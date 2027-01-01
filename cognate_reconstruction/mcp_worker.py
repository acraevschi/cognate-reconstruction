"""Fresh-process line-delimited JSON worker for ``cognate_reconstruction.mcp_server``.

Launched as ``python -m cognate_reconstruction.mcp_worker`` by
``SubprocessWorkspaceSessionManager`` on every ``load_wordlist_workspace`` call with
an ``input_path`` or ``checkpoint_path``. Because each loaded session runs inside a
brand-new Python interpreter, edits to ``cognate_reconstruction/*.py`` (including
workspace logic, sound-change rules, evaluators, and MCP response compaction) are
picked up automatically without restarting the persistent Antigravity stdio MCP server.

Wire framing:
- Request (stdin): one compact UTF-8 JSON object per line with ``id`` and ``op`` in
  ``{"call_tool", "mark_inactive", "ping", "shutdown"}``.
- Response (stdout): one compact UTF-8 JSON object per line with ``id``, ``ok``, and
  ``result`` or ``error``.
- Stdout isolation: ``main()`` duplicates OS fd 1 to a private protocol stream and
  redirects both fd 1 and ``sys.stdout`` to ``sys.stderr`` *before* importing heavy
  modules, so accidental ``print()`` calls or library output can never corrupt framing.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import logging
import os
import sys
import traceback
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, TextIO

if TYPE_CHECKING:
    from cognate_reconstruction.mcp_server import WorkspaceSessionManager

logger = logging.getLogger(__name__)


def _write_protocol_line(out_stream: TextIO, payload: Mapping[str, Any]) -> None:
    # ensure_ascii=True prevents lone-surrogate UnicodeEncodeError on UTF-8 pipes;
    # json.loads on the parent restores all IPA/Unicode strings losslessly.
    line = json.dumps(payload, ensure_ascii=True, separators=(",", ":"))
    out_stream.write(line + "\n")
    out_stream.flush()


def handle_worker_request(
    request: Mapping[str, Any],
    manager: WorkspaceSessionManager,
) -> tuple[dict[str, Any], bool]:
    """Execute one decoded JSON worker request and return ``(response, should_exit)``."""
    from cognate_reconstruction.mcp_server import serialize_call_tool_result

    req_id = request.get("id")
    op = request.get("op")

    if op == "ping":
        session = manager.session
        return (
            {
                "id": req_id,
                "ok": True,
                "result": {
                    "pid": os.getpid(),
                    "has_session": session is not None,
                    "session_id": session.session_id if session is not None else None,
                    "rev": session.workspace.rev if session is not None else None,
                    "status_file": str(manager.status_file),
                },
            },
            False,
        )

    if op == "call_tool":
        name = request.get("name")
        arguments = request.get("arguments")
        if not isinstance(name, str) or not name:
            return (
                {
                    "id": req_id,
                    "ok": False,
                    "error": {
                        "code": "invalid-request",
                        "error_type": "ValueError",
                        "message": "call_tool requires a non-empty string 'name'.",
                    },
                },
                False,
            )
        if arguments is not None and not isinstance(arguments, Mapping):
            return (
                {
                    "id": req_id,
                    "ok": False,
                    "error": {
                        "code": "invalid-request",
                        "error_type": "ValueError",
                        "message": "call_tool 'arguments' must be a JSON object or null.",
                    },
                },
                False,
            )
        with contextlib.redirect_stdout(sys.stderr):
            tool_result = manager.call_tool(name, arguments)
        return (
            {
                "id": req_id,
                "ok": True,
                "result": serialize_call_tool_result(tool_result),
            },
            False,
        )

    if op == "mark_inactive":
        with contextlib.redirect_stdout(sys.stderr):
            manager.mark_inactive()
        return (
            {
                "id": req_id,
                "ok": True,
                "result": {"marked_inactive": True},
            },
            False,
        )

    if op == "shutdown":
        with contextlib.redirect_stdout(sys.stderr):
            manager.mark_inactive()
        return (
            {
                "id": req_id,
                "ok": True,
                "result": {"shutdown": True},
            },
            True,
        )

    return (
        {
            "id": req_id,
            "ok": False,
            "error": {
                "code": "unknown-op",
                "error_type": "ValueError",
                "message": f"Unknown worker op: {op!r}",
            },
        },
        False,
    )


def run_worker(
    in_stream: TextIO,
    out_stream: TextIO,
    manager: WorkspaceSessionManager,
) -> None:
    """Serve line-delimited JSON requests until ``shutdown`` or stdin EOF."""
    marked_inactive = False
    try:
        for raw_line in in_stream:
            stripped = raw_line.strip()
            if not stripped:
                continue
            req_id: Any = None
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError as exc:
                _write_protocol_line(
                    out_stream,
                    {
                        "id": None,
                        "ok": False,
                        "error": {
                            "code": "invalid-json",
                            "error_type": "JSONDecodeError",
                            "message": str(exc),
                        },
                    },
                )
                continue

            if not isinstance(parsed, Mapping):
                _write_protocol_line(
                    out_stream,
                    {
                        "id": None,
                        "ok": False,
                        "error": {
                            "code": "invalid-request",
                            "error_type": "TypeError",
                            "message": "Worker request must be a JSON object.",
                        },
                    },
                )
                continue

            req_id = parsed.get("id")
            op = parsed.get("op")
            try:
                response, should_exit = handle_worker_request(parsed, manager)
                if op in {"mark_inactive", "shutdown"}:
                    marked_inactive = True
                elif op == "call_tool":
                    marked_inactive = False
            except Exception as exc:  # pragma: no cover - defensive guard
                traceback.print_exc(file=sys.stderr)
                response = {
                    "id": req_id,
                    "ok": False,
                    "error": {
                        "code": "worker-exception",
                        "error_type": type(exc).__name__,
                        "message": str(exc),
                    },
                }
                should_exit = False

            try:
                _write_protocol_line(out_stream, response)
            except BrokenPipeError:
                break

            if should_exit:
                break
    except (BrokenPipeError, KeyboardInterrupt):
        pass
    finally:
        if not marked_inactive:
            try:
                with contextlib.redirect_stdout(sys.stderr):
                    manager.mark_inactive()
            except Exception:  # pragma: no cover - shutdown safety
                pass


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="cognate_reconstruction.mcp_worker",
        description="Line-delimited JSON worker process for cognate_reconstruction.mcp_server.",
    )
    parser.add_argument("--status-file", default=None)
    parser.add_argument("--app-html-path", default=None)
    parser.add_argument("--default-runs-dir", default=None)
    parser.add_argument("--workspace-root", default=None)
    parser.add_argument(
        "--log-level",
        default=os.environ.get("COGNATE_MCP_LOG_LEVEL", "WARNING").upper(),
    )
    return parser.parse_args(argv)


def _isolate_protocol_stdout() -> tuple[TextIO, bool]:
    """Move OS fd 1 onto a private protocol stream and route fd 1 + sys.stdout to stderr."""
    try:
        raw_stdout_fd = sys.stdout.fileno()
        raw_stderr_fd = sys.stderr.fileno()
        sys.stdout.flush()
        proto_fd = os.dup(raw_stdout_fd)
        os.dup2(raw_stderr_fd, raw_stdout_fd)
        sys.stdout = sys.stderr
        proto_out = os.fdopen(proto_fd, "w", encoding="utf-8", closefd=True)
        return proto_out, True
    except (AttributeError, OSError, io.UnsupportedOperation):
        proto_out = sys.stdout
        sys.stdout = sys.stderr
        return proto_out, False


def main(argv: Sequence[str] | None = None) -> None:
    proto_out, owns_proto_out = _isolate_protocol_stdout()
    try:
        args = _parse_args(argv)
        logging.basicConfig(
            level=args.log_level,
            stream=sys.stderr,
        )
        # Import lazily AFTER stdout isolation so any import-time prints go to stderr.
        from cognate_reconstruction.mcp_server import WorkspaceSessionManager

        manager = WorkspaceSessionManager(
            status_file=args.status_file,
            app_html_path=args.app_html_path,
            default_runs_dir=args.default_runs_dir,
            workspace_root=args.workspace_root,
        )
        run_worker(sys.stdin, proto_out, manager)
    finally:
        if owns_proto_out:
            try:
                proto_out.close()
            except Exception:
                pass


__all__ = [
    "handle_worker_request",
    "main",
    "run_worker",
]


if __name__ == "__main__":
    main()
