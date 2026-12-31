#!/usr/bin/env python3
"""Antigravity Stop lifecycle hook ensuring active FamilyWorkspace sessions finalize cleanly.

Reads camelCase protojson Stop hook payload from stdin and writes strict protojson
Stop hook output to stdout:
- Returns {"decision": "continue", "reason": "..."} when an active workspace session
  is not yet finalized and continuationActive is False (normal completion only).
- Returns {} to allow stopping cleanly when no session is loaded, the session is
  already finalized, continuationActive is True, or termination was an error/cancel/limit.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

ENV_STATUS_FILE = "COGNATE_MCP_STATUS_FILE"
CONTINUE_REASON = (
    "Workspace is not finalized yet; call finalize_reconstruction before concluding."
)
_NORMAL_TERMINATION_REASONS = frozenset({"", "NO_TOOL_CALL"})


def _candidate_status_paths(payload: dict[str, Any]) -> list[Path]:
    paths: list[Path] = []
    explicit = os.environ.get(ENV_STATUS_FILE, "").strip()
    if explicit:
        paths.append(Path(explicit).expanduser())
        return paths

    plugin_data = os.environ.get("PLUGIN_DATA", "").strip()
    if plugin_data:
        paths.append(Path(plugin_data).expanduser() / "active_session_status.json")

    roots: list[str] = []
    cwd = payload.get("cwd")
    if isinstance(cwd, str) and cwd.strip():
        roots.append(cwd.strip())
    workspace_paths = payload.get("workspacePaths")
    if isinstance(workspace_paths, list):
        for item in workspace_paths:
            if isinstance(item, str) and item.strip():
                roots.append(item.strip())

    # Fallback: repository root 4 levels above <repo>/.agents/plugins/cognate-reconstructor/scripts/stop_hook.py
    repo_fallback = Path(__file__).resolve().parents[4]
    roots.append(str(repo_fallback))

    seen_digests: set[str] = set()
    tmp_dir = Path(tempfile.gettempdir())
    for raw_root in roots:
        try:
            resolved = str(Path(raw_root).expanduser().resolve())
        except OSError:
            continue
        digest = hashlib.sha256(resolved.encode("utf-8")).hexdigest()[:12]
        if digest in seen_digests:
            continue
        seen_digests.add(digest)
        paths.append(tmp_dir / f"cognate-reconstructor-session-{digest}.json")

    return paths


def _checkpoint_is_finalized(checkpoint_path: str | None) -> bool:
    if not checkpoint_path:
        return False
    path = Path(checkpoint_path).expanduser()
    if not path.is_file():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    ws_session = data.get("workspace_session")
    if isinstance(ws_session, dict) and ws_session.get("finalized") is True:
        return True
    return False


def _conversation_used_cognate_workspace(payload: dict[str, Any]) -> bool:
    """Return True iff this conversation invoked cognate-reconstructor MCP workspace tools.

    Prevents the plugin's global Stop hook from blocking unrelated coding conversations
    when a comparative-reconstructor run is actively in progress in another chat.
    When ``transcriptPath`` is omitted (e.g. minimal unit-test payloads), returns True.
    """
    raw_path = payload.get("transcriptPath")
    if not isinstance(raw_path, str) or not raw_path.strip():
        return True
    transcript = Path(raw_path.strip()).expanduser()
    if not transcript.is_file():
        return False
    try:
        with transcript.open("r", encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                if "cognate-reconstructor" not in line and "load_wordlist_workspace" not in line:
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(entry, dict):
                    continue
                tool_calls = entry.get("tool_calls")
                if not isinstance(tool_calls, list):
                    continue
                for tc in tool_calls:
                    if not isinstance(tc, dict):
                        continue
                    tname = str(tc.get("name") or "")
                    if (
                        tname.startswith("mcp_cognate-reconstructor_")
                        or tname == "load_wordlist_workspace"
                        or tname.endswith("_load_wordlist_workspace")
                    ):
                        return True
                    if tname == "call_mcp_tool":
                        args = tc.get("arguments")
                        if isinstance(args, dict) and str(args.get("ServerName") or "").startswith(
                            "cognate-reconstructor"
                        ):
                            return True
    except OSError:
        return False
    return False


def evaluate_stop_hook(payload: dict[str, Any]) -> dict[str, Any]:
    """Compute the strict protojson Stop hook response for ``payload``."""
    if bool(payload.get("continuationActive", False)):
        return {}

    termination_reason = str(payload.get("terminationReason") or "").strip()
    if termination_reason not in _NORMAL_TERMINATION_REASONS:
        return {}

    if not _conversation_used_cognate_workspace(payload):
        return {}

    status_data: dict[str, Any] | None = None
    for candidate in _candidate_status_paths(payload):
        if not candidate.is_file():
            continue
        try:
            loaded = json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(loaded, dict):
            status_data = loaded
            break

    if not status_data:
        return {}

    if not bool(status_data.get("active", False)):
        return {}

    if bool(status_data.get("finalized", False)):
        return {}

    if _checkpoint_is_finalized(status_data.get("checkpoint_path")):
        return {}

    return {
        "decision": "continue",
        "reason": CONTINUE_REASON,
    }


def main() -> int:
    raw = sys.stdin.read()
    if not raw.strip():
        payload: dict[str, Any] = {}
    else:
        try:
            parsed = json.loads(raw)
            payload = parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            # Fail open on malformed input per Antigravity hook contract.
            sys.stdout.write("{}\n")
            return 0

    result = evaluate_stop_hook(payload)
    sys.stdout.write(json.dumps(result) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
