"""Validation tests for the Antigravity plugin manifests, agent definition, and Stop hook."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from cognate_reconstruction.mcp_server import (
    ENV_STATUS_FILE,
    WorkspaceSessionManager,
)
from cognate_reconstruction.schemas.wordlist_input import (
    InputForm,
    TaxonSpec,
    WordlistInput,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
PLUGIN_DIR = REPO_ROOT / ".agents" / "plugins" / "cognate-reconstructor"
STOP_HOOK_SCRIPT = PLUGIN_DIR / "scripts" / "stop_hook.py"

ALLOWED_PLUGIN_JSON_KEYS = frozenset(
    {
        "$schema",
        "name",
        "displayName",
        "description",
        "version",
        "disabled",
        "logo",
        "suggestedPrompts",
        "skills",
        "author",
        "homepage",
        "repository",
        "license",
        "keywords",
        "extensions",
    }
)


def _parse_agent_frontmatter(md_text: str) -> tuple[dict[str, Any], str]:
    """Minimal deterministic YAML frontmatter parser for agent markdown validation."""
    lines = md_text.splitlines()
    assert lines and lines[0].strip() == "---", "Agent file must start with YAML frontmatter ---"
    end_idx = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    assert end_idx is not None, "Agent YAML frontmatter missing closing ---"

    fm_lines = lines[1:end_idx]
    body = "\n".join(lines[end_idx + 1 :])

    data: dict[str, Any] = {}
    i = 0
    while i < len(fm_lines):
        line = fm_lines[i]
        if not line.strip() or line.strip().startswith("#"):
            i += 1
            continue
        assert ":" in line, f"Unexpected frontmatter line: {line!r}"
        key, rest = line.split(":", 1)
        key = key.strip()
        val = rest.strip()
        if val in {">-", "|", ">", "|-"}:
            block: list[str] = []
            i += 1
            while i < len(fm_lines) and (fm_lines[i].startswith("  ") or not fm_lines[i].strip()):
                block.append(fm_lines[i].strip())
                i += 1
            data[key] = " ".join(s for s in block if s)
            continue
        if val == "":
            items: list[str] = []
            i += 1
            while i < len(fm_lines) and fm_lines[i].startswith("  - "):
                items.append(fm_lines[i].strip()[2:].strip())
                i += 1
            data[key] = items
            continue
        if val == "true":
            data[key] = True
        elif val == "false":
            data[key] = False
        else:
            data[key] = val.strip('"').strip("'")
        i += 1
    return data, body


def _run_stop_hook(
    stdin_payload: dict[str, Any] | str,
    *,
    env_overrides: dict[str, str] | None = None,
) -> tuple[int, dict[str, Any]]:
    env = os.environ.copy()
    env.pop(ENV_STATUS_FILE, None)
    env.pop("PLUGIN_DATA", None)
    if env_overrides:
        env.update(env_overrides)
    raw_in = (
        stdin_payload
        if isinstance(stdin_payload, str)
        else json.dumps(stdin_payload)
    )
    proc = subprocess.run(
        [sys.executable, str(STOP_HOOK_SCRIPT)],
        input=raw_in,
        text=True,
        capture_output=True,
        cwd=str(PLUGIN_DIR),
        env=env,
        timeout=10,
        check=False,
    )
    parsed = json.loads(proc.stdout.strip()) if proc.stdout.strip() else {}
    return proc.returncode, parsed


def test_plugin_json_schema_compliance() -> None:
    manifest_path = PLUGIN_DIR / "plugin.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # Strict additionalProperties=false compliance
    unknown_keys = set(manifest.keys()) - ALLOWED_PLUGIN_JSON_KEYS
    assert not unknown_keys, f"Disallowed plugin.json keys: {unknown_keys}"

    assert re.match(r"^[a-z0-9]+(-[a-z0-9]+)*$", manifest["name"])
    assert manifest["name"] == "cognate-reconstructor"
    assert isinstance(manifest["displayName"], str) and manifest["displayName"]
    assert isinstance(manifest["description"], str) and len(manifest["description"]) >= 20
    assert isinstance(manifest["version"], str)

    prompts = manifest["suggestedPrompts"]
    assert isinstance(prompts, list) and 1 <= len(prompts) <= 3
    for prompt in prompts:
        assert isinstance(prompt, str) and prompt.strip()

    logo_rel = manifest.get("logo")
    assert logo_rel
    logo_path = PLUGIN_DIR / logo_rel
    assert logo_path.is_file()
    assert logo_path.suffix == ".svg"
    assert "<svg" in logo_path.read_text(encoding="utf-8")


def test_mcp_config_json_compliance() -> None:
    cfg_path = PLUGIN_DIR / "mcp_config.json"
    assert cfg_path.is_file()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert "mcpServers" in cfg
    servers = cfg["mcpServers"]
    # Short server key "ws" keeps all mcp_cognate-reconstructor_ws_<tool> names <= 64 chars
    assert "ws" in servers
    srv = servers["ws"]
    assert srv["command"] == "/opt/anaconda3/envs/llm_reconstruction/bin/python"
    assert srv["args"] == ["-m", "cognate_reconstruction.mcp_server"]
    # Per build-plugins.md checklist: do not duplicate PLUGIN_ROOT / PLUGIN_DATA in env
    env_map = srv.get("env", {})
    assert "PLUGIN_ROOT" not in env_map
    assert "PLUGIN_DATA" not in env_map

    # Every model-visible tool must be marked eager=true and stay strictly <= 64 chars total
    mgr = WorkspaceSessionManager()
    expected_visible = set(mgr.model_visible_tool_names())
    tools_cfg = srv.get("tools", {})
    assert set(tools_cfg.keys()) == expected_visible
    for name in expected_visible:
        assert tools_cfg[name].get("eager") is True, f"Tool {name} must be eager"
        full_name = f"mcp_cognate-reconstructor_ws_{name}"
        assert len(full_name) <= 64, f"MCP tool name exceeds 64-char limit: {full_name} ({len(full_name)})"

    # App-only helpers and dead-letter compact_context must NOT be marked eager
    assert "get_workspace_snapshot" not in tools_cfg
    assert "get_workspace_diff" not in tools_cfg
    assert "compact_context" not in tools_cfg


def test_hooks_json_structure_and_script() -> None:
    hooks_path = PLUGIN_DIR / "hooks.json"
    assert hooks_path.is_file()
    hooks = json.loads(hooks_path.read_text(encoding="utf-8"))
    assert isinstance(hooks, dict) and hooks
    guard = hooks["workspace-finalization-guard"]
    assert guard.get("enabled", True) is True
    stop_handlers = guard["Stop"]
    # Stop must be a flat list of handler objects (no matcher/hooks wrapper)
    assert isinstance(stop_handlers, list) and len(stop_handlers) == 1
    handler = stop_handlers[0]
    assert handler.get("type", "command") == "command"
    assert "matcher" not in handler
    assert "./scripts/stop_hook.py" in handler["command"]
    assert "${PLUGIN_ROOT}" not in handler["command"]
    assert STOP_HOOK_SCRIPT.is_file()
    assert os.access(STOP_HOOK_SCRIPT, os.X_OK)


def test_comparative_reconstructor_agent_frontmatter_and_tools() -> None:
    agent_path = PLUGIN_DIR / "agents" / "comparative-reconstructor.md"
    assert agent_path.is_file()
    md_text = agent_path.read_text(encoding="utf-8")
    fm, body = _parse_agent_frontmatter(md_text)

    assert fm["name"] == "comparative-reconstructor"
    assert fm["mainAgent"] is True
    assert fm["subagent"] is True
    assert fm["excludeDefaultComponents"] is True
    assert fm["model"] == "pro"
    assert fm["inheritMcp"] is True

    tools = fm["tools"]
    assert isinstance(tools, list)
    # Antigravity agent `tools:` allowlists static built-in registry tools only (MCP tools come via inheritMcp).
    # Listing `mcp_*` or dynamic `call_mcp_tool` in `tools:` causes `unknown component: tool "..." not found in registry`.
    assert "send_message" in tools
    assert "call_mcp_tool" not in tools
    assert not any(t.startswith("mcp_") for t in tools)
    # Strict blind zero-leakage isolation: no built-in filesystem or shell tools!
    for forbidden_builtin in ("read_file", "write_file", "edit_file", "run_command", "search_web"):
        assert forbidden_builtin not in tools

    # Prompt instructions must cover load_wordlist_workspace, /compact -> read_working_board, and core playbook
    assert "mcp_cognate-reconstructor_ws_load_wordlist_workspace" in body
    assert "mcp_cognate-reconstructor_ws_read_working_board" in body
    assert "mcp_cognate-reconstructor_ws_finalize_reconstruction" in body
    assert "load_wordlist_workspace" in body
    assert "/compact" in body
    assert "read_working_board" in body
    assert "finalize_reconstruction" in body
    assert "Polytomy-First Topology" in body
    assert "Merger-Asymmetry Rooting" in body


def test_stop_hook_decision_matrix(tmp_path: Path) -> None:
    status_file = tmp_path / "status.json"
    env = {ENV_STATUS_FILE: str(status_file)}

    # 1. No session loaded (status file absent) -> allow stop ({})
    rc, out = _run_stop_hook(
        {
            "hookEventName": "Stop",
            "continuationActive": False,
            "terminationReason": "NO_TOOL_CALL",
            "cwd": str(tmp_path),
        },
        env_overrides=env,
    )
    assert rc == 0
    assert out == {}

    # 2. Active unfinalized session + !continuationActive -> continue
    status_file.write_text(
        json.dumps(
            {
                "active": True,
                "session_id": "s1",
                "rev": 4,
                "finalized": False,
            }
        ),
        encoding="utf-8",
    )
    rc, out = _run_stop_hook(
        {
            "hookEventName": "Stop",
            "continuationActive": False,
            "terminationReason": "NO_TOOL_CALL",
            "cwd": str(tmp_path),
        },
        env_overrides=env,
    )
    assert rc == 0
    assert out == {
        "decision": "continue",
        "reason": "Workspace is not finalized yet; call finalize_reconstruction before concluding.",
    }

    # 3. Active unfinalized session + continuationActive=True -> allow stop (no infinite loop)
    rc, out = _run_stop_hook(
        {
            "hookEventName": "Stop",
            "continuationActive": True,
            "terminationReason": "NO_TOOL_CALL",
            "cwd": str(tmp_path),
        },
        env_overrides=env,
    )
    assert rc == 0
    assert out == {}

    # 4. Active unfinalized session + USER_CANCELED / ERROR / MAX_INVOCATIONS -> allow stop
    for reason in ("USER_CANCELED", "ERROR", "MAX_INVOCATIONS", "MAX_TOKEN_BUDGET_EXCEEDED"):
        rc, out = _run_stop_hook(
            {
                "hookEventName": "Stop",
                "continuationActive": False,
                "terminationReason": reason,
                "cwd": str(tmp_path),
            },
            env_overrides=env,
        )
        assert rc == 0
        assert out == {}, f"Expected allow-stop on terminationReason={reason}"

    # 5. Active finalized session -> allow stop
    status_file.write_text(
        json.dumps(
            {
                "active": True,
                "session_id": "s1",
                "rev": 10,
                "finalized": True,
            }
        ),
        encoding="utf-8",
    )
    rc, out = _run_stop_hook(
        {
            "hookEventName": "Stop",
            "continuationActive": False,
            "terminationReason": "NO_TOOL_CALL",
            "cwd": str(tmp_path),
        },
        env_overrides=env,
    )
    assert rc == 0
    assert out == {}

    # 6. Status file stale (finalized=False) but checkpoint.json on disk is finalized -> allow stop
    fake_ckpt = tmp_path / "checkpoint.json"
    fake_ckpt.write_text(
        json.dumps({"workspace_session": {"finalized": True}}),
        encoding="utf-8",
    )
    status_file.write_text(
        json.dumps(
            {
                "active": True,
                "session_id": "s1",
                "rev": 10,
                "finalized": False,
                "checkpoint_path": str(fake_ckpt),
            }
        ),
        encoding="utf-8",
    )
    rc, out = _run_stop_hook(
        {
            "hookEventName": "Stop",
            "continuationActive": False,
            "terminationReason": "NO_TOOL_CALL",
            "cwd": str(tmp_path),
        },
        env_overrides=env,
    )
    assert rc == 0
    assert out == {}

    # 7. Inactive session (active=False) -> allow stop
    status_file.write_text(
        json.dumps({"active": False, "finalized": False}),
        encoding="utf-8",
    )
    rc, out = _run_stop_hook(
        {
            "hookEventName": "Stop",
            "continuationActive": False,
            "terminationReason": "NO_TOOL_CALL",
            "cwd": str(tmp_path),
        },
        env_overrides=env,
    )
    assert rc == 0
    assert out == {}

    # 8. Malformed stdin JSON fails open with exit 0 and {}
    rc, out = _run_stop_hook("{not-valid-json", env_overrides=env)
    assert rc == 0
    assert out == {}


def test_stop_hook_integration_with_workspace_session_manager(tmp_path: Path) -> None:
    """Verify stop_hook.py reads status written by WorkspaceSessionManager via PLUGIN_DATA."""
    plugin_data = tmp_path / "plugin_data"
    status_file = plugin_data / "active_session_status.json"

    taxa = (
        TaxonSpec(taxon_id="A", origin="attested"),
        TaxonSpec(taxon_id="B", origin="attested"),
        TaxonSpec(taxon_id="C", origin="attested"),
    )
    concepts = tuple(f"C{i:03d}" for i in range(1, 11))
    forms = tuple(
        InputForm(form_id=f"{t.taxon_id}:{c}:1", taxon_id=t.taxon_id, concept_id=c, segments=("p", "a", "t", "a"))
        for c in concepts
        for t in taxa
    )
    wl_path = tmp_path / "wl.json"
    wl_path.write_text(
        WordlistInput(dataset_id="hook_int", taxa=taxa, concept_ids=concepts, forms=forms).model_dump_json(),
        encoding="utf-8",
    )

    mgr = WorkspaceSessionManager(
        status_file=status_file,
        default_runs_dir=tmp_path / "runs",
        workspace_root=tmp_path,
    )
    assert not mgr.call_tool(
        "load_wordlist_workspace",
        {"input_path": str(wl_path), "runs_dir": str(tmp_path / "runs")},
    ).is_error

    # Via PLUGIN_DATA env var (exact Antigravity plugin runtime mechanism)
    rc, out = _run_stop_hook(
        {
            "hookEventName": "Stop",
            "continuationActive": False,
            "terminationReason": "NO_TOOL_CALL",
            "cwd": str(tmp_path),
        },
        env_overrides={"PLUGIN_DATA": str(plugin_data)},
    )
    assert rc == 0
    assert out["decision"] == "continue"

    # When manager marks session inactive on clean shutdown, Stop hook allows stopping
    mgr.mark_inactive()
    rc, out = _run_stop_hook(
        {
            "hookEventName": "Stop",
            "continuationActive": False,
            "terminationReason": "NO_TOOL_CALL",
            "cwd": str(tmp_path),
        },
        env_overrides={"PLUGIN_DATA": str(plugin_data)},
    )
    assert rc == 0
    assert out == {}


def test_stop_hook_scopes_strictly_to_conversations_using_cognate_tools(tmp_path: Path) -> None:
    """Unrelated coding chats must NOT be blocked while a parallel reconstruction runs."""
    status_file = tmp_path / "status_scoped.json"
    status_file.write_text(
        json.dumps({"active": True, "session_id": "s_live", "rev": 2, "finalized": False}),
        encoding="utf-8",
    )
    env = {ENV_STATUS_FILE: str(status_file)}

    # Unrelated conversation transcript (even if it mentions cognate-reconstructor in prose/shell)
    coding_transcript = tmp_path / "coding_transcript.jsonl"
    coding_transcript.write_text(
        json.dumps({"type": "PLANNER_RESPONSE", "tool_calls": [{"name": "run_command"}], "content": "Checked cognate-reconstructor_ws"}) + "\n",
        encoding="utf-8",
    )
    rc, out = _run_stop_hook(
        {
            "hookEventName": "Stop",
            "continuationActive": False,
            "terminationReason": "NO_TOOL_CALL",
            "cwd": str(tmp_path),
            "transcriptPath": str(coding_transcript),
        },
        env_overrides=env,
    )
    assert rc == 0
    assert out == {}

    # Owning reconstruction conversation transcript with actual cognate MCP tool call -> continues
    recon_transcript = tmp_path / "recon_transcript.jsonl"
    recon_transcript.write_text(
        json.dumps({
            "type": "PLANNER_RESPONSE",
            "tool_calls": [{"name": "mcp_cognate-reconstructor_ws_load_wordlist_workspace"}],
        }) + "\n",
        encoding="utf-8",
    )
    rc2, out2 = _run_stop_hook(
        {
            "hookEventName": "Stop",
            "continuationActive": False,
            "terminationReason": "NO_TOOL_CALL",
            "cwd": str(tmp_path),
            "transcriptPath": str(recon_transcript),
        },
        env_overrides=env,
    )
    assert rc2 == 0
    assert out2["decision"] == "continue"
