"""Comprehensive pytest suite for cognate_reconstruction.mcp_server."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from mcp.client.session import ClientSession
from mcp.shared.memory import create_client_server_memory_streams

from cognate_reconstruction.agent.family_orchestrator import (
    build_initial_family_user_message,
)
from cognate_reconstruction.agent.tools.workspace_tools import (
    default_workspace_tool_registry,
)
from cognate_reconstruction.hitl.events import load_events_jsonl
from cognate_reconstruction.mcp_server import (
    APP_ONLY_TOOL_META,
    AUX_PANE_TOOL_META,
    ENV_MCP_APP_HTML,
    MAX_MCP_INITIAL_MESSAGE_BYTES,
    MAX_MCP_INLINE_RESPONSE_BYTES,
    MCP_APP_MIME_TYPE,
    UI_RESOURCE_META,
    UI_RESOURCE_URI,
    WORKSPACE_MUTATING_UI_TOOLS,
    WorkspaceSessionManager,
    _render_mcp_initial_user_message,
    compact_mcp_tool_response,
    create_mcp_server,
)
from cognate_reconstruction.schemas.wordlist_input import (
    InputForm,
    TaxonSpec,
    WordlistInput,
)
from cognate_reconstruction.traversal.checkpoint import (
    CHECKPOINT_SCHEMA_VERSION_V4,
    CheckpointStore,
    WorkspaceSessionCheckpoint,
)
from cognate_reconstruction.workspace.snapshots import reconstruct_snapshots_from_journal


def _build_synthetic_wordlist(dataset_id: str = "mcp_test_family") -> WordlistInput:
    """Create a clean 12-concept, 4-taxon family with p > f shared by A & B plus 1 loan in D."""
    taxa = (
        TaxonSpec(taxon_id="A", origin="attested"),
        TaxonSpec(taxon_id="B", origin="attested"),
        TaxonSpec(taxon_id="C", origin="attested"),
        TaxonSpec(taxon_id="D", origin="attested"),
    )
    stems: list[tuple[str, tuple[str, ...]]] = [
        ("C001", ("p", "a", "t", "a")),
        ("C002", ("p", "i", "k", "a")),
        ("C003", ("p", "u", "n", "a")),
        ("C004", ("p", "a", "l", "a")),
        ("C005", ("p", "o", "r", "a")),
        ("C006", ("p", "e", "m", "a")),
        ("C007", ("t", "a", "k", "a")),
        ("C008", ("k", "a", "n", "a")),
        ("C009", ("m", "a", "t", "a")),
        ("C010", ("s", "a", "l", "a")),
        ("C011", ("l", "a", "m", "a")),
        ("C012", ("n", "a", "p", "a")),
    ]
    concepts = tuple(cid for cid, _ in stems)
    forms: list[InputForm] = []
    for cid, proto in stems:
        ab_segs = tuple("f" if s == "p" else s for s in proto)
        forms.append(InputForm(form_id=f"A:{cid}:1", taxon_id="A", concept_id=cid, segments=ab_segs))
        forms.append(InputForm(form_id=f"B:{cid}:1", taxon_id="B", concept_id=cid, segments=ab_segs))
        forms.append(InputForm(form_id=f"C:{cid}:1", taxon_id="C", concept_id=cid, segments=proto))
        # Plant a clear anomalous loan in D for C012
        d_segs = ("q", "o", "z", "u") if cid == "C012" else proto
        forms.append(InputForm(form_id=f"D:{cid}:1", taxon_id="D", concept_id=cid, segments=d_segs))

    return WordlistInput(
        dataset_id=dataset_id,
        taxa=taxa,
        concept_ids=concepts,
        forms=tuple(forms),
    )


def _write_wordlist_json(tmp_path: Path, wl: WordlistInput | None = None) -> Path:
    data = wl or _build_synthetic_wordlist()
    path = tmp_path / f"{data.dataset_id}.json"
    path.write_text(data.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return path


def _write_cldf_wordlist(cldf_dir: Path, wl: WordlistInput) -> Path:
    """Write a valid pycldf Wordlist directory."""
    from pycldf import Wordlist

    cldf_dir.mkdir(parents=True, exist_ok=True)
    ds = Wordlist.in_dir(cldf_dir)
    ds.add_component("LanguageTable")
    ds.add_component("ParameterTable")
    ds.write(
        LanguageTable=[{"ID": t.taxon_id, "Name": t.taxon_id} for t in wl.taxa],
        ParameterTable=[{"ID": c, "Name": c} for c in wl.concept_ids],
        FormTable=[
            {
                "ID": f.form_id.replace(":", "_"),
                "Language_ID": f.taxon_id,
                "Parameter_ID": f.concept_id,
                "Value": "".join(f.segments),
                "Form": "".join(f.segments),
                "Segments": list(f.segments),
            }
            for f in wl.forms
        ],
    )
    return cldf_dir


def _write_synthphylo_solver_input(tmp_path: Path) -> Path:
    """Create a valid zero-leakage SynthPhylo blind solver_input/ bundle."""
    from pycldf import Wordlist

    from cognate_reconstruction.ingestion.synthphylo import (
        compute_cldf_directory_sha256,
    )

    bundle_root = tmp_path / "synth_bundle"
    solver_dir = bundle_root / "solver_input"
    cldf_dir = solver_dir / "cldf"
    cldf_dir.mkdir(parents=True, exist_ok=True)

    ds = Wordlist.in_dir(cldf_dir)
    ds.add_component("LanguageTable")
    ds.add_component("ParameterTable")
    # Strip geographical/glottolog metadata columns forbidden in blind solver_input
    forbidden_lang_cols = {"Glottocode", "ISO639P3code", "Latitude", "Longitude", "Macroarea"}
    ds["LanguageTable"].tableSchema.columns = [
        col for col in ds["LanguageTable"].tableSchema.columns if col.name not in forbidden_lang_cols
    ]

    taxa = ("L01", "L02", "L03", "L04")
    concepts = tuple(f"CONCEPT_{i:03d}" for i in range(1, 13))
    lang_rows = [{"ID": tid, "Name": tid} for tid in taxa]
    param_rows = [{"ID": cid, "Name": cid} for cid in concepts]
    form_rows: list[dict[str, Any]] = []
    idx = 0
    for cid in concepts:
        for tid in taxa:
            idx += 1
            segs = ["f", "a", "t", "a"] if tid in {"L01", "L02"} else ["p", "a", "t", "a"]
            form_rows.append(
                {
                    "ID": f"F{idx:05d}",
                    "Language_ID": tid,
                    "Parameter_ID": cid,
                    "Value": "".join(segs),
                    "Form": "".join(segs),
                    "Segments": segs,
                }
            )

    ds.write(
        LanguageTable=lang_rows,
        ParameterTable=param_rows,
        FormTable=form_rows,
    )

    (solver_dir / "blind_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "synthphylo-blind-input-v1",
                "dataset_id": "synth_mcp_family",
                "taxon_count": len(taxa),
                "concept_count": len(concepts),
                "form_count": len(form_rows),
                "include_paradigms": False,
                "has_leaf_phoneme_classes": False,
                "cldf_sha256": compute_cldf_directory_sha256(cldf_dir),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return bundle_root


def test_dynamic_tool_registration_preserves_schemas_and_meta(tmp_path: Path) -> None:
    mgr = WorkspaceSessionManager(
        status_file=tmp_path / "status.json",
        workspace_root=tmp_path,
    )
    mcp_tools = mgr.list_tools()
    by_name = {t.name: t for t in mcp_tools}

    expected_registry = default_workspace_tool_registry(
        include_paradigms=True,
        enable_ask_linguist=False,
        enable_promotion_tools=True,
    )
    expected_defs = {d.name: d for d in expected_registry.definitions()}

    # Dead-letter compact_context must NOT be registered in MCP mode (Antigravity manages compaction natively).
    assert "compact_context" not in by_name
    expected_defs.pop("compact_context", None)

    # Every active FamilyWorkspace tool must be registered with exact parameter keys/order/required
    # and compact wire schema sizing so all 39 model-visible tools fit Antigravity's eager MCP budget.
    total_wire_bytes = 0
    for tool_name, expected_def in expected_defs.items():
        assert tool_name in by_name, f"Missing workspace tool {tool_name}"
        mcp_tool = by_name[tool_name]
        assert list(mcp_tool.input_schema.get("properties", {}).keys()) == list(
            expected_def.parameters.get("properties", {}).keys()
        )
        assert mcp_tool.input_schema.get("required") == expected_def.parameters.get("required")
        assert mcp_tool.description

    # Curated hints preserved on error-prone fields despite compact wire schemas
    assert "EXT_SUBSTRATE" in by_name["mark_borrowing"].input_schema["properties"]["donor"].get("description", "")
    assert "STRESS" in by_name["edit_branch_rules"].input_schema["properties"]["rules"].get("description", "")
    assert "direct children" in by_name["propose_clade"].input_schema["properties"]["children"].get("description", "")

    for visible_name in mgr.model_visible_tool_names():
        mcp_tool = by_name[visible_name]
        wire_blob = json.dumps(
            {
                "name": mcp_tool.name,
                "description": mcp_tool.description,
                "parameters": mcp_tool.input_schema,
            },
            separators=(",", ":"),
        )
        wire_bytes = len(wire_blob.encode("utf-8"))
        assert wire_bytes <= 1_400, (
            f"Compact wire schema for {visible_name} is {wire_bytes} B (> 1400 B eager cap)"
        )
        total_wire_bytes += wire_bytes
    assert total_wire_bytes <= 23_000, (
        f"Total compact wire schema bytes for 39 tools is {total_wire_bytes} B (> 23 KB budget)"
    )

    # Rationale-first property order preserved on mutating tools
    propose_props = list(by_name["propose_clade"].input_schema["properties"].keys())
    assert propose_props[0] == "rationale"
    edit_props = list(by_name["edit_branch_rules"].input_schema["properties"].keys())
    assert edit_props[0] == "rationale"

    # Server lifecycle & app-only tools registered
    for extra in (
        "load_wordlist_workspace",
        "export_submission",
        "get_workspace_snapshot",
        "get_workspace_diff",
    ):
        assert extra in by_name

    # App-only visibility check
    assert by_name["get_workspace_snapshot"].meta == APP_ONLY_TOOL_META
    assert by_name["get_workspace_diff"].meta == APP_ONLY_TOOL_META

    # Shared aux_pane entrypoint check on load_wordlist_workspace and workspace-mutating tools
    for ui_tool in WORKSPACE_MUTATING_UI_TOOLS:
        assert ui_tool in by_name
        assert by_name[ui_tool].meta == AUX_PANE_TOOL_META
        dumped = by_name[ui_tool].model_dump(by_alias=True, exclude_none=True)
        assert dumped["_meta"]["ui"]["resourceUri"] == UI_RESOURCE_URI
        assert dumped["_meta"]["com.google.antigravity/ui"]["entrypoints"] == [
            {
                "type": "aux_pane",
                "tabKey": "resourceUri",
                "title": "Phylogeny Tree",
            }
        ]

    # Pure read-only tools should NOT trigger aux_pane entrypoints
    assert by_name["read_working_board"].meta is None
    assert by_name["test_clade_consistency"].meta is None


def test_ui_resource_serving_and_env_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import re

    from cognate_reconstruction.mcp_server import DEFAULT_MCP_APP_HTML_PATH

    mgr = WorkspaceSessionManager(
        status_file=tmp_path / "status.json",
        workspace_root=tmp_path,
    )
    resources = mgr.list_resources()
    assert len(resources) == 1
    res = resources[0]
    assert str(res.uri) == UI_RESOURCE_URI
    assert res.mime_type == MCP_APP_MIME_TYPE
    assert res.meta == UI_RESOURCE_META

    # Built single-file MCP App bundle exists and is served directly
    assert DEFAULT_MCP_APP_HTML_PATH.is_file()
    read_default = mgr.read_resource(UI_RESOURCE_URI)
    assert len(read_default.contents) == 1
    content = read_default.contents[0]
    assert str(content.uri) == UI_RESOURCE_URI
    assert content.mime_type == MCP_APP_MIME_TYPE
    assert content.meta == UI_RESOURCE_META
    html_text = content.text
    assert "<html" in html_text.lower()
    assert "has not been compiled yet" not in html_text
    assert "Gentium Plus" in html_text
    assert len(re.findall(r"<script[^>]+src=", html_text, re.I)) == 0
    assert len(re.findall(r"<link[^>]+rel=[\"']stylesheet", html_text, re.I)) == 0
    assert len(html_text.encode("utf-8")) <= 10 * 1024 * 1024
    # Regression guard: Tailwind v4 @source must compile component utilities outside src/mcp-app
    style_blocks = "".join(re.findall(r"<style[^>]*>(.*?)</style>", html_text, re.I | re.S))
    for expected_css in (
        r".text-\[10px\]",
        r".h-3\.5",
        r".w-3\.5",
        r".px-1\.5",
        r"data-\[state\=active\]",
    ):
        assert expected_css in style_blocks, (
            f"Missing Tailwind utility {expected_css} in single-file MCP App tree.html CSS"
        )

    # COGNATE_MCP_APP_HTML override works live without restarting server
    custom_html = tmp_path / "custom_tree.html"
    custom_html.write_text("<!doctype html><html><body>CUSTOM_APP_MARKER</body></html>", encoding="utf-8")
    monkeypatch.setenv(ENV_MCP_APP_HTML, str(custom_html))
    read_override = mgr.read_resource(UI_RESOURCE_URI)
    assert "CUSTOM_APP_MARKER" in read_override.contents[0].text

    with pytest.raises(ValueError, match="Unknown resource URI"):
        mgr.read_resource("ui://cognate-workspace/unknown.html")


def test_tool_guards_before_load_and_validation_errors(tmp_path: Path) -> None:
    mgr = WorkspaceSessionManager(
        status_file=tmp_path / "status_guard.json",
        workspace_root=tmp_path,
    )
    # Calling workspace tool before load_wordlist_workspace returns structured error
    no_ws = mgr.call_tool("read_working_board", {})
    assert no_ws.is_error
    err = json.loads(no_ws.content[0].text)
    assert err["error"]["code"] == "no-active-workspace"

    # Load dataset and verify invalid schema call fails cleanly without bumping rev
    wl_path = _write_wordlist_json(tmp_path)
    assert not mgr.call_tool(
        "load_wordlist_workspace",
        {"input_path": str(wl_path), "runs_dir": str(tmp_path / "runs_guard")},
    ).is_error
    bad_propose = mgr.call_tool(
        "propose_clade",
        {"parent_id": "Root", "children": ["A", "B"], "proposed_node_id": "BadNoRationale"},
    )
    assert bad_propose.is_error
    assert mgr.session is not None
    assert mgr.session.workspace.rev == 0


def test_end_to_end_workspace_lifecycle_over_mcp_wire(tmp_path: Path) -> None:
    wl_path = _write_wordlist_json(tmp_path)
    runs_dir = tmp_path / "runs"
    status_file = tmp_path / "active_session_status.json"

    async def _run_wire_session() -> dict[str, Any]:
        mgr = WorkspaceSessionManager(
            status_file=status_file,
            default_runs_dir=runs_dir,
            workspace_root=tmp_path,
        )
        server, _ = create_mcp_server(mgr)

        async with create_client_server_memory_streams() as (client_streams, server_streams):
            c_read, c_write = client_streams
            s_read, s_write = server_streams
            server_task = asyncio.create_task(
                server.run(
                    s_read,
                    s_write,
                    server.create_initialization_options(),
                    raise_exceptions=True,
                )
            )
            try:
                async with ClientSession(c_read, c_write) as client:
                    init = await client.initialize()
                    assert init.server_info.name == "cognate-workspace"
                    assert init.capabilities.tools is not None
                    assert init.capabilities.resources is not None

                    # 0. Manual aux_pane empty launch `{}` works cleanly before any dataset is loaded
                    empty_open = await client.call_tool("load_wordlist_workspace", {})
                    assert not empty_open.is_error
                    assert empty_open.structured_content["loaded"] is False

                    # 1. Load dataset -> rev=0, emits session_started, writes v4.0 checkpoint.json
                    load_res = await client.call_tool(
                        "load_wordlist_workspace",
                        {
                            "input_path": str(wl_path),
                            "session_name": "wire_e2e",
                            "runs_dir": str(runs_dir),
                        },
                    )
                    assert not load_res.is_error
                    load_payload = json.loads(load_res.content[0].text)
                    assert load_payload["ok"] is True
                    assert load_payload["rev"] == 0
                    assert load_res.structured_content["rev"] == 0
                    assert len(json.dumps(load_res.structured_content).encode("utf-8")) < 16_384

                    run_dir = Path(load_payload["run_dir"])
                    ckpt_path = Path(load_payload["checkpoint_path"])
                    events_path = Path(load_payload["events_path"])
                    assert ckpt_path.is_file()
                    assert events_path.is_file()

                    # Status file reflects active unfinalized session
                    status_data = json.loads(status_file.read_text(encoding="utf-8"))
                    assert status_data["active"] is True
                    assert status_data["finalized"] is False
                    assert status_data["rev"] == 0

                    # 2. Propose clade Proto_AB = (A, B) -> rev=1
                    propose_res = await client.call_tool(
                        "propose_clade",
                        {
                            "rationale": "A and B share the regular unconditioned lenition *p > f across 6 cognate items.",
                            "parent_id": "Root",
                            "children": ["A", "B"],
                            "proposed_node_id": "Proto_AB",
                        },
                    )
                    assert not propose_res.is_error
                    assert propose_res.structured_content["rev"] == 1
                    assert propose_res.structured_content["mutated"] is True
                    assert len(json.dumps(propose_res.structured_content).encode("utf-8")) < 16_384

                    # 3. Edit branch rules on Root->Proto_AB -> rev=2
                    rules_res = await client.call_tool(
                        "edit_branch_rules",
                        {
                            "rationale": "Install shared lenition *p > f on Root->Proto_AB.",
                            "parent_id": "Root",
                            "child_id": "Proto_AB",
                            "action": "batch_set",
                            "rules": [
                                {
                                    "rationale": "Unconditioned bilabial stop lenition *p > f.",
                                    "dsl": "p > f",
                                }
                            ],
                        },
                    )
                    assert not rules_res.is_error
                    assert rules_res.structured_content["rev"] == 2

                    # 4. Mark anomalous loan in D:C012:1 -> rev=3
                    loan_res = await client.call_tool(
                        "mark_borrowing",
                        {
                            "rationale": "D:C012:1 (q o z u) contains non-native segments inconsistent with *n a p a.",
                            "form_id": "D:C012:1",
                            "status": "borrowed",
                            "donor": "?",
                        },
                    )
                    assert not loan_res.is_error
                    assert loan_res.structured_content["rev"] == 3

                    # 5. App-only get_workspace_snapshot at rev=0 and latest + include_wordlist
                    snap0_res = await client.call_tool("get_workspace_snapshot", {"rev": 0})
                    assert not snap0_res.is_error
                    assert snap0_res.structured_content["rev"] == 0
                    assert "Proto_AB" not in snap0_res.structured_content["snapshot"]["nodes"]

                    snap3_res = await client.call_tool(
                        "get_workspace_snapshot", {"include_wordlist": True}
                    )
                    assert not snap3_res.is_error
                    snap3 = snap3_res.structured_content
                    assert snap3["rev"] == 3
                    assert snap3["latest_rev"] == 3
                    assert "Proto_AB" in snap3["snapshot"]["nodes"]
                    assert len(snap3["revisions"]) == 4
                    assert "wordlist_input" in snap3
                    assert len(snap3["wordlist_input"]["forms"]) == 48

                    # 6. App-only get_workspace_diff rev 0 -> 3 (RevisionDiffResponse schema)
                    diff_res = await client.call_tool(
                        "get_workspace_diff", {"from_rev": 0, "to_rev": 3}
                    )
                    assert not diff_res.is_error
                    diff = diff_res.structured_content
                    assert diff["from_rev"] == 0
                    assert diff["to_rev"] == 3
                    assert any(n["node_id"] == "Proto_AB" for n in diff["topology"]["added_nodes"])
                    assert any(e["edge_key"] == "Root->Proto_AB" for e in diff["branch_rules"])
                    assert any(b["form_id"] == "D:C012:1" for b in diff["borrowings"])

                    # 7. Export submission (default session dir + custom output path)
                    exp_res = await client.call_tool("export_submission", {})
                    assert not exp_res.is_error
                    exp_payload = json.loads(exp_res.content[0].text)
                    assert Path(exp_payload["submission_path"]).is_file()
                    assert Path(exp_payload["audit_path"]).is_file()
                    assert "Proto_AB" in exp_payload["inferred_newick"]

                    custom_sub = tmp_path / "custom_out" / "my_submission.json"
                    exp2_res = await client.call_tool(
                        "export_submission", {"output_path": str(custom_sub)}
                    )
                    assert not exp2_res.is_error
                    assert custom_sub.is_file()
                    assert (custom_sub.parent / "substance_v2_audit.json").is_file()

                    # 8. Read ui:// resource over wire
                    ui_res = await client.read_resource(UI_RESOURCE_URI)
                    assert ui_res.contents[0].mime_type == MCP_APP_MIME_TYPE
                    assert "<html" in ui_res.contents[0].text.lower()

                    return {
                        "run_dir": run_dir,
                        "ckpt_path": ckpt_path,
                        "events_path": events_path,
                    }
            finally:
                server_task.cancel()
                try:
                    await server_task
                except asyncio.CancelledError:
                    pass

    artifacts = asyncio.run(_run_wire_session())

    # Verify workspace_events.jsonl loads cleanly via load_events_jsonl
    events = load_events_jsonl(artifacts["events_path"])
    kinds = [ev.kind for ev in events]
    assert "session_started" in kinds
    assert kinds.count("workspace_mutated") == 3
    assert "tool_called" in kinds

    # Verify checkpoint.json loads cleanly via CheckpointStore & WorkspaceSessionCheckpoint
    loaded_ckpt = CheckpointStore(artifacts["ckpt_path"]).load()
    assert loaded_ckpt.schema_version == CHECKPOINT_SCHEMA_VERSION_V4
    assert isinstance(loaded_ckpt.workspace_session, WorkspaceSessionCheckpoint)
    ws_ckpt = loaded_ckpt.workspace_session
    assert ws_ckpt.latest_snapshot.rev == 3
    assert len(ws_ckpt.delta_journal) == 3
    rebuilt = reconstruct_snapshots_from_journal(
        ws_ckpt.latest_snapshot, ws_ckpt.delta_journal
    )
    assert set(rebuilt.keys()) == {0, 1, 2, 3}
    assert "Proto_AB" not in rebuilt[0].nodes
    assert "Proto_AB" in rebuilt[1].nodes
    assert "D:C012:1" in rebuilt[3].borrowings

    # Verify resuming from the generated checkpoint.json in a fresh manager restores rev=3
    resumed_mgr = WorkspaceSessionManager(
        status_file=tmp_path / "status_resumed.json",
        workspace_root=tmp_path,
    )
    resume_res = resumed_mgr.call_tool(
        "load_wordlist_workspace",
        {"checkpoint_path": str(artifacts["ckpt_path"])},
    )
    assert not resume_res.is_error
    resume_payload = json.loads(resume_res.content[0].text)
    assert resume_payload["resumed"] is True
    assert resume_payload["rev"] == 3


def test_loaders_cldf_and_synthphylo_solver_input(tmp_path: Path) -> None:
    # 1. SynthPhylo solver_input/ bundle
    bundle_root = _write_synthphylo_solver_input(tmp_path)
    mgr = WorkspaceSessionManager(
        status_file=tmp_path / "status_sp.json",
        default_runs_dir=tmp_path / "runs_sp",
        workspace_root=tmp_path,
    )
    res_sp = mgr.call_tool(
        "load_wordlist_workspace",
        {"input_path": str(bundle_root), "runs_dir": str(tmp_path / "runs_sp")},
    )
    assert not res_sp.is_error
    payload_sp = json.loads(res_sp.content[0].text)
    assert payload_sp["dataset_id"] == "synth_mcp_family"
    assert payload_sp["concept_count"] == 12

    # Also supports passing solver_input/ directly
    res_sp_sub = mgr.call_tool(
        "load_wordlist_workspace",
        {"input_path": str(bundle_root / "solver_input"), "runs_dir": str(tmp_path / "runs_sp")},
    )
    assert not res_sp_sub.is_error

    # 2. Standalone CLDF directory (12 concepts)
    cldf_standalone = _write_cldf_wordlist(
        tmp_path / "standalone_cldf",
        _build_synthetic_wordlist("cldf_mcp_family"),
    )
    res_cldf = mgr.call_tool(
        "load_wordlist_workspace",
        {"input_path": str(cldf_standalone), "runs_dir": str(tmp_path / "runs_cldf")},
    )
    assert not res_cldf.is_error
    payload_cldf = json.loads(res_cldf.content[0].text)
    assert payload_cldf["concept_count"] == 12
    assert len(payload_cldf["taxon_ids"]) == 4


def test_full_finalization_updates_checkpoint_and_status_file(tmp_path: Path) -> None:
    """Commit proto-lexicons for Proto_AB and Root, add branch rule, and finalize cleanly."""
    wl_path = _write_wordlist_json(tmp_path)
    status_file = tmp_path / "finalize_status.json"
    runs_dir = tmp_path / "runs_fin"
    mgr = WorkspaceSessionManager(
        status_file=status_file,
        default_runs_dir=runs_dir,
        workspace_root=tmp_path,
    )

    assert not mgr.call_tool(
        "load_wordlist_workspace",
        {"input_path": str(wl_path), "runs_dir": str(runs_dir)},
    ).is_error

    # Quarantine loan D:C012:1
    assert not mgr.call_tool(
        "mark_borrowing",
        {
            "rationale": "D:C012:1 has exotic segments q/z outside inherited inventory.",
            "form_id": "D:C012:1",
            "status": "borrowed",
            "donor": "?",
        },
    ).is_error

    # Propose Proto_AB = (A, B)
    assert not mgr.call_tool(
        "propose_clade",
        {
            "rationale": "A and B share *p > f innovation across 6 concepts.",
            "parent_id": "Root",
            "children": ["A", "B"],
            "proposed_node_id": "Proto_AB",
        },
    ).is_error

    # Assemble & commit Proto_AB
    ab_asm = mgr.call_tool(
        "test_proto_assembly",
        {
            "node_id": "Proto_AB",
            "shared_claims": [],
            "residue_policy": "retain_from_witness",
            "residue_witness_child_id": "A",
        },
    )
    assert not ab_asm.is_error
    ab_hyp = json.loads(ab_asm.content[0].text)["hypothesis_id"]
    assert not mgr.call_tool(
        "commit_node_proto_lexicon",
        {
            "rationale": "Commit Proto_AB proto-lexicon retaining conservative f-initial forms.",
            "node_id": "Proto_AB",
            "hypothesis_id": ab_hyp,
        },
    ).is_error

    # Assemble & commit Root
    root_asm = mgr.call_tool(
        "test_proto_assembly",
        {
            "node_id": "Root",
            "shared_claims": [],
            "residue_policy": "retain_from_witness",
            "residue_witness_child_id": "C",
        },
    )
    assert not root_asm.is_error
    root_hyp = json.loads(root_asm.content[0].text)["hypothesis_id"]
    assert not mgr.call_tool(
        "commit_node_proto_lexicon",
        {
            "rationale": "Commit Root proto-lexicon retaining conservative p-initial forms from C.",
            "node_id": "Root",
            "hypothesis_id": root_hyp,
        },
    ).is_error

    # Install p > f on Root->Proto_AB
    assert not mgr.call_tool(
        "edit_branch_rules",
        {
            "rationale": "Install shared lenition *p > f deriving Proto_AB from Root.",
            "parent_id": "Root",
            "child_id": "Proto_AB",
            "action": "batch_set",
            "rules": [
                {"rationale": "Regular unconditioned *p > f.", "dsl": "p > f"}
            ],
        },
    ).is_error

    # Before finalize: status file shows finalized=False
    assert json.loads(status_file.read_text(encoding="utf-8"))["finalized"] is False

    # Finalize (may succeed on attempt 1 cleanly since fit is 100% on all branches)
    fin_res = mgr.call_tool(
        "finalize_reconstruction",
        {
            "rationale": "All internal nodes have committed proto-lexicons and 100% verified branch derivations.",
            "summary_notes": "Clean 4-taxon test family with Proto_AB (*p > f) and quarantined D:C012:1 loan.",
        },
    )
    assert not fin_res.is_error
    fin_payload = json.loads(fin_res.content[0].text)
    assert fin_payload["accepted"] is True
    assert fin_payload["status"] == "finalized"
    assert Path(fin_payload["submission_path"]).is_file()
    assert Path(fin_payload["audit_report_path"]).is_file()

    # Status file & checkpoint.json & workspace_events.jsonl all record finalized=True
    status_after = json.loads(status_file.read_text(encoding="utf-8"))
    assert status_after["finalized"] is True

    ckpt = CheckpointStore(mgr.session.checkpoint_path).load()
    assert ckpt.workspace_session is not None
    assert ckpt.workspace_session.finalized is True

    events = load_events_jsonl(mgr.session.events_path)
    assert any(ev.kind == "session_finalized" for ev in events)

    # Verify get_workspace_diff across proto-lexicon commits and finalization (rev 0 -> latest)
    diff_res = mgr.call_tool(
        "get_workspace_diff",
        {"from_rev": 0, "to_rev": mgr.session.workspace.rev},
    )
    assert not diff_res.is_error
    diff = diff_res.structured_content
    proto_nodes_diffed = {item["node_id"]: item for item in diff["proto_lexicons"]}
    assert "Proto_AB" in proto_nodes_diffed
    assert "Root" in proto_nodes_diffed
    assert proto_nodes_diffed["Root"]["after_status"] == "finalized"
    assert proto_nodes_diffed["Root"]["after_count"] == 12


def _write_lexibank_like_cldf_with_proto(cldf_root: Path) -> Path:
    """Create a Lexibank-style CLDF wordlist with ProtoMock, OldHist, and numeric Concepticon IDs."""
    from pycldf import Wordlist

    cldf_dir = cldf_root / "cldf"
    cldf_dir.mkdir(parents=True, exist_ok=True)
    ds = Wordlist.in_dir(cldf_dir)
    ds.add_component("LanguageTable")
    ds.add_component("ParameterTable")
    ds.add_columns("LanguageTable", "historical")
    ds.add_columns("ParameterTable", "Concepticon_ID", "Concepticon_Gloss")

    taxa_rows = [
        {"ID": "LangA", "Name": "Language A", "historical": "false"},
        {"ID": "LangB", "Name": "Language B", "historical": "false"},
        {"ID": "LangC", "Name": "Language C", "historical": "false"},
        {"ID": "ProtoMock", "Name": "Proto-Mock", "historical": "false"},
        {"ID": "OldHist", "Name": "Old Historical", "historical": "true"},
    ]
    concept_defs = [
        ("948_water", "water", "948", "WATER", ["p", "a", "t", "a"]),
        ("221_fire", "fire", "221", "FIRE", ["p", "u", "r"]),
        ("1042_burn_tr", "burn (tr.)", "1042", "BURN", ["t", "a", "k", "a"]),
        ("1043_burn_intr", "burn (intr.)", "1043", "BURN", ["t", "i", "k", "a"]),
        ("111_sun", "sun", "111", "SUN", ["s", "a", "l", "a"]),
        ("222_moon", "moon", "222", "MOON", ["m", "a", "n", "a"]),
        ("333_star", "star", "333", "STAR", ["k", "a", "r", "a"]),
        ("444_stone", "stone", "444", "STONE", ["p", "e", "l", "a"]),
        ("555_tree", "tree", "555", "TREE", ["l", "o", "m", "a"]),
        ("666_leaf", "leaf", "666", "LEAF", ["n", "a", "p", "a"]),
        ("777_hand", "hand", "777", "HAND", ["m", "i", "t", "a"]),
        ("888_foot", "foot", "888", "FOOT", ["p", "o", "k", "a"]),
    ]
    param_rows = [
        {
            "ID": pid,
            "Name": name,
            "Concepticon_ID": cc_id,
            "Concepticon_Gloss": cc_gloss,
        }
        for pid, name, cc_id, cc_gloss, _ in concept_defs
    ]
    form_rows: list[dict[str, Any]] = []
    idx = 0
    for pid, _name, _cc_id, _cc_gloss, base_segs in concept_defs:
        for trow in taxa_rows:
            idx += 1
            tid = trow["ID"]
            segs = ["f" if s == "p" else s for s in base_segs] if tid == "LangA" else list(base_segs)
            form_rows.append(
                {
                    "ID": f"{tid}-{pid}-{idx}",
                    "Language_ID": tid,
                    "Parameter_ID": pid,
                    "Value": "".join(segs),
                    "Form": "".join(segs),
                    "Segments": segs,
                }
            )

    ds.write(
        LanguageTable=taxa_rows,
        ParameterTable=param_rows,
        FormTable=form_rows,
    )
    return cldf_root


def test_cldf_turn1_parity_proto_exclusion_canonical_ids_and_overrides(tmp_path: Path) -> None:
    """load_wordlist_workspace applies UI CLDF cleanup and returns verbatim Turn-1 [FORMS_GRID]."""
    import re

    cldf_dir = _write_lexibank_like_cldf_with_proto(tmp_path / "mocklex")
    runs_dir = tmp_path / "runs_cldf_parity"
    mgr = WorkspaceSessionManager(
        status_file=tmp_path / "status_cldf_parity.json",
        default_runs_dir=runs_dir,
        workspace_root=tmp_path,
    )

    # 1. Default load: auto-excludes ProtoMock & OldHist, strips prefixes, maps numeric glosses,
    # canonicalizes form_ids, writes input_wordlist.json + cldf_id_map.json, and returns Turn-1 msg.
    res = mgr.call_tool(
        "load_wordlist_workspace",
        {
            "input_path": str(cldf_dir),
            "runs_dir": str(runs_dir),
            "initial_prior_text": "Check labial lenition in LangA.",
        },
    )
    assert not res.is_error
    assert len(res.content) == 2

    payload = json.loads(res.content[0].text)
    initial_msg = res.content[1].text
    assert payload["ok"] is True
    assert payload["initial_user_message_included"] is True
    assert set(payload["auto_excluded_proto_taxa"]) == {"ProtoMock", "OldHist"}
    assert payload["taxon_ids"] == ["LangA", "LangB", "LangC"]
    assert not any(":" in tid for tid in payload["taxon_ids"])

    # Exact 1-to-1 Turn-1 parity with build_initial_family_user_message(workspace)
    assert mgr.session is not None
    ws = mgr.session.workspace
    expected_msg = build_initial_family_user_message(ws)
    assert initial_msg == expected_msg
    assert "[LEXICON_PROFILE]" in initial_msg
    assert "[FORMS_GRID]" in initial_msg
    assert "[INITIAL_LINGUIST_PRIORS source=antigravity_mcp]" in initial_msg
    assert "Check labial lenition in LangA." in initial_msg

    # Readable unique concept glosses + disambiguated collisions
    assert {
        "WATER",
        "FIRE",
        "BURN_1042",
        "BURN_1043",
        "SUN",
        "MOON",
        "STAR",
        "STONE",
        "TREE",
        "LEAF",
        "HAND",
        "FOOT",
    } == set(ws.wordlist_input.concept_ids)
    # All form_ids canonical -> ZERO inline [form_id] tags in [FORMS_GRID]
    for f in ws.wordlist_input.forms:
        assert re.match(rf"^F_{re.escape(f.taxon_id)}_{re.escape(f.concept_id)}_\d\d$", f.form_id)
    grid_section = initial_msg.split("[FORMS_GRID]", 1)[1].split("[INITIAL_LINGUIST_PRIORS", 1)[0]
    assert not re.search(r"\[[^\]]+\]\s*=", grid_section)

    # Materialized artifacts written inside run_dir
    run_dir = Path(payload["run_dir"])
    assert Path(payload["input_wordlist_path"]) == run_dir / "input_wordlist.json"
    assert Path(payload["cldf_id_map_path"]) == run_dir / "cldf_id_map.json"
    assert (run_dir / "input_wordlist.json").is_file()
    id_map = json.loads((run_dir / "cldf_id_map.json").read_text(encoding="utf-8"))
    assert id_map["dataset_id"] == "mocklex"
    assert id_map["concepts"]["WATER"] == "948"
    assert id_map["concepts"]["BURN_1042"] == "1042"
    assert id_map["concepts"]["BURN_1043"] == "1043"
    assert len(id_map["forms"]) == len(ws.wordlist_input.forms)

    # Total serialized CallToolResult well under Antigravity's 1 MiB trajectory cap
    total_bytes = sum(len(c.text.encode("utf-8")) for c in res.content)
    assert total_bytes < 1_048_576
    assert len(json.dumps(res.structured_content).encode("utf-8")) < 16_384

    # 2. exclude_proto_taxa=False keeps ProtoMock & OldHist
    res_all = mgr.call_tool(
        "load_wordlist_workspace",
        {
            "input_path": str(cldf_dir),
            "runs_dir": str(runs_dir),
            "exclude_proto_taxa": False,
        },
    )
    assert not res_all.is_error
    payload_all = json.loads(res_all.content[0].text)
    assert payload_all["auto_excluded_proto_taxa"] == []
    assert set(payload_all["taxon_ids"]) == {
        "LangA",
        "LangB",
        "LangC",
        "ProtoMock",
        "OldHist",
    }

    # 3. Explicit selected_taxa & selected_concepts (accepting both numeric IDs and clean glosses)
    res_sub = mgr.call_tool(
        "load_wordlist_workspace",
        {
            "input_path": str(cldf_dir),
            "runs_dir": str(runs_dir),
            "selected_taxa": ["LangA", "ProtoMock"],
            "selected_concepts": [
                "948",
                "FIRE",
                "1042",
                "BURN_1043",
                "SUN",
                "MOON",
                "STAR",
                "STONE",
                "TREE",
                "LEAF",
            ],
        },
    )
    assert not res_sub.is_error
    payload_sub = json.loads(res_sub.content[0].text)
    assert payload_sub["auto_excluded_proto_taxa"] == []
    assert payload_sub["taxon_ids"] == ["LangA", "ProtoMock"]
    assert payload_sub["concept_count"] == 10
    assert {"WATER", "FIRE", "BURN_1042", "BURN_1043"}.issubset(
        set(mgr.session.workspace.wordlist_input.concept_ids)
    )
    assert "HAND" not in mgr.session.workspace.wordlist_input.concept_ids


def test_synthphylo_blind_bundle_stays_untouched_with_turn1_grid(tmp_path: Path) -> None:
    """SynthPhylo blind solver_input/ preserves opaque IDs, writes NO cldf_id_map, returns [FORMS_GRID]."""
    bundle_root = _write_synthphylo_solver_input(tmp_path)
    runs_dir = tmp_path / "runs_sp_parity"
    mgr = WorkspaceSessionManager(
        status_file=tmp_path / "status_sp_parity.json",
        default_runs_dir=runs_dir,
        workspace_root=tmp_path,
    )
    res = mgr.call_tool(
        "load_wordlist_workspace",
        {"input_path": str(bundle_root), "runs_dir": str(runs_dir)},
    )
    assert not res.is_error
    assert len(res.content) == 2

    payload = json.loads(res.content[0].text)
    initial_msg = res.content[1].text
    assert payload["auto_excluded_proto_taxa"] == []
    assert "cldf_id_map_path" not in payload
    run_dir = Path(payload["run_dir"])
    assert not (run_dir / "cldf_id_map.json").exists()

    assert mgr.session is not None
    ws = mgr.session.workspace
    assert ws.wordlist_input.taxon_ids == ("L01", "L02", "L03", "L04")
    assert ws.wordlist_input.concept_ids[0] == "CONCEPT_001"
    assert initial_msg == build_initial_family_user_message(ws)
    assert "[FORMS_GRID]" in initial_msg
    assert "CONCEPT_001:" in initial_msg


def test_mcp_initial_message_byte_cap_spills_cleanly(tmp_path: Path) -> None:
    """Byte-cap guard shrinks inline lexicon token budget cleanly to [FORMS_GRID_OVERFLOW]."""
    wl_path = _write_wordlist_json(tmp_path)
    mgr = WorkspaceSessionManager(
        status_file=tmp_path / "status_cap.json",
        default_runs_dir=tmp_path / "runs_cap",
        workspace_root=tmp_path,
    )
    res = mgr.call_tool(
        "load_wordlist_workspace",
        {"input_path": str(wl_path), "runs_dir": str(tmp_path / "runs_cap")},
    )
    assert not res.is_error
    assert mgr.session is not None
    ws = mgr.session.workspace

    # Normal call fits well within MAX_MCP_INITIAL_MESSAGE_BYTES
    assert len(res.content[1].text.encode("utf-8")) < MAX_MCP_INITIAL_MESSAGE_BYTES

    # Tight synthetic cap triggers clean [FORMS_GRID_OVERFLOW: ...] spilling without crashing
    tight_msg = _render_mcp_initial_user_message(ws, max_bytes=1200)
    assert "[FORMS_GRID]" in tight_msg
    assert "[FORMS_GRID_OVERFLOW:" in tight_msg or len(tight_msg.encode("utf-8")) <= 1200


def test_real_davletshinaztecan_mcp_parity_readonly(tmp_path: Path) -> None:
    """Read-only integration test against real Lexibank davletshinaztecan (when present)."""
    import re

    real_ds = Path("/Users/acraev/Work/cognate-reconstruction/data/lexibank/davletshinaztecan")
    if not real_ds.is_dir():
        pytest.skip("Real Lexibank davletshinaztecan dataset not present on disk")

    runs_dir = tmp_path / "runs_aztecan"
    mgr = WorkspaceSessionManager(
        status_file=tmp_path / "status_aztecan.json",
        default_runs_dir=runs_dir,
        workspace_root=tmp_path,
    )
    res = mgr.call_tool(
        "load_wordlist_workspace",
        {"input_path": str(real_ds), "runs_dir": str(runs_dir)},
    )
    assert not res.is_error
    assert len(res.content) == 2

    payload = json.loads(res.content[0].text)
    initial_msg = res.content[1].text
    assert payload["auto_excluded_proto_taxa"] == ["ProtoAztecan"]
    assert len(payload["taxon_ids"]) == 8
    assert "ProtoAztecan" not in payload["taxon_ids"]
    assert not any(tid.startswith("davletshinaztecan:") for tid in payload["taxon_ids"])

    assert mgr.session is not None
    ws = mgr.session.workspace
    assert {"ALL", "ASH", "GOOD"}.issubset(set(ws.wordlist_input.concept_ids))
    # Full Turn-1 prompt has ZERO inline [form_id] tags
    full_msg = build_initial_family_user_message(ws)
    full_grid_section = full_msg.split("[FORMS_GRID]", 1)[1]
    assert not re.search(r"\[[^\]]+\]\s*=", full_grid_section)
    # Inline MCP response stays strictly <= MAX_MCP_INLINE_RESPONSE_BYTES so Antigravity
    # NEVER offloads load_wordlist_workspace to a zero-preview output.txt!
    assert "[LEXICON_PROFILE]" in initial_msg
    assert "[FORMS_GRID]" in initial_msg
    total_bytes = sum(len(c.text.encode("utf-8")) for c in res.content)
    assert total_bytes <= MAX_MCP_INLINE_RESPONSE_BYTES
    assert Path(payload["cldf_id_map_path"]).is_file()

    # Overriding exclude_proto_taxa=False restores all 9 taxa including ProtoAztecan
    res_9 = mgr.call_tool(
        "load_wordlist_workspace",
        {
            "input_path": str(real_ds),
            "runs_dir": str(runs_dir),
            "exclude_proto_taxa": False,
        },
    )
    assert not res_9.is_error
    payload_9 = json.loads(res_9.content[0].text)
    assert payload_9["auto_excluded_proto_taxa"] == []
    assert len(payload_9["taxon_ids"]) == 9
    assert "ProtoAztecan" in payload_9["taxon_ids"]


def test_compact_mcp_tool_response_prevents_output_truncation() -> None:
    """Oversized diagnostic and finalize payloads compact to valid JSON <= 8.8 KB preserving critical data."""
    # 1. finalize_reconstruction rejection: preserves ALL blocking_defects while dropping bloated advisories
    fin_rejection = {
        "accepted": False,
        "status": "rejected",
        "rev": 72,
        "blocking_defects": [
            {"edge_key": "Root->Pochutec", "summary": "Low fit 0.473", "remediation": "Fix rules"},
            {"edge_key": "Proto_East->Jalupa", "summary": "Low fit 0.338", "remediation": "Fix rules"},
        ],
        "advisory_warnings": [f"Advisory #{i}: " + ("x" * 600) for i in range(20)],
        "substance_v2_report": {
            "passed": False,
            "rev": 72,
            "blocking_count": 2,
            "advisory_count": 20,
            "counts_by_check": {"forward_cascade_residual_mismatch": 22},
            "findings": [
                {"severity": "blocking", "check_kind": "forward_cascade_residual_mismatch", "edge_key": "Root->Pochutec", "summary": "Low fit 0.473"},
                {"severity": "blocking", "check_kind": "forward_cascade_residual_mismatch", "edge_key": "Proto_East->Jalupa", "summary": "Low fit 0.338"},
                *[
                    {"severity": "advisory", "check_kind": "forward_cascade_residual_mismatch", "edge_key": f"E{i}", "summary": f"Adv {i}", "evidence": {"blob": "y" * 500}}
                    for i in range(20)
                ],
            ],
        },
        "audit_report_path": "/tmp/substance_v2_audit.json",
        "summary": "Finalization rejected with 2 blocking defects.",
    }
    comp_fin = compact_mcp_tool_response("finalize_reconstruction", fin_rejection)
    assert len(comp_fin.encode("utf-8")) <= MAX_MCP_INLINE_RESPONSE_BYTES
    parsed_fin = json.loads(comp_fin)
    assert parsed_fin["accepted"] is False
    assert len(parsed_fin["blocking_defects"]) == 2
    assert len(parsed_fin["substance_v2_report"]["blocking_findings"]) == 2
    assert "advisory_warnings" not in parsed_fin

    # 2. query_workspace_ledger pagination recalculates returned_count & next_offset cleanly
    big_ledger = {
        "kind": "cognate_clusters",
        "offset": 10,
        "total_count": 100,
        "returned_count": 50,
        "items": [{"cluster_id": f"cg{i}", "members": [f"F_L01_C{i:03d}_01"] * 12, "note": "z" * 400} for i in range(50)],
    }
    comp_led = compact_mcp_tool_response("query_workspace_ledger", big_ledger)
    assert len(comp_led.encode("utf-8")) <= MAX_MCP_INLINE_RESPONSE_BYTES
    parsed_led = json.loads(comp_led)
    shown = len(parsed_led["items"])
    assert 1 <= shown < 50
    assert parsed_led["returned_count"] == shown
    assert parsed_led["next_offset"] == 10 + shown

    # 3. inspect_cognate_candidates keeps cluster_outliers intact while trimming giant pairs/shifts
    big_cand = {
        "summary": "Found 100 shifts and 80 borderline pairs.",
        "cluster_outliers": [{"form_id": "F_L01_DOG_01", "score": 0.99}],
        "borderline_pairs": [{"pair": [f"F_A_{i}", f"F_B_{i}"], "detail": "a" * 350} for i in range(80)],
        "cross_concept_shift_candidates": [{"concepts": [f"C{i}", f"D{i}"], "detail": "b" * 450} for i in range(100)],
    }
    comp_cand = compact_mcp_tool_response("inspect_cognate_candidates", big_cand)
    assert len(comp_cand.encode("utf-8")) <= MAX_MCP_INLINE_RESPONSE_BYTES
    parsed_cand = json.loads(comp_cand)
    assert parsed_cand["cluster_outliers"] == big_cand["cluster_outliers"]
    assert "mcp_truncated" in parsed_cand

    # 4. Small payloads pass through untouched (except compact JSON whitespace)
    small = {"ok": True, "rev": 3, "summary": "Short response."}
    assert json.loads(compact_mcp_tool_response("read_working_board", small)) == small
