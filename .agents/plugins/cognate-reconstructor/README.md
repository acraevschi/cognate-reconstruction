# Cognate Reconstructor (Antigravity Plugin & MCP App)

Companion Antigravity plugin wrapping the deterministic `FamilyWorkspace` comparative historical linguistics engine over stdio MCP (`cognate_reconstruction.mcp_server`) with a live side-pane **Phylogeny Tree** MCP App (`ui://cognate-workspace/tree.html`).

## Included Components

- **MCP Server (`mcp_config.json` -> `ws`)**
  - Spawns `python -m cognate_reconstruction.mcp_server` (configured for the `llm_reconstruction` conda environment by default; update `command` in `mcp_config.json` and `hooks.json` to any Python 3.11+ interpreter with `pip install -e ".[mcp]"`).
  - Dynamically registers **39 model-visible Pydantic-validated `FamilyWorkspace` tools** from `default_workspace_tool_registry` (plus 2 app-only UI snapshot/diff tools = 41 total) preserving exact schemas and handler semantics (zero rewritten tool logic).
  - Adds `load_wordlist_workspace` (CLDF, SynthPhylo `solver_input/`, `WordlistInput` JSON, or v4.0 `checkpoint.json` resume), `export_submission` (`synthphylo_submission.json` + `substance_v2_audit.json`), deterministic `<= 8.8 KB` inline response compaction, and app-only (`visibility: ["app"]`) `get_workspace_snapshot` + `get_workspace_diff`.
  - Streams `workspace_events.jsonl` and atomically writes v4.0 `checkpoint.json` into `<runs_dir>/<session_id>/` on load and every workspace mutation so every Antigravity session is 100% replayable in the standalone web workbench.
- **Interactive Side-Pane MCP App (`ui://cognate-workspace/tree.html`)**
  - Single-file HTML bundle (`text/html;profile=mcp-app`) mounted into one shared `aux_pane` tab (`tabKey: "resourceUri"`, title `"Phylogeny Tree"`) that updates live on every mutating workspace tool call.
  - Clicking nodes, branches, rules, or borrowings attaches linguistic context pills to your next chat message via `app.updateModelContext(...)`.
- **Custom Agent (`agents/comparative-reconstructor.md`)**
  - Selectable as a primary session agent (`mainAgent: true`) or background subagent (`subagent: true`) with `excludeDefaultComponents: true` and `model: pro`.
  - Syncs the full comparative-reconstruction methodology and enforces loading a dataset via `load_wordlist_workspace` and re-grounding via `read_working_board` after `/compact` or auto-compaction.
- **Finalization Stop Hook (`hooks.json` -> `scripts/stop_hook.py`)**
  - Prevents premature exit while an active workspace session is unfinalized (`!continuationActive`), reminding the agent to run `finalize_reconstruction`. Allows clean stops when no session is loaded, when finalized, or on user cancel/error.

## Usage

1. Open this repository in Antigravity (the workspace plugin under `.agents/plugins/cognate-reconstructor/` is discovered automatically once workspace trust is granted).
2. Select the **comparative-reconstructor** agent (or click one of the starter prompt chips on the plugin card).
3. Ask the agent to load a dataset (for example, `examples/reconstruction_input.json`, a CLDF folder, or a SynthPhylo `solver_input/` directory).
4. Watch the **Phylogeny Tree** side pane update live as clades, sound-change rules, proto-lexicons, and borrowings evolve. Click any entity to attach context to your next steering message.

## Rebuilding the MCP App Bundle

```bash
pnpm --dir frontend exec vite build --config vite.mcp-app.config.ts
```

This emits a single self-contained HTML bundle (`<= 10 MiB`) at `cognate_reconstruction/mcp_app_static/tree.html`. For rapid UI iteration without restarting the server, point `COGNATE_MCP_APP_HTML` at a built HTML file path.
