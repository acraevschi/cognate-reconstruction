"""Thin stdio MCP server exposing FamilyWorkspace tools and the Antigravity MCP App.

Design principles:
- Zero rewritten tool logic: dynamically wraps every ``ToolSpec`` registered by
  ``default_workspace_tool_registry`` preserving exact Pydantic JSON schemas and
  ``ToolRegistry.execute`` semantics.
- Full artifact parity with the standalone CLI/web workbench: every session writes
  ``workspace_events.jsonl`` via ``WorkspaceEventBus`` and atomically updates v4.0
  ``checkpoint.json`` via ``CheckpointStore`` on load and after every workspace mutation.
- Compact ``CallToolResult`` payloads (well under Antigravity's 1 MiB trajectory cap)
  paired with ``visibility: ["app"]`` snapshot/diff helpers for the side-pane MCP App
  served at ``ui://cognate-workspace/tree.html`` (``text/html;profile=mcp-app``).
"""

from __future__ import annotations

import asyncio
import atexit
import hashlib
import json
import logging
import os
import re
import tempfile
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import mcp.types as types
from mcp.server.lowlevel import Server
from mcp.server.lowlevel.server import ServerRequestContext
from mcp.server.stdio import stdio_server
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from cognate_reconstruction.agent.compaction import (
    DEFAULT_CLOUD_COMPACTION_WATERMARK_TOKENS,
    compute_compaction_thresholds,
    is_mutating_tool,
)
from cognate_reconstruction.agent.family_orchestrator import (
    DEFAULT_MAX_INLINE_LEXICON_TOKENS,
    FamilySessionContext,
    build_initial_family_user_message,
)
from cognate_reconstruction.agent.schemas import LLMToolCall
from cognate_reconstruction.agent.tools.registry import ToolRegistry, ToolSpec
from cognate_reconstruction.agent.tools.workspace_tools import (
    default_workspace_tool_registry,
)
from cognate_reconstruction.evaluation.substance_critic import (
    evaluate_real_run_substance_v2,
)
from cognate_reconstruction.evaluation.synthphylo_eval import (
    workspace_to_synthphylo_submission,
)
from cognate_reconstruction.hitl.events import WorkspaceEventBus
from cognate_reconstruction.ingestion.service import ingest_payload
from cognate_reconstruction.schemas.ingestion import WorkbenchPayload
from cognate_reconstruction.schemas.wordlist_input import (
    InitialPromptPriors,
    PartialStructuredPriors,
    WordlistInput,
    lexicons_to_wordlist_input,
)
from cognate_reconstruction.schemas.workspace import WorkspaceSnapshot
from cognate_reconstruction.traversal.checkpoint import (
    CHECKPOINT_SCHEMA_VERSION_V4,
    CheckpointStore,
    FamilyCheckpoint,
    WorkspaceSessionCheckpoint,
)
from cognate_reconstruction.ui.dataset_api import (
    load_wordlist_bundle,
)
from cognate_reconstruction.workspace.state import FamilyWorkspace

logger = logging.getLogger(__name__)

SERVER_NAME = "cognate-workspace"
SERVER_VERSION = "0.1.0"
UI_RESOURCE_URI = "ui://cognate-workspace/tree.html"
MCP_APP_MIME_TYPE = "text/html;profile=mcp-app"
DEFAULT_MCP_APP_HTML_PATH = (
    Path(__file__).resolve().parent / "mcp_app_static" / "tree.html"
)
ENV_MCP_APP_HTML = "COGNATE_MCP_APP_HTML"
ENV_STATUS_FILE = "COGNATE_MCP_STATUS_FILE"
ENV_RUNS_DIR = "COGNATE_RUNS_DIR"
# Keep the Turn-1 [FORMS_GRID] block comfortably inside Antigravity's 1 MiB
# trajectory CallToolResult limit alongside JSON metadata and working_board.
MAX_MCP_INITIAL_MESSAGE_BYTES = 600_000
# Antigravity enforces an eager MCP declaration budget (~28–30 KB total / ~1.5 KB per tool).
# Compact wire schemas keep all 40 workspace tools strictly within budget while
# full Pydantic validation still executes on every call inside ToolRegistry / args models.
MAX_MCP_WIRE_DESCRIPTION_CHARS = 80
_COMPACT_SCHEMA_STRIP_KEYS: frozenset[str] = frozenset(
    {
        "title",
        "description",
        "minLength",
        "maxLength",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "minItems",
        "maxItems",
        "pattern",
        "propertyNames",
    }
)


def _trim_wire_description(text: str, max_len: int = MAX_MCP_WIRE_DESCRIPTION_CHARS) -> str:
    cleaned = " ".join(text.split())
    if len(cleaned) <= max_len:
        return cleaned
    cut = cleaned[: max_len - 1].rsplit(" ", 1)[0]
    return (cut or cleaned[: max_len - 1]).rstrip(".,;:") + "…"


def compact_mcp_tool_schema(schema: Mapping[str, Any]) -> dict[str, Any]:
    """Strip verbose Pydantic JSON-schema boilerplate for compact MCP eager wire declarations.

    Preserves 100% of property names, exact key ordering (``rationale`` strictly #1),
    types, enums, ``const``, ``required``, and ``$defs``/``$ref`` while removing
    redundant ``title``/``description``/facet metadata and simplifying ``Optional[T]``
    ``anyOf: [T, {"type": "null"}]`` unions into ``T``. Full Pydantic validation still
    runs on every invocation inside ``call_tool``.
    """

    def _walk(node: Any) -> Any:
        if isinstance(node, list):
            return [_walk(item) for item in node]
        if not isinstance(node, Mapping):
            return node
        any_of = node.get("anyOf")
        if isinstance(any_of, list):
            non_null = [item for item in any_of if item != {"type": "null"}]
            if len(non_null) == 1 and len(non_null) < len(any_of):
                merged = dict(non_null[0]) if isinstance(non_null[0], Mapping) else {}
                for k, v in node.items():
                    if k not in ("anyOf", "default") and k not in _COMPACT_SCHEMA_STRIP_KEYS and k not in merged:
                        merged[k] = v
                return _walk(merged)
        out: dict[str, Any] = {}
        for k, v in node.items():
            if k in _COMPACT_SCHEMA_STRIP_KEYS:
                continue
            if k == "default" and v is None:
                continue
            if k == "additionalProperties" and v is False:
                continue
            out[k] = _walk(v)
        return out

    result = _walk(schema)
    return result if isinstance(result, dict) else {}

AUX_PANE_TOOL_META: dict[str, Any] = {
    "ui": {
        "resourceUri": UI_RESOURCE_URI,
    },
    "com.google.antigravity/ui": {
        "entrypoints": [
            {
                "type": "aux_pane",
                "tabKey": "resourceUri",
                "title": "Phylogeny Tree",
            }
        ]
    },
}

APP_ONLY_TOOL_META: dict[str, Any] = {
    "ui": {
        "visibility": ["app"],
    }
}

UI_RESOURCE_META: dict[str, Any] = {
    "ui": {
        "prefersBorder": False,
    }
}

# All FamilyWorkspace tools that can mutate workspace state (or load/refresh the live tree).
WORKSPACE_MUTATING_UI_TOOLS: frozenset[str] = frozenset(
    {
        "load_wordlist_workspace",
        "apply_morpheme_pattern",
        "commit_node_proto_lexicon",
        "dissolve_clade",
        "edit_branch_rules",
        "edit_cognate_clusters",
        "emend_form_orthography",
        "finalize_reconstruction",
        "link_semantic_shift",
        "mark_borrowing",
        "move_subclade",
        "propose_clade",
        "realign",
        "remove_morpheme_pattern",
        "reroot_tree",
        "revert_orthography_emendation",
        "revert_workspace",
        "revise_promoted_proto_form",
        "segment_morphemes",
        "set_board_focus",
    }
)

_FALLBACK_APP_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Phylogeny Tree Workbench</title>
  <style>
    body {
      margin: 0;
      padding: 20px;
      background: var(--color-background-primary, #F6F4EF);
      color: var(--color-text-primary, #1C1B18);
      font-family: var(--font-sans, system-ui, -apple-system, sans-serif);
    }
    .card {
      border: 1px solid var(--color-border-primary, #DDD7CA);
      background: var(--color-background-secondary, #FCFBF8);
      border-radius: 8px;
      padding: 16px;
      max-width: 680px;
    }
    h1 { font-size: 15px; margin: 0 0 8px 0; }
    p { font-size: 13px; color: var(--color-text-secondary, #5C584F); margin: 0; line-height: 1.5; }
    code { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; }
  </style>
</head>
<body>
  <div class="card">
    <h1>Phylogeny Tree Workbench</h1>
    <p>
      Single-file MCP App bundle has not been compiled yet. Build it with
      <code>pnpm --dir frontend exec vite build --config vite.mcp-app.config.ts</code>
      to emit <code>cognate_reconstruction/mcp_app_static/tree.html</code>.
    </p>
  </div>
</body>
</html>
"""


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sanitize_slug(raw: str, *, fallback: str = "session") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw.strip()).strip("._-")
    return cleaned[:80] or fallback


def default_status_file_path(workspace_root: str | Path | None = None) -> Path:
    """Resolve the shared active-session status file path used by server & Stop hook."""
    explicit = os.environ.get(ENV_STATUS_FILE, "").strip()
    if explicit:
        return Path(explicit).expanduser()
    plugin_data = os.environ.get("PLUGIN_DATA", "").strip()
    if plugin_data:
        return Path(plugin_data).expanduser() / "active_session_status.json"
    root = Path(workspace_root).expanduser().resolve() if workspace_root else Path.cwd().resolve()
    digest = hashlib.sha256(str(root).encode("utf-8")).hexdigest()[:12]
    return Path(tempfile.gettempdir()) / f"cognate-reconstructor-session-{digest}.json"


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    try:
        with tmp.open("w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


@dataclass(frozen=True)
class _MCPWordlistLoadResult:
    wordlist: WordlistInput
    raw_text: str
    kind: str
    is_synthphylo: bool
    needs_subsetting: bool
    auto_excluded_proto_taxa: tuple[str, ...] = ()
    cldf_id_map: dict[str, Any] | None = None
    warnings: tuple[str, ...] = ()


def _render_mcp_initial_user_message(
    workspace: FamilyWorkspace,
    *,
    max_bytes: int = MAX_MCP_INITIAL_MESSAGE_BYTES,
) -> str:
    """Render the exact FamilySessionOrchestrator Turn-1 prompt block with a byte-cap safety guard."""
    token_budget = DEFAULT_MAX_INLINE_LEXICON_TOKENS
    text = build_initial_family_user_message(
        workspace,
        max_inline_lexicon_tokens=token_budget,
    )
    while len(text.encode("utf-8")) > max_bytes and token_budget > 128:
        token_budget = max(128, token_budget // 2)
        text = build_initial_family_user_message(
            workspace,
            max_inline_lexicon_tokens=token_budget,
        )
    return text


def _load_wordlist_for_mcp(
    input_path: str | Path,
    *,
    include_paradigms: bool | None = None,
    selected_taxa: list[str] | None = None,
    selected_concepts: list[str] | None = None,
    exclude_proto_taxa: bool = True,
) -> _MCPWordlistLoadResult:
    """Load CLDF, SynthPhylo solver_input/, WordlistInput JSON, or legacy JSON with UI/CLI parity.

    Non-SynthPhylo CLDF datasets receive the exact same cleanup as the standalone UI:
    default proto-language auto-exclusion (when ``exclude_proto_taxa=True`` and
    ``selected_taxa`` is omitted), stripped ``<dataset_id>:`` prefixes, unique readable
    uppercase concept glosses, canonical ``F_<taxon>_<concept>_<k:02d>`` form IDs,
    and full ``cldf_id_map.json`` traceability. SynthPhylo blind ``solver_input/``
    bundles remain 100% untouched (zero-leakage verified).
    """
    path = Path(input_path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Input dataset path does not exist: {path}")

    if path.is_dir():
        if (path / "solver_input" / "blind_manifest.json").exists():
            manifest_path: Path | None = path / "solver_input" / "blind_manifest.json"
        elif (path / "blind_manifest.json").exists():
            manifest_path = path / "blind_manifest.json"
        else:
            manifest_path = None

        if manifest_path is not None and include_paradigms is None:
            manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
            resolved_include = bool(manifest_data.get("include_paradigms", False))
        else:
            resolved_include = bool(include_paradigms) if include_paradigms is not None else False

        bundle = load_wordlist_bundle(
            path,
            include_paradigms=resolved_include,
            selected_taxa=selected_taxa,
            selected_concepts=selected_concepts,
            exclude_proto_taxa=exclude_proto_taxa,
        )
        if bundle.errors or bundle.wordlist is None:
            raise ValueError("; ".join(bundle.errors) or f"Failed to load dataset from {path}")
        wl = bundle.wordlist
        return _MCPWordlistLoadResult(
            wordlist=wl,
            raw_text=wl.model_dump_json(indent=2),
            kind=bundle.kind,
            is_synthphylo=bundle.is_synthphylo,
            needs_subsetting=bundle.needs_subsetting,
            auto_excluded_proto_taxa=tuple(bundle.auto_excluded_proto_taxa),
            cldf_id_map=bundle.cldf_id_map,
            warnings=tuple(bundle.warnings),
        )

    raw_text = path.read_text(encoding="utf-8")
    raw_wl: WordlistInput | None = None
    try:
        raw_wl = WordlistInput.model_validate_json(raw_text)
    except Exception:
        raw_wl = None

    if raw_wl is not None:
        if include_paradigms is None:
            resolved_include = bool(raw_wl.include_paradigms)
        elif include_paradigms is True and (not raw_wl.include_paradigms or not raw_wl.paradigms):
            raise ValueError(
                "include_paradigms=True was requested, but the input WordlistInput JSON has no paradigms"
            )
        else:
            resolved_include = bool(include_paradigms)

        bundle = load_wordlist_bundle(
            path,
            include_paradigms=resolved_include,
            selected_taxa=selected_taxa,
            selected_concepts=selected_concepts,
            exclude_proto_taxa=exclude_proto_taxa,
        )
        if bundle.errors or bundle.wordlist is None:
            raise ValueError("; ".join(bundle.errors) or f"Failed to load WordlistInput from {path}")
        wl = bundle.wordlist
        return _MCPWordlistLoadResult(
            wordlist=wl,
            raw_text=wl.model_dump_json(indent=2),
            kind=bundle.kind,
            is_synthphylo=bundle.is_synthphylo,
            needs_subsetting=bundle.needs_subsetting,
            auto_excluded_proto_taxa=tuple(bundle.auto_excluded_proto_taxa),
            cldf_id_map=bundle.cldf_id_map,
            warnings=tuple(bundle.warnings),
        )

    # Legacy WorkbenchPayload JSON fallback
    if include_paradigms is True:
        raise ValueError(
            "include_paradigms=True cannot be enabled for legacy WorkbenchPayload JSON inputs lacking paradigms"
        )
    payload = WorkbenchPayload.model_validate_json(raw_text)
    dataset = ingest_payload(payload)
    dataset_id = (
        next((lex.dataset_id for lex in dataset.lexicons if lex.dataset_id), None)
        or path.stem
    )
    wl = lexicons_to_wordlist_input(dataset_id, dataset.lexicons)
    return _MCPWordlistLoadResult(
        wordlist=wl,
        raw_text=raw_text,
        kind="wordlist_json",
        is_synthphylo=False,
        needs_subsetting=False,
    )


def load_wordlist_from_path(
    input_path: str | Path,
    *,
    include_paradigms: bool | None = None,
    selected_taxa: list[str] | None = None,
    selected_concepts: list[str] | None = None,
    exclude_proto_taxa: bool = True,
) -> tuple[WordlistInput, str]:
    """Load CLDF directory, SynthPhylo solver_input/, WordlistInput JSON, or legacy JSON."""
    loaded = _load_wordlist_for_mcp(
        input_path,
        include_paradigms=include_paradigms,
        selected_taxa=selected_taxa,
        selected_concepts=selected_concepts,
        exclude_proto_taxa=exclude_proto_taxa,
    )
    return loaded.wordlist, loaded.raw_text


def compute_snapshot_diff(
    from_snap: WorkspaceSnapshot,
    to_snap: WorkspaceSnapshot,
) -> dict[str, Any]:
    """Compute a RevisionDiffResponse-compatible topology, rule, proto-lexicon, and borrowing diff."""
    from_nodes = set(from_snap.nodes.keys())
    to_nodes = set(to_snap.nodes.keys())
    added_nodes = [
        {
            "node_id": nid,
            "parent_id": to_snap.nodes[nid].parent_id,
            "children": list(to_snap.nodes[nid].children),
            "origin": to_snap.nodes[nid].origin,
        }
        for nid in sorted(to_nodes - from_nodes)
    ]
    removed_nodes = [
        {
            "node_id": nid,
            "parent_id": from_snap.nodes[nid].parent_id,
            "children": list(from_snap.nodes[nid].children),
            "origin": from_snap.nodes[nid].origin,
        }
        for nid in sorted(from_nodes - to_nodes)
    ]
    moved_nodes: list[dict[str, Any]] = []
    children_changed: list[dict[str, Any]] = []
    for nid in sorted(from_nodes & to_nodes):
        old_node = from_snap.nodes[nid]
        new_node = to_snap.nodes[nid]
        if old_node.parent_id != new_node.parent_id:
            moved_nodes.append(
                {
                    "node_id": nid,
                    "from_parent": old_node.parent_id,
                    "to_parent": new_node.parent_id,
                }
            )
        if old_node.children != new_node.children:
            children_changed.append(
                {
                    "node_id": nid,
                    "before_children": list(old_node.children),
                    "after_children": list(new_node.children),
                }
            )
    rerooted = (
        to_snap.trigger_tool == "reroot_tree"
        or from_snap.nodes["Root"].children != to_snap.nodes["Root"].children
        and bool(moved_nodes)
    )

    all_edges = sorted(set(from_snap.branch_rules.keys()) | set(to_snap.branch_rules.keys()))
    branch_rule_diffs: list[dict[str, Any]] = []
    for edge in all_edges:
        old_rules = from_snap.branch_rules.get(edge, ())
        new_rules = to_snap.branch_rules.get(edge, ())
        if old_rules == new_rules:
            continue
        old_ids = [r.rule_id for r in old_rules]
        new_ids = [r.rule_id for r in new_rules]
        old_by_id = {r.rule_id: r for r in old_rules}
        new_by_id = {r.rule_id: r for r in new_rules}
        added_ids = [rid for rid in new_ids if rid not in old_by_id]
        removed_ids = [rid for rid in old_ids if rid not in new_by_id]
        common_old = [rid for rid in old_ids if rid in new_by_id]
        common_new = [rid for rid in new_ids if rid in old_by_id]
        reordered = common_old != common_new
        modified_ids = [
            rid
            for rid in common_new
            if old_by_id[rid] != new_by_id[rid]
        ]
        branch_rule_diffs.append(
            {
                "edge_key": edge,
                "added": [new_by_id[rid].model_dump(mode="json") for rid in added_ids],
                "removed": [old_by_id[rid].model_dump(mode="json") for rid in removed_ids],
                "modified": [
                    {
                        "rule_id": rid,
                        "before": old_by_id[rid].model_dump(mode="json"),
                        "after": new_by_id[rid].model_dump(mode="json"),
                    }
                    for rid in modified_ids
                ],
                "reordered": reordered,
                "before_order": old_ids,
                "after_order": new_ids,
            }
        )

    all_proto_nodes = sorted(
        set(from_snap.node_proto_lexicons.keys()) | set(to_snap.node_proto_lexicons.keys())
    )
    proto_deltas: list[dict[str, Any]] = []
    for nid in all_proto_nodes:
        old_lex = from_snap.node_proto_lexicons.get(nid)
        new_lex = to_snap.node_proto_lexicons.get(nid)
        old_forms = old_lex.proto_forms_by_concept if old_lex else {}
        new_forms = new_lex.proto_forms_by_concept if new_lex else {}
        added_concepts = sorted(set(new_forms.keys()) - set(old_forms.keys()))
        removed_concepts = sorted(set(old_forms.keys()) - set(new_forms.keys()))
        changed_forms = [
            {
                "concept_id": cid,
                "before": list(old_forms[cid]),
                "after": list(new_forms[cid]),
            }
            for cid in sorted(set(old_forms.keys()) & set(new_forms.keys()))
            if old_forms[cid] != new_forms[cid]
        ]
        if (
            added_concepts
            or removed_concepts
            or changed_forms
            or (old_lex is None) != (new_lex is None)
            or (
                old_lex is not None
                and new_lex is not None
                and (
                    old_lex.status != new_lex.status
                    or old_lex.forward_exact_match_rate != new_lex.forward_exact_match_rate
                )
            )
        ):
            proto_deltas.append(
                {
                    "node_id": nid,
                    "before_count": len(old_forms),
                    "after_count": len(new_forms),
                    "before_status": old_lex.status if old_lex else None,
                    "after_status": new_lex.status if new_lex else None,
                    "before_fit": (
                        old_lex.forward_exact_match_rate if old_lex else None
                    ),
                    "after_fit": (
                        new_lex.forward_exact_match_rate if new_lex else None
                    ),
                    "added_concepts": added_concepts[:200],
                    "removed_concepts": removed_concepts[:200],
                    "changed_forms": changed_forms[:200],
                }
            )

    all_borrowings = sorted(set(from_snap.borrowings.keys()) | set(to_snap.borrowings.keys()))
    borrowing_changes: list[dict[str, Any]] = []
    for fid in all_borrowings:
        old_b = from_snap.borrowings.get(fid)
        new_b = to_snap.borrowings.get(fid)
        if old_b == new_b:
            continue
        borrowing_id = (
            new_b.borrowing_id
            if new_b is not None
            else (old_b.borrowing_id if old_b is not None else fid)
        )
        borrowing_changes.append(
            {
                "form_id": fid,
                "borrowing_id": borrowing_id,
                "change": (
                    "added"
                    if old_b is None
                    else ("removed" if new_b is None else "modified")
                ),
                "before": old_b.model_dump(mode="json") if old_b is not None else None,
                "after": new_b.model_dump(mode="json") if new_b is not None else None,
            }
        )

    summary_parts: list[str] = []
    if added_nodes:
        summary_parts.append(f"+{len(added_nodes)} clades")
    if removed_nodes:
        summary_parts.append(f"-{len(removed_nodes)} clades")
    if moved_nodes:
        summary_parts.append(f"{len(moved_nodes)} moved")
    if branch_rule_diffs:
        summary_parts.append(f"{len(branch_rule_diffs)} edges changed")
    if proto_deltas:
        summary_parts.append(f"{len(proto_deltas)} proto-lexicons changed")
    if borrowing_changes:
        summary_parts.append(f"{len(borrowing_changes)} borrowings changed")

    return {
        "from_rev": from_snap.rev,
        "to_rev": to_snap.rev,
        "stage": "single",
        "subsession_id": None,
        "topology": {
            "added_nodes": added_nodes,
            "removed_nodes": removed_nodes,
            "moved_nodes": moved_nodes,
            "children_changed": children_changed,
            "rerooted": rerooted,
        },
        "branch_rules": branch_rule_diffs,
        "proto_lexicons": proto_deltas,
        "borrowings": borrowing_changes,
        "summary": (
            f"rev {from_snap.rev} -> rev {to_snap.rev}: "
            + (", ".join(summary_parts) if summary_parts else "no structural changes")
        ),
    }


# ---------------------------------------------------------------------------
# Pydantic schemas for server-level lifecycle & app-only MCP tools
# ---------------------------------------------------------------------------


class LoadWordlistWorkspaceArgs(BaseModel):
    """Load a CLDF, SynthPhylo solver_input/, or WordlistInput JSON dataset into FamilyWorkspace."""

    model_config = ConfigDict(extra="forbid")

    input_path: str | None = Field(
        default=None,
        description=(
            "Path to a CLDF directory, SynthPhylo solver_input/ bundle directory, "
            "WordlistInput JSON file, or v4.0 checkpoint.json to resume. "
            "Omit (empty object {}) when opening the Phylogeny Tree side pane manually "
            "to inspect the currently loaded workspace."
        ),
    )
    include_paradigms: bool | None = Field(
        default=None,
        description=(
            "Enable opt-in inflectional paradigm internal reconstruction "
            "(False/None disables paradigms unless a SynthPhylo blind_manifest enables them)."
        ),
    )
    session_name: str | None = Field(
        default=None,
        description="Optional human-readable prefix for the session directory under runs_dir.",
    )
    runs_dir: str = Field(
        default="runs",
        description="Parent directory where <session_id>/ (workspace_events.jsonl, checkpoint.json) is created.",
    )
    checkpoint_path: str | None = Field(
        default=None,
        description="Optional path to an existing v4.0 checkpoint.json to resume instead of starting at rev=0.",
    )
    initial_tree_newick: str | None = Field(
        default=None,
        description="Optional partial or full starting topology Newick (branch lengths stripped) tagged human_steered.",
    )
    initial_prior_text: str | None = Field(
        default=None,
        description="Optional free-text historical-linguistics priors recorded into WordlistInput.prompt_priors.",
    )
    selected_taxa: list[str] | None = Field(
        default=None,
        description=(
            "Optional explicit subset of taxon/variety IDs to include (accepts stripped "
            "or '<dataset>:'-prefixed IDs). Overrides default proto-language auto-exclusion "
            "and enables fast streaming on large CLDF families."
        ),
    )
    selected_concepts: list[str] | None = Field(
        default=None,
        description=(
            "Optional explicit subset of concept IDs to include (accepts clean uppercase "
            "glosses, raw numeric Concepticon IDs, Parameter_IDs, or '<dataset>:'-prefixed IDs)."
        ),
    )
    exclude_proto_taxa: bool = Field(
        default=True,
        description=(
            "Automatically exclude detected proto-languages / historical varieties "
            "(e.g. ProtoAztecan) on non-SynthPhylo datasets when selected_taxa is omitted "
            "and at least 2 modern varieties remain. Set False to include them."
        ),
    )


class ExportSubmissionArgs(BaseModel):
    """Export synthphylo_submission.json and substance_v2_audit.json from the active workspace."""

    model_config = ConfigDict(extra="forbid")

    output_path: str | None = Field(
        default=None,
        description=(
            "Optional output directory or .json file path. When omitted, writes "
            "synthphylo_submission.json and substance_v2_audit.json into the active session run_dir."
        ),
    )


class GetWorkspaceSnapshotArgs(BaseModel):
    """App-only tool for fetching a full WorkspaceSnapshot and revision metadata."""

    model_config = ConfigDict(extra="forbid")

    rev: int | None = Field(
        default=None,
        ge=0,
        description="Optional historical revision 0..latest_rev to fetch. Omit for latest revision.",
    )
    include_wordlist: bool = Field(
        default=False,
        description="When true, include full wordlist taxa, concepts, forms, and paradigms for inspectors.",
    )


class GetWorkspaceDiffArgs(BaseModel):
    """App-only tool for computing a structured diff between two revisions."""

    model_config = ConfigDict(extra="forbid")

    from_rev: int = Field(ge=0, description="Baseline revision index.")
    to_rev: int = Field(ge=0, description="Target revision index.")


# ---------------------------------------------------------------------------
# Active Session Container & Manager
# ---------------------------------------------------------------------------


@dataclass
class ActiveWorkspaceSession:
    session_id: str
    run_dir: Path
    checkpoint_path: Path
    events_path: Path
    input_path: str
    input_sha256: str
    workspace: FamilyWorkspace
    event_bus: WorkspaceEventBus
    context: FamilySessionContext
    tool_call_count: int = 0
    started_at_utc: str = field(default_factory=_utc_now_iso)


class WorkspaceSessionManager:
    """Manages one active FamilyWorkspace session + persistence + dynamic tool execution."""

    def __init__(
        self,
        *,
        status_file: str | Path | None = None,
        app_html_path: str | Path | None = None,
        default_runs_dir: str | Path | None = None,
        workspace_root: str | Path | None = None,
    ) -> None:
        self.workspace_root: Path = (
            Path(workspace_root).expanduser().resolve()
            if workspace_root is not None
            else Path.cwd().resolve()
        )
        self.status_file: Path = (
            Path(status_file).expanduser()
            if status_file is not None
            else default_status_file_path(self.workspace_root)
        )
        self.app_html_path: Path | None = (
            Path(app_html_path).expanduser() if app_html_path is not None else None
        )
        self.default_runs_dir: str = (
            str(default_runs_dir)
            if default_runs_dir is not None
            else os.environ.get(ENV_RUNS_DIR, "runs")
        )
        # Register the full FamilyWorkspace tool suite statically (including paradigms
        # & promotion tools, which self-gate cleanly via ToolInputError when inactive;
        # ask_linguist is omitted because Antigravity chat handles user Q&A natively).
        self.registry: ToolRegistry = default_workspace_tool_registry(
            include_paradigms=True,
            enable_ask_linguist=False,
            enable_promotion_tools=True,
        )
        self.session: ActiveWorkspaceSession | None = None
        self._tool_specs_by_name: dict[str, ToolSpec] = {
            name: self.registry._tools[name] for name in sorted(self.registry._tools)
        }

    def workspace_tool_names(self) -> tuple[str, ...]:
        return tuple(sorted(self._tool_specs_by_name.keys()))

    def model_visible_tool_names(self) -> tuple[str, ...]:
        return (
            "load_wordlist_workspace",
            "export_submission",
            *self.workspace_tool_names(),
        )

    def read_app_html(self) -> str:
        """Read the bundled single-file MCP App HTML (honoring COGNATE_MCP_APP_HTML override)."""
        env_override = os.environ.get(ENV_MCP_APP_HTML, "").strip()
        candidates: list[Path] = []
        if self.app_html_path is not None:
            candidates.append(self.app_html_path)
        if env_override:
            candidates.append(Path(env_override).expanduser())
        candidates.append(DEFAULT_MCP_APP_HTML_PATH)

        for candidate in candidates:
            if candidate.is_file():
                text = candidate.read_text(encoding="utf-8")
                if text.strip():
                    return text
        return _FALLBACK_APP_HTML

    def list_resources(self) -> list[types.Resource]:
        return [
            types.Resource(
                uri=UI_RESOURCE_URI,
                name="Phylogeny Tree Workbench",
                title="Phylogeny Tree",
                description=(
                    "Interactive phylogenetic cladogram, sound-change chronology lens, "
                    "relative-chronology borrowing workbench, and proto-lexicon inspector."
                ),
                mime_type=MCP_APP_MIME_TYPE,
                _meta=dict(UI_RESOURCE_META),
            )
        ]

    def read_resource(self, uri: str) -> types.ReadResourceResult:
        if str(uri) != UI_RESOURCE_URI:
            raise ValueError(f"Unknown resource URI: {uri!r}")
        html = self.read_app_html()
        return types.ReadResourceResult(
            contents=[
                types.TextResourceContents(
                    uri=UI_RESOURCE_URI,
                    mime_type=MCP_APP_MIME_TYPE,
                    text=html,
                    _meta=dict(UI_RESOURCE_META),
                )
            ]
        )

    def _tool_meta_for(self, tool_name: str) -> dict[str, Any] | None:
        if tool_name in WORKSPACE_MUTATING_UI_TOOLS or is_mutating_tool(tool_name):
            return dict(AUX_PANE_TOOL_META)
        return None

    def list_tools(self) -> list[types.Tool]:
        tools: list[types.Tool] = [
            types.Tool(
                name="load_wordlist_workspace",
                title="Load Wordlist Workspace",
                description=_trim_wire_description(
                    "Load CLDF, SynthPhylo solver_input/, WordlistInput JSON, or checkpoint.json; returns Turn-1 [FORMS_GRID] and opens Phylogeny Tree."
                ),
                input_schema=compact_mcp_tool_schema(
                    LoadWordlistWorkspaceArgs.model_json_schema()
                ),
                _meta=dict(AUX_PANE_TOOL_META),
            ),
            types.Tool(
                name="export_submission",
                title="Export Reconstruction Submission",
                description=_trim_wire_description(
                    "Export synthphylo_submission.json and substance_v2_audit.json from the active session."
                ),
                input_schema=compact_mcp_tool_schema(
                    ExportSubmissionArgs.model_json_schema()
                ),
            ),
            types.Tool(
                name="get_workspace_snapshot",
                title="Get Workspace Snapshot (App)",
                description=_trim_wire_description(
                    "App-only helper returning full WorkspaceSnapshot state and optional wordlist."
                ),
                input_schema=compact_mcp_tool_schema(
                    GetWorkspaceSnapshotArgs.model_json_schema()
                ),
                _meta=dict(APP_ONLY_TOOL_META),
            ),
            types.Tool(
                name="get_workspace_diff",
                title="Get Workspace Revision Diff (App)",
                description=_trim_wire_description(
                    "App-only helper returning structured topology, rule, proto-lexicon, and borrowing diffs."
                ),
                input_schema=compact_mcp_tool_schema(
                    GetWorkspaceDiffArgs.model_json_schema()
                ),
                _meta=dict(APP_ONLY_TOOL_META),
            ),
        ]

        for name in sorted(self._tool_specs_by_name):
            spec = self._tool_specs_by_name[name]
            defn = spec.definition()
            meta = self._tool_meta_for(name)
            tools.append(
                types.Tool(
                    name=defn.name,
                    description=_trim_wire_description(defn.description),
                    input_schema=compact_mcp_tool_schema(defn.parameters),
                    _meta=meta,
                )
            )
        return tools

    def get_tool_input_schema(self, name: str) -> Mapping[str, Any] | None:
        if name == "load_wordlist_workspace":
            return compact_mcp_tool_schema(LoadWordlistWorkspaceArgs.model_json_schema())
        if name == "export_submission":
            return compact_mcp_tool_schema(ExportSubmissionArgs.model_json_schema())
        if name == "get_workspace_snapshot":
            return compact_mcp_tool_schema(GetWorkspaceSnapshotArgs.model_json_schema())
        if name == "get_workspace_diff":
            return compact_mcp_tool_schema(GetWorkspaceDiffArgs.model_json_schema())
        spec = self._tool_specs_by_name.get(name)
        if spec is not None:
            return compact_mcp_tool_schema(spec.definition().parameters)
        return None

    def _build_checkpoint(self, session: ActiveWorkspaceSession) -> FamilyCheckpoint:
        latest_snap, delta_journal, id_counters = session.workspace.export_checkpoint_state()
        stored_hyps, units_v3_maps = session.workspace.export_runtime_state()
        ws_session = WorkspaceSessionCheckpoint(
            dataset_id=session.workspace.dataset_id,
            wordlist_input=session.workspace.wordlist_input,
            latest_snapshot=latest_snap,
            delta_journal=delta_journal,
            id_counters=id_counters,
            active_focus_node_ids=latest_snap.active_focus_node_ids,
            human_interventions_log=tuple(session.context.human_interventions_log),
            active_runtime_handles=session.context.active_runtime_handles(),
            turn_count=session.context.current_turn,
            tool_call_count=session.tool_call_count,
            compaction_watermark_tokens=session.context.context_ceiling_tokens,
            finalized=session.context.finalized,
            finalize_rejection_count=session.context.finalize_rejection_count,
            ask_linguist_calls_used=session.context.ask_linguist_calls_used,
            last_ask_linguist_turn=session.context.last_ask_linguist_turn,
            initial_survey_tools_called=tuple(
                sorted(session.context.initial_survey_tools_called)
            ),
            last_event_id=session.workspace.last_event_id,
            stored_node_hypotheses=stored_hyps,
            units_v3_id_maps=units_v3_maps,
        )
        return FamilyCheckpoint(
            schema_version=CHECKPOINT_SCHEMA_VERSION_V4,
            compatibility_policy="operational-retry-v1",
            operational_settings={"source": "antigravity_mcp"},
            run_id=session.session_id,
            input_sha256=session.input_sha256,
            configuration_sha256=_sha256_text("antigravity-mcp-server-v1"),
            normalized_tree_sha256=_sha256_text("blind-polytomy-v1"),
            workspace_session=ws_session,
        )

    def _persist_checkpoint_and_status(self, session: ActiveWorkspaceSession) -> None:
        checkpoint = self._build_checkpoint(session)
        CheckpointStore(session.checkpoint_path).save(checkpoint)
        self._write_status_file(session=session, active=True)

    def _write_status_file(
        self,
        *,
        session: ActiveWorkspaceSession | None,
        active: bool,
    ) -> None:
        if session is None:
            payload: dict[str, Any] = {
                "active": False,
                "finalized": True,
                "updated_at_utc": _utc_now_iso(),
            }
        else:
            payload = {
                "active": active,
                "session_id": session.session_id,
                "dataset_id": session.workspace.dataset_id,
                "run_dir": str(session.run_dir),
                "checkpoint_path": str(session.checkpoint_path),
                "events_path": str(session.events_path),
                "rev": session.workspace.rev,
                "finalized": bool(session.context.finalized),
                "pid": os.getpid(),
                "updated_at_utc": _utc_now_iso(),
            }
        try:
            _atomic_write_json(self.status_file, payload)
        except OSError as exc:
            logger.warning("Failed to write MCP session status file %s: %s", self.status_file, exc)

    def mark_inactive(self) -> None:
        """Mark the status file inactive when the stdio server exits cleanly."""
        if self.session is not None:
            self._write_status_file(session=self.session, active=False)

    def _compact_ui_envelope(
        self,
        *,
        tool_name: str,
        ok: bool,
        mutated: bool = False,
        summary: str = "",
    ) -> dict[str, Any]:
        if self.session is None:
            return {
                "ok": ok,
                "loaded": False,
                "tool_name": tool_name,
                "summary": summary or "No workspace session loaded.",
            }
        ws = self.session.workspace
        snap = ws.current_snapshot
        return {
            "ok": ok,
            "loaded": True,
            "session_id": self.session.session_id,
            "dataset_id": ws.dataset_id,
            "run_dir": str(self.session.run_dir),
            "tool_name": tool_name,
            "rev": ws.rev,
            "latest_rev": ws.rev,
            "mutated": mutated,
            "finalized": bool(self.session.context.finalized),
            "active_focus_node_ids": list(snap.active_focus_node_ids),
            "node_count": len(snap.nodes),
            "summary": summary,
        }

    def _error_result(
        self,
        *,
        code: str,
        message: str,
        error_type: str = "ToolError",
        remediation: str | None = None,
        tool_name: str = "",
        include_ui_envelope: bool = False,
    ) -> types.CallToolResult:
        err_obj: dict[str, Any] = {
            "error_type": error_type,
            "code": code,
            "message": message,
        }
        if remediation:
            err_obj["remediation"] = remediation
        body = {"ok": False, "error": err_obj}
        structured = (
            self._compact_ui_envelope(
                tool_name=tool_name,
                ok=False,
                mutated=False,
                summary=message,
            )
            if include_ui_envelope
            else None
        )
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=json.dumps(body, ensure_ascii=False))],
            structured_content=structured,
            is_error=True,
        )

    def _resolve_path(self, raw: str) -> Path:
        candidate = Path(raw).expanduser()
        if candidate.is_absolute():
            return candidate
        under_root = (self.workspace_root / candidate).resolve()
        if under_root.exists():
            return under_root
        return candidate

    def _handle_load_wordlist_workspace(
        self, raw_args: Mapping[str, Any]
    ) -> types.CallToolResult:
        try:
            args = LoadWordlistWorkspaceArgs.model_validate(raw_args)
        except ValidationError as exc:
            return self._error_result(
                code="invalid-arguments",
                message=str(exc),
                error_type="ValidationError",
                tool_name="load_wordlist_workspace",
                include_ui_envelope=True,
            )

        # Manual aux_pane entrypoint launch passes {} -> return active session summary or empty state.
        if args.input_path is None and args.checkpoint_path is None:
            if self.session is None:
                empty_payload = {
                    "ok": True,
                    "loaded": False,
                    "message": (
                        "No workspace is currently loaded. Call load_wordlist_workspace(input_path=...) "
                        "with a CLDF directory, SynthPhylo solver_input/, or WordlistInput JSON path."
                    ),
                }
                return types.CallToolResult(
                    content=[
                        types.TextContent(
                            type="text",
                            text=json.dumps(empty_payload, ensure_ascii=False),
                        )
                    ],
                    structured_content=self._compact_ui_envelope(
                        tool_name="load_wordlist_workspace",
                        ok=True,
                        mutated=False,
                        summary="No workspace loaded yet.",
                    ),
                    is_error=False,
                )

            ws = self.session.workspace
            board = ws.render_working_board()
            active_payload = {
                "ok": True,
                "loaded": True,
                "resumed_active_session": True,
                "session_id": self.session.session_id,
                "dataset_id": ws.dataset_id,
                "run_dir": str(self.session.run_dir),
                "rev": ws.rev,
                "finalized": bool(self.session.context.finalized),
                "working_board": board.model_dump(mode="json"),
            }
            return types.CallToolResult(
                content=[
                    types.TextContent(
                        type="text",
                        text=json.dumps(active_payload, ensure_ascii=False),
                    )
                ],
                structured_content=self._compact_ui_envelope(
                    tool_name="load_wordlist_workspace",
                    ok=True,
                    mutated=False,
                    summary=f"Active workspace {ws.dataset_id} at rev={ws.rev}",
                ),
                is_error=False,
            )

        try:
            ckpt_to_load: Path | None = None
            resolved_input: Path | None = (
                self._resolve_path(args.input_path)
                if args.input_path is not None
                else None
            )
            if args.checkpoint_path is not None:
                ckpt_to_load = self._resolve_path(args.checkpoint_path)
            elif (
                resolved_input is not None
                and resolved_input.is_file()
                and resolved_input.name == "checkpoint.json"
            ):
                ckpt_to_load = resolved_input

            if ckpt_to_load is not None:
                checkpoint = CheckpointStore(ckpt_to_load).load()
                if checkpoint.workspace_session is None:
                    raise ValueError(
                        f"Checkpoint {ckpt_to_load} is not a v4.0 FamilyWorkspace checkpoint"
                    )
                ws_state = checkpoint.workspace_session
                run_dir = ckpt_to_load.parent.resolve()
                events_path = run_dir / "workspace_events.jsonl"
                event_bus = WorkspaceEventBus(jsonl_path=events_path)
                workspace = FamilyWorkspace.from_checkpoint_state(
                    ws_state.wordlist_input,
                    latest_snapshot=ws_state.latest_snapshot,
                    delta_journal=ws_state.delta_journal,
                    id_counters=ws_state.id_counters,
                    event_listener=event_bus,
                    stored_node_hypotheses=ws_state.stored_node_hypotheses,
                    units_v3_id_maps=ws_state.units_v3_id_maps,
                    last_event_id=max(ws_state.last_event_id, event_bus.max_event_id),
                )
                thresholds = compute_compaction_thresholds(
                    ws_state.compaction_watermark_tokens
                )
                context = FamilySessionContext(
                    workspace,
                    thresholds=thresholds,
                    handles=ws_state.active_runtime_handles,
                    run_dir=run_dir,
                )
                context._orchestrator_emits_finalized = False
                context.finalized = bool(ws_state.finalized)
                context.finalize_rejection_count = int(ws_state.finalize_rejection_count)
                context.current_turn = int(ws_state.turn_count)
                context.initial_survey_tools_called = set(ws_state.initial_survey_tools_called)
                context.human_interventions_log = list(ws_state.human_interventions_log)

                session = ActiveWorkspaceSession(
                    session_id=checkpoint.run_id,
                    run_dir=run_dir,
                    checkpoint_path=ckpt_to_load.resolve(),
                    events_path=events_path,
                    input_path=str(ckpt_to_load.resolve()),
                    input_sha256=checkpoint.input_sha256,
                    workspace=workspace,
                    event_bus=event_bus,
                    context=context,
                    tool_call_count=int(ws_state.tool_call_count),
                )
                self.session = session
                workspace.emit_event(
                    "session_resumed",
                    tool_name="load_wordlist_workspace",
                    summary=f"Resumed workspace {workspace.dataset_id} at rev={workspace.rev}",
                    board=workspace._live_board_for_event(),
                    payload_excerpt={
                        "session_id": session.session_id,
                        "dataset_id": workspace.dataset_id,
                        "checkpoint_path": str(session.checkpoint_path),
                        "source": "antigravity_mcp",
                    },
                )
                self._persist_checkpoint_and_status(session)
                resumed = True
                auto_excluded_proto_taxa: list[str] = []
                load_warnings: list[str] = []
                existing_wl_file = run_dir / "input_wordlist.json"
                input_wordlist_path: str | None = (
                    str(existing_wl_file) if existing_wl_file.is_file() else None
                )
                existing_id_map_file = run_dir / "cldf_id_map.json"
                cldf_id_map_path: str | None = (
                    str(existing_id_map_file) if existing_id_map_file.is_file() else None
                )
            else:
                assert resolved_input is not None
                loaded = _load_wordlist_for_mcp(
                    resolved_input,
                    include_paradigms=args.include_paradigms,
                    selected_taxa=args.selected_taxa,
                    selected_concepts=args.selected_concepts,
                    exclude_proto_taxa=args.exclude_proto_taxa,
                )
                wordlist_input = loaded.wordlist
                raw_text = loaded.raw_text
                updates: dict[str, Any] = {}
                if args.initial_tree_newick is not None:
                    base_priors = wordlist_input.partial_priors or PartialStructuredPriors()
                    updates["partial_priors"] = base_priors.model_copy(
                        update={"initial_tree_newick": args.initial_tree_newick}
                    )
                if args.initial_prior_text is not None and args.initial_prior_text.strip():
                    updates["prompt_priors"] = InitialPromptPriors(
                        free_text=args.initial_prior_text.strip(),
                        source_label="antigravity_mcp",
                    )
                if updates:
                    wordlist_input = wordlist_input.model_copy(update=updates)
                    raw_text = wordlist_input.model_dump_json(indent=2)

                runs_base = Path(args.runs_dir or self.default_runs_dir).expanduser()
                if not runs_base.is_absolute():
                    runs_base = (self.workspace_root / runs_base).resolve()

                stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
                slug = _sanitize_slug(
                    args.session_name or wordlist_input.dataset_id,
                    fallback="workspace",
                )
                session_id = f"{slug}_{stamp}_{uuid.uuid4().hex[:6]}"
                run_dir = runs_base / session_id
                run_dir.mkdir(parents=True, exist_ok=True)
                events_path = run_dir / "workspace_events.jsonl"
                checkpoint_path = run_dir / "checkpoint.json"

                is_non_synthphylo_cldf = loaded.kind == "cldf" and not loaded.is_synthphylo
                needs_materialization = bool(
                    is_non_synthphylo_cldf
                    or loaded.needs_subsetting
                    or bool(loaded.auto_excluded_proto_taxa)
                    or args.selected_taxa
                    or args.selected_concepts
                    or bool(updates)
                )
                input_wordlist_path = None
                cldf_id_map_path = None
                if needs_materialization:
                    wl_out_path = run_dir / "input_wordlist.json"
                    wl_out_path.write_text(
                        wordlist_input.model_dump_json(indent=2) + "\n",
                        encoding="utf-8",
                    )
                    input_wordlist_path = str(wl_out_path)
                if is_non_synthphylo_cldf and loaded.cldf_id_map is not None:
                    id_map_out_path = run_dir / "cldf_id_map.json"
                    _atomic_write_json(id_map_out_path, loaded.cldf_id_map)
                    cldf_id_map_path = str(id_map_out_path)

                event_bus = WorkspaceEventBus(jsonl_path=events_path)
                workspace = FamilyWorkspace(
                    wordlist_input,
                    event_listener=event_bus,
                )
                thresholds = compute_compaction_thresholds(
                    DEFAULT_CLOUD_COMPACTION_WATERMARK_TOKENS
                )
                context = FamilySessionContext(
                    workspace,
                    thresholds=thresholds,
                    run_dir=run_dir,
                )
                context._orchestrator_emits_finalized = False

                session = ActiveWorkspaceSession(
                    session_id=session_id,
                    run_dir=run_dir,
                    checkpoint_path=checkpoint_path,
                    events_path=events_path,
                    input_path=str(resolved_input.resolve()),
                    input_sha256=_sha256_text(raw_text),
                    workspace=workspace,
                    event_bus=event_bus,
                    context=context,
                )
                self.session = session

                auto_excluded_proto_taxa = list(loaded.auto_excluded_proto_taxa)
                load_warnings = list(loaded.warnings)

                workspace.emit_event(
                    "session_started",
                    tool_name="load_wordlist_workspace",
                    summary=(
                        f"Started FamilyWorkspace {workspace.dataset_id} "
                        f"({len(wordlist_input.taxa)} taxa, {len(wordlist_input.concept_ids)} concepts, "
                        f"{len(wordlist_input.forms)} forms, paradigms={wordlist_input.include_paradigms})"
                    ),
                    board=workspace._live_board_for_event(),
                    payload_excerpt={
                        "session_id": session.session_id,
                        "dataset_id": workspace.dataset_id,
                        "input_path": session.input_path,
                        "taxon_count": len(wordlist_input.taxa),
                        "concept_count": len(wordlist_input.concept_ids),
                        "form_count": len(wordlist_input.forms),
                        "include_paradigms": bool(wordlist_input.include_paradigms),
                        "auto_excluded_proto_taxa": auto_excluded_proto_taxa,
                        "cldf_cleaned": is_non_synthphylo_cldf,
                        "source": "antigravity_mcp",
                    },
                )
                self._persist_checkpoint_and_status(session)
                resumed = False
        except Exception as exc:
            return self._error_result(
                code="load-failed",
                message=str(exc),
                error_type=type(exc).__name__,
                tool_name="load_wordlist_workspace",
                include_ui_envelope=True,
            )

        assert self.session is not None
        ws = self.session.workspace
        wl = ws.wordlist_input
        board = ws.render_working_board()
        initial_user_message = _render_mcp_initial_user_message(ws)
        excluded_note = (
            f", auto_excluded_proto_taxa={auto_excluded_proto_taxa}"
            if auto_excluded_proto_taxa
            else ""
        )
        summary_msg = (
            f"{'Resumed' if resumed else 'Loaded'} workspace {ws.dataset_id!r} "
            f"(session_id={self.session.session_id}, rev={ws.rev}, "
            f"{len(wl.taxa)} taxa, {len(wl.concept_ids)} concepts, {len(wl.forms)} forms, "
            f"paradigms={wl.include_paradigms}{excluded_note})."
        )
        result_payload: dict[str, Any] = {
            "ok": True,
            "loaded": True,
            "resumed": resumed,
            "session_id": self.session.session_id,
            "dataset_id": ws.dataset_id,
            "run_dir": str(self.session.run_dir),
            "checkpoint_path": str(self.session.checkpoint_path),
            "events_path": str(self.session.events_path),
            "rev": ws.rev,
            "finalized": bool(self.session.context.finalized),
            "taxon_ids": list(wl.taxon_ids),
            "auto_excluded_proto_taxa": auto_excluded_proto_taxa,
            "concept_count": len(wl.concept_ids),
            "form_count": len(wl.forms),
            "include_paradigms": bool(wl.include_paradigms),
            "initial_user_message_included": True,
            "working_board": board.model_dump(mode="json"),
            "summary": summary_msg,
        }
        if input_wordlist_path is not None:
            result_payload["input_wordlist_path"] = input_wordlist_path
        if cldf_id_map_path is not None:
            result_payload["cldf_id_map_path"] = cldf_id_map_path
        if load_warnings:
            result_payload["warnings"] = load_warnings

        return types.CallToolResult(
            content=[
                types.TextContent(
                    type="text",
                    text=json.dumps(result_payload, ensure_ascii=False),
                ),
                types.TextContent(
                    type="text",
                    text=initial_user_message,
                ),
            ],
            structured_content=self._compact_ui_envelope(
                tool_name="load_wordlist_workspace",
                ok=True,
                mutated=True,
                summary=summary_msg,
            ),
            is_error=False,
        )

    def _handle_export_submission(
        self, raw_args: Mapping[str, Any]
    ) -> types.CallToolResult:
        if self.session is None:
            return self._error_result(
                code="no-active-workspace",
                message="No workspace is loaded. Call load_wordlist_workspace(input_path=...) first.",
                tool_name="export_submission",
            )
        try:
            args = ExportSubmissionArgs.model_validate(raw_args)
        except ValidationError as exc:
            return self._error_result(
                code="invalid-arguments",
                message=str(exc),
                error_type="ValidationError",
                tool_name="export_submission",
            )

        ws = self.session.workspace
        try:
            if args.output_path is None:
                out_dir = self.session.run_dir
                out_dir.mkdir(parents=True, exist_ok=True)
                sub_path = out_dir / "synthphylo_submission.json"
                audit_path = out_dir / "substance_v2_audit.json"
            else:
                target = Path(args.output_path).expanduser()
                if not target.is_absolute():
                    target = (self.workspace_root / target).resolve()
                if target.suffix.lower() == ".json":
                    target.parent.mkdir(parents=True, exist_ok=True)
                    sub_path = target
                    audit_path = target.parent / "substance_v2_audit.json"
                else:
                    target.mkdir(parents=True, exist_ok=True)
                    sub_path = target / "synthphylo_submission.json"
                    audit_path = target / "substance_v2_audit.json"

            submission = workspace_to_synthphylo_submission(ws)
            audit_report = evaluate_real_run_substance_v2(ws)

            sub_tmp = sub_path.with_name(f".{sub_path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
            sub_tmp.write_text(submission.model_dump_json(indent=2) + "\n", encoding="utf-8")
            os.replace(sub_tmp, sub_path)

            aud_tmp = audit_path.with_name(f".{audit_path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
            aud_tmp.write_text(audit_report.model_dump_json(indent=2) + "\n", encoding="utf-8")
            os.replace(aud_tmp, audit_path)
        except Exception as exc:
            return self._error_result(
                code="export-failed",
                message=str(exc),
                error_type=type(exc).__name__,
                tool_name="export_submission",
            )

        snap = ws.current_snapshot
        payload = {
            "ok": True,
            "session_id": self.session.session_id,
            "dataset_id": ws.dataset_id,
            "rev": ws.rev,
            "finalized": bool(self.session.context.finalized),
            "submission_path": str(sub_path),
            "audit_path": str(audit_path),
            "inferred_newick": submission.inferred_newick,
            "audit_passed": bool(audit_report.passed),
            "blocking_count": int(audit_report.blocking_count),
            "advisory_count": int(audit_report.advisory_count),
            "node_count": len(snap.nodes),
            "branch_rule_count": sum(len(rules) for rules in snap.branch_rules.values()),
            "borrowing_count": len(snap.borrowings),
            "summary": (
                f"Exported synthphylo_submission.json and substance_v2_audit.json "
                f"(rev={ws.rev}, audit_passed={audit_report.passed}, "
                f"blocking={audit_report.blocking_count}, advisory={audit_report.advisory_count})."
            ),
        }
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=json.dumps(payload, ensure_ascii=False))],
            structured_content=payload,
            is_error=False,
        )

    def _revision_summaries(self, ws: FamilyWorkspace) -> list[dict[str, Any]]:
        latest = ws.current_snapshot
        deltas = ws.snapshots.delta_journal
        delta_by_rev = {d.rev: d for d in deltas}
        entries: list[dict[str, Any]] = []
        for rev in range(0, latest.rev + 1):
            snap = ws.snapshots.get(rev)
            delta = delta_by_rev.get(rev)
            changed = (
                [
                    f
                    for f in delta.changed_fields
                    if f not in {"rev", "trigger_tool", "trigger_rationale"}
                ]
                if delta is not None
                else []
            )
            focus_only = (
                rev > 0
                and snap.trigger_tool == "set_board_focus"
                and set(changed).issubset({"active_focus_node_ids"})
            )
            is_revert = snap.trigger_tool == "revert_workspace"
            entries.append(
                {
                    "rev": rev,
                    "trigger_tool": snap.trigger_tool,
                    "trigger_rationale": snap.trigger_rationale,
                    "changed_fields": changed,
                    "focus_only": focus_only,
                    "is_focus_only": focus_only,
                    "is_revert": is_revert,
                    "reverted_to_rev": None,
                }
            )
        return entries

    def _handle_get_workspace_snapshot(
        self, raw_args: Mapping[str, Any]
    ) -> types.CallToolResult:
        try:
            args = GetWorkspaceSnapshotArgs.model_validate(raw_args)
        except ValidationError as exc:
            return self._error_result(
                code="invalid-arguments",
                message=str(exc),
                error_type="ValidationError",
                tool_name="get_workspace_snapshot",
            )

        if self.session is None:
            empty = {
                "loaded": False,
                "session_id": None,
                "dataset_id": None,
                "run_dir": None,
                "finalized": False,
                "rev": 0,
                "latest_rev": 0,
                "snapshot": None,
                "revisions": [],
            }
            return types.CallToolResult(
                content=[types.TextContent(type="text", text=json.dumps(empty, ensure_ascii=False))],
                structured_content=empty,
                is_error=False,
            )

        ws = self.session.workspace
        latest_rev = ws.rev
        target_rev = latest_rev if args.rev is None else args.rev
        try:
            snap = ws.snapshots.get(target_rev)
        except KeyError as exc:
            return self._error_result(
                code="unknown-revision",
                message=str(exc),
                error_type="KeyError",
                tool_name="get_workspace_snapshot",
            )

        wl = ws.wordlist_input
        board = ws.render_working_board()
        node_rollups = {
            rollup.node_id: rollup.model_dump(mode="json")
            for rollup in board.node_rollups
        }
        payload: dict[str, Any] = {
            "loaded": True,
            "session_id": self.session.session_id,
            "dataset_id": ws.dataset_id,
            "run_dir": str(self.session.run_dir),
            "finalized": bool(self.session.context.finalized),
            "rev": snap.rev,
            "latest_rev": latest_rev,
            "snapshot": snap.model_dump(mode="json"),
            "node_rollups": node_rollups,
            "revisions": self._revision_summaries(ws),
            "available_revs": list(range(0, latest_rev + 1)),
            "wordlist_summary": {
                "dataset_id": wl.dataset_id,
                "taxon_ids": list(wl.taxon_ids),
                "concept_count": len(wl.concept_ids),
                "form_count": len(wl.forms),
                "include_paradigms": bool(wl.include_paradigms),
                "paradigm_count": len(wl.paradigms),
            },
        }
        if args.include_wordlist:
            payload["wordlist_input"] = wl.model_dump(mode="json")

        return types.CallToolResult(
            content=[types.TextContent(type="text", text=json.dumps(payload, ensure_ascii=False))],
            structured_content=payload,
            is_error=False,
        )

    def _handle_get_workspace_diff(
        self, raw_args: Mapping[str, Any]
    ) -> types.CallToolResult:
        if self.session is None:
            return self._error_result(
                code="no-active-workspace",
                message="No workspace is loaded.",
                tool_name="get_workspace_diff",
            )
        try:
            args = GetWorkspaceDiffArgs.model_validate(raw_args)
        except ValidationError as exc:
            return self._error_result(
                code="invalid-arguments",
                message=str(exc),
                error_type="ValidationError",
                tool_name="get_workspace_diff",
            )

        ws = self.session.workspace
        try:
            from_snap = ws.snapshots.get(args.from_rev)
            to_snap = ws.snapshots.get(args.to_rev)
        except KeyError as exc:
            return self._error_result(
                code="unknown-revision",
                message=str(exc),
                error_type="KeyError",
                tool_name="get_workspace_diff",
            )

        diff = compute_snapshot_diff(from_snap, to_snap)
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=json.dumps(diff, ensure_ascii=False))],
            structured_content=diff,
            is_error=False,
        )

    def call_tool(
        self,
        name: str,
        arguments: Mapping[str, Any] | None = None,
    ) -> types.CallToolResult:
        """Dispatch any lifecycle, app-helper, or FamilyWorkspace tool call."""
        args_dict = dict(arguments) if arguments is not None else {}

        if name == "load_wordlist_workspace":
            return self._handle_load_wordlist_workspace(args_dict)
        if name == "export_submission":
            return self._handle_export_submission(args_dict)
        if name == "get_workspace_snapshot":
            return self._handle_get_workspace_snapshot(args_dict)
        if name == "get_workspace_diff":
            return self._handle_get_workspace_diff(args_dict)

        is_ui_tool = self._tool_meta_for(name) is not None
        if name not in self._tool_specs_by_name:
            return self._error_result(
                code="unknown-tool",
                message=f"Unknown tool {name!r}",
                error_type="UnknownToolError",
                tool_name=name,
                include_ui_envelope=False,
            )

        if self.session is None:
            return self._error_result(
                code="no-active-workspace",
                message=(
                    f"Cannot run {name!r}: no workspace is loaded. "
                    "Call load_wordlist_workspace(input_path=...) first."
                ),
                tool_name=name,
                include_ui_envelope=is_ui_tool,
            )

        session = self.session
        ws = session.workspace
        prev_rev = ws.rev
        call_id = f"mcp_{uuid.uuid4().hex[:10]}"

        exec_result = self.registry.execute(
            LLMToolCall(call_id=call_id, name=name, arguments=args_dict),
            session.context,
        )
        session.tool_call_count += 1
        session.context.current_turn += 1

        mutated = ws.rev != prev_rev
        finalized_now = False
        if (
            name == "finalize_reconstruction"
            and exec_result.ok
            and isinstance(exec_result.result, Mapping)
            and exec_result.result.get("accepted") is True
        ):
            session.context.finalized = True
            finalized_now = True

        if exec_result.ok and isinstance(exec_result.result, Mapping):
            session.context.record_tool_handles(name, call_id, exec_result.result)

        tool_excerpt: dict[str, Any] = {
            "call_id": call_id,
            "ok": exec_result.ok,
            "staged": False,
        }
        if isinstance(args_dict.get("rationale"), str) and args_dict["rationale"].strip():
            tool_excerpt["rationale"] = args_dict["rationale"].strip()[:300]
        if not exec_result.ok and exec_result.error is not None:
            tool_excerpt["error_code"] = exec_result.error.code
            tool_excerpt["error_type"] = exec_result.error.error_type

        ws.emit_event(
            "tool_called",
            tool_name=name,
            summary=(
                f"{name} -> ok (rev={ws.rev})"
                if exec_result.ok
                else f"{name} -> error ({exec_result.error.code if exec_result.error else 'error'})"
            ),
            board=None,
            payload_excerpt=tool_excerpt,
        )

        # Persist atomic v4.0 checkpoint + Stop-hook status after any mutation or finalization.
        if mutated or finalized_now or (
            name == "finalize_reconstruction" and session.context.finalize_rejection_count > 0
        ):
            self._persist_checkpoint_and_status(session)

        if not exec_result.ok:
            err = exec_result.error
            return self._error_result(
                code=err.code if err is not None else "tool-error",
                message=err.message if err is not None else f"{name} failed",
                error_type=err.error_type if err is not None else "ToolError",
                remediation=err.remediation if err is not None else None,
                tool_name=name,
                include_ui_envelope=is_ui_tool,
            )

        payload = exec_result.result if exec_result.result is not None else {}
        summary_str = (
            str(payload.get("summary"))
            if isinstance(payload, Mapping) and payload.get("summary")
            else f"{name} completed at rev={ws.rev}"
        )
        structured = (
            self._compact_ui_envelope(
                tool_name=name,
                ok=True,
                mutated=mutated,
                summary=summary_str,
            )
            if is_ui_tool
            else None
        )
        return types.CallToolResult(
            content=[
                types.TextContent(
                    type="text",
                    text=json.dumps(payload, ensure_ascii=False),
                )
            ],
            structured_content=structured,
            is_error=False,
        )


def create_mcp_server(
    manager: WorkspaceSessionManager | None = None,
) -> tuple[Server[Any], WorkspaceSessionManager]:
    """Build the mcp 2.4.1 lowlevel Server bound to ``WorkspaceSessionManager``."""
    session_manager = manager or WorkspaceSessionManager()

    async def handle_list_tools(
        _ctx: ServerRequestContext[Any],
        _params: types.PaginatedRequestParams | None,
    ) -> types.ListToolsResult:
        return types.ListToolsResult(tools=session_manager.list_tools())

    async def handle_call_tool(
        _ctx: ServerRequestContext[Any],
        params: types.CallToolRequestParams,
    ) -> types.CallToolResult:
        return session_manager.call_tool(params.name, params.arguments)

    async def handle_list_resources(
        _ctx: ServerRequestContext[Any],
        _params: types.PaginatedRequestParams | None,
    ) -> types.ListResourcesResult:
        return types.ListResourcesResult(resources=session_manager.list_resources())

    async def handle_read_resource(
        _ctx: ServerRequestContext[Any],
        params: types.ReadResourceRequestParams,
    ) -> types.ReadResourceResult:
        return session_manager.read_resource(str(params.uri))

    server: Server[Any] = Server(
        name=SERVER_NAME,
        version=SERVER_VERSION,
        title="Cognate Reconstruction Workspace",
        description=(
            "Comparative historical linguistics FamilyWorkspace MCP server with "
            "live Antigravity side-pane Phylogeny Tree MCP App."
        ),
        get_tool_input_schema=session_manager.get_tool_input_schema,
        on_list_tools=handle_list_tools,
        on_call_tool=handle_call_tool,
        on_list_resources=handle_list_resources,
        on_read_resource=handle_read_resource,
    )
    return server, session_manager


async def run_stdio_server(
    manager: WorkspaceSessionManager | None = None,
) -> None:
    """Serve the Cognate Reconstruction MCP server over stdio."""
    server, session_manager = create_mcp_server(manager)
    atexit.register(session_manager.mark_inactive)
    try:
        async with stdio_server() as (read_stream, write_stream):
            await server.run(
                read_stream,
                write_stream,
                server.create_initialization_options(),
            )
    finally:
        session_manager.mark_inactive()


def main() -> None:
    logging.basicConfig(
        level=os.environ.get("COGNATE_MCP_LOG_LEVEL", "WARNING").upper(),
    )
    asyncio.run(run_stdio_server())


__all__ = [
    "APP_ONLY_TOOL_META",
    "AUX_PANE_TOOL_META",
    "ActiveWorkspaceSession",
    "DEFAULT_MCP_APP_HTML_PATH",
    "ENV_MCP_APP_HTML",
    "ENV_RUNS_DIR",
    "ENV_STATUS_FILE",
    "ExportSubmissionArgs",
    "GetWorkspaceDiffArgs",
    "GetWorkspaceSnapshotArgs",
    "LoadWordlistWorkspaceArgs",
    "MAX_MCP_INITIAL_MESSAGE_BYTES",
    "MCP_APP_MIME_TYPE",
    "SERVER_NAME",
    "SERVER_VERSION",
    "UI_RESOURCE_META",
    "UI_RESOURCE_URI",
    "WORKSPACE_MUTATING_UI_TOOLS",
    "WorkspaceSessionManager",
    "compact_mcp_tool_schema",
    "compute_snapshot_diff",
    "create_mcp_server",
    "default_status_file_path",
    "load_wordlist_from_path",
    "main",
    "run_stdio_server",
]


if __name__ == "__main__":
    main()
