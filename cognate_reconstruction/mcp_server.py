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
from collections import deque
import hashlib
import json
import logging
import os
import re
import selectors
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import weakref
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
ENV_MCP_INPROCESS = "COGNATE_MCP_INPROCESS"
ENV_STATUS_FILE = "COGNATE_MCP_STATUS_FILE"
ENV_RUNS_DIR = "COGNATE_RUNS_DIR"
# Antigravity offloads tool results above ~10 KB to output.txt (and saves AUX_PANE
# tool results >10 KB with zero inline preview). Keep every MCP tool result strictly
# <= 8,800 bytes of valid compact JSON so blind agents (with no read_file tool) never
# hit zero-preview or mid-JSON truncation black holes.
MAX_MCP_INLINE_RESPONSE_BYTES = 8_800
MAX_MCP_INITIAL_MESSAGE_BYTES = MAX_MCP_INLINE_RESPONSE_BYTES
# Antigravity enforces an eager MCP declaration budget (~28–30 KB total / ~1.5 KB per tool).
# Compact wire schemas keep all 39 model-visible workspace tools strictly within budget
# while preserving critical hints on error-prone parameters and full Pydantic validation
# on every call inside ToolRegistry / args models.
MAX_MCP_WIRE_DESCRIPTION_CHARS = 80
_MCP_EXCLUDED_WORKSPACE_TOOLS: frozenset[str] = frozenset(
    {
        # Antigravity manages context compaction natively; mcp_server has no compaction loop.
        "compact_context",
    }
)
_PRESERVED_FIELD_HINTS: Mapping[tuple[str, str], str] = {
    ("mark_borrowing", "donor"): "Use '?', 'EXT_SUBSTRATE', or a workspace node_id.",
    ("mark_borrowing", "stratum_label"): "External donor/stratum label (e.g. Spanish).",
    ("edit_branch_rules", "rules"): "Ordered [{rationale, dsl, ...}]; stress: STRESS > <policy> (or <policy>_polysyllabic / '/ polysyllabic').",
    ("propose_clade", "children"): "2..(len(parent.children)-1) direct children of parent_id.",
    ("read_lexicon_slice", "limit"): "Concepts per page (use <=35 to stay inline).",
    ("query_workspace_ledger", "limit"): "Entries per page (use <=15 for large ledgers).",
    ("test_proto_assembly", "detail"): "Prefer 'summary'.",
}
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


def compact_mcp_tool_schema(
    schema: Mapping[str, Any],
    *,
    tool_name: str | None = None,
) -> dict[str, Any]:
    """Strip verbose Pydantic JSON-schema boilerplate for compact MCP eager wire declarations.

    Preserves 100% of property names, exact key ordering (``rationale`` strictly #1),
    types, enums, ``const``, ``required``, ``$defs``/``$ref``, and curated hints on
    error-prone parameters while removing redundant ``title``/``description``/facet
    metadata and simplifying ``Optional[T]`` ``anyOf: [T, {"type": "null"}]`` unions
    into ``T``. Full Pydantic validation still runs on every invocation inside ``call_tool``.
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
    if not isinstance(result, dict):
        return {}
    if tool_name and isinstance(result.get("properties"), dict):
        props = result["properties"]
        for (hint_tool, hint_prop), hint_text in _PRESERVED_FIELD_HINTS.items():
            if hint_tool == tool_name and isinstance(props.get(hint_prop), dict):
                props[hint_prop]["description"] = hint_text
    return result


def _compact_json_str(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def _compact_json_bytes(obj: Any) -> int:
    return len(_compact_json_str(obj).encode("utf-8"))


_PROTECTED_RESPONSE_KEYS: frozenset[str] = frozenset(
    {
        "ok",
        "accepted",
        "status",
        "rev",
        "node_id",
        "parent_id",
        "child_id",
        "edge_key",
        "hypothesis_id",
        "summary",
        "blocking_defects",
        "substance_v2_report",
        "missing_proto_node_ids",
        "submission_path",
        "audit_report_path",
        "net_weighted_score",
        "consistency_verdict",
        "is_root_ambiguous",
        "exact_match_rate",
        "mean_feature_ned",
        "end_to_end_exact_match_rate",
        "end_to_end_mean_feature_ned",
        "mcp_truncated",
        "mcp_hint",
        "next_offset",
        "returned_count",
        "total_count",
    }
)

_ROOT_CANDIDATE_WITNESS_KEYS: tuple[str, ...] = (
    "impossible_split_witnesses",
    "polarized_merger_witnesses",
    "lost_trigger_violations",
    "evidence",
    "supporting_mergers",
    "asymmetry_witnesses",
    "witnesses",
)

_SUBSTANCE_V2_REPORT_KEYS: tuple[str, ...] = (
    "passed",
    "rev",
    "blocking_count",
    "advisory_count",
    "counts_by_check",
    "downgraded_post_repair_count",
    "blocking_findings",
    "advisory_summaries",
    "advisories_omitted",
)


def _trim_text(value: Any, max_chars: int) -> Any:
    if not isinstance(value, str) or len(value) <= max_chars:
        return value
    if max_chars <= 1:
        return "…"
    return value[: max_chars - 1].rstrip() + "…"


def _compact_finding_evidence(
    evidence: Any,
    *,
    max_str_chars: int = 120,
    max_list_items: int = 4,
) -> dict[str, Any]:
    """Keep scalar metrics and short scalar lists from finding evidence; drop giant blobs."""
    if not isinstance(evidence, Mapping):
        return {}
    out: dict[str, Any] = {}
    for k, v in evidence.items():
        if v is None or isinstance(v, (bool, int, float)):
            out[k] = v
        elif isinstance(v, str):
            out[k] = _trim_text(v, max_str_chars)
        elif isinstance(v, list) and all(
            item is None or isinstance(item, (bool, int, float, str)) for item in v
        ):
            trimmed = [_trim_text(item, 60) if isinstance(item, str) else item for item in v[:max_list_items]]
            out[k] = trimmed
    return out


def _shrink_nested_list_to_fit(
    root_data: dict[str, Any],
    container: dict[str, Any],
    key: str,
    target_bytes: int,
    *,
    min_keep: int = 0,
    truncated_meta: dict[str, Any],
    meta_key: str,
) -> None:
    items = container.get(key)
    if not isinstance(items, list) or len(items) <= min_keep:
        return
    if _compact_json_bytes(root_data) <= target_bytes:
        return
    orig_len = len(items)
    existing_meta = truncated_meta.get(meta_key)
    orig_total = (
        int(existing_meta["total"])
        if isinstance(existing_meta, Mapping) and isinstance(existing_meta.get("total"), int)
        else orig_len
    )
    lo, hi = min_keep, orig_len
    best = min_keep
    while lo <= hi:
        mid = (lo + hi) // 2
        container[key] = items[:mid]
        if _compact_json_bytes(root_data) <= target_bytes:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    container[key] = items[:best]
    if best < orig_total:
        truncated_meta[meta_key] = {"shown": best, "total": orig_total}


def _compact_finalize_reconstruction_payload(
    data: dict[str, Any],
    target_bytes: int,
    *,
    truncated_meta: dict[str, Any],
    total_advisories_override: int | None = None,
) -> None:
    """Progressively shrink finalize_reconstruction lists/descriptions while keeping all 9 substance_v2_report keys."""
    if _compact_json_bytes(data) <= target_bytes:
        return

    report = data.get("substance_v2_report")
    if isinstance(report, dict):
        # Step 1: Trim/shrink advisory_summaries while keeping advisories_omitted accurate.
        adv_summaries = report.get("advisory_summaries")
        if isinstance(adv_summaries, list):
            total_adv = (
                total_advisories_override
                if total_advisories_override is not None
                else len(adv_summaries) + int(report.get("advisories_omitted") or 0)
            )
            for item in adv_summaries:
                if isinstance(item, dict) and isinstance(item.get("summary"), str):
                    item["summary"] = _trim_text(item["summary"], 140)
            if _compact_json_bytes(data) > target_bytes and adv_summaries:
                lo, hi = 0, len(adv_summaries)
                best = 0
                orig_adv = list(adv_summaries)
                while lo <= hi:
                    mid = (lo + hi) // 2
                    report["advisory_summaries"] = orig_adv[:mid]
                    report["advisories_omitted"] = max(0, total_adv - mid)
                    if _compact_json_bytes(data) <= target_bytes:
                        best = mid
                        lo = mid + 1
                    else:
                        hi = mid - 1
                report["advisory_summaries"] = orig_adv[:best]
                report["advisories_omitted"] = max(0, total_adv - best)
                if best < total_adv:
                    truncated_meta["advisory_summaries"] = {"shown": best, "total": total_adv}

        # Step 2: Compact duplicated blocking_findings inside substance_v2_report (top-level blocking_defects has full details).
        if _compact_json_bytes(data) > target_bytes and isinstance(report.get("blocking_findings"), list):
            slim_bf: list[Any] = []
            for f in report["blocking_findings"]:
                if isinstance(f, dict):
                    slim_item: dict[str, Any] = {
                        k: f.get(k)
                        for k in (
                            "check_kind",
                            "severity",
                            "node_id",
                            "edge_key",
                            "subject_id",
                            "summary",
                            "remediation",
                            "blocked_e2e_bled_attempt2_repair",
                        )
                        if f.get(k) is not None
                    }
                    ev = f.get("evidence")
                    if (
                        "blocked_e2e_bled_attempt2_repair" not in slim_item
                        and isinstance(ev, Mapping)
                        and "blocked_e2e_bled_attempt2_repair" in ev
                    ):
                        slim_item["blocked_e2e_bled_attempt2_repair"] = bool(
                            ev["blocked_e2e_bled_attempt2_repair"]
                        )
                    slim_bf.append(slim_item)
                else:
                    slim_bf.append(f)
            report["blocking_findings"] = slim_bf

        if _compact_json_bytes(data) > target_bytes and isinstance(report.get("blocking_findings"), list):
            for f in report["blocking_findings"]:
                if isinstance(f, dict):
                    if isinstance(f.get("summary"), str):
                        f["summary"] = _trim_text(f["summary"], 160)
                    f.pop("remediation", None)

    # Step 3: Compact verbose evidence/descriptions inside top-level blocking_defects before dropping any defect.
    if _compact_json_bytes(data) > target_bytes and isinstance(data.get("blocking_defects"), list):
        for defect in data["blocking_defects"]:
            if isinstance(defect, dict) and isinstance(defect.get("evidence"), Mapping):
                defect["evidence"] = _compact_finding_evidence(defect["evidence"])
    if _compact_json_bytes(data) > target_bytes and isinstance(data.get("blocking_defects"), list):
        for defect in data["blocking_defects"]:
            if isinstance(defect, dict):
                ev = defect.pop("evidence", None)
                if (
                    "blocked_e2e_bled_attempt2_repair" not in defect
                    and isinstance(ev, Mapping)
                    and "blocked_e2e_bled_attempt2_repair" in ev
                ):
                    defect["blocked_e2e_bled_attempt2_repair"] = bool(
                        ev["blocked_e2e_bled_attempt2_repair"]
                    )
    if _compact_json_bytes(data) > target_bytes and isinstance(data.get("blocking_defects"), list):
        for max_chars in (200, 120):
            if _compact_json_bytes(data) <= target_bytes:
                break
            for defect in data["blocking_defects"]:
                if isinstance(defect, dict):
                    if isinstance(defect.get("summary"), str):
                        defect["summary"] = _trim_text(defect["summary"], max_chars)
                    if isinstance(defect.get("remediation"), str):
                        defect["remediation"] = _trim_text(defect["remediation"], max_chars)

    # Step 4: Only if still over budget, shrink blocking_findings / blocking_defects list counts (never drop report keys).
    if _compact_json_bytes(data) > target_bytes and isinstance(report, dict):
        if isinstance(report.get("blocking_findings"), list):
            for f in report["blocking_findings"]:
                if isinstance(f, dict) and isinstance(f.get("summary"), str):
                    f["summary"] = _trim_text(f["summary"], 90)
            _shrink_nested_list_to_fit(
                data,
                report,
                "blocking_findings",
                target_bytes,
                min_keep=1,
                truncated_meta=truncated_meta,
                meta_key="substance_v2_report.blocking_findings",
            )
            if _compact_json_bytes(data) > target_bytes:
                _shrink_nested_list_to_fit(
                    data,
                    report,
                    "blocking_findings",
                    target_bytes,
                    min_keep=0,
                    truncated_meta=truncated_meta,
                    meta_key="substance_v2_report.blocking_findings",
                )

    if _compact_json_bytes(data) > target_bytes and isinstance(data.get("blocking_defects"), list):
        _shrink_list_to_fit(data, "blocking_defects", target_bytes, min_keep=1, truncated_meta=truncated_meta)
        if _compact_json_bytes(data) > target_bytes:
            _shrink_list_to_fit(data, "blocking_defects", target_bytes, min_keep=0, truncated_meta=truncated_meta)

    if _compact_json_bytes(data) > target_bytes and isinstance(data.get("summary"), str) and len(data["summary"]) > 200:
        data["summary"] = _trim_text(data["summary"], 200)


def _trim_root_candidate_witnesses(
    candidates: list[Any],
    *,
    max_items: int,
    max_chars: int,
) -> bool:
    trimmed_any = False
    for cand in candidates:
        if not isinstance(cand, dict):
            continue
        for ev_k in _ROOT_CANDIDATE_WITNESS_KEYS:
            items = cand.get(ev_k)
            if not isinstance(items, list):
                continue
            new_items: list[Any] = []
            if len(items) > max_items:
                trimmed_any = True
            for item in items[:max_items]:
                if isinstance(item, str) and len(item) > max_chars:
                    new_items.append(_trim_text(item, max_chars))
                    trimmed_any = True
                else:
                    new_items.append(item)
            cand[ev_k] = new_items
    return trimmed_any


def _compact_candidate_primary_subtrees(
    candidates: list[Any],
    *,
    mode: Literal["summarize", "drop"],
) -> bool:
    changed = False
    for cand in candidates:
        if not isinstance(cand, dict) or "primary_subtrees" not in cand:
            continue
        if mode == "drop":
            cand.pop("primary_subtrees", None)
            changed = True
            continue
        subtrees = cand.get("primary_subtrees")
        if not isinstance(subtrees, list):
            continue
        new_subtrees: list[Any] = []
        for st in subtrees:
            if isinstance(st, list) and len(st) > 3:
                new_subtrees.append([st[0], st[1], f"...({len(st)} taxa)"])
                changed = True
            else:
                new_subtrees.append(st)
        cand["primary_subtrees"] = new_subtrees
    return changed


def _shrink_ranked_candidates_preserving_current_root(
    data: dict[str, Any],
    target_bytes: int,
    *,
    truncated_meta: dict[str, Any],
) -> None:
    """Truncate diagnose_root_asymmetries.ranked_candidates while ALWAYS retaining is_current_root=True and its rank."""
    items = data.get("ranked_candidates")
    if not isinstance(items, list) or len(items) <= 1:
        return
    if _compact_json_bytes(data) <= target_bytes:
        return

    orig_len = len(items)
    existing_meta = truncated_meta.get("ranked_candidates")
    orig_total = (
        int(existing_meta["total"])
        if isinstance(existing_meta, Mapping) and isinstance(existing_meta.get("total"), int)
        else orig_len
    )

    current_root_idx: int | None = None
    for idx, cand in enumerate(items):
        if isinstance(cand, dict) and cand.get("is_current_root") is True:
            current_root_idx = idx
            break
    current_root = items[current_root_idx] if current_root_idx is not None else None

    def _build_subset(prefix_k: int) -> list[Any]:
        prefix = items[:prefix_k]
        if current_root is not None and current_root_idx is not None and current_root_idx >= prefix_k:
            return [*prefix, current_root]
        return prefix

    lo, hi = 1, orig_len
    best_subset: list[Any] | None = None
    while lo <= hi:
        mid = (lo + hi) // 2
        subset = _build_subset(mid)
        data["ranked_candidates"] = subset
        if _compact_json_bytes(data) <= target_bytes:
            best_subset = subset
            lo = mid + 1
        else:
            hi = mid - 1

    if best_subset is None:
        # Strip verbose witness arrays & primary_subtrees on the minimal kept set
        # (rank #1 + current root) so BOTH survive with exact scalar scores and rank.
        minimal = _build_subset(1)
        slim_minimal: list[Any] = []
        for cand in minimal:
            if isinstance(cand, dict):
                c_copy = dict(cand)
                for ev_k in _ROOT_CANDIDATE_WITNESS_KEYS:
                    if ev_k in c_copy:
                        c_copy[ev_k] = []
                c_copy.pop("primary_subtrees", None)
                slim_minimal.append(c_copy)
            else:
                slim_minimal.append(cand)
        data["ranked_candidates"] = slim_minimal
        if _compact_json_bytes(data) > target_bytes:
            for sec_k in (
                "detected_merger_pairs",
                "lost_trigger_witnesses",
                "branch_rule_merger_hints",
                "paradigm_ir_signals",
            ):
                _shrink_list_to_fit(
                    data,
                    sec_k,
                    target_bytes,
                    min_keep=0,
                    truncated_meta=truncated_meta,
                )
                if _compact_json_bytes(data) <= target_bytes:
                    break
        best_subset = data["ranked_candidates"]
    else:
        data["ranked_candidates"] = best_subset

    if len(best_subset) < orig_total:
        meta: dict[str, Any] = {"shown": len(best_subset), "total": orig_total}
        if current_root is not None:
            meta["current_root_preserved"] = True
            if isinstance(current_root, dict) and "rank" in current_root:
                meta["current_root_rank"] = current_root["rank"]
        truncated_meta["ranked_candidates"] = meta


def _shrink_list_to_fit(
    data: dict[str, Any],
    key: str,
    target_bytes: int,
    *,
    min_keep: int = 0,
    truncated_meta: dict[str, Any],
) -> None:
    items = data.get(key)
    if not isinstance(items, list) or len(items) <= min_keep:
        return
    if _compact_json_bytes(data) <= target_bytes:
        return
    orig_len = len(items)
    existing_meta = truncated_meta.get(key)
    orig_total = (
        int(existing_meta["total"])
        if isinstance(existing_meta, Mapping) and isinstance(existing_meta.get("total"), int)
        else orig_len
    )
    lo, hi = min_keep, orig_len
    best = min_keep
    while lo <= hi:
        mid = (lo + hi) // 2
        data[key] = items[:mid]
        if _compact_json_bytes(data) <= target_bytes:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    data[key] = items[:best]
    if best < orig_total:
        truncated_meta[key] = {"shown": best, "total": orig_total}


def compact_mcp_tool_response(
    tool_name: str,
    payload: Any,
    *,
    max_bytes: int = MAX_MCP_INLINE_RESPONSE_BYTES,
) -> str:
    """Serialize an MCP tool response as compact valid JSON strictly ``<= max_bytes``.

    Payloads already ``<= max_bytes`` pass through untouched (compact whitespace only).
    Oversized responses are trimmed semantically per tool so verdicts, scalar metrics,
    IDs, and blocking defects are never lost and the model never hits Antigravity's
    ~10 KB ``output.txt`` truncation cliff.
    """
    raw = _compact_json_str(payload)
    if len(raw.encode("utf-8")) <= max_bytes or not isinstance(payload, Mapping):
        return raw

    data: dict[str, Any] = json.loads(raw)
    truncated: dict[str, Any] = {}
    hint: str | None = None
    reserve = min(220, max_bytes // 4)
    target = max(128, max_bytes - reserve)

    if tool_name == "finalize_reconstruction":
        # Remove duplicated advisory_warnings (full audit is on disk at audit_report_path).
        if "advisory_warnings" in data:
            adv_w = data.pop("advisory_warnings")
            if isinstance(adv_w, list):
                truncated["advisory_warnings"] = {"shown": 0, "total": len(adv_w)}
        report = data.get("substance_v2_report")
        total_advisories: int | None = None
        if isinstance(report, dict):
            findings = report.get("findings")
            if isinstance(findings, list):
                blocking = [f for f in findings if isinstance(f, dict) and f.get("severity") == "blocking"]
                advisories = [f for f in findings if isinstance(f, dict) and f.get("severity") != "blocking"]
                total_advisories = len(advisories)
                compact_adv = [
                    {
                        k: f.get(k)
                        for k in ("check_kind", "edge_key", "node_id", "summary")
                        if f.get(k) is not None
                    }
                    for f in advisories[:10]
                ]
                compact_report: dict[str, Any] = {
                    "passed": report.get("passed"),
                    "rev": report.get("rev"),
                    "blocking_count": report.get("blocking_count"),
                    "advisory_count": report.get("advisory_count"),
                    "counts_by_check": report.get("counts_by_check"),
                    "downgraded_post_repair_count": report.get("downgraded_post_repair_count"),
                    "blocking_findings": blocking,
                    "advisory_summaries": compact_adv,
                    "advisories_omitted": max(0, total_advisories - len(compact_adv)),
                }
                for audit_key in (
                    "zero_improvement_downgraded_edges",
                    "regressed_downgraded_edges",
                    "e2e_bled_crossed_edges",
                ):
                    if audit_key in report:
                        compact_report[audit_key] = report.get(audit_key)
                data["substance_v2_report"] = compact_report
        _compact_finalize_reconstruction_payload(
            data,
            target,
            truncated_meta=truncated,
            total_advisories_override=total_advisories,
        )
        hint = "Full audit persisted in audit_report_path (substance_v2_audit.json)."

    elif tool_name == "survey_node_dossier":
        if isinstance(data.get("unanimous_identities"), list) and len(data["unanimous_identities"]) > 12:
            unans = data["unanimous_identities"]
            compact_u: list[str] = []
            for item in unans:
                if isinstance(item, dict):
                    seg = item.get("segment") or item.get("proto_segment") or item.get("reflex") or "?"
                    sup = item.get("support") or item.get("support_count") or item.get("count")
                    compact_u.append(f"{seg}:{sup}" if sup is not None else str(seg))
                else:
                    compact_u.append(str(item))
            data["unanimous_identities"] = compact_u
        if isinstance(data.get("marginal_segment_profiles"), dict):
            profiles = data["marginal_segment_profiles"]
            slim_profiles: dict[str, Any] = {}
            for child_id, prof in profiles.items():
                if isinstance(prof, dict):
                    top_items = sorted(
                        prof.items(),
                        key=lambda kv: (-(kv[1] if isinstance(kv[1], (int, float)) else 0), str(kv[0])),
                    )[:12]
                    slim_profiles[child_id] = dict(top_items)
                elif isinstance(prof, list):
                    slim_profiles[child_id] = prof[:12]
                else:
                    slim_profiles[child_id] = prof
            data["marginal_segment_profiles"] = slim_profiles
            truncated["marginal_segment_profiles"] = "top_12_per_child"
        if _compact_json_bytes(data) > max_bytes and isinstance(data.get("conservatism_reports"), list):
            for rep in data["conservatism_reports"]:
                if isinstance(rep, dict):
                    rep.pop("environment_profiles", None)
                    rep.pop("segment_profiles", None)
        if _compact_json_bytes(data) > max_bytes:
            _shrink_list_to_fit(data, "disagreeing_patterns", target, min_keep=8, truncated_meta=truncated)
        if _compact_json_bytes(data) > max_bytes:
            data.pop("marginal_segment_profiles", None)
            truncated["marginal_segment_profiles"] = "omitted_for_inline_budget"
        hint = "Call summarize_correspondences(node_id=..., offset=..., limit=25) to paginate remaining P* patterns."

    elif tool_name == "inspect_cognate_candidates":
        # Preserve cluster_outliers first; share remaining budget across borderline_pairs & cross_concept_shift_candidates.
        for field_name in ("cross_concept_shift_candidates", "borderline_pairs"):
            if isinstance(data.get(field_name), list) and len(data[field_name]) > 20:
                orig = len(data[field_name])
                data[field_name] = data[field_name][:20]
                truncated[field_name] = {"shown": 20, "total": orig}
        if _compact_json_bytes(data) > max_bytes:
            _shrink_list_to_fit(data, "cross_concept_shift_candidates", target, min_keep=5, truncated_meta=truncated)
        if _compact_json_bytes(data) > max_bytes:
            _shrink_list_to_fit(data, "borderline_pairs", target, min_keep=5, truncated_meta=truncated)
        hint = "Pass concept_ids=[...] or smaller limit to inspect additional candidates."

    elif tool_name == "test_clade_consistency":
        for field_name in ("cross_branch_conflicts", "consistent_synapomorphies"):
            if isinstance(data.get(field_name), list) and len(data[field_name]) > 15:
                orig = len(data[field_name])
                data[field_name] = data[field_name][:15]
                truncated[field_name] = {"shown": 15, "total": orig}
        if _compact_json_bytes(data) > max_bytes:
            _shrink_list_to_fit(data, "cross_branch_conflicts", target, min_keep=5, truncated_meta=truncated)
        if _compact_json_bytes(data) > max_bytes:
            _shrink_list_to_fit(data, "consistent_synapomorphies", target, min_keep=5, truncated_meta=truncated)
        hint = "Scalar net_weighted_score, verdict, and alternative_clade_suggestions are complete; item lists trimmed to stay inline."

    elif tool_name == "diagnose_root_asymmetries":
        ranked = data.get("ranked_candidates")
        if isinstance(ranked, list):
            # Preserve true 1-indexed rank on every candidate before any truncation.
            annotated: list[Any] = []
            for idx, cand in enumerate(ranked):
                if isinstance(cand, dict):
                    if "rank" in cand:
                        annotated.append(cand)
                    else:
                        annotated.append({"rank": idx + 1, **cand})
                else:
                    annotated.append(cand)
            data["ranked_candidates"] = annotated
            ranked = annotated

            # Pass 1: Trim verbose witness strings inside candidates first so more candidates fit inline.
            if _trim_root_candidate_witnesses(ranked, max_items=3, max_chars=140):
                truncated["candidate_witnesses"] = "capped_to_3_per_field"

        # Pass 2: Trim secondary top-level lists before squeezing ranked_candidates.
        if _compact_json_bytes(data) > target:
            _shrink_list_to_fit(data, "detected_merger_pairs", target, min_keep=6, truncated_meta=truncated)
        if _compact_json_bytes(data) > target:
            _shrink_list_to_fit(data, "lost_trigger_witnesses", target, min_keep=4, truncated_meta=truncated)
        if _compact_json_bytes(data) > target:
            _shrink_list_to_fit(data, "branch_rule_merger_hints", target, min_keep=4, truncated_meta=truncated)
        if _compact_json_bytes(data) > target:
            _shrink_list_to_fit(data, "paradigm_ir_signals", target, min_keep=4, truncated_meta=truncated)

        # Pass 3: Tighter witness & primary_subtrees compaction so top candidates fit richly.
        if _compact_json_bytes(data) > target and isinstance(ranked, list):
            if _trim_root_candidate_witnesses(ranked, max_items=2, max_chars=110):
                truncated["candidate_witnesses"] = "capped_to_2_per_field"
        if _compact_json_bytes(data) > target and isinstance(ranked, list):
            if _compact_candidate_primary_subtrees(ranked, mode="summarize"):
                truncated["primary_subtrees"] = "summarized"

        # Pass 3b: If > 5 candidates still exceed budget, trim tail candidates (preserving
        # is_current_root + its true 1-indexed rank!) before sacrificing witnesses/subtrees/mergers.
        if _compact_json_bytes(data) > target and isinstance(ranked, list) and len(ranked) > 5:
            orig_total = len(ranked)
            cur_idx = next(
                (i for i, c in enumerate(ranked) if isinstance(c, dict) and c.get("is_current_root") is True),
                None,
            )
            trimmed_top5 = list(ranked[:5])
            if cur_idx is not None and cur_idx >= 5:
                trimmed_top5.append(ranked[cur_idx])
            data["ranked_candidates"] = trimmed_top5
            ranked = trimmed_top5
            if len(trimmed_top5) < orig_total:
                rc_meta: dict[str, Any] = {"shown": len(trimmed_top5), "total": orig_total}
                if cur_idx is not None:
                    rc_meta["current_root_preserved"] = True
                    cur_cand = trimmed_top5[-1] if cur_idx >= 5 else trimmed_top5[cur_idx]
                    if isinstance(cur_cand, dict) and "rank" in cur_cand:
                        rc_meta["current_root_rank"] = cur_cand["rank"]
                truncated["ranked_candidates"] = rc_meta

        if _compact_json_bytes(data) > target:
            _shrink_list_to_fit(data, "detected_merger_pairs", target, min_keep=2, truncated_meta=truncated)
        if _compact_json_bytes(data) > target:
            _shrink_list_to_fit(data, "lost_trigger_witnesses", target, min_keep=2, truncated_meta=truncated)
        if _compact_json_bytes(data) > target:
            _shrink_list_to_fit(data, "branch_rule_merger_hints", target, min_keep=0, truncated_meta=truncated)
        if _compact_json_bytes(data) > target:
            _shrink_list_to_fit(data, "paradigm_ir_signals", target, min_keep=0, truncated_meta=truncated)
        if _compact_json_bytes(data) > target and isinstance(ranked, list):
            if _trim_root_candidate_witnesses(ranked, max_items=1, max_chars=80):
                truncated["candidate_witnesses"] = "capped_to_1_per_field"
        if _compact_json_bytes(data) > target and isinstance(ranked, list):
            if _compact_candidate_primary_subtrees(ranked, mode="drop"):
                truncated["primary_subtrees"] = "omitted_for_inline_budget"

        # Pass 4: If ranked_candidates still must be truncated, ALWAYS preserve is_current_root=True + its rank.
        if _compact_json_bytes(data) > target:
            _shrink_ranked_candidates_preserving_current_root(
                data,
                target,
                truncated_meta=truncated,
            )
        hint = "Top ranked root placements (plus current Root with true rank) and merger asymmetries preserved inline."

    elif tool_name == "test_proto_assembly":
        _shrink_list_to_fit(data, "concepts", target, min_keep=8, truncated_meta=truncated)
        hint = "Use detail='summary' or 'delta_and_residuals' for compact assembly previews."

    elif tool_name == "verify_branch_derivation":
        _shrink_list_to_fit(data, "entries", target, min_keep=6, truncated_meta=truncated)
        if _compact_json_bytes(data) > max_bytes:
            _shrink_list_to_fit(data, "ordering_diagnostics", target, min_keep=3, truncated_meta=truncated)
        hint = "Pass concept_ids=[...] to inspect specific residual concepts."

    elif tool_name == "verify_family_derivation":
        if isinstance(data.get("branch_rollups"), list):
            data["branch_rollups"] = [
                {
                    k: br.get(k)
                    for k in (
                        "edge_key",
                        "rule_count",
                        "evaluated_concept_count",
                        "exact_match_rate",
                        "segmental_exact_match_rate",
                        "mean_feature_ned",
                        "residual_count",
                        "vacuous_rule_ids",
                        "beneficial_swap_count",
                    )
                    if k in br
                }
                for br in data["branch_rollups"]
                if isinstance(br, dict)
            ]
        _shrink_list_to_fit(data, "leaf_attributions", target, min_keep=4, truncated_meta=truncated)
        if _compact_json_bytes(data) > max_bytes:
            _shrink_list_to_fit(data, "advisories", target, min_keep=4, truncated_meta=truncated)
        hint = "Call verify_branch_derivation(parent_id=..., child_id=...) to drill into a specific branch."

    elif tool_name == "query_workspace_ledger":
        orig_items = data.get("items")
        orig_len = len(orig_items) if isinstance(orig_items, list) else 0
        _shrink_list_to_fit(data, "items", target, min_keep=1, truncated_meta=truncated)
        if isinstance(data.get("items"), list) and len(data["items"]) < orig_len:
            offset_val = int(data.get("offset") or 0)
            total_val = int(data.get("total_count") or orig_len)
            shown = len(data["items"])
            data["returned_count"] = shown
            if offset_val + shown < total_val:
                data["next_offset"] = offset_val + shown
            hint = f"Page trimmed to fit inline budget; call query_workspace_ledger with offset={offset_val + shown}, limit={max(5, shown)}."

    elif tool_name == "get_alignments":
        _shrink_list_to_fit(data, "alignments", target, min_keep=2, truncated_meta=truncated)
        hint = "Pass concept_ids=[...] (<=10 concepts) to inspect specific alignments."

    # Generic fallback guard for any remaining oversized list/dict fields
    for _ in range(12):
        if _compact_json_bytes(data) <= target:
            break
        candidates: list[tuple[int, str]] = []
        for k, v in data.items():
            if k in _PROTECTED_RESPONSE_KEYS:
                continue
            if tool_name == "diagnose_root_asymmetries" and k == "ranked_candidates":
                continue
            if isinstance(v, list) and len(v) > 1:
                candidates.append((_compact_json_bytes(v), k))
            elif isinstance(v, dict) and len(v) > 2:
                candidates.append((_compact_json_bytes(v), k))
            elif isinstance(v, str) and len(v) > 800:
                candidates.append((len(v.encode("utf-8")), k))
        if not candidates:
            break
        candidates.sort(reverse=True)
        _, biggest_key = candidates[0]
        val = data[biggest_key]
        if isinstance(val, list):
            _shrink_list_to_fit(data, biggest_key, target, min_keep=1, truncated_meta=truncated)
            if len(data[biggest_key]) == len(val):
                data[biggest_key] = val[: max(1, len(val) // 2)]
                truncated[biggest_key] = {"shown": len(data[biggest_key]), "total": len(val)}
        elif isinstance(val, dict):
            orig_n = len(val)
            keep_n = max(1, orig_n // 2)
            data[biggest_key] = dict(list(val.items())[:keep_n])
            truncated[biggest_key] = {"shown": keep_n, "total": orig_n}
        elif isinstance(val, str):
            orig_n = len(val)
            cut = max(200, len(val) // 2)
            data[biggest_key] = val[:cut] + "… [truncated]"
            truncated[biggest_key] = {"shown_chars": cut, "total_chars": orig_n}

    if truncated:
        data["mcp_truncated"] = truncated
    if hint:
        data["mcp_hint"] = hint

    out_str = _compact_json_str(data)
    # Final hard safety trim if metadata itself nudged slightly past max_bytes
    if len(out_str.encode("utf-8")) > max_bytes:
        data.pop("mcp_hint", None)
        out_str = _compact_json_str(data)
    if len(out_str.encode("utf-8")) > max_bytes:
        if tool_name == "finalize_reconstruction":
            _compact_finalize_reconstruction_payload(data, max_bytes, truncated_meta=truncated)
            if truncated:
                data["mcp_truncated"] = truncated
            out_str = _compact_json_str(data)
        if len(out_str.encode("utf-8")) > max_bytes:
            for k in sorted(
                [
                    k
                    for k in data
                    if k not in _PROTECTED_RESPONSE_KEYS
                    and not (tool_name == "diagnose_root_asymmetries" and k == "ranked_candidates")
                    and isinstance(data[k], list)
                ],
                key=lambda k: -_compact_json_bytes(data[k]),
            ):
                _shrink_list_to_fit(data, k, max_bytes, min_keep=0, truncated_meta=truncated)
                data["mcp_truncated"] = truncated
                out_str = _compact_json_str(data)
                if len(out_str.encode("utf-8")) <= max_bytes:
                    break
        if len(out_str.encode("utf-8")) > max_bytes and tool_name == "diagnose_root_asymmetries":
            _shrink_ranked_candidates_preserving_current_root(
                data,
                max_bytes,
                truncated_meta=truncated,
            )
            if truncated:
                data["mcp_truncated"] = truncated
            out_str = _compact_json_str(data)
    return out_str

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
    """Render the FamilySessionOrchestrator Turn-1 prompt block fitted strictly within ``max_bytes``.

    Small datasets fit 100% verbatim. Larger wordlists pack as many inline ``[FORMS_GRID]``
    concepts as fit within ``max_bytes`` and spill the remainder cleanly to
    ``[FORMS_GRID_OVERFLOW: ... -> inspect via read_lexicon_slice(limit=35, offset=...)]``
    so Antigravity never offloads ``load_wordlist_workspace`` to a zero-preview ``output.txt``.
    """
    full = build_initial_family_user_message(
        workspace,
        max_inline_lexicon_tokens=DEFAULT_MAX_INLINE_LEXICON_TOKENS,
    )
    if len(full.encode("utf-8")) <= max_bytes:
        return full

    zero_grid = build_initial_family_user_message(
        workspace,
        max_inline_lexicon_tokens=0,
    )
    if len(zero_grid.encode("utf-8")) <= max_bytes:
        # Binary-search the largest inline token budget that stays <= max_bytes.
        lo = 0
        hi = min(DEFAULT_MAX_INLINE_LEXICON_TOKENS, max(256, max_bytes // 2))
        best = zero_grid
        while lo <= hi:
            mid = (lo + hi) // 2
            cand = build_initial_family_user_message(
                workspace,
                max_inline_lexicon_tokens=mid,
            )
            if len(cand.encode("utf-8")) <= max_bytes:
                best = cand
                lo = mid + 1
            else:
                hi = mid - 1
        return best.replace(
            "-> inspect via read_lexicon_slice]",
            "-> inspect via read_lexicon_slice(limit=35, offset=...)]",
        )

    # Even zero inline grid rows exceeded max_bytes (e.g. giant 100+ concept ID list):
    # shorten the overflow ID list cleanly while preserving [LEXICON_PROFILE] and priors.
    compacted = re.sub(
        r"\[FORMS_GRID_OVERFLOW: showed (\d+)/(\d+) concepts; remaining concept_ids=\[.*?\] -> inspect via read_lexicon_slice\]",
        r"[FORMS_GRID_OVERFLOW: showed \1/\2 concepts -> paginate via read_lexicon_slice(limit=35, offset=0)]",
        zero_grid,
        flags=re.S,
    )
    if len(compacted.encode("utf-8")) <= max_bytes:
        return compacted
    encoded = compacted.encode("utf-8")
    suffix = "\n... [truncated for inline MCP budget; paginate via read_lexicon_slice(limit=35, offset=0)]"
    keep = max(256, max_bytes - len(suffix.encode("utf-8")))
    return encoded[:keep].decode("utf-8", errors="ignore") + suffix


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
        # Register the FamilyWorkspace tool suite statically (including paradigms &
        # promotion tools, which self-gate cleanly via ToolInputError when inactive).
        # ask_linguist (chat handles user Q&A) and compact_context (Antigravity manages
        # compaction natively; mcp_server has no compaction loop) are intentionally omitted.
        self.registry: ToolRegistry = default_workspace_tool_registry(
            include_paradigms=True,
            enable_ask_linguist=False,
            enable_promotion_tools=True,
        )
        self.session: ActiveWorkspaceSession | None = None
        self._tool_specs_by_name: dict[str, ToolSpec] = {
            name: self.registry._tools[name]
            for name in sorted(self.registry._tools)
            if name not in _MCP_EXCLUDED_WORKSPACE_TOOLS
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
                    input_schema=compact_mcp_tool_schema(defn.parameters, tool_name=defn.name),
                    _meta=meta,
                )
            )
        return tools

    def get_tool_input_schema(self, name: str) -> Mapping[str, Any] | None:
        if name == "load_wordlist_workspace":
            return compact_mcp_tool_schema(LoadWordlistWorkspaceArgs.model_json_schema(), tool_name=name)
        if name == "export_submission":
            return compact_mcp_tool_schema(ExportSubmissionArgs.model_json_schema(), tool_name=name)
        if name == "get_workspace_snapshot":
            return compact_mcp_tool_schema(GetWorkspaceSnapshotArgs.model_json_schema(), tool_name=name)
        if name == "get_workspace_diff":
            return compact_mcp_tool_schema(GetWorkspaceDiffArgs.model_json_schema(), tool_name=name)
        spec = self._tool_specs_by_name.get(name)
        if spec is not None:
            return compact_mcp_tool_schema(spec.definition().parameters, tool_name=name)
        return None

    def _build_checkpoint(self, session: ActiveWorkspaceSession) -> FamilyCheckpoint:
        latest_snap, delta_journal, id_counters = session.workspace.export_checkpoint_state()
        stored_hyps, units_v3_maps = session.workspace.export_runtime_state()
        first_rates = {
            str(k): float(v)
            for k, v in (
                getattr(session.context, "first_finalize_branch_exact_rates", None) or {}
            ).items()
        }
        first_residuals = {
            str(k): int(v)
            for k, v in (
                getattr(session.context, "first_finalize_branch_residual_counts", None) or {}
            ).items()
        }
        last_rates = {
            str(k): float(v)
            for k, v in (
                getattr(session.context, "last_finalize_branch_exact_rates", None) or {}
            ).items()
        }
        last_residuals = {
            str(k): int(v)
            for k, v in (
                getattr(session.context, "last_finalize_branch_residual_counts", None) or {}
            ).items()
        }
        last_bled_raw = (
            getattr(session.context, "last_finalize_e2e_bled_rule_apps", None) or {}
        )
        last_bled_rule_apps = {
            str(edge): {str(rid): int(cnt) for rid, cnt in rules.items()}
            for edge, rules in last_bled_raw.items()
            if isinstance(rules, Mapping)
        }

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
            first_finalize_branch_exact_rates=first_rates,
            first_finalize_branch_residual_counts=first_residuals,
            last_finalize_branch_exact_rates=last_rates,
            last_finalize_branch_residual_counts=last_residuals,
            last_finalize_e2e_bled_rule_apps=last_bled_rule_apps,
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
                context.first_finalize_branch_exact_rates = {
                    str(k): float(v)
                    for k, v in (
                        getattr(ws_state, "first_finalize_branch_exact_rates", None) or {}
                    ).items()
                }
                context.first_finalize_branch_residual_counts = {
                    str(k): int(v)
                    for k, v in (
                        getattr(ws_state, "first_finalize_branch_residual_counts", None) or {}
                    ).items()
                }
                context.last_finalize_branch_exact_rates = {
                    str(k): float(v)
                    for k, v in (
                        getattr(ws_state, "last_finalize_branch_exact_rates", None) or {}
                    ).items()
                }
                context.last_finalize_branch_residual_counts = {
                    str(k): int(v)
                    for k, v in (
                        getattr(ws_state, "last_finalize_branch_residual_counts", None) or {}
                    ).items()
                }
                context.last_finalize_e2e_bled_rule_apps = {
                    str(edge): {str(rid): int(cnt) for rid, cnt in rules.items()}
                    for edge, rules in (
                        getattr(ws_state, "last_finalize_e2e_bled_rule_apps", None) or {}
                    ).items()
                    if isinstance(rules, Mapping)
                }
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

        # Keep combined content[0] + content[1] strictly <= MAX_MCP_INLINE_RESPONSE_BYTES
        # so Antigravity NEVER offloads load_wordlist_workspace to a zero-preview output.txt.
        meta_json = _compact_json_str(result_payload)
        meta_bytes = len(meta_json.encode("utf-8"))
        if meta_bytes > MAX_MCP_INLINE_RESPONSE_BYTES - 2_800:
            # Compact working_board if it dominates the inline budget (e.g. rich resumed rev)
            result_payload["working_board"] = {
                "rev": board.rev,
                "topology_ascii": board.topology_ascii,
                "active_focus_node_ids": list(board.active_focus_node_ids),
                "note": "Call read_working_board() for full Tier A/B tables.",
            }
            meta_json = _compact_json_str(result_payload)
            meta_bytes = len(meta_json.encode("utf-8"))

        grid_budget = max(1_200, MAX_MCP_INLINE_RESPONSE_BYTES - meta_bytes)
        initial_user_message = _render_mcp_initial_user_message(ws, max_bytes=grid_budget)

        return types.CallToolResult(
            content=[
                types.TextContent(
                    type="text",
                    text=meta_json,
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
                    text=compact_mcp_tool_response(name, payload),
                )
            ],
            structured_content=structured,
            is_error=False,
        )


def serialize_call_tool_result(result: types.CallToolResult) -> dict[str, Any]:
    """Serialize ``mcp.types.CallToolResult`` to a plain JSON-compatible dict."""
    payload: dict[str, Any] = {
        "content": [
            item.model_dump(mode="json", by_alias=True, exclude_none=True)
            for item in result.content
        ],
        "structured_content": result.structured_content,
        "is_error": bool(result.is_error),
    }
    if result.meta is not None:
        payload["_meta"] = result.meta
    return payload


def deserialize_call_tool_result(data: Mapping[str, Any]) -> types.CallToolResult:
    """Reconstruct ``mcp.types.CallToolResult`` from ``serialize_call_tool_result`` output."""
    wire: dict[str, Any] = {
        "content": list(data.get("content") or ()),
        "structuredContent": data.get("structured_content", data.get("structuredContent")),
        "isError": bool(data.get("is_error", data.get("isError", False))),
    }
    if "_meta" in data and data["_meta"] is not None:
        wire["_meta"] = data["_meta"]
    return types.CallToolResult.model_validate(wire)


def _shutdown_subprocess_manager_weak(
    ref: weakref.ReferenceType[SubprocessWorkspaceSessionManager],
) -> None:
    mgr = ref()
    if mgr is not None:
        mgr.shutdown()


class SubprocessWorkspaceSessionManager:
    """Session manager that isolates workspace execution in a respawnable worker subprocess.

    Antigravity keeps ``python -m cognate_reconstruction.mcp_server`` open across runs.
    By spawning a fresh ``python -m cognate_reconstruction.mcp_worker`` subprocess on
    every ``load_wordlist_workspace`` call that specifies ``input_path`` or
    ``checkpoint_path``, overnight edits to ``cognate_reconstruction/*.py`` (including
    workspace tools, sound-change rules, evaluators, and response compaction) take effect
    automatically on the very next session without restarting the persistent MCP server.
    """

    def __init__(
        self,
        *,
        status_file: str | Path | None = None,
        app_html_path: str | Path | None = None,
        default_runs_dir: str | Path | None = None,
        workspace_root: str | Path | None = None,
        python_executable: str | None = None,
        worker_env: Mapping[str, str] | None = None,
        request_timeout: float | None = None,
        shutdown_timeout: float = 5.0,
    ) -> None:
        self._metadata_manager = WorkspaceSessionManager(
            status_file=status_file,
            app_html_path=app_html_path,
            default_runs_dir=default_runs_dir,
            workspace_root=workspace_root,
        )
        self.workspace_root: Path = self._metadata_manager.workspace_root
        self.status_file: Path = self._metadata_manager.status_file
        self.app_html_path: Path | None = self._metadata_manager.app_html_path
        self.default_runs_dir: str = self._metadata_manager.default_runs_dir
        self._python_executable: str = python_executable or sys.executable
        self._worker_env: dict[str, str] | None = (
            dict(worker_env) if worker_env is not None else None
        )
        self._request_timeout: float | None = request_timeout
        self._shutdown_timeout: float = shutdown_timeout

        self._lock = threading.RLock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._stdout_buf = bytearray()
        self._stderr_tail: deque[str] = deque(maxlen=60)
        self._stderr_thread: threading.Thread | None = None
        self._next_req_id: int = 0

        atexit.register(_shutdown_subprocess_manager_weak, weakref.ref(self))

    def __enter__(self) -> SubprocessWorkspaceSessionManager:
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.shutdown()

    @property
    def worker_pid(self) -> int | None:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return self._proc.pid
            return None

    def workspace_tool_names(self) -> tuple[str, ...]:
        return self._metadata_manager.workspace_tool_names()

    def model_visible_tool_names(self) -> tuple[str, ...]:
        return self._metadata_manager.model_visible_tool_names()

    def read_app_html(self) -> str:
        return self._metadata_manager.read_app_html()

    def list_resources(self) -> list[types.Resource]:
        return self._metadata_manager.list_resources()

    def read_resource(self, uri: str) -> types.ReadResourceResult:
        return self._metadata_manager.read_resource(uri)

    def list_tools(self) -> list[types.Tool]:
        return self._metadata_manager.list_tools()

    def get_tool_input_schema(self, name: str) -> Mapping[str, Any] | None:
        return self._metadata_manager.get_tool_input_schema(name)

    def _worker_is_alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def _build_worker_cmd(self) -> list[str]:
        cmd = [
            self._python_executable,
            "-B",
            "-m",
            "cognate_reconstruction.mcp_worker",
            "--status-file",
            str(self.status_file),
            "--default-runs-dir",
            str(self.default_runs_dir),
            "--workspace-root",
            str(self.workspace_root),
        ]
        if self.app_html_path is not None:
            cmd.extend(["--app-html-path", str(self.app_html_path)])
        return cmd

    def _build_worker_env(self) -> dict[str, str]:
        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        if self._worker_env:
            env.update(self._worker_env)
        repo_root = str(Path(__file__).resolve().parents[1])
        existing_py = env.get("PYTHONPATH", "").strip()
        if existing_py:
            parts = existing_py.split(os.pathsep)
            if repo_root not in parts:
                env["PYTHONPATH"] = existing_py + os.pathsep + repo_root
        else:
            env["PYTHONPATH"] = repo_root
        return env

    def _drain_stderr(
        self,
        stream: Any,
        tail: deque[str],
    ) -> None:
        try:
            for raw_line in iter(stream.readline, b""):
                text = raw_line.decode("utf-8", errors="replace")
                tail.append(text.rstrip("\r\n"))
                try:
                    sys.stderr.write(text)
                    sys.stderr.flush()
                except Exception:
                    pass
        except Exception:
            pass
        finally:
            try:
                stream.close()
            except Exception:
                pass

    def _start_worker(self) -> None:
        cmd = self._build_worker_cmd()
        env = self._build_worker_env()
        self._stdout_buf = bytearray()
        tail: deque[str] = deque(maxlen=60)
        self._stderr_tail = tail
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(self.workspace_root),
            env=env,
            bufsize=0,
        )
        self._proc = proc
        if proc.stderr is not None:
            t = threading.Thread(
                target=self._drain_stderr,
                args=(proc.stderr, tail),
                name=f"mcp-worker-stderr-{proc.pid}",
                daemon=True,
            )
            t.start()
            self._stderr_thread = t
        else:
            self._stderr_thread = None

    def _stderr_excerpt(self, *, wait_briefly: bool = False) -> str:
        if wait_briefly:
            if self._proc is not None and self._proc.poll() is None:
                try:
                    self._proc.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    pass
            if self._stderr_thread is not None and self._stderr_thread.is_alive():
                self._stderr_thread.join(timeout=0.5)
        lines = list(self._stderr_tail)[-20:]
        return "\n".join(lines).strip()

    def _readline_from_worker(self, timeout: float | None) -> bytes | None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return None
        nl = self._stdout_buf.find(b"\n")
        if nl != -1:
            line = bytes(self._stdout_buf[:nl])
            del self._stdout_buf[: nl + 1]
            return line

        fd = proc.stdout.fileno()
        deadline = None if timeout is None else (time.monotonic() + timeout)
        while True:
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"Worker did not respond within {timeout:.1f}s")
                with selectors.DefaultSelector() as sel:
                    sel.register(fd, selectors.EVENT_READ)
                    ready = sel.select(timeout=remaining)
                if not ready:
                    raise TimeoutError(f"Worker did not respond within {timeout:.1f}s")
            chunk = os.read(fd, 65536)
            if not chunk:
                if self._stdout_buf:
                    line = bytes(self._stdout_buf)
                    self._stdout_buf.clear()
                    return line
                return None
            prev_len = len(self._stdout_buf)
            self._stdout_buf.extend(chunk)
            nl = self._stdout_buf.find(b"\n", prev_len)
            if nl != -1:
                line = bytes(self._stdout_buf[:nl])
                del self._stdout_buf[: nl + 1]
                return line

    def _send_request(
        self,
        payload: dict[str, Any],
        *,
        timeout: float | None,
    ) -> dict[str, Any]:
        proc = self._proc
        if proc is None or proc.stdin is None or proc.stdout is None:
            raise RuntimeError("Worker subprocess is not running")
        self._next_req_id += 1
        req_id = self._next_req_id
        wire = {"id": req_id, **payload}
        # ensure_ascii=True prevents lone-surrogate UnicodeEncodeError on UTF-8 pipes.
        encoded = (
            json.dumps(wire, ensure_ascii=True, separators=(",", ":")) + "\n"
        ).encode("utf-8")
        proc.stdin.write(encoded)
        proc.stdin.flush()

        raw_line = self._readline_from_worker(timeout)
        if raw_line is None:
            raise EOFError("Worker subprocess closed stdout without responding")
        parsed = json.loads(raw_line.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError(f"Worker returned non-object response: {parsed!r}")
        if parsed.get("id") != req_id:
            raise RuntimeError(
                f"Worker protocol desync: expected response id={req_id}, got {parsed.get('id')!r}"
            )
        return parsed

    def _stop_worker(self) -> None:
        proc = self._proc
        thread = self._stderr_thread
        if proc is None:
            return
        try:
            if proc.poll() is None:
                try:
                    self._send_request(
                        {"op": "shutdown"},
                        timeout=min(self._shutdown_timeout, 2.0),
                    )
                except Exception:
                    pass
            if proc.stdin is not None:
                try:
                    proc.stdin.close()
                except Exception:
                    pass
            if proc.poll() is None:
                try:
                    proc.wait(timeout=self._shutdown_timeout)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    try:
                        proc.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=2.0)
        finally:
            if proc.stdout is not None:
                try:
                    proc.stdout.close()
                except Exception:
                    pass
            if thread is not None and thread.is_alive():
                thread.join(timeout=1.0)
            if proc.stderr is not None:
                try:
                    proc.stderr.close()
                except Exception:
                    pass
            self._proc = None
            self._stderr_thread = None
            self._stdout_buf.clear()

    def _mark_status_file_inactive_fallback(self) -> None:
        """Ensure status_file does not remain active=True if worker already exited."""
        try:
            if not self.status_file.is_file():
                return
            current = json.loads(self.status_file.read_text(encoding="utf-8"))
            if isinstance(current, dict) and current.get("active") is True:
                current["active"] = False
                current["updated_at_utc"] = _utc_now_iso()
                _atomic_write_json(self.status_file, current)
        except Exception as exc:
            logger.warning(
                "Failed to mark status file %s inactive on fallback: %s",
                self.status_file,
                exc,
            )

    def ping(self) -> dict[str, Any] | None:
        """Ping the live worker subprocess (returns None when no worker is running)."""
        with self._lock:
            if not self._worker_is_alive():
                return None
            resp = self._send_request({"op": "ping"}, timeout=self._request_timeout or 5.0)
            if not resp.get("ok"):
                raise RuntimeError(f"Worker ping failed: {resp.get('error')}")
            result = resp.get("result")
            return dict(result) if isinstance(result, Mapping) else None

    def mark_inactive(self) -> None:
        """Mark the active session status file inactive via the live worker or fallback."""
        with self._lock:
            if self._worker_is_alive():
                try:
                    self._send_request({"op": "mark_inactive"}, timeout=2.0)
                    return
                except Exception:
                    pass
            self._mark_status_file_inactive_fallback()

    def shutdown(self) -> None:
        """Gracefully terminate the worker subprocess and mark any active session inactive."""
        with self._lock:
            self._stop_worker()
            self._mark_status_file_inactive_fallback()

    def call_tool(
        self,
        name: str,
        arguments: Mapping[str, Any] | None = None,
    ) -> types.CallToolResult:
        """Dispatch a tool call to the worker subprocess, respawning on dataset/checkpoint load."""
        args_dict = dict(arguments) if arguments is not None else {}
        should_respawn = (
            name == "load_wordlist_workspace"
            and (
                args_dict.get("input_path") is not None
                or args_dict.get("checkpoint_path") is not None
            )
        )
        include_ui_env = self._metadata_manager._tool_meta_for(name) is not None

        with self._lock:
            if should_respawn:
                self._stop_worker()
                try:
                    self._start_worker()
                except Exception as exc:
                    return self._metadata_manager._error_result(
                        code="worker-spawn-failed",
                        message=f"Failed to spawn MCP worker subprocess: {exc}",
                        error_type=type(exc).__name__,
                        tool_name=name,
                        include_ui_envelope=True,
                    )
            elif not self._worker_is_alive():
                if self._proc is not None:
                    rc = self._proc.poll()
                    stderr_excerpt = self._stderr_excerpt(wait_briefly=True)
                    self._stop_worker()
                    if name not in {"load_wordlist_workspace", "get_workspace_snapshot"}:
                        msg = (
                            f"MCP worker subprocess exited unexpectedly before {name!r} "
                            f"(rc={rc})."
                        )
                        if stderr_excerpt:
                            msg = f"{msg}\nWorker stderr:\n{stderr_excerpt}"
                        return self._metadata_manager._error_result(
                            code="worker-crashed",
                            message=msg,
                            error_type="RuntimeError",
                            remediation=(
                                "Call load_wordlist_workspace(checkpoint_path=...) or "
                                "load_wordlist_workspace(input_path=...) to start a fresh worker."
                            ),
                            tool_name=name,
                            include_ui_envelope=include_ui_env,
                        )
                return self._metadata_manager.call_tool(name, args_dict)

            try:
                resp = self._send_request(
                    {
                        "op": "call_tool",
                        "name": name,
                        "arguments": args_dict,
                    },
                    timeout=self._request_timeout,
                )
            except TimeoutError as exc:
                stderr_excerpt = self._stderr_excerpt(wait_briefly=False)
                self._stop_worker()
                msg = f"MCP worker timed out while executing {name!r}: {exc}"
                if stderr_excerpt:
                    msg = f"{msg}\nWorker stderr:\n{stderr_excerpt}"
                return self._metadata_manager._error_result(
                    code="worker-timeout",
                    message=msg,
                    error_type="TimeoutError",
                    remediation=(
                        "Retry or resume the session via "
                        "load_wordlist_workspace(checkpoint_path=...)."
                    ),
                    tool_name=name,
                    include_ui_envelope=include_ui_env,
                )
            except Exception as exc:
                stderr_excerpt = self._stderr_excerpt(wait_briefly=True)
                rc = self._proc.poll() if self._proc is not None else None
                self._stop_worker()
                msg = f"MCP worker subprocess failed during {name!r} (rc={rc}): {exc}"
                if stderr_excerpt:
                    msg = f"{msg}\nWorker stderr:\n{stderr_excerpt}"
                return self._metadata_manager._error_result(
                    code="worker-crashed",
                    message=msg,
                    error_type=type(exc).__name__,
                    remediation=(
                        "Call load_wordlist_workspace(checkpoint_path=...) or "
                        "load_wordlist_workspace(input_path=...) to start a fresh worker."
                    ),
                    tool_name=name,
                    include_ui_envelope=include_ui_env,
                )

            if not resp.get("ok"):
                err = resp.get("error") if isinstance(resp.get("error"), Mapping) else {}
                return self._metadata_manager._error_result(
                    code=str(err.get("code") or "worker-error"),
                    message=str(err.get("message") or f"Worker error executing {name!r}"),
                    error_type=str(err.get("error_type") or "WorkerError"),
                    tool_name=name,
                    include_ui_envelope=include_ui_env,
                )

            raw_result = resp.get("result")
            if not isinstance(raw_result, Mapping):
                return self._metadata_manager._error_result(
                    code="worker-invalid-result",
                    message=f"Worker returned invalid CallToolResult payload for {name!r}",
                    error_type="ValueError",
                    tool_name=name,
                    include_ui_envelope=include_ui_env,
                )
            return deserialize_call_tool_result(raw_result)


SessionManagerLike = WorkspaceSessionManager | SubprocessWorkspaceSessionManager


def _use_inprocess_manager() -> bool:
    raw = os.environ.get(ENV_MCP_INPROCESS, "").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def create_mcp_server(
    manager: SessionManagerLike | None = None,
) -> tuple[Server[Any], SessionManagerLike]:
    """Build the mcp 2.4.1 lowlevel Server bound to a session manager."""
    session_manager: SessionManagerLike = manager or WorkspaceSessionManager()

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
    manager: SessionManagerLike | None = None,
) -> None:
    """Serve the Cognate Reconstruction MCP server over stdio."""
    server, session_manager = create_mcp_server(manager)

    def _cleanup() -> None:
        if isinstance(session_manager, SubprocessWorkspaceSessionManager):
            session_manager.shutdown()
        else:
            session_manager.mark_inactive()

    atexit.register(_cleanup)
    try:
        async with stdio_server() as (read_stream, write_stream):
            await server.run(
                read_stream,
                write_stream,
                server.create_initialization_options(),
            )
    finally:
        _cleanup()


def main() -> None:
    logging.basicConfig(
        level=os.environ.get("COGNATE_MCP_LOG_LEVEL", "WARNING").upper(),
    )
    manager: SessionManagerLike = (
        WorkspaceSessionManager()
        if _use_inprocess_manager()
        else SubprocessWorkspaceSessionManager()
    )
    asyncio.run(run_stdio_server(manager))


__all__ = [
    "APP_ONLY_TOOL_META",
    "AUX_PANE_TOOL_META",
    "ActiveWorkspaceSession",
    "DEFAULT_MCP_APP_HTML_PATH",
    "ENV_MCP_APP_HTML",
    "ENV_MCP_INPROCESS",
    "ENV_RUNS_DIR",
    "ENV_STATUS_FILE",
    "ExportSubmissionArgs",
    "GetWorkspaceDiffArgs",
    "GetWorkspaceSnapshotArgs",
    "LoadWordlistWorkspaceArgs",
    "MAX_MCP_INITIAL_MESSAGE_BYTES",
    "MAX_MCP_INLINE_RESPONSE_BYTES",
    "MCP_APP_MIME_TYPE",
    "SERVER_NAME",
    "SERVER_VERSION",
    "SessionManagerLike",
    "SubprocessWorkspaceSessionManager",
    "UI_RESOURCE_META",
    "UI_RESOURCE_URI",
    "WORKSPACE_MUTATING_UI_TOOLS",
    "WorkspaceSessionManager",
    "compact_mcp_tool_response",
    "compact_mcp_tool_schema",
    "compute_snapshot_diff",
    "create_mcp_server",
    "default_status_file_path",
    "deserialize_call_tool_result",
    "load_wordlist_from_path",
    "main",
    "run_stdio_server",
    "serialize_call_tool_result",
]


if __name__ == "__main__":
    main()
