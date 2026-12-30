"""Lossless replay, rev A/B diff, composite-offset tailing, and historical fallback hydration.

Implements §7.2 and §7.3.6 of ``ui_specification.md``:
- Deterministic composite byte-offset ``Last-Event-ID`` (``we:...|ut:...|rq:...|ck:...``).
- Partial-line safe JSONL byte-offset tailer (never half-parses an unterminated write).
- Atomic-rename ``checkpoint.json`` watcher tracking ``(st_ino, st_mtime_ns, st_size)`` with retry.
- Lossless ``rev=0..R`` copy-on-write snapshot reconstruction via ``delta_journal``.
- ``rev=0`` polytomy fallback synthesis from ``session_started.board`` before first checkpoint flush.
- Structured ``rev A vs rev B`` topology, branch-rule, proto-lexicon, and borrowing diff.
- Full historical fallback hydration (when ``ui_trace.jsonl`` is absent) merging
  ``workspace_events.jsonl``, ``checkpoint.json`` (``audit_messages``, reasoning/thinking maps),
  and ``checkpoint.requests.jsonl``.
"""

from __future__ import annotations

import json
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from cognate_reconstruction.hitl.ui_trace import (
    cap_tool_result_payload,
    make_thinking_preview,
)
from cognate_reconstruction.schemas.workspace import (
    TreeNodeState,
    WorkingBoard,
    WorkspaceEvent,
    WorkspaceSnapshot,
)
from cognate_reconstruction.traversal.checkpoint import (
    FamilyCheckpoint,
    WorkspaceSessionCheckpoint,
)
from cognate_reconstruction.ui.schemas import (
    BorrowingDiffItem,
    BranchRuleDiffItem,
    CladeTopologyDiffDTO,
    HierarchicalStage,
    ProtoLexiconDiffItem,
    RevisionDiffResponse,
    RevisionMetaDTO,
    SnapshotResponse,
    SnapshotWatermarkDTO,
    ThinkingState,
    UIStreamItem,
    UITraceRecord,
    WorkingBoardResponse,
)
from cognate_reconstruction.workspace.board import WorkingBoardRenderer
from cognate_reconstruction.workspace.snapshots import (
    reconstruct_snapshots_from_journal,
)

CheckpointFileStamp = tuple[int, int, int]  # (st_ino, st_mtime_ns, st_size)

_REVERT_REV_RE = re.compile(r"\brev\s*=?\s*(\d+)\b", re.IGNORECASE)
_FOCUS_ONLY_FIELDS = frozenset(
    {"rev", "trigger_tool", "trigger_rationale", "active_focus_node_ids"}
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


# ---------------------------------------------------------------------------
# Deterministic Composite Byte-Offset Cursor
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CompositeCursor:
    """Deterministic byte-offset + checkpoint mtime cursor encoded into SSE ``Last-Event-ID``."""

    we: int = 0  # workspace_events.jsonl byte offset
    ut: int = 0  # ui_trace.jsonl byte offset
    rq: int = 0  # checkpoint.requests.jsonl byte offset
    ck: int = 0  # checkpoint.json st_mtime_ns

    def encode(self) -> str:
        return f"we:{self.we}|ut:{self.ut}|rq:{self.rq}|ck:{self.ck}"

    @classmethod
    def parse(cls, raw: str | None) -> CompositeCursor:
        if not raw or not isinstance(raw, str):
            return cls()
        values = {"we": 0, "ut": 0, "rq": 0, "ck": 0}
        for part in raw.strip().split("|"):
            key, sep, val = part.partition(":")
            if not sep or key not in values:
                continue
            try:
                parsed = int(val)
                if parsed >= 0:
                    values[key] = parsed
            except ValueError:
                continue
        return cls(**values)


# ---------------------------------------------------------------------------
# Partial-Line Safe JSONL Tailer & Atomic Checkpoint Loader
# ---------------------------------------------------------------------------


def read_complete_jsonl_lines(
    path: Path,
    offset: int = 0,
) -> tuple[list[tuple[int, dict[str, Any]]], int]:
    """Read complete ``\\n``-terminated JSONL objects starting at byte ``offset``.

    Any incomplete trailing line lacking ``\\n`` is left unread so the next poll
    consumes it atomically once the writer finishes flushing. Handles file
    truncation/rotation cleanly by resetting to offset 0 when ``st_size < offset``.
    """
    if not path.exists():
        return [], 0
    try:
        st_size = path.stat().st_size
    except OSError:
        return [], offset
    if st_size < offset:
        offset = 0
    if st_size == offset:
        return [], offset
    try:
        with path.open("rb") as handle:
            handle.seek(offset)
            raw_chunk = handle.read()
    except OSError:
        return [], offset
    if not raw_chunk:
        return [], offset
    last_nl = raw_chunk.rfind(b"\n")
    if last_nl == -1:
        # Unterminated partial line at EOF — retain current offset until newline lands.
        return [], offset
    complete_bytes = raw_chunk[: last_nl + 1]
    records: list[tuple[int, dict[str, Any]]] = []
    pos = 0
    while pos < len(complete_bytes):
        nl_idx = complete_bytes.find(b"\n", pos)
        if nl_idx == -1:
            break
        raw_line = complete_bytes[pos:nl_idx]
        line_end_offset = offset + nl_idx + 1
        pos = nl_idx + 1
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            decoded = stripped.decode("utf-8")
            parsed = json.loads(decoded)
            if isinstance(parsed, dict):
                records.append((line_end_offset, parsed))
        except (UnicodeDecodeError, json.JSONDecodeError):
            # Ignore malformed lines rather than crashing live SSE streams.
            continue
    return records, offset + len(complete_bytes)


def stat_checkpoint_file(path: Path) -> CheckpointFileStamp | None:
    """Return ``(st_ino, st_mtime_ns, st_size)`` for atomic-rename change detection."""
    try:
        st = path.stat()
        return (st.st_ino, st.st_mtime_ns, st.st_size)
    except OSError:
        return None


def load_checkpoint_atomic(
    path: Path,
    *,
    retries: int = 3,
    retry_delay: float = 0.02,
) -> tuple[FamilyCheckpoint | None, CheckpointFileStamp | None]:
    """Load ``checkpoint.json`` tolerating transient mid-flight ``os.replace()`` races."""
    if not path.exists():
        return None, None
    last_error: Exception | None = None
    for attempt in range(max(1, retries)):
        stamp_before = stat_checkpoint_file(path)
        if stamp_before is None:
            return None, None
        try:
            content = path.read_text(encoding="utf-8")
            cp = FamilyCheckpoint.model_validate_json(
                content,
                context={"legacy_tolerant": True},
            )
            stamp_after = stat_checkpoint_file(path) or stamp_before
            return cp, stamp_after
        except Exception as exc:
            last_error = exc
            if attempt + 1 < retries:
                time.sleep(retry_delay * (attempt + 1))
    if last_error is not None:
        return None, stat_checkpoint_file(path)
    return None, None


# ---------------------------------------------------------------------------
# Hierarchical Path Resolution
# ---------------------------------------------------------------------------


def resolve_stage_checkpoint_path(
    run_dir: Path,
    *,
    stage: HierarchicalStage = "single",
    subsession_id: str | None = None,
) -> Path:
    """Resolve the ``checkpoint.json`` path for single or 4-view hierarchical inspection."""
    if stage == "stage2" and subsession_id:
        candidate = run_dir / "subsessions" / subsession_id / "checkpoint.json"
        if candidate.exists():
            return candidate
        # Also search nested recursive stage3/subsessions/<id>/checkpoint.json
        nested = run_dir / "stage3" / "subsessions" / subsession_id / "checkpoint.json"
        if nested.exists():
            return nested
        return candidate
    if stage == "stage3":
        return run_dir / "stage3" / "checkpoint.json"
    return run_dir / "checkpoint.json"


# ---------------------------------------------------------------------------
# rev=0 Fallback Synthesis (Before First Checkpoint Flush)
# ---------------------------------------------------------------------------


def synthesize_rev0_snapshot_from_board(
    board: WorkingBoard,
    *,
    trigger_tool: str = "session_started",
) -> WorkspaceSnapshot:
    """Synthesize a valid ``rev=0`` flat polytomy ``WorkspaceSnapshot`` from ``session_started.board``.

    Used when attaching to an external CLI run at ``rev=0`` before ``checkpoint.json``
    has been flushed on disk (§7.2.4).
    """
    leaf_rollups = [r for r in board.node_rollups if r.node_id != "Root"]
    nodes: dict[str, TreeNodeState] = {}
    leaf_ids: list[str] = []
    for rollup in leaf_rollups:
        leaf_ids.append(rollup.node_id)
        nodes[rollup.node_id] = TreeNodeState(
            node_id=rollup.node_id,
            parent_id="Root",
            children=(),
            is_leaf=True,
            origin=rollup.origin,
            created_at_rev=0,
        )
    if len(leaf_ids) < 2:
        # Ensure TreeNodeState invariant (>=2 children on internal Root) holds even for minimal boards.
        for fallback_idx in range(len(leaf_ids), 2):
            fid = f"Taxon_{fallback_idx + 1}"
            leaf_ids.append(fid)
            nodes[fid] = TreeNodeState(
                node_id=fid,
                parent_id="Root",
                children=(),
                is_leaf=True,
                origin="initial_polytomy",
                created_at_rev=0,
            )
    nodes["Root"] = TreeNodeState(
        node_id="Root",
        parent_id=None,
        children=tuple(leaf_ids),
        is_leaf=False,
        origin="initial_polytomy",
        created_at_rev=0,
    )
    valid_focus = tuple(
        nid for nid in board.active_focus_node_ids if nid in nodes
    ) or ("Root",)
    return WorkspaceSnapshot(
        rev=0,
        trigger_tool=trigger_tool,
        trigger_rationale="Synthesized rev=0 flat polytomy from session_started.board.",
        nodes=nodes,
        active_focus_node_ids=valid_focus[:4],
    )


def find_session_started_board(
    run_dir: Path,
    *,
    stage: HierarchicalStage = "single",
    subsession_id: str | None = None,
) -> WorkingBoard | None:
    """Locate the earliest ``session_started`` (or ``board_snapshot``) board matching scope."""
    events_path = run_dir / "workspace_events.jsonl"
    if not events_path.exists():
        return None
    records, _ = read_complete_jsonl_lines(events_path, 0)
    fallback_board: WorkingBoard | None = None
    for _, raw in records:
        excerpt = raw.get("payload_excerpt")
        ev_stage, ev_sub = _extract_event_scope(excerpt)
        if not _matches_scope(
            ev_stage, ev_sub, target_stage=stage, target_subsession=subsession_id
        ):
            continue
        raw_board = raw.get("board")
        if not isinstance(raw_board, Mapping):
            continue
        try:
            board = WorkingBoard.model_validate_json(json.dumps(raw_board))
        except Exception:
            continue
        if raw.get("kind") == "session_started":
            return board
        if fallback_board is None:
            fallback_board = board
    return fallback_board


# ---------------------------------------------------------------------------
# Lossless Snapshot Replay Cache
# ---------------------------------------------------------------------------


@dataclass
class CachedCheckpointReplay:
    checkpoint: FamilyCheckpoint
    stamp: CheckpointFileStamp
    snapshots_by_rev: dict[int, WorkspaceSnapshot]
    rev_metadata: tuple[RevisionMetaDTO, ...]


class RunReplayCache:
    """Thread-safe bounded LRU cache of reconstructed ``rev=0..R`` snapshot tables."""

    def __init__(self, *, max_entries: int = 4) -> None:
        self._lock = threading.RLock()
        self._max_entries = max(1, int(max_entries))
        self._entries: OrderedDict[tuple[str, CheckpointFileStamp], CachedCheckpointReplay] = (
            OrderedDict()
        )

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    @property
    def max_entries(self) -> int:
        return self._max_entries

    def get_or_load(
        self,
        checkpoint_path: Path,
    ) -> CachedCheckpointReplay | None:
        stamp = stat_checkpoint_file(checkpoint_path)
        if stamp is None:
            return None
        key = (str(checkpoint_path.resolve()), stamp)
        with self._lock:
            cached = self._entries.get(key)
            if cached is not None:
                self._entries.move_to_end(key)
                return cached

        cp, actual_stamp = load_checkpoint_atomic(checkpoint_path)
        if cp is None or actual_stamp is None or cp.workspace_session is None:
            return None
        ws = cp.workspace_session
        snapshots = reconstruct_snapshots_from_journal(
            ws.latest_snapshot,
            ws.delta_journal,
        )
        rev_meta = _build_rev_metadata(ws, snapshots)
        entry = CachedCheckpointReplay(
            checkpoint=cp,
            stamp=actual_stamp,
            snapshots_by_rev=snapshots,
            rev_metadata=tuple(rev_meta),
        )
        actual_key = (str(checkpoint_path.resolve()), actual_stamp)
        with self._lock:
            # Drop stale stamps for the same file path so memory stays bounded.
            stale_keys = [k for k in self._entries if k[0] == actual_key[0] and k != actual_key]
            for sk in stale_keys:
                self._entries.pop(sk, None)
            self._entries[actual_key] = entry
            self._entries.move_to_end(actual_key)
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)
        return entry


def _extract_reverted_to_rev(
    trigger_rationale: str,
    notes: Sequence[str],
) -> int | None:
    for text in (trigger_rationale, *(reversed(notes) if notes else ())):
        if not text:
            continue
        match = _REVERT_REV_RE.search(text)
        if match:
            try:
                return int(match.group(1))
            except ValueError:
                continue
    return None


def _build_rev_metadata(
    ws: WorkspaceSessionCheckpoint,
    snapshots_by_rev: Mapping[int, WorkspaceSnapshot],
) -> list[RevisionMetaDTO]:
    items: list[RevisionMetaDTO] = [
        RevisionMetaDTO(
            rev=0,
            trigger_tool=snapshots_by_rev[0].trigger_tool if 0 in snapshots_by_rev else "session_started",
            trigger_rationale=(
                snapshots_by_rev[0].trigger_rationale if 0 in snapshots_by_rev else ""
            ),
            changed_fields=[],
            is_focus_only=False,
            is_revert=False,
        )
    ]
    for delta in ws.delta_journal:
        changed = list(delta.changed_fields)
        is_focus_only = delta.trigger_tool == "set_board_focus" or (
            bool(changed) and set(changed) <= _FOCUS_ONLY_FIELDS
        )
        is_revert = delta.trigger_tool == "revert_workspace"
        snap = snapshots_by_rev.get(delta.rev)
        reverted_to = (
            _extract_reverted_to_rev(
                delta.trigger_rationale,
                snap.reverted_history_notes if snap is not None else (),
            )
            if is_revert
            else None
        )
        items.append(
            RevisionMetaDTO(
                rev=delta.rev,
                trigger_tool=delta.trigger_tool,
                trigger_rationale=delta.trigger_rationale,
                changed_fields=changed,
                is_focus_only=is_focus_only,
                is_revert=is_revert,
                reverted_to_rev=reverted_to,
            )
        )
    return items


def _enrich_rev_metadata_with_events(
    rev_meta: Sequence[RevisionMetaDTO],
    events_path: Path,
    *,
    stage: HierarchicalStage = "single",
    subsession_id: str | None = None,
) -> list[RevisionMetaDTO]:
    if not events_path.exists():
        return list(rev_meta)
    event_by_rev: dict[int, tuple[str, int]] = {}
    records, _ = read_complete_jsonl_lines(events_path, 0)
    for _, raw in records:
        ev_stage, ev_sub = _extract_event_scope(raw.get("payload_excerpt"))
        if not _matches_scope(
            ev_stage, ev_sub, target_stage=stage, target_subsession=subsession_id
        ):
            continue
        kind = raw.get("kind")
        rev = raw.get("rev")
        ev_id = raw.get("event_id")
        ts = raw.get("timestamp_utc")
        if (
            isinstance(rev, int)
            and not isinstance(rev, bool)
            and isinstance(ev_id, int)
            and isinstance(ts, str)
        ):
            if kind == "workspace_mutated" or (rev == 0 and kind == "session_started"):
                event_by_rev.setdefault(rev, (ts, ev_id))
    enriched: list[RevisionMetaDTO] = []
    for item in rev_meta:
        ev_info = event_by_rev.get(item.rev)
        if ev_info is not None:
            enriched.append(
                item.model_copy(
                    update={"timestamp_utc": ev_info[0], "event_id": ev_info[1]}
                )
            )
        else:
            enriched.append(item)
    return enriched


def get_live_board_rev(
    run_dir: Path,
    *,
    stage: HierarchicalStage = "single",
    subsession_id: str | None = None,
) -> int:
    """Return the highest ``rev`` observed in ``workspace_events.jsonl`` for this scope."""
    events_path = run_dir / "workspace_events.jsonl"
    if not events_path.exists():
        return 0
    max_rev = 0
    records, _ = read_complete_jsonl_lines(events_path, 0)
    for _, raw in records:
        ev_stage, ev_sub = _extract_event_scope(raw.get("payload_excerpt"))
        if not _matches_scope(
            ev_stage, ev_sub, target_stage=stage, target_subsession=subsession_id
        ):
            continue
        rev = raw.get("rev")
        if isinstance(rev, int) and not isinstance(rev, bool) and rev > max_rev:
            max_rev = rev
    return max_rev


def current_run_cursor(run_dir: Path, *, checkpoint_path: Path | None = None) -> CompositeCursor:
    """Compute the current composite byte-offset cursor for a run directory."""
    cp_path = checkpoint_path or (run_dir / "checkpoint.json")
    _, we_off = read_complete_jsonl_lines(run_dir / "workspace_events.jsonl", 0)
    _, ut_off = read_complete_jsonl_lines(run_dir / "ui_trace.jsonl", 0)
    _, rq_off = read_complete_jsonl_lines(run_dir / "checkpoint.requests.jsonl", 0)
    stamp = stat_checkpoint_file(cp_path)
    ck_mtime = stamp[1] if stamp is not None else 0
    return CompositeCursor(we=we_off, ut=ut_off, rq=rq_off, ck=ck_mtime)


def load_snapshot_response(
    run_dir: Path,
    cache: RunReplayCache,
    *,
    rev: int | None = None,
    stage: HierarchicalStage = "single",
    subsession_id: str | None = None,
) -> SnapshotResponse:
    """Load exact ``WorkspaceSnapshot`` + watermark at ``rev`` (or latest), with ``rev=0`` fallback."""
    cp_path = resolve_stage_checkpoint_path(
        run_dir, stage=stage, subsession_id=subsession_id
    )
    cursor = current_run_cursor(run_dir, checkpoint_path=cp_path)
    live_rev = get_live_board_rev(run_dir, stage=stage, subsession_id=subsession_id)
    cached = cache.get_or_load(cp_path)

    if cached is not None:
        available_revs = sorted(cached.snapshots_by_rev.keys())
        latest_rev = available_revs[-1]
        target_rev = latest_rev if rev is None else int(rev)
        if target_rev not in cached.snapshots_by_rev:
            raise KeyError(
                f"Revision rev={target_rev} not found (available: 0..{latest_rev})"
            )
        snap = cached.snapshots_by_rev[target_rev]
        enriched_meta = _enrich_rev_metadata_with_events(
            cached.rev_metadata,
            run_dir / "workspace_events.jsonl",
            stage=stage,
            subsession_id=subsession_id,
        )
        rev_meta_match = next(
            (m for m in enriched_meta if m.rev == target_rev), None
        )
        return SnapshotResponse(
            snapshot=snap.model_dump(mode="json"),
            watermark=SnapshotWatermarkDTO(
                rev=target_rev,
                stage=stage,
                subsession_id=subsession_id,
                hydrated_up_to_offset=cursor.encode(),
                synthesized_rev0=False,
                latest_available_rev=latest_rev,
                live_board_rev=max(live_rev, latest_rev),
            ),
            rev_meta=rev_meta_match,
            available_revs=available_revs,
        )

    # rev=0 external-run fallback: synthesize flat polytomy from session_started.board
    if rev is not None and rev != 0:
        raise KeyError(
            f"Revision rev={rev} unavailable: checkpoint.json has not flushed yet (only synthesized rev=0 available)"
        )
    board = find_session_started_board(
        run_dir, stage=stage, subsession_id=subsession_id
    )
    if board is None:
        raise FileNotFoundError(
            f"No checkpoint.json or session_started.board found for {run_dir} (stage={stage}, subsession={subsession_id})"
        )
    synth_snap = synthesize_rev0_snapshot_from_board(board)
    return SnapshotResponse(
        snapshot=synth_snap.model_dump(mode="json"),
        watermark=SnapshotWatermarkDTO(
            rev=0,
            stage=stage,
            subsession_id=subsession_id,
            hydrated_up_to_offset=cursor.encode(),
            synthesized_rev0=True,
            latest_available_rev=0,
            live_board_rev=live_rev,
        ),
        rev_meta=RevisionMetaDTO(
            rev=0,
            trigger_tool="session_started",
            trigger_rationale="Synthesized from session_started.board prior to initial checkpoint flush.",
            is_focus_only=False,
            is_revert=False,
        ),
        available_revs=[0],
    )


# ---------------------------------------------------------------------------
# Structured rev A vs rev B Diff
# ---------------------------------------------------------------------------


def compute_revision_diff(
    snap_a: WorkspaceSnapshot,
    snap_b: WorkspaceSnapshot,
    *,
    stage: HierarchicalStage = "single",
    subsession_id: str | None = None,
) -> RevisionDiffResponse:
    """Compute structured topology, branch-rule, proto-lexicon, and borrowing diff."""
    nodes_a = snap_a.nodes
    nodes_b = snap_b.nodes
    ids_a = set(nodes_a.keys())
    ids_b = set(nodes_b.keys())

    added_nodes = [
        nodes_b[nid].model_dump(mode="json") for nid in sorted(ids_b - ids_a)
    ]
    removed_nodes = [
        nodes_a[nid].model_dump(mode="json") for nid in sorted(ids_a - ids_b)
    ]
    moved_nodes: list[dict[str, Any]] = []
    children_changed: list[dict[str, Any]] = []
    for nid in sorted(ids_a & ids_b):
        na = nodes_a[nid]
        nb = nodes_b[nid]
        if na.parent_id != nb.parent_id:
            moved_nodes.append(
                {
                    "node_id": nid,
                    "old_parent_id": na.parent_id,
                    "new_parent_id": nb.parent_id,
                }
            )
        if na.children != nb.children:
            children_changed.append(
                {
                    "node_id": nid,
                    "old_children": list(na.children),
                    "new_children": list(nb.children),
                }
            )

    # Detect rerooting: trigger_tool == reroot_tree OR parent-child polarity reversal
    edges_a = {(n.parent_id, nid) for nid, n in nodes_a.items() if n.parent_id}
    edges_b = {(n.parent_id, nid) for nid, n in nodes_b.items() if n.parent_id}
    polarity_reversed = any((c, p) in edges_b for (p, c) in edges_a)
    rerooted = bool(polarity_reversed or snap_b.trigger_tool == "reroot_tree")

    topology = CladeTopologyDiffDTO(
        added_nodes=added_nodes,
        removed_nodes=removed_nodes,
        moved_nodes=moved_nodes,
        children_changed=children_changed,
        rerooted=rerooted,
    )

    # Branch rules diff
    branch_diffs: list[BranchRuleDiffItem] = []
    all_edges = sorted(set(snap_a.branch_rules.keys()) | set(snap_b.branch_rules.keys()))
    for edge_key in all_edges:
        rules_a = snap_a.branch_rules.get(edge_key, ())
        rules_b = snap_b.branch_rules.get(edge_key, ())
        if rules_a == rules_b:
            continue
        map_a = {r.rule_id: r for r in rules_a}
        map_b = {r.rule_id: r for r in rules_b}
        order_a = [r.rule_id for r in rules_a]
        order_b = [r.rule_id for r in rules_b]
        added_r = [r.model_dump(mode="json") for r in rules_b if r.rule_id not in map_a]
        removed_r = [r.model_dump(mode="json") for r in rules_a if r.rule_id not in map_b]
        modified_r: list[dict[str, Any]] = []
        for rid in order_b:
            if rid in map_a and map_a[rid] != map_b[rid]:
                modified_r.append(
                    {
                        "rule_id": rid,
                        "before": map_a[rid].model_dump(mode="json"),
                        "after": map_b[rid].model_dump(mode="json"),
                    }
                )
        common_a = [rid for rid in order_a if rid in map_b]
        common_b = [rid for rid in order_b if rid in map_a]
        reordered = common_a != common_b
        branch_diffs.append(
            BranchRuleDiffItem(
                edge_key=edge_key,
                added=added_r,
                removed=removed_r,
                modified=modified_r,
                reordered=reordered,
                before_order=order_a,
                after_order=order_b,
            )
        )

    # Proto-lexicon diff
    proto_diffs: list[ProtoLexiconDiffItem] = []
    all_proto_nodes = sorted(
        set(snap_a.node_proto_lexicons.keys()) | set(snap_b.node_proto_lexicons.keys())
    )
    for nid in all_proto_nodes:
        la = snap_a.node_proto_lexicons.get(nid)
        lb = snap_b.node_proto_lexicons.get(nid)
        if la == lb:
            continue
        forms_a = la.proto_forms_by_concept if la is not None else {}
        forms_b = lb.proto_forms_by_concept if lb is not None else {}
        cids_a = set(forms_a.keys())
        cids_b = set(forms_b.keys())
        added_c = sorted(cids_b - cids_a)
        removed_c = sorted(cids_a - cids_b)
        changed_f: list[dict[str, Any]] = []
        for cid in sorted(cids_a & cids_b):
            if forms_a[cid] != forms_b[cid]:
                changed_f.append(
                    {
                        "concept_id": cid,
                        "before_segments": list(forms_a[cid]),
                        "after_segments": list(forms_b[cid]),
                    }
                )
        proto_diffs.append(
            ProtoLexiconDiffItem(
                node_id=nid,
                before_count=len(forms_a),
                after_count=len(forms_b),
                before_status=la.status if la is not None else None,
                after_status=lb.status if lb is not None else None,
                before_fit=la.forward_exact_match_rate if la is not None else None,
                after_fit=lb.forward_exact_match_rate if lb is not None else None,
                added_concepts=added_c,
                removed_concepts=removed_c,
                changed_forms=changed_f,
            )
        )

    # Borrowings diff
    borrowing_diffs: list[BorrowingDiffItem] = []
    all_fids = sorted(set(snap_a.borrowings.keys()) | set(snap_b.borrowings.keys()))
    for fid in all_fids:
        ba = snap_a.borrowings.get(fid)
        bb = snap_b.borrowings.get(fid)
        if ba == bb:
            continue
        if ba is None and bb is not None:
            borrowing_diffs.append(
                BorrowingDiffItem(
                    form_id=fid,
                    borrowing_id=bb.borrowing_id,
                    change="added",
                    before=None,
                    after=bb.model_dump(mode="json"),
                )
            )
        elif ba is not None and bb is None:
            borrowing_diffs.append(
                BorrowingDiffItem(
                    form_id=fid,
                    borrowing_id=ba.borrowing_id,
                    change="removed",
                    before=ba.model_dump(mode="json"),
                    after=None,
                )
            )
        elif ba is not None and bb is not None:
            borrowing_diffs.append(
                BorrowingDiffItem(
                    form_id=fid,
                    borrowing_id=bb.borrowing_id,
                    change="modified",
                    before=ba.model_dump(mode="json"),
                    after=bb.model_dump(mode="json"),
                )
            )

    summary_parts: list[str] = []
    if added_nodes:
        summary_parts.append(f"+{len(added_nodes)} clade(s)")
    if removed_nodes:
        summary_parts.append(f"-{len(removed_nodes)} clade(s)")
    if moved_nodes:
        summary_parts.append(f"{len(moved_nodes)} moved")
    if rerooted:
        summary_parts.append("rerooted")
    if branch_diffs:
        summary_parts.append(f"{len(branch_diffs)} branch rule set(s) changed")
    if proto_diffs:
        summary_parts.append(f"{len(proto_diffs)} proto-lexicon(s) changed")
    if borrowing_diffs:
        summary_parts.append(f"{len(borrowing_diffs)} borrowing(s) changed")
    summary = (
        f"rev {snap_a.rev} → rev {snap_b.rev}: "
        + (", ".join(summary_parts) if summary_parts else "no structural changes")
    )

    return RevisionDiffResponse(
        from_rev=snap_a.rev,
        to_rev=snap_b.rev,
        stage=stage,
        subsession_id=subsession_id,
        topology=topology,
        branch_rules=branch_diffs,
        proto_lexicons=proto_diffs,
        borrowings=borrowing_diffs,
        summary=summary,
    )


# ---------------------------------------------------------------------------
# Stream Lifting & Historical Fallback Hydration (Without ui_trace.jsonl)
# ---------------------------------------------------------------------------


def _extract_event_scope(
    payload_excerpt: Any,
) -> tuple[HierarchicalStage, str | None]:
    if not isinstance(payload_excerpt, Mapping):
        return "single", None
    raw_stage = payload_excerpt.get("stage")
    stage: HierarchicalStage = (
        raw_stage
        if raw_stage in ("single", "stage1", "stage2", "stage3", "stitched")
        else "single"
    )
    raw_sub = payload_excerpt.get("subsession_id")
    sub = str(raw_sub) if isinstance(raw_sub, str) and raw_sub.strip() else None
    return stage, sub


def _matches_scope(
    ev_stage: HierarchicalStage,
    ev_sub: str | None,
    *,
    target_stage: HierarchicalStage,
    target_subsession: str | None,
) -> bool:
    if target_stage in ("single", "stitched") and target_subsession is None:
        return True
    if target_subsession is not None:
        return ev_sub == target_subsession
    return ev_stage == target_stage


def workspace_event_dict_to_stream_item(raw: Mapping[str, Any]) -> UIStreamItem:
    """Lift a raw ``WorkspaceEvent`` JSON object onto ``UIStreamItem``."""
    excerpt = (
        dict(raw["payload_excerpt"])
        if isinstance(raw.get("payload_excerpt"), Mapping)
        else {}
    )
    stage, subsession_id = _extract_event_scope(excerpt)
    event_id = int(raw.get("event_id", 0))
    raw_turn = excerpt.get("turn_count")
    turn = (
        int(raw_turn)
        if isinstance(raw_turn, int) and not isinstance(raw_turn, bool)
        else None
    )
    return UIStreamItem(
        item_id=f"we:{event_id}",
        source="workspace_event",
        timestamp_utc=str(raw.get("timestamp_utc") or _utc_now_iso()),
        stage=stage,
        subsession_id=subsession_id,
        turn=turn,
        rev=int(raw.get("rev", 0)),
        event_id=event_id if event_id > 0 else None,
        kind=str(raw.get("kind") or "board_snapshot"),
        tool_name=(
            str(raw["tool_name"]) if isinstance(raw.get("tool_name"), str) else None
        ),
        summary=str(raw.get("summary") or ""),
        payload_excerpt=excerpt,
        board=dict(raw["board"]) if isinstance(raw.get("board"), Mapping) else None,
        call_id=(
            str(excerpt["call_id"]) if isinstance(excerpt.get("call_id"), str) else None
        ),
        ok=(bool(excerpt["ok"]) if isinstance(excerpt.get("ok"), bool) else None),
    )


def ui_trace_dict_to_stream_item(raw: Mapping[str, Any]) -> UIStreamItem:
    """Lift a raw ``UITraceRecord`` JSON object onto ``UIStreamItem``."""
    rec = UITraceRecord.model_validate(raw)
    summary = ""
    if rec.kind == "model_turn":
        n_calls = len(rec.tool_calls)
        if rec.assistant_text and rec.assistant_text.strip():
            first_line = rec.assistant_text.strip().splitlines()[0][:120]
            summary = first_line
        elif n_calls:
            names = ", ".join(str(c.get("name", "?")) for c in rec.tool_calls[:3])
            summary = f"Called {names}" + (f" (+{n_calls - 3})" if n_calls > 3 else "")
        else:
            summary = f"Model turn {rec.turn}"
    else:
        summary = f"{rec.tool_name or 'tool'} -> {'ok' if rec.ok else 'error'}"
    return UIStreamItem(
        item_id=f"ut:{rec.trace_id}",
        source="ui_trace",
        timestamp_utc=rec.timestamp_utc,
        stage=rec.stage,
        subsession_id=rec.subsession_id,
        turn=rec.turn,
        rev=rec.rev,
        kind=rec.kind,
        tool_name=rec.tool_name,
        summary=summary,
        model_id=rec.model_id,
        provider_id=rec.provider_id,
        finish_reason=rec.finish_reason,
        duration_seconds=rec.duration_seconds,
        assistant_text=rec.assistant_text,
        thinking_state=rec.thinking_state,
        thinking_text=rec.thinking_text,
        thinking_tokens=rec.thinking_tokens,
        thinking_preview=rec.thinking_preview,
        tool_calls=rec.tool_calls,
        usage=rec.usage,
        call_id=rec.call_id,
        ok=rec.ok,
        arguments=rec.arguments,
        result=rec.result,
        error=rec.error,
        truncated=rec.truncated,
        original_bytes=rec.original_bytes,
    )


def _classify_fallback_thinking(
    call_ids: Sequence[str],
    reasoning_history: Mapping[str, tuple[str, int]],
    thinking_blocks: Mapping[str, Sequence[Mapping[str, Any]]],
    thought_signatures: Mapping[str, str],
    reasoning_output_tokens: int | None,
) -> tuple[ThinkingState, str | None, int | None, str | None]:
    """Reconstruct strict 3-state thinking metadata from v4.0 checkpoint maps + request journal."""
    visible_parts: list[str] = []
    tokens: int | None = reasoning_output_tokens
    has_redacted = False
    has_signature = False

    for cid in call_ids:
        if cid in reasoning_history:
            text, tok_count = reasoning_history[cid]
            if isinstance(text, str) and text.strip():
                visible_parts.append(text.strip())
                if tokens is None and isinstance(tok_count, int):
                    tokens = tok_count
        if cid in thinking_blocks:
            for block in thinking_blocks[cid]:
                btype = block.get("type")
                if btype == "redacted_thinking":
                    has_redacted = True
                elif btype == "thinking":
                    btext = block.get("thinking") or block.get("text")
                    if isinstance(btext, str) and btext.strip():
                        if btext.strip() not in visible_parts:
                            visible_parts.append(btext.strip())
                    elif block.get("signature"):
                        has_signature = True
        if cid in thought_signatures:
            has_signature = True

    if visible_parts:
        combined = "\n\n".join(visible_parts)
        resolved_tokens = tokens if tokens is not None else (len(combined) // 4 + 1)
        return "visible", combined, resolved_tokens, make_thinking_preview(combined)

    if (
        (tokens is not None and tokens > 0)
        or has_redacted
        or has_signature
    ):
        return "opaque", None, tokens, None

    return "none", None, None, None


def hydrate_fallback_stream_from_checkpoint(
    ws: WorkspaceSessionCheckpoint,
    request_records: Sequence[Mapping[str, Any]],
    workspace_events: Sequence[UIStreamItem],
    *,
    stage: HierarchicalStage = "single",
    subsession_id: str | None = None,
) -> list[UIStreamItem]:
    """Hydrate ``model_turn`` and ``tool_detail`` stream items when ``ui_trace.jsonl`` is absent.

    Merges ``checkpoint.json`` (``audit_messages``, ``provider_reasoning_history``,
    ``provider_thinking_blocks``, ``provider_thought_signatures``) with
    ``checkpoint.requests.jsonl`` (per-turn latency, tokens, reasoning_output_tokens, cost).
    """
    # Map request_end response records by provider_turn_index and positional order.
    resp_records: list[Mapping[str, Any]] = [
        r
        for r in request_records
        if r.get("event") == "request_end" and r.get("outcome") == "response"
    ]
    resp_by_turn: dict[int, Mapping[str, Any]] = {}
    for pos_idx, rec in enumerate(resp_records, start=1):
        pti = rec.get("provider_turn_index")
        if isinstance(pti, int) and not isinstance(pti, bool):
            resp_by_turn[pti] = rec
        else:
            resp_by_turn.setdefault(pos_idx, rec)

    # Index turn_started and tool_called workspace events for accurate rev & timestamps.
    turn_start_events: list[UIStreamItem] = [
        ev for ev in workspace_events if ev.kind == "turn_started"
    ]
    tool_event_by_call_id: dict[str, UIStreamItem] = {}
    for ev in workspace_events:
        if ev.kind == "tool_called" and ev.call_id:
            tool_event_by_call_id[ev.call_id] = ev

    fallback_items: list[UIStreamItem] = []
    args_by_call_id: dict[str, dict[str, Any]] = {}
    turn_by_call_id: dict[str, int] = {}
    assistant_turn_idx = 0
    last_ts = workspace_events[0].timestamp_utc if workspace_events else _utc_now_iso()
    last_rev = 0

    for msg in ws.audit_messages:
        role = msg.role.value if hasattr(msg.role, "value") else str(msg.role)
        if role == "assistant":
            assistant_turn_idx += 1
            call_ids = [c.call_id for c in msg.tool_calls]
            for c in msg.tool_calls:
                args_by_call_id[c.call_id] = dict(c.arguments)
                turn_by_call_id[c.call_id] = assistant_turn_idx

            req = resp_by_turn.get(assistant_turn_idx)
            if req is None and assistant_turn_idx - 1 < len(resp_records):
                req = resp_records[assistant_turn_idx - 1]
            ts_ev = (
                turn_start_events[assistant_turn_idx - 1]
                if assistant_turn_idx - 1 < len(turn_start_events)
                else None
            )
            if ts_ev is not None:
                last_rev = ts_ev.rev
                last_ts = ts_ev.timestamp_utc
            ts = str((req or {}).get("recorded_at") or last_ts)
            last_ts = ts
            dur = (
                float(req["duration_seconds"])
                if req and isinstance(req.get("duration_seconds"), (int, float))
                else None
            )
            raw_reasoning_tok = (req or {}).get("reasoning_output_tokens")
            reasoning_tok = (
                int(raw_reasoning_tok)
                if isinstance(raw_reasoning_tok, int) and not isinstance(raw_reasoning_tok, bool)
                else None
            )
            t_state, t_text, t_tokens, t_preview = _classify_fallback_thinking(
                call_ids,
                ws.provider_reasoning_history,
                ws.provider_thinking_blocks,
                ws.provider_thought_signatures,
                reasoning_tok,
            )
            usage_dict: dict[str, Any] | None = None
            if req is not None:
                usage_dict = {
                    k: req.get(k)
                    for k in (
                        "input_tokens",
                        "cached_input_tokens",
                        "output_tokens",
                        "reasoning_output_tokens",
                        "total_tokens",
                        "cost_usd",
                    )
                    if req.get(k) is not None
                } or None

            summary = ""
            if msg.content and msg.content.strip():
                summary = msg.content.strip().splitlines()[0][:120]
            elif msg.tool_calls:
                names = ", ".join(c.name for c in msg.tool_calls[:3])
                summary = f"Called {names}" + (
                    f" (+{len(msg.tool_calls) - 3})" if len(msg.tool_calls) > 3 else ""
                )
            else:
                summary = f"Model turn {assistant_turn_idx}"

            fallback_items.append(
                UIStreamItem(
                    item_id=f"fb:turn:{assistant_turn_idx}",
                    source="fallback_checkpoint",
                    timestamp_utc=ts,
                    stage=stage,
                    subsession_id=subsession_id,
                    turn=assistant_turn_idx,
                    rev=last_rev,
                    kind="model_turn",
                    summary=summary,
                    duration_seconds=dur,
                    assistant_text=msg.content,
                    thinking_state=t_state,
                    thinking_text=t_text,
                    thinking_tokens=t_tokens,
                    thinking_preview=t_preview,
                    tool_calls=[
                        {
                            "call_id": c.call_id,
                            "name": c.name,
                            "arguments": dict(c.arguments),
                        }
                        for c in msg.tool_calls
                    ],
                    usage=usage_dict,
                )
            )
        elif role == "tool" and msg.tool_call_id:
            cid = msg.tool_call_id
            tname = msg.name or "tool"
            te = tool_event_by_call_id.get(cid)
            ts = te.timestamp_utc if te is not None else last_ts
            rev = te.rev if te is not None else last_rev
            last_rev = rev
            ok = True
            result_val: Any = None
            error_val: dict[str, Any] | None = None
            truncated = False
            orig_bytes: int | None = None
            if isinstance(msg.content, str) and msg.content.strip():
                try:
                    parsed_tool = json.loads(msg.content)
                    if isinstance(parsed_tool, dict):
                        ok = bool(parsed_tool.get("ok", True))
                        raw_res = parsed_tool.get("result")
                        if raw_res is not None:
                            result_val, truncated, orig_bytes = cap_tool_result_payload(
                                tname, raw_res
                            )
                        raw_err = parsed_tool.get("error")
                        if isinstance(raw_err, dict):
                            error_val = raw_err
                except json.JSONDecodeError:
                    result_val = msg.content[:4096]
            fallback_items.append(
                UIStreamItem(
                    item_id=f"fb:tool:{cid}",
                    source="fallback_checkpoint",
                    timestamp_utc=ts,
                    stage=stage,
                    subsession_id=subsession_id,
                    turn=turn_by_call_id.get(cid, assistant_turn_idx),
                    rev=rev,
                    kind="tool_detail",
                    tool_name=tname,
                    summary=f"{tname} -> {'ok' if ok else 'error'}",
                    call_id=cid,
                    ok=ok,
                    arguments=args_by_call_id.get(cid),
                    result=result_val,
                    error=error_val,
                    truncated=truncated,
                    original_bytes=orig_bytes,
                )
            )
    return fallback_items


def hydrate_run_stream(
    run_dir: Path,
    cache: RunReplayCache,
    *,
    stage: HierarchicalStage = "single",
    subsession_id: str | None = None,
) -> tuple[list[UIStreamItem], CompositeCursor, bool]:
    """Hydrate the full ordered stream for a run, falling back cleanly when ``ui_trace.jsonl`` is absent.

    Returns ``(items, cursor, hydrated_from_fallback)``.
    """
    we_path = run_dir / "workspace_events.jsonl"
    ut_path = run_dir / "ui_trace.jsonl"
    rq_path = run_dir / "checkpoint.requests.jsonl"
    cp_path = resolve_stage_checkpoint_path(
        run_dir, stage=stage, subsession_id=subsession_id
    )

    we_rows, we_off = read_complete_jsonl_lines(we_path, 0)
    ut_rows, ut_off = read_complete_jsonl_lines(ut_path, 0)
    rq_rows, rq_off = read_complete_jsonl_lines(rq_path, 0)
    stamp = stat_checkpoint_file(cp_path)
    cursor = CompositeCursor(
        we=we_off, ut=ut_off, rq=rq_off, ck=(stamp[1] if stamp is not None else 0)
    )

    we_items: list[UIStreamItem] = []
    for _, raw in we_rows:
        item = workspace_event_dict_to_stream_item(raw)
        if _matches_scope(
            item.stage, item.subsession_id, target_stage=stage, target_subsession=subsession_id
        ):
            we_items.append(item)

    ut_items: list[UIStreamItem] = []
    for _, raw in ut_rows:
        try:
            item = ui_trace_dict_to_stream_item(raw)
        except Exception:
            continue
        if _matches_scope(
            item.stage, item.subsession_id, target_stage=stage, target_subsession=subsession_id
        ):
            ut_items.append(item)

    if ut_items:
        merged = _interleave_stream_items(we_items, ut_items)
        return merged, cursor, False

    # Fallback hydration from checkpoint.json + checkpoint.requests.jsonl
    cached = cache.get_or_load(cp_path)
    if cached is not None and cached.checkpoint.workspace_session is not None:
        rq_dicts = [row for _, row in rq_rows]
        fb_items = hydrate_fallback_stream_from_checkpoint(
            cached.checkpoint.workspace_session,
            rq_dicts,
            we_items,
            stage=stage,
            subsession_id=subsession_id,
        )
        merged = _interleave_stream_items(we_items, fb_items)
        return merged, cursor, True

    return we_items, cursor, False


def _interleave_stream_items(
    workspace_items: Sequence[UIStreamItem],
    trace_items: Sequence[UIStreamItem],
) -> list[UIStreamItem]:
    """Merge ``workspace_event`` items and ``model_turn``/``tool_detail`` items deterministically."""
    # Priority ensures natural order when timestamps tie:
    # session_started < turn_started < model_turn < tool_called < tool_detail < workspace_mutated < session_finalized
    kind_rank = {
        "session_started": 0,
        "human_intervention_injected": 1,
        "turn_started": 2,
        "provider_retry": 3,
        "model_turn": 4,
        "ask_linguist_waiting": 5,
        "tool_called": 6,
        "tool_detail": 7,
        "workspace_mutated": 8,
        "board_snapshot": 9,
        "compaction_triggered": 10,
        "compaction_prespill_paused": 11,
        "compaction_completed": 12,
        "session_paused": 13,
        "session_resumed": 14,
        "session_finalized": 15,
    }
    indexed: list[tuple[str, int, int, UIStreamItem]] = []
    for idx, item in enumerate(workspace_items):
        indexed.append((item.timestamp_utc, kind_rank.get(item.kind, 20), idx, item))
    offset = len(workspace_items)
    for idx, item in enumerate(trace_items):
        indexed.append(
            (item.timestamp_utc, kind_rank.get(item.kind, 20), offset + idx, item)
        )
    indexed.sort(key=lambda tup: (tup[0], tup[1], tup[2]))
    return [tup[3] for tup in indexed]


def find_latest_event_board(
    run_dir: Path,
    *,
    stage: HierarchicalStage = "single",
    subsession_id: str | None = None,
    rev: int | None = None,
) -> tuple[dict[str, Any] | None, int]:
    """Return the latest non-null ``WorkingBoard`` dict from ``workspace_events.jsonl`` and its rev."""
    events_path = run_dir / "workspace_events.jsonl"
    if not events_path.exists():
        return None, 0
    records, _ = read_complete_jsonl_lines(events_path, 0)
    latest_board: dict[str, Any] | None = None
    latest_rev = 0
    for _, raw in records:
        ev_stage, ev_sub = _extract_event_scope(raw.get("payload_excerpt"))
        if not _matches_scope(
            ev_stage, ev_sub, target_stage=stage, target_subsession=subsession_id
        ):
            continue
        raw_board = raw.get("board")
        if not isinstance(raw_board, Mapping):
            continue
        ev_rev = raw.get("rev")
        board_rev = (
            int(ev_rev)
            if isinstance(ev_rev, int) and not isinstance(ev_rev, bool)
            else int(raw_board.get("rev") or 0)
        )
        if rev is not None and board_rev != rev:
            continue
        latest_board = dict(raw_board)
        latest_rev = board_rev
    return latest_board, latest_rev


def build_working_board_from_checkpoint(
    ws_cp: WorkspaceSessionCheckpoint,
    *,
    rev: int | None = None,
    snapshots_by_rev: Mapping[int, WorkspaceSnapshot] | None = None,
) -> dict[str, Any]:
    """Synthesize a deterministic Two-Tier ``WorkingBoard`` dict from a checkpoint snapshot."""
    if rev is not None and snapshots_by_rev is not None and rev in snapshots_by_rev:
        snap = snapshots_by_rev[rev]
    else:
        snap = ws_cp.latest_snapshot
    wl = ws_cp.wordlist_input
    taxa_by_id = {t.taxon_id: t for t in wl.taxa}
    forms_by_id = {f.form_id: f for f in wl.forms}
    renderer = WorkingBoardRenderer()
    board = renderer.render(
        snap,
        dataset_id=ws_cp.dataset_id,
        taxa_by_id=taxa_by_id,
        total_concepts=len(wl.concept_ids),
        forms_by_id=forms_by_id,
        compaction_count=int(ws_cp.compaction_telemetry.total_compactions),
    )
    return board.model_dump(mode="json")


def load_latest_working_board(
    run_dir: Path,
    cache: RunReplayCache,
    *,
    run_id: str,
    stage: HierarchicalStage = "single",
    subsession_id: str | None = None,
    rev: int | None = None,
) -> WorkingBoardResponse:
    """Return the latest non-null ``WorkingBoard`` from events, or synthesize from checkpoint."""
    cp_path = resolve_stage_checkpoint_path(
        run_dir, stage=stage, subsession_id=subsession_id
    )
    cached = cache.get_or_load(cp_path) if cp_path.is_file() else None
    ws_cp = (
        cached.checkpoint.workspace_session
        if (cached is not None and cached.checkpoint.workspace_session is not None)
        else None
    )

    if rev is not None:
        if cached is not None and ws_cp is not None and rev in cached.snapshots_by_rev:
            board_dict = build_working_board_from_checkpoint(
                ws_cp, rev=rev, snapshots_by_rev=cached.snapshots_by_rev
            )
            return WorkingBoardResponse(
                run_id=run_id,
                stage=stage,
                subsession_id=subsession_id,
                rev=rev,
                source="synthesized_checkpoint",
                board=board_dict,
            )
        ev_board, ev_rev = find_latest_event_board(
            run_dir, stage=stage, subsession_id=subsession_id, rev=rev
        )
        if ev_board is not None:
            return WorkingBoardResponse(
                run_id=run_id,
                stage=stage,
                subsession_id=subsession_id,
                rev=ev_rev,
                source="workspace_event",
                board=ev_board,
            )
        raise KeyError(f"WorkingBoard for rev={rev} not available.")

    ev_board, ev_rev = find_latest_event_board(
        run_dir, stage=stage, subsession_id=subsession_id
    )
    cp_rev = ws_cp.latest_snapshot.rev if ws_cp is not None else None

    if ev_board is not None and (cp_rev is None or ev_rev >= cp_rev):
        return WorkingBoardResponse(
            run_id=run_id,
            stage=stage,
            subsession_id=subsession_id,
            rev=ev_rev,
            source="workspace_event",
            board=ev_board,
        )

    if ws_cp is not None:
        board_dict = build_working_board_from_checkpoint(ws_cp)
        return WorkingBoardResponse(
            run_id=run_id,
            stage=stage,
            subsession_id=subsession_id,
            rev=ws_cp.latest_snapshot.rev,
            source="synthesized_checkpoint",
            board=board_dict,
        )

    return WorkingBoardResponse(
        run_id=run_id,
        stage=stage,
        subsession_id=subsession_id,
        rev=0,
        source="none",
        board=None,
    )


__all__ = [
    "CachedCheckpointReplay",
    "CheckpointFileStamp",
    "CompositeCursor",
    "RunReplayCache",
    "build_working_board_from_checkpoint",
    "compute_revision_diff",
    "current_run_cursor",
    "find_latest_event_board",
    "find_session_started_board",
    "get_live_board_rev",
    "hydrate_fallback_stream_from_checkpoint",
    "hydrate_run_stream",
    "load_checkpoint_atomic",
    "load_latest_working_board",
    "load_snapshot_response",
    "read_complete_jsonl_lines",
    "resolve_stage_checkpoint_path",
    "stat_checkpoint_file",
    "synthesize_rev0_snapshot_from_board",
    "ui_trace_dict_to_stream_item",
    "workspace_event_dict_to_stream_item",
]
