"""Opt-in non-throwing ``ui_trace.jsonl`` telemetry sidecar for the Web UI workbench.

Design invariants (§7.3 of ui_specification.md):
- Strictly opt-in (enabled only when ``--ui-trace`` is passed; OFF by default for CLI sweeps).
- Every file I/O operation is wrapped in non-throwing ``try/except``; errors log once and
  NEVER crash or disturb the running orchestrator.
- Read-only tool ``result`` payloads are strictly capped at ``<= 32 KB`` serialized UTF-8
  JSON with ``truncated=True`` and ``original_bytes`` recorded.
- Thread-safe across concurrent Stage-2 hierarchical sub-sessions via shared state and
  ``.scoped(stage=..., subsession_id=...)`` lightweight views.
"""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from cognate_reconstruction.agent.compaction import is_mutating_tool
from cognate_reconstruction.ui.schemas import (
    HierarchicalStage,
    ThinkingState,
    UITraceRecord,
)

logger = logging.getLogger(__name__)

MAX_READONLY_RESULT_BYTES = 32 * 1024
THINKING_PREVIEW_MAX_CHARS = 160


def _utc_now_iso() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat()
        .replace("+00:00", "Z")
    )


def make_thinking_preview(
    thinking_text: str | None,
    *,
    max_chars: int = THINKING_PREVIEW_MAX_CHARS,
) -> str | None:
    """Return a clean single-line truncated preview of visible thinking text."""
    if not isinstance(thinking_text, str):
        return None
    for raw_line in thinking_text.splitlines():
        cleaned = " ".join(raw_line.strip().split())
        if cleaned:
            if len(cleaned) <= max_chars:
                return cleaned
            return cleaned[: max(1, max_chars - 1)].rstrip() + "…"
    return None


def _truncate_utf8_prefix(text: str, max_bytes: int) -> str:
    """Return the longest prefix of ``text`` whose UTF-8 encoding fits in ``max_bytes``."""
    if max_bytes <= 0:
        return ""
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    return encoded[:max_bytes].decode("utf-8", errors="ignore")


def cap_tool_result_payload(
    tool_name: str,
    result: Any,
    *,
    max_bytes: int = MAX_READONLY_RESULT_BYTES,
) -> tuple[Any, bool, int]:
    """Normalize and cap read-only tool ``result`` payloads strictly at ``<= max_bytes``.

    Returns ``(normalized_result, truncated, original_bytes)``.
    Mutating tools preserve their compact structured result unclipped.
    """
    serialized = json.dumps(result, ensure_ascii=False, default=str)
    orig_bytes = len(serialized.encode("utf-8"))
    if is_mutating_tool(tool_name) or orig_bytes <= max_bytes:
        return json.loads(serialized), False, orig_bytes

    # Build a strictly <= max_bytes JSON object preserving a readable prefix preview.
    # Start with conservative budget accounting for JSON escaping overhead.
    envelope_overhead = len(
        json.dumps(
            {
                "_truncated": True,
                "_original_bytes": orig_bytes,
                "preview": "",
            },
            ensure_ascii=False,
        ).encode("utf-8")
    )
    budget = max(0, max_bytes - envelope_overhead)
    # Binary search on character count so escaped UTF-8 JSON never exceeds max_bytes.
    lo = 0
    hi = min(len(serialized), budget)
    best_preview = ""
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = serialized[:mid]
        wrapped = {
            "_truncated": True,
            "_original_bytes": orig_bytes,
            "preview": candidate,
        }
        size = len(json.dumps(wrapped, ensure_ascii=False).encode("utf-8"))
        if size <= max_bytes:
            best_preview = candidate
            lo = mid + 1
        else:
            hi = mid - 1
    capped = {
        "_truncated": True,
        "_original_bytes": orig_bytes,
        "preview": best_preview,
    }
    return capped, True, orig_bytes


def _scan_max_trace_id(path: Path) -> int:
    """Best-effort scan of an existing ``ui_trace.jsonl`` to continue monotonic IDs on resume."""
    max_id = 0
    try:
        if not path.exists():
            return 0
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            for raw_line in handle:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    parsed = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(parsed, dict):
                    tid = parsed.get("trace_id")
                    if isinstance(tid, int) and not isinstance(tid, bool) and tid > max_id:
                        max_id = tid
    except Exception:
        return max_id
    return max_id


@dataclass
class _SharedTraceState:
    path: Path
    lock: threading.RLock = field(default_factory=threading.RLock)
    next_trace_id: int = 1
    logged_failure: bool = False


class UITraceWriter:
    """Thread-safe, non-throwing JSONL telemetry writer for ``ui_trace.jsonl``."""

    def __init__(
        self,
        path: str | Path,
        *,
        stage: HierarchicalStage = "single",
        subsession_id: str | None = None,
        max_readonly_result_bytes: int = MAX_READONLY_RESULT_BYTES,
        _shared_state: _SharedTraceState | None = None,
    ) -> None:
        resolved = Path(path).expanduser()
        if _shared_state is not None:
            self._state = _shared_state
        else:
            start_id = _scan_max_trace_id(resolved) + 1
            self._state = _SharedTraceState(path=resolved, next_trace_id=start_id)
        self.stage: HierarchicalStage = stage
        self.subsession_id: str | None = subsession_id
        self.max_readonly_result_bytes: int = int(max_readonly_result_bytes)

    @property
    def path(self) -> Path:
        return self._state.path

    def scoped(
        self,
        *,
        stage: HierarchicalStage,
        subsession_id: str | None = None,
    ) -> UITraceWriter:
        """Return a subsession-scoped view sharing lock, file path, and monotonic trace IDs."""
        return UITraceWriter(
            self._state.path,
            stage=stage,
            subsession_id=subsession_id,
            max_readonly_result_bytes=self.max_readonly_result_bytes,
            _shared_state=self._state,
        )

    def _append_record(self, payload_fields: dict[str, Any]) -> UITraceRecord | None:
        try:
            with self._state.lock:
                trace_id = self._state.next_trace_id
                self._state.next_trace_id += 1
                record = UITraceRecord(
                    trace_id=trace_id,
                    timestamp_utc=_utc_now_iso(),
                    stage=self.stage,
                    subsession_id=self.subsession_id,
                    **payload_fields,
                )
                line = record.model_dump_json() + "\n"
                self._state.path.parent.mkdir(parents=True, exist_ok=True)
                with self._state.path.open("a", encoding="utf-8") as handle:
                    handle.write(line)
                    handle.flush()
                return record
        except Exception as exc:
            with self._state.lock:
                if not self._state.logged_failure:
                    self._state.logged_failure = True
                    logger.warning(
                        "ui_trace.jsonl write failed (suppressing further telemetry errors): %s",
                        exc,
                    )
            return None

    def write_model_turn(
        self,
        *,
        turn: int,
        rev: int,
        model_id: str | None = None,
        provider_id: str | None = None,
        finish_reason: str | None = None,
        duration_seconds: float | None = None,
        assistant_text: str | None = None,
        thinking_state: ThinkingState = "none",
        thinking_text: str | None = None,
        thinking_tokens: int | None = None,
        tool_calls: Sequence[Mapping[str, Any]] = (),
        usage: Mapping[str, Any] | None = None,
    ) -> UITraceRecord | None:
        """Record one completed LLM turn (text, 3-state thinking metadata, tool calls, usage)."""
        try:
            normalized_calls = [
                json.loads(json.dumps(dict(tc), ensure_ascii=False, default=str))
                for tc in tool_calls
            ]
            normalized_usage = (
                json.loads(json.dumps(dict(usage), ensure_ascii=False, default=str))
                if usage is not None
                else None
            )
            preview = (
                make_thinking_preview(thinking_text)
                if thinking_state == "visible"
                else None
            )
            return self._append_record(
                {
                    "turn": max(0, int(turn)),
                    "rev": max(0, int(rev)),
                    "kind": "model_turn",
                    "model_id": model_id,
                    "provider_id": provider_id,
                    "finish_reason": finish_reason,
                    "duration_seconds": (
                        round(float(duration_seconds), 4)
                        if duration_seconds is not None
                        else None
                    ),
                    "assistant_text": assistant_text,
                    "thinking_state": thinking_state,
                    "thinking_text": thinking_text if thinking_state == "visible" else None,
                    "thinking_tokens": thinking_tokens,
                    "thinking_preview": preview,
                    "tool_calls": normalized_calls,
                    "usage": normalized_usage,
                }
            )
        except Exception as exc:
            with self._state.lock:
                if not self._state.logged_failure:
                    self._state.logged_failure = True
                    logger.warning(
                        "ui_trace.jsonl model_turn serialization failed: %s",
                        exc,
                    )
            return None

    def write_tool_detail(
        self,
        *,
        turn: int,
        rev: int,
        call_id: str,
        tool_name: str,
        ok: bool,
        arguments: Mapping[str, Any] | None = None,
        result: Any = None,
        error: Mapping[str, Any] | None = None,
        duration_seconds: float | None = None,
    ) -> UITraceRecord | None:
        """Record one executed tool call detail with <=32 KB capping on read-only results."""
        try:
            normalized_args = (
                json.loads(json.dumps(dict(arguments), ensure_ascii=False, default=str))
                if arguments is not None
                else None
            )
            normalized_error = (
                json.loads(json.dumps(dict(error), ensure_ascii=False, default=str))
                if error is not None
                else None
            )
            capped_result, truncated, orig_bytes = (
                cap_tool_result_payload(
                    tool_name,
                    result,
                    max_bytes=self.max_readonly_result_bytes,
                )
                if result is not None
                else (None, False, 0)
            )
            return self._append_record(
                {
                    "turn": max(0, int(turn)),
                    "rev": max(0, int(rev)),
                    "kind": "tool_detail",
                    "call_id": call_id,
                    "tool_name": tool_name,
                    "ok": bool(ok),
                    "arguments": normalized_args,
                    "result": capped_result,
                    "error": normalized_error,
                    "truncated": truncated,
                    "original_bytes": orig_bytes if result is not None else None,
                    "duration_seconds": (
                        round(float(duration_seconds), 4)
                        if duration_seconds is not None
                        else None
                    ),
                }
            )
        except Exception as exc:
            with self._state.lock:
                if not self._state.logged_failure:
                    self._state.logged_failure = True
                    logger.warning(
                        "ui_trace.jsonl tool_detail serialization failed: %s",
                        exc,
                    )
            return None


def load_ui_trace_jsonl(path: str | Path) -> tuple[UITraceRecord, ...]:
    """Load persisted ``UITraceRecord`` lines from ``ui_trace.jsonl`` (tolerating torn EOF)."""
    file_path = Path(path).expanduser()
    if not file_path.exists():
        return ()
    records: list[UITraceRecord] = []
    with file_path.open("r", encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            try:
                records.append(UITraceRecord.model_validate_json(line))
            except Exception:
                continue
    return tuple(records)


__all__ = [
    "MAX_READONLY_RESULT_BYTES",
    "THINKING_PREVIEW_MAX_CHARS",
    "UITraceRecord",
    "UITraceWriter",
    "cap_tool_result_payload",
    "load_ui_trace_jsonl",
    "make_thinking_preview",
]
