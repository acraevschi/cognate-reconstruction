"""Thread- and async-safe turn-boundary pause & free-text message injection queue."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from cognate_reconstruction.schemas.common import NonEmptyStr, WorkbenchModel
from cognate_reconstruction.schemas.workspace import HumanInterventionMessage


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


class AskLinguistPrompt(WorkbenchModel):
    """Pending question emitted by ``ask_linguist`` awaiting a human linguist response."""

    question_category: Literal[
        "root_polarization_tie",
        "crossing_dialect_continuum",
        "ambiguous_orthography",
        "semantic_shift_direction",
        "contact_history",
    ]
    rationale: NonEmptyStr
    what_was_checked_already: NonEmptyStr
    candidate_options: tuple[NonEmptyStr, ...]
    question: NonEmptyStr


class AskLinguistAnswer(WorkbenchModel):
    """Structured human linguist answer returned to ``ask_linguist``."""

    text: NonEmptyStr
    selected_option_index: int | None = None
    timestamp_utc: NonEmptyStr


AskLinguistResponder = Callable[[AskLinguistPrompt], AskLinguistAnswer | str]


class InterventionQueueTimeoutError(TimeoutError):
    """Raised when waiting for a human linguist answer exceeds an explicit timeout."""


class InterventionQueue:
    """Thread- & async-safe turn-boundary steering queue polled by ``FamilySessionOrchestrator``.

    Supports:
    - Turn-boundary pause/resume (idling at zero token cost while paused),
    - Live or paused free-text message injection (``HumanInterventionMessage``),
    - Non-blocking ``drain_now()`` for post-tool & Mid-Compaction HITL Race Guard checks,
    - Optional ``<run_dir>/interventions_inbox.jsonl`` file-drop polling,
    - Coordinated ``[Q]`` save-checkpoint-and-exit signaling,
    - Interactive ``ask_linguist`` wait/answer handshake.
    """

    def __init__(
        self,
        *,
        inbox_path: str | Path | None = None,
        initial_paused: bool = False,
        initial_inbox_offset: int = 0,
        poll_interval_seconds: float = 0.02,
    ) -> None:
        if poll_interval_seconds <= 0:
            raise ValueError(
                f"poll_interval_seconds must be > 0, got {poll_interval_seconds!r}"
            )
        if initial_inbox_offset < 0:
            raise ValueError(
                f"initial_inbox_offset must be >= 0, got {initial_inbox_offset!r}"
            )
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._paused: bool = bool(initial_paused)
        self._stop_requested: bool = False
        self._pending: deque[HumanInterventionMessage] = deque()
        self._counter: int = 0
        self._seen_ids: set[str] = set()
        self._id_allocator: Callable[[], str] | None = None
        self._on_observe_id: Callable[[str], None] | None = None
        self._inbox_path: Path | None = (
            Path(inbox_path).expanduser() if inbox_path is not None else None
        )
        self._inbox_offset: int = int(initial_inbox_offset)
        self._poll_interval_seconds = float(poll_interval_seconds)

        # Coordinated focus-shift & ask_linguist channels for live UIs / tests.
        self._pending_focus_request: tuple[str, ...] | None = None
        self._pending_ask_prompt: AskLinguistPrompt | None = None
        self._ask_answers: deque[AskLinguistAnswer] = deque()

    @property
    def is_paused(self) -> bool:
        with self._lock:
            self._poll_inbox_file_locked()
            return self._paused

    @property
    def stop_requested(self) -> bool:
        with self._lock:
            self._poll_inbox_file_locked()
            return self._stop_requested

    @property
    def pending_count(self) -> int:
        with self._lock:
            self._poll_inbox_file_locked()
            return len(self._pending)

    @property
    def pending_ask_prompt(self) -> AskLinguistPrompt | None:
        with self._lock:
            return self._pending_ask_prompt

    @property
    def inbox_offset(self) -> int:
        """Current byte offset consumed from ``inbox_path`` (persisted across v4.0 checkpoints)."""
        with self._lock:
            return self._inbox_offset

    def set_inbox_offset(self, offset: int) -> None:
        """Restore persisted inbox byte offset (e.g. on v4.0 ``--resume``) to avoid replaying Run-1 lines."""
        if offset < 0:
            raise ValueError(f"inbox_offset must be >= 0, got {offset!r}")
        with self._lock:
            self._inbox_offset = int(offset)

    def bind_id_allocator(
        self,
        next_id_fn: Callable[[], str],
        *,
        on_observe_id: Callable[[str], None] | None = None,
        existing_ids: Sequence[str] = (),
    ) -> None:
        """Synchronize ``hitl*`` ID allocation and deduplication with ``FamilyWorkspace.id_allocator``."""
        with self._lock:
            self._id_allocator = next_id_fn
            self._on_observe_id = on_observe_id
            for eid in existing_ids:
                if eid:
                    self._observe_id_locked(str(eid), notify_external=True)
            for pending_msg in self._pending:
                self._observe_id_locked(
                    pending_msg.intervention_id, notify_external=True
                )

    def observe_id(self, intervention_id: str) -> None:
        """Record an externally allocated ``hitl*`` ID (e.g. from ``ask_linguist``) to prevent collisions."""
        if not intervention_id:
            return
        with self._lock:
            self._observe_id_locked(intervention_id, notify_external=False)

    def request_pause(self) -> None:
        """Request pause at the next turn boundary (idles at zero token cost)."""
        with self._cond:
            self._paused = True
            self._cond.notify_all()

    def resume(self) -> None:
        """Resume a paused session immediately."""
        with self._cond:
            self._paused = False
            self._cond.notify_all()

    def request_stop(self) -> None:
        """Request clean checkpoint-and-exit at the next turn boundary (waking any pause)."""
        with self._cond:
            self._stop_requested = True
            self._paused = False
            self._cond.notify_all()

    def request_focus_shift(self, node_ids: tuple[str, ...] | list[str]) -> None:
        """Queue an optional live UI WorkingBoard focus shift (1..4 node IDs)."""
        unique = tuple(dict.fromkeys(str(n).strip() for n in node_ids if str(n).strip()))
        if not (1 <= len(unique) <= 4):
            raise ValueError(f"Focus shift requires 1..4 node IDs, got {unique!r}")
        with self._cond:
            self._pending_focus_request = unique
            self._cond.notify_all()

    def consume_focus_shift(self) -> tuple[str, ...] | None:
        """Pop and return any pending focus-shift request."""
        with self._lock:
            req = self._pending_focus_request
            self._pending_focus_request = None
            return req

    def _next_id_locked(self) -> str:
        if self._id_allocator is not None:
            while True:
                candidate = self._id_allocator()
                if candidate not in self._seen_ids:
                    self._observe_id_locked(candidate, notify_external=False)
                    return candidate
        while True:
            self._counter += 1
            candidate = f"hitl{self._counter}"
            if candidate not in self._seen_ids:
                self._seen_ids.add(candidate)
                return candidate

    def _observe_id_locked(
        self,
        intervention_id: str,
        *,
        notify_external: bool = True,
    ) -> None:
        self._seen_ids.add(intervention_id)
        if intervention_id.startswith("hitl") and intervention_id[4:].isdigit():
            self._counter = max(self._counter, int(intervention_id[4:]))
        if notify_external and self._on_observe_id is not None:
            self._on_observe_id(intervention_id)

    def enqueue_message(self, msg: HumanInterventionMessage) -> HumanInterventionMessage:
        """Enqueue a typed ``HumanInterventionMessage`` for turn-boundary delivery."""
        validated = HumanInterventionMessage.model_validate(msg)
        with self._cond:
            self._observe_id_locked(validated.intervention_id)
            self._pending.append(validated)
            self._cond.notify_all()
        return validated

    def enqueue_text(
        self,
        text: str,
        *,
        source: Literal["cli_live", "web_ui", "file_drop", "ask_linguist"] = "cli_live",
        intervention_id: str | None = None,
        pause_after_delivery: bool = False,
        timestamp_utc: str | None = None,
    ) -> HumanInterventionMessage:
        """Create and enqueue a ``HumanInterventionMessage`` from raw free text."""
        with self._cond:
            if intervention_id is not None:
                resolved_id = intervention_id
                self._observe_id_locked(resolved_id)
            else:
                resolved_id = self._next_id_locked()
            msg = HumanInterventionMessage(
                intervention_id=resolved_id,
                timestamp_utc=timestamp_utc or _utc_now_iso(),
                source=source,
                text=text,
                pause_after_delivery=pause_after_delivery,
            )
            self._pending.append(msg)
            self._cond.notify_all()
            return msg

    def _poll_inbox_file_locked(self) -> None:
        if self._inbox_path is None or not self._inbox_path.exists():
            return
        try:
            file_size = self._inbox_path.stat().st_size
        except OSError:
            return
        if file_size < self._inbox_offset:
            # File was truncated or rotated; restart from offset 0.
            self._inbox_offset = 0
        if file_size == self._inbox_offset:
            return
        try:
            with self._inbox_path.open("rb") as handle:
                handle.seek(self._inbox_offset)
                raw_chunk = handle.read()
                self._inbox_offset = handle.tell()
        except OSError:
            return
        decoded = raw_chunk.decode("utf-8", errors="replace")
        for raw_line in decoded.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            self._ingest_inbox_line_locked(line)

    def _ingest_inbox_line_locked(self, line: str) -> None:
        try:
            parsed: Any = json.loads(line)
        except json.JSONDecodeError:
            # Plain-text drop line -> file_drop intervention.
            self.enqueue_text(line, source="file_drop")
            return
        if not isinstance(parsed, dict):
            self.enqueue_text(str(parsed), source="file_drop")
            return

        action = parsed.get("action")
        if action == "pause":
            self._paused = True
            return
        if action == "resume":
            self._paused = False
            return
        if action == "stop":
            self._stop_requested = True
            self._paused = False
            return
        if action == "ask_linguist_answer" and isinstance(parsed.get("text"), str):
            raw_idx = parsed.get("selected_option_index")
            idx = int(raw_idx) if isinstance(raw_idx, int) and not isinstance(raw_idx, bool) else None
            self._ask_answers.append(
                AskLinguistAnswer(
                    text=parsed["text"],
                    selected_option_index=idx,
                    timestamp_utc=str(parsed.get("timestamp_utc") or _utc_now_iso()),
                )
            )
            return

        if "intervention_id" in parsed and "timestamp_utc" in parsed and "text" in parsed:
            msg = HumanInterventionMessage.model_validate(parsed)
            if msg.intervention_id in self._seen_ids:
                return
            self._observe_id_locked(msg.intervention_id)
            self._pending.append(msg)
            return

        text = parsed.get("text") or parsed.get("message")
        if isinstance(text, str) and text.strip():
            explicit_id = (
                str(parsed["intervention_id"]).strip()
                if isinstance(parsed.get("intervention_id"), str)
                and parsed["intervention_id"].strip()
                else None
            )
            if explicit_id is not None and explicit_id in self._seen_ids:
                return
            pause_after = bool(parsed.get("pause_after_delivery", False))
            source = parsed.get("source", "file_drop")
            if source not in ("cli_live", "web_ui", "file_drop", "ask_linguist"):
                source = "file_drop"
            self.enqueue_text(
                text,
                source=source,
                intervention_id=explicit_id,
                pause_after_delivery=pause_after,
                timestamp_utc=(
                    str(parsed["timestamp_utc"])
                    if isinstance(parsed.get("timestamp_utc"), str)
                    and parsed["timestamp_utc"].strip()
                    else None
                ),
            )
            if parsed.get("pause") is True:
                self._paused = True
            elif parsed.get("resume") is True:
                self._paused = False

    def drain_now(self) -> list[HumanInterventionMessage]:
        """Non-blocking synchronous drain (used by Mid-Compaction HITL Race Guard & post-tool checks)."""
        with self._lock:
            self._poll_inbox_file_locked()
            drained = list(self._pending)
            self._pending.clear()
            if any(msg.pause_after_delivery for msg in drained):
                self._paused = True
            return drained

    def wait_if_paused_sync(
        self,
        *,
        on_pause: Callable[[], None] | None = None,
        on_resume: Callable[[], None] | None = None,
        poll_interval_seconds: float | None = None,
    ) -> bool:
        """Block synchronously at zero token cost while paused; returns True if a pause occurred."""
        interval = poll_interval_seconds or self._poll_interval_seconds
        entered_pause = False
        with self._cond:
            self._poll_inbox_file_locked()
            if self._paused and not self._stop_requested:
                entered_pause = True
        if entered_pause and on_pause is not None:
            on_pause()
        if entered_pause:
            with self._cond:
                while self._paused and not self._stop_requested:
                    self._cond.wait(timeout=interval)
                    self._poll_inbox_file_locked()
            if on_resume is not None:
                on_resume()
        return entered_pause

    def wait_if_paused_and_drain_sync(
        self,
        *,
        on_pause: Callable[[], None] | None = None,
        on_resume: Callable[[], None] | None = None,
        poll_interval_seconds: float | None = None,
    ) -> list[HumanInterventionMessage]:
        """Synchronous turn-boundary pause check followed by FIFO message drain."""
        self.wait_if_paused_sync(
            on_pause=on_pause,
            on_resume=on_resume,
            poll_interval_seconds=poll_interval_seconds,
        )
        return self.drain_now()

    async def wait_if_paused_and_drain(
        self,
        *,
        on_pause: Callable[[], None] | None = None,
        on_resume: Callable[[], None] | None = None,
        poll_interval_seconds: float | None = None,
    ) -> list[HumanInterventionMessage]:
        """Async turn-boundary pause check followed by FIFO message drain (never blocks event loop)."""
        interval = poll_interval_seconds or self._poll_interval_seconds
        entered_pause = False
        with self._lock:
            self._poll_inbox_file_locked()
            if self._paused and not self._stop_requested:
                entered_pause = True
        if entered_pause and on_pause is not None:
            on_pause()
        if entered_pause:
            while True:
                with self._lock:
                    self._poll_inbox_file_locked()
                    if not self._paused or self._stop_requested:
                        break
                await asyncio.sleep(interval)
            if on_resume is not None:
                on_resume()
        return self.drain_now()

    def submit_ask_linguist_answer(
        self,
        text: str,
        *,
        selected_option_index: int | None = None,
        timestamp_utc: str | None = None,
    ) -> AskLinguistAnswer:
        """Deliver a human linguist answer for an active ``ask_linguist`` prompt."""
        answer = AskLinguistAnswer(
            text=text,
            selected_option_index=selected_option_index,
            timestamp_utc=timestamp_utc or _utc_now_iso(),
        )
        with self._cond:
            self._ask_answers.append(answer)
            self._cond.notify_all()
        return answer

    def wait_for_ask_linguist_answer(
        self,
        prompt: AskLinguistPrompt,
        *,
        timeout_seconds: float | None = None,
        poll_interval_seconds: float | None = None,
    ) -> AskLinguistAnswer:
        """Wait synchronously until a human answer arrives via API or file-drop inbox."""
        interval = poll_interval_seconds or self._poll_interval_seconds
        deadline = (
            time.monotonic() + timeout_seconds if timeout_seconds is not None else None
        )
        with self._cond:
            self._pending_ask_prompt = prompt
            try:
                while True:
                    self._poll_inbox_file_locked()
                    if self._ask_answers:
                        return self._ask_answers.popleft()
                    if self._stop_requested:
                        raise InterventionQueueTimeoutError(
                            "Session stop requested while waiting for ask_linguist answer."
                        )
                    if deadline is not None:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise InterventionQueueTimeoutError(
                                "Timed out waiting for human linguist answer to ask_linguist."
                            )
                        wait_time = min(interval, remaining)
                    else:
                        wait_time = interval
                    self._cond.wait(timeout=wait_time)
            finally:
                self._pending_ask_prompt = None


__all__ = [
    "AskLinguistAnswer",
    "AskLinguistPrompt",
    "AskLinguistResponder",
    "InterventionQueue",
    "InterventionQueueTimeoutError",
]
