"""Thread- and async-safe WorkspaceEventBus, JSONL persistence, and SSE formatting."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from cognate_reconstruction.schemas.workspace import WorkingBoard, WorkspaceEvent

WORKSPACE_EVENT_KINDS: tuple[str, ...] = (
    "session_started",
    "turn_started",
    "tool_called",
    "workspace_mutated",
    "board_snapshot",
    "provider_retry",
    "compaction_triggered",
    "compaction_prespill_paused",
    "compaction_completed",
    "session_paused",
    "human_intervention_injected",
    "ask_linguist_waiting",
    "session_resumed",
    "session_finalized",
)

EventSubscriber = Callable[[WorkspaceEvent], None]


def format_sse_event(event: WorkspaceEvent) -> str:
    """Format one ``WorkspaceEvent`` as an RFC-compliant Server-Sent Events frame."""
    payload = event.model_dump_json()
    return f"id: {event.event_id}\nevent: {event.kind}\ndata: {payload}\n\n"


def load_events_jsonl(path: str | Path) -> tuple[WorkspaceEvent, ...]:
    """Load persisted ``WorkspaceEvent`` records from a JSONL stream file."""
    file_path = Path(path).expanduser()
    if not file_path.exists():
        return ()
    loaded: list[WorkspaceEvent] = []
    with file_path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            loaded.append(WorkspaceEvent.model_validate_json(line))
    return tuple(loaded)


class WorkspaceEventBus:
    """Thread- & async-safe event bus for live CLI dashboards, Web UI SSE, and JSONL logs.

    Instances are directly callable as ``EventListener`` callbacks so they can be
    registered onto ``FamilyWorkspace.add_event_listener(bus)``.
    """

    def __init__(
        self,
        *,
        jsonl_path: str | Path | None = None,
        max_history: int | None = None,
        on_subscriber_error: Callable[[Exception, WorkspaceEvent], None] | None = None,
    ) -> None:
        if max_history is not None and max_history < 1:
            raise ValueError(f"max_history must be >= 1 when set, got {max_history!r}")
        self._lock = threading.RLock()
        self._jsonl_path: Path | None = (
            Path(jsonl_path).expanduser() if jsonl_path is not None else None
        )
        self._max_history = max_history
        self._on_subscriber_error = on_subscriber_error
        self._history: list[WorkspaceEvent] = []
        self._latest_board: WorkingBoard | None = None
        self._max_event_id: int = 0
        self._subscribers: list[EventSubscriber] = []
        self._async_subscribers: list[
            tuple[asyncio.AbstractEventLoop, asyncio.Queue[WorkspaceEvent]]
        ] = []
        if self._jsonl_path is not None and self._jsonl_path.exists():
            for existing_ev in load_events_jsonl(self._jsonl_path):
                if existing_ev.event_id > self._max_event_id:
                    self._max_event_id = existing_ev.event_id
                if existing_ev.board is not None:
                    self._latest_board = existing_ev.board

    @property
    def max_event_id(self) -> int:
        """Highest ``event_id`` seen in memory or persisted in ``jsonl_path``."""
        with self._lock:
            return self._max_event_id

    @property
    def jsonl_path(self) -> Path | None:
        return self._jsonl_path

    @property
    def latest_event(self) -> WorkspaceEvent | None:
        with self._lock:
            return self._history[-1] if self._history else None

    @property
    def latest_board(self) -> WorkingBoard | None:
        with self._lock:
            return self._latest_board

    def events(self) -> tuple[WorkspaceEvent, ...]:
        """Return a snapshot of all retained ``WorkspaceEvent`` instances in order."""
        with self._lock:
            return tuple(self._history)

    def events_since(self, last_event_id: int) -> tuple[WorkspaceEvent, ...]:
        """Return retained events with ``event_id > last_event_id``."""
        with self._lock:
            return tuple(ev for ev in self._history if ev.event_id > last_event_id)

    def iter_sse_history(self, *, since_event_id: int = 0) -> tuple[str, ...]:
        """Render retained events after ``since_event_id`` as SSE frames."""
        return tuple(
            format_sse_event(ev) for ev in self.events_since(since_event_id)
        )

    def subscribe(self, callback: EventSubscriber) -> Callable[[], None]:
        """Register a synchronous subscriber callback; returns an unsubscribe callable."""
        with self._lock:
            if callback not in self._subscribers:
                self._subscribers.append(callback)

        def _unsubscribe() -> None:
            self.unsubscribe(callback)

        return _unsubscribe

    def unsubscribe(self, callback: EventSubscriber) -> None:
        """Remove a previously registered synchronous subscriber callback."""
        with self._lock:
            try:
                self._subscribers.remove(callback)
            except ValueError:
                pass

    def subscribe_async(
        self,
        *,
        loop: asyncio.AbstractEventLoop | None = None,
        maxsize: int = 0,
    ) -> tuple[asyncio.Queue[WorkspaceEvent], Callable[[], None]]:
        """Register an ``asyncio.Queue`` receiving events thread-safely for SSE/Web UI."""
        target_loop = loop or asyncio.get_running_loop()
        queue: asyncio.Queue[WorkspaceEvent] = asyncio.Queue(maxsize=maxsize)
        entry = (target_loop, queue)
        with self._lock:
            self._async_subscribers.append(entry)

        def _unsubscribe() -> None:
            with self._lock:
                try:
                    self._async_subscribers.remove(entry)
                except ValueError:
                    pass

        return queue, _unsubscribe

    def publish(self, event: WorkspaceEvent) -> WorkspaceEvent:
        """Persist (if configured), record, and fan out one ``WorkspaceEvent``."""
        with self._lock:
            self._history.append(event)
            if event.event_id > self._max_event_id:
                self._max_event_id = event.event_id
            if self._max_history is not None and len(self._history) > self._max_history:
                del self._history[: len(self._history) - self._max_history]
            if event.board is not None:
                self._latest_board = event.board
            if self._jsonl_path is not None:
                self._jsonl_path.parent.mkdir(parents=True, exist_ok=True)
                with self._jsonl_path.open("a", encoding="utf-8") as handle:
                    handle.write(event.model_dump_json() + "\n")
                    handle.flush()
            sync_subs = tuple(self._subscribers)
            async_subs = tuple(self._async_subscribers)

        for callback in sync_subs:
            try:
                callback(event)
            except Exception as error:
                if self._on_subscriber_error is not None:
                    self._on_subscriber_error(error, event)

        for loop, queue in async_subs:
            if loop.is_closed():
                continue

            def _put(q: asyncio.Queue[WorkspaceEvent] = queue, ev: WorkspaceEvent = event) -> None:
                try:
                    q.put_nowait(ev)
                except asyncio.QueueFull:
                    pass

            try:
                loop.call_soon_threadsafe(_put)
            except RuntimeError:
                pass

        return event

    def publish_scoped(
        self,
        event: WorkspaceEvent,
        *,
        stage: str,
        subsession_id: str | None = None,
    ) -> WorkspaceEvent:
        """Stamp ``stage``/``subsession_id`` into ``payload_excerpt`` and publish with a unique ``event_id``.

        Preserves ``WorkspaceEvent(extra="forbid")`` compatibility by never adding
        top-level schema fields. Thread-safe for parallel Stage-2 sub-sessions.
        """
        with self._lock:
            next_id = self._max_event_id + 1
            excerpt = dict(event.payload_excerpt)
            excerpt["stage"] = stage
            excerpt["subsession_id"] = subsession_id
            stamped = event.model_copy(
                update={
                    "event_id": next_id,
                    "payload_excerpt": excerpt,
                }
            )
            return self.publish(stamped)

    def scoped_listener(
        self,
        *,
        stage: str,
        subsession_id: str | None = None,
        extra_listener: EventSubscriber | None = None,
    ) -> EventSubscriber:
        """Return a thread-safe listener that stamps ``stage``/``subsession_id`` into ``payload_excerpt``."""

        def _listener(event: WorkspaceEvent) -> None:
            stamped = self.publish_scoped(
                event,
                stage=stage,
                subsession_id=subsession_id,
            )
            if extra_listener is not None:
                try:
                    extra_listener(stamped)
                except Exception as error:
                    if self._on_subscriber_error is not None:
                        self._on_subscriber_error(error, stamped)

        return _listener

    def __call__(self, event: WorkspaceEvent) -> None:
        """``EventListener`` protocol adapter delegating directly to :meth:`publish`."""
        self.publish(event)


__all__ = [
    "EventSubscriber",
    "WORKSPACE_EVENT_KINDS",
    "WorkspaceEvent",
    "WorkspaceEventBus",
    "format_sse_event",
    "load_events_jsonl",
]
