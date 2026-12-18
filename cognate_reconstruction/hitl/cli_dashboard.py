"""Zero-extra-dependency split-pane CLI Live Board & HITL steering dashboard."""

from __future__ import annotations

import shutil
import sys
import threading
from collections.abc import Callable, Sequence
from typing import TextIO

from cognate_reconstruction.hitl.events import WorkspaceEvent, WorkspaceEventBus
from cognate_reconstruction.hitl.intervention import InterventionQueue
from cognate_reconstruction.schemas.workspace import WorkingBoard

_ANSI_RESET = "\x1b[0m"
_ANSI_BOLD = "\x1b[1m"
_ANSI_DIM = "\x1b[2m"
_ANSI_CYAN = "\x1b[36m"
_ANSI_GREEN = "\x1b[32m"
_ANSI_YELLOW = "\x1b[33m"
_ANSI_RED = "\x1b[31m"
_ANSI_MAGENTA = "\x1b[35m"
_ANSI_CLEAR_HOME = "\x1b[2J\x1b[H"


def _fmt_k(tokens: int) -> str:
    if tokens >= 1_000:
        val = tokens / 1000.0
        return f"{val:.1f}k" if (tokens % 1000) else f"{tokens // 1000}k"
    return str(tokens)


def format_context_meter(
    board: WorkingBoard,
    *,
    bar_width: int = 24,
) -> str:
    """Render compact context usage bar showing Soft / Reserve / Ceiling watermarks."""
    used = max(0, int(board.context_tokens_used))
    ceiling = max(1, int(board.context_ceiling_tokens))
    soft = int(board.soft_compaction_watermark_tokens)
    reserve = int(board.hard_reserve_watermark_tokens)

    ratio = min(1.0, used / float(ceiling))
    filled = int(round(ratio * bar_width))
    bar = "#" * filled + "-" * (bar_width - filled)
    if used >= ceiling:
        zone = "CEILING"
    elif used >= reserve:
        zone = "RESERVE"
    elif used >= soft:
        zone = "SOFT"
    else:
        zone = "OK"
    return (
        f"Context [{bar}] {_fmt_k(used)}/{_fmt_k(ceiling)} ({zone} | "
        f"Soft {_fmt_k(soft)} / Reserve {_fmt_k(reserve)} / C {_fmt_k(ceiling)} | "
        f"compactions={board.compaction_count})"
    )


def _wrap_line(text: str, width: int) -> list[str]:
    clean = " ".join(text.splitlines()).strip()
    if width <= 4:
        return [clean[: max(1, width)]]
    if len(clean) <= width:
        return [clean]
    out: list[str] = []
    remaining = clean
    while len(remaining) > width:
        split_at = remaining.rfind(" ", 0, width + 1)
        if split_at <= 0:
            split_at = width
        out.append(remaining[:split_at].rstrip())
        remaining = remaining[split_at:].lstrip()
    if remaining:
        out.append(remaining)
    return out


def _pad_cell(text: str, width: int) -> str:
    if len(text) > width:
        if width <= 1:
            return text[:width]
        return text[: width - 1] + "…"
    return text + (" " * (width - len(text)))


def _build_left_pane_lines(board: WorkingBoard | None, width: int) -> list[str]:
    lines: list[str] = []
    if board is None:
        lines.append("Waiting for initial WorkingBoard snapshot...")
        return lines

    lines.append(f"TIER A — GLOBAL FAMILY MAP (rev={board.rev}, tok~{board.board_token_estimate}/3500)")
    lines.extend(_wrap_line(f"Tree: {board.topology_ascii}", width))
    if board.polytomy_nodes:
        lines.extend(_wrap_line(f"Polytomies: {', '.join(board.polytomy_nodes)}", width))
    lines.extend(_wrap_line(format_context_meter(board, bar_width=max(12, min(22, width - 48))), width))
    lines.append(
        f"Archived clades: {board.total_archived_clades} | Unresolved donors (?): {board.total_unresolved_donors}"
    )
    lines.append("Node Rollups:")
    for rollup in board.node_rollups:
        badge = f" {rollup.epistemic_badge}" if rollup.epistemic_badge else f" [{rollup.origin}]"
        fit_str = f" fit={rollup.forward_fit_pct:.0f}%" if rollup.forward_fit_pct is not None else ""
        proto_str = (
            f" proto={rollup.proto_draft_count}/{rollup.proto_target_count}({rollup.proto_status})"
            if rollup.proto_status != "leaf"
            else ""
        )
        loan_str = (
            f" loans={rollup.quarantined_loan_count}(?={rollup.unresolved_donor_count})"
            if rollup.quarantined_loan_count
            else ""
        )
        shift_str = f" shifts={rollup.semantic_shift_count}" if rollup.semantic_shift_count else ""
        rep_str = f" rep={rollup.repair_count}" if rollup.repair_count else ""
        row = (
            f"  {rollup.node_id}{badge}: r={rollup.rule_count}"
            f"{proto_str}{fit_str}{loan_str}{shift_str}{rep_str}"
        )
        lines.extend(_wrap_line(row, width))

    lines.append("-" * max(4, width))
    lines.append(
        f"TIER B — ACTIVE FOCUS LENS ({', '.join(board.active_focus_node_ids)})"
    )
    if board.focused_branch_rules:
        lines.append("Branch Rules:")
        for edge, rules in sorted(board.focused_branch_rules.items()):
            rendered_rules = "; ".join(rules) if rules else "(identity)"
            lines.extend(_wrap_line(f"  {edge}: {rendered_rules}", width))
    else:
        lines.append("Branch Rules: (none in focus)")

    if board.focused_open_borrowings_and_shifts:
        lines.append("Open Loans & Shifts:")
        for item in board.focused_open_borrowings_and_shifts:
            lines.extend(_wrap_line(f"  * {item}", width))

    if board.focused_repairs_summary:
        lines.append("Repairs (mp*/e*/pr*):")
        for item in board.focused_repairs_summary:
            lines.extend(_wrap_line(f"  * {item}", width))

    if board.focused_open_diagnostics:
        lines.append("Top-5 Open Diagnostics:")
        for diag in board.focused_open_diagnostics[:5]:
            lines.extend(_wrap_line(f"  ! {diag}", width))

    if board.focused_archived_clade_tombstones:
        lines.append("Archived Clade Tombstones:")
        for tomb in board.focused_archived_clade_tombstones:
            lines.extend(_wrap_line(f"  x {tomb}", width))

    if board.reverted_history_notes:
        lines.append("Reverted History Notes:")
        for note in board.reverted_history_notes:
            lines.extend(_wrap_line(f"  ~ {note}", width))

    if board.overflow_hints:
        lines.append("Overflow Hints:")
        for hint in board.overflow_hints:
            lines.extend(_wrap_line(f"  > {hint}", width))

    return lines


def _build_right_pane_lines(
    events: Sequence[WorkspaceEvent],
    width: int,
    *,
    max_events: int = 24,
) -> list[str]:
    lines: list[str] = ["LIVE TOOL & COMPACTION STREAM"]
    if not events:
        lines.append("  (no events recorded yet)")
        return lines
    tail = events[-max_events:]
    for ev in tail:
        tool_tag = f" [{ev.tool_name}]" if ev.tool_name else ""
        head = f"#{ev.event_id} r{ev.rev} {ev.kind}{tool_tag}"
        lines.extend(_wrap_line(head, width))
        lines.extend(_wrap_line(f"   {ev.summary}", width))
        rationale = ev.payload_excerpt.get("rationale")
        if isinstance(rationale, str) and rationale.strip():
            lines.extend(_wrap_line(f"   rationale: {rationale.strip()[:140]}", width))
    return lines


def render_live_board_frame(
    board: WorkingBoard | None,
    events: Sequence[WorkspaceEvent],
    *,
    paused: bool = False,
    waiting_for_linguist: bool = False,
    finalized: bool = False,
    width: int = 120,
    height: int = 34,
    ansi: bool = False,
    status_note: str | None = None,
) -> str:
    """Render one complete deterministic split-pane CLI Live Board frame."""
    safe_width = max(72, int(width))
    safe_height = max(14, int(height))
    left_w = max(40, int((safe_width - 3) * 0.56))
    right_w = max(28, safe_width - 3 - left_w)

    if finalized:
        state_label = "FINALIZED"
        state_color = _ANSI_GREEN
    elif waiting_for_linguist:
        state_label = "WAITING FOR LINGUIST (ask_linguist)"
        state_color = _ANSI_MAGENTA
    elif paused:
        state_label = "PAUSED (0 tok idle)"
        state_color = _ANSI_YELLOW
    else:
        state_label = "RUNNING"
        state_color = _ANSI_CYAN

    ds_id = board.dataset_id if board is not None else "unknown"
    rev_str = f"rev={board.rev}" if board is not None else "rev=0"
    header_plain = f" COGNATE RECONSTRUCTION LIVE BOARD | {ds_id} | {rev_str} | {state_label} "
    header_line = _pad_cell(header_plain, safe_width)
    if ansi:
        header_line = f"{_ANSI_BOLD}{state_color}{header_line}{_ANSI_RESET}"

    left_lines = _build_left_pane_lines(board, left_w)
    right_lines = _build_right_pane_lines(events, right_w)

    body_rows = max(6, safe_height - 4)
    # Keep newest lines in the right pane visible while keeping Tier A at top of left pane.
    if len(right_lines) > body_rows:
        right_lines = [right_lines[0], *right_lines[-(body_rows - 1) :]]
    if len(left_lines) > body_rows:
        left_lines = left_lines[:body_rows]

    sep_line = "=" * safe_width
    body: list[str] = [header_line, sep_line]
    row_count = max(len(left_lines), len(right_lines), min(body_rows, 10))
    for i in range(min(row_count, body_rows)):
        l_cell = _pad_cell(left_lines[i] if i < len(left_lines) else "", left_w)
        r_cell = _pad_cell(right_lines[i] if i < len(right_lines) else "", right_w)
        body.append(f"{l_cell} | {r_cell}")

    pause_toggle = "[R] Resume" if paused else "[P] Pause"
    controls_plain = (
        f" Controls: {pause_toggle}  [I] Inject Message  [F] Shift Board Focus  "
        "[Q] Save Checkpoint & Exit"
    )
    if status_note:
        controls_plain += f"  | {status_note}"
    controls_line = _pad_cell(controls_plain, safe_width)
    if ansi:
        controls_line = f"{_ANSI_BOLD}{controls_line}{_ANSI_RESET}"

    body.append("-" * safe_width)
    body.append(controls_line)
    return "\n".join(body)


class CliLiveDashboard:
    """Interactive & headless-safe CLI Live Dashboard bound to ``WorkspaceEventBus`` + ``InterventionQueue``."""

    def __init__(
        self,
        event_bus: WorkspaceEventBus,
        intervention_queue: InterventionQueue,
        *,
        stream: TextIO | None = None,
        stdin: TextIO | None = None,
        ansi: bool | None = None,
        width: int | None = None,
        height: int | None = None,
        interactive: bool = True,
        on_focus_shift: Callable[[tuple[str, ...]], None] | None = None,
    ) -> None:
        self.event_bus = event_bus
        self.intervention_queue = intervention_queue
        self.stream: TextIO = stream if stream is not None else sys.stderr
        self.stdin: TextIO = stdin if stdin is not None else sys.stdin
        self._is_tty = bool(getattr(self.stream, "isatty", lambda: False)())
        self.ansi = self._is_tty if ansi is None else bool(ansi)
        self._explicit_width = width
        self._explicit_height = height
        self.interactive = interactive
        self._on_focus_shift = on_focus_shift

        self._lock = threading.RLock()
        self._unsubscribe: Callable[[], None] | None = None
        self._status_note: str | None = None
        self._finalized: bool = False
        self._waiting_for_linguist: bool = False
        self._frames_rendered: int = 0
        self._last_frame: str = ""
        self._stop_input = threading.Event()
        self._input_thread: threading.Thread | None = None

    @property
    def frames_rendered(self) -> int:
        with self._lock:
            return self._frames_rendered

    @property
    def last_frame(self) -> str:
        with self._lock:
            return self._last_frame

    def _terminal_dims(self) -> tuple[int, int]:
        if self._explicit_width is not None and self._explicit_height is not None:
            return self._explicit_width, self._explicit_height
        size = shutil.get_terminal_size(fallback=(120, 34))
        return (
            self._explicit_width if self._explicit_width is not None else size.columns,
            self._explicit_height if self._explicit_height is not None else size.lines,
        )

    def render_frame(self) -> str:
        """Render the current split-pane Live Board snapshot as a string."""
        width, height = self._terminal_dims()
        with self._lock:
            note = self._status_note
            finalized = self._finalized
            waiting = self._waiting_for_linguist
        return render_live_board_frame(
            self.event_bus.latest_board,
            self.event_bus.events(),
            paused=self.intervention_queue.is_paused,
            waiting_for_linguist=waiting,
            finalized=finalized,
            width=width,
            height=height,
            ansi=self.ansi,
            status_note=note,
        )

    def redraw(self) -> str:
        """Render and write a frame to ``self.stream``."""
        frame = self.render_frame()
        with self._lock:
            self._last_frame = frame
            self._frames_rendered += 1
            if self.ansi and self._is_tty:
                self.stream.write(_ANSI_CLEAR_HOME + frame + "\n")
            else:
                self.stream.write(frame + "\n")
            self.stream.flush()
        return frame

    def on_event(self, event: WorkspaceEvent) -> None:
        """``WorkspaceEventBus`` callback updating state flags and refreshing the display."""
        with self._lock:
            if event.kind == "session_finalized":
                self._finalized = True
                self._waiting_for_linguist = False
            elif event.kind == "ask_linguist_waiting":
                self._waiting_for_linguist = True
            elif event.kind in ("human_intervention_injected", "turn_started", "session_resumed"):
                self._waiting_for_linguist = False
        self.redraw()

    def handle_command(
        self,
        command: str,
        *,
        argument: str | None = None,
    ) -> str:
        """Handle a dashboard control action (``P``, ``R``, ``I``, ``F``, ``Q``) programmatically."""
        cmd = command.strip().upper()
        if cmd == "P":
            if self.intervention_queue.is_paused:
                self.intervention_queue.resume()
                note = "Resumed session."
            else:
                self.intervention_queue.request_pause()
                note = "Pause requested (will pause & checkpoint at next turn boundary)."
        elif cmd == "R":
            self.intervention_queue.resume()
            note = "Resumed session."
        elif cmd == "I":
            text = (argument or "").strip()
            if not text:
                note = "Ignored empty intervention message."
            elif self.intervention_queue.pending_ask_prompt is not None:
                self.intervention_queue.submit_ask_linguist_answer(text)
                note = "Delivered answer to ask_linguist."
            else:
                msg = self.intervention_queue.enqueue_text(text, source="cli_live")
                note = f"Queued {msg.intervention_id} for next turn boundary."
        elif cmd == "F":
            raw = (argument or "").strip()
            nodes = tuple(
                part.strip()
                for part in raw.replace(",", " ").split()
                if part.strip()
            )
            if not (1 <= len(nodes) <= 4):
                note = "Focus shift requires 1..4 node IDs."
            else:
                self.intervention_queue.request_focus_shift(nodes)
                if self._on_focus_shift is not None:
                    self._on_focus_shift(nodes)
                note = f"Requested focus shift -> {', '.join(nodes)}."
        elif cmd == "Q":
            self.intervention_queue.request_stop()
            note = "Checkpoint & exit requested."
        else:
            note = f"Unknown live-board command {command!r} (use P, R, I, F, Q)."

        with self._lock:
            self._status_note = note
        self.redraw()
        return note

    def _interactive_input_loop(self) -> None:
        while not self._stop_input.is_set():
            try:
                raw_line = self.stdin.readline()
            except Exception:
                break
            if raw_line == "":
                break
            stripped = raw_line.strip()
            if not stripped:
                continue
            parts = stripped.split(None, 1)
            cmd = parts[0]
            arg = parts[1] if len(parts) > 1 else None
            self.handle_command(cmd, argument=arg)
            if cmd.upper() == "Q":
                break

    def start(self) -> None:
        """Attach to ``event_bus`` and optionally start non-blocking TTY command reader."""
        with self._lock:
            if self._unsubscribe is None:
                self._unsubscribe = self.event_bus.subscribe(self.on_event)
            stdin_tty = bool(getattr(self.stdin, "isatty", lambda: False)())
            if (
                self.interactive
                and stdin_tty
                and self._input_thread is None
            ):
                self._stop_input.clear()
                self._input_thread = threading.Thread(
                    target=self._interactive_input_loop,
                    name="cognate-live-board-input",
                    daemon=True,
                )
                self._input_thread.start()

    def stop(self) -> None:
        """Detach from ``event_bus`` and stop any interactive input thread cleanly."""
        self._stop_input.set()
        with self._lock:
            unsub = self._unsubscribe
            self._unsubscribe = None
        if unsub is not None:
            unsub()


__all__ = [
    "CliLiveDashboard",
    "format_context_meter",
    "render_live_board_frame",
]
