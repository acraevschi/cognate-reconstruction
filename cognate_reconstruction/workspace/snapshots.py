"""Copy-on-write revision snapshots and compact delta journal for FamilyWorkspace."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from cognate_reconstruction.schemas.workspace import (
    WorkspaceDeltaEntry,
    WorkspaceSnapshot,
)

_SNAPSHOT_FIELD_NAMES: tuple[str, ...] = tuple(WorkspaceSnapshot.model_fields.keys())


def compute_snapshot_delta(
    previous: WorkspaceSnapshot,
    current: WorkspaceSnapshot,
) -> WorkspaceDeltaEntry:
    """Build a reverse-patchable compact delta from ``previous`` to ``current``.

    Only fields whose value changed between ``previous`` and ``current`` are serialized
    into ``previous_field_values``, enabling lossless backward reconstruction of any
    historical revision ``0..R`` from ``(latest_snapshot, delta_journal)``.
    """
    if current.rev != previous.rev + 1:
        raise ValueError(
            f"Expected monotonic revision {previous.rev + 1}, got {current.rev}"
        )
    changed_fields: list[str] = []
    previous_dumped: dict[str, Any] | None = None
    previous_values: dict[str, Any] = {}

    for field_name in _SNAPSHOT_FIELD_NAMES:
        prev_val = getattr(previous, field_name)
        curr_val = getattr(current, field_name)
        if prev_val is curr_val or prev_val == curr_val:
            continue
        changed_fields.append(field_name)
        if previous_dumped is None:
            previous_dumped = previous.model_dump(mode="json")
        previous_values[field_name] = previous_dumped[field_name]

    return WorkspaceDeltaEntry(
        rev=current.rev,
        parent_rev=previous.rev,
        trigger_tool=current.trigger_tool,
        trigger_rationale=current.trigger_rationale,
        changed_fields=tuple(changed_fields),
        previous_field_values=previous_values,
    )


def reconstruct_snapshots_from_journal(
    latest_snapshot: WorkspaceSnapshot,
    delta_journal: Sequence[WorkspaceDeltaEntry],
) -> dict[int, WorkspaceSnapshot]:
    """Reconstruct all copy-on-write snapshots ``0..latest_snapshot.rev`` losslessly."""
    if latest_snapshot.rev == 0:
        if delta_journal:
            raise ValueError("rev=0 snapshot must have an empty delta_journal")
        return {0: latest_snapshot}

    expected_revs = list(range(1, latest_snapshot.rev + 1))
    actual_revs = [entry.rev for entry in delta_journal]
    if actual_revs != expected_revs:
        raise ValueError(
            f"delta_journal revisions {actual_revs} do not match expected {expected_revs}"
        )

    snapshots: dict[int, WorkspaceSnapshot] = {latest_snapshot.rev: latest_snapshot}
    current_json = latest_snapshot.model_dump(mode="json")
    newer_snapshot = latest_snapshot

    for entry in reversed(delta_journal):
        if entry.parent_rev != entry.rev - 1:
            raise ValueError(
                f"delta entry rev={entry.rev} has invalid parent_rev={entry.parent_rev}"
            )
        prev_json = dict(current_json)
        for field_name, prev_value in entry.previous_field_values.items():
            prev_json[field_name] = prev_value
        rebuilt = WorkspaceSnapshot.model_validate_json(json.dumps(prev_json))
        # Share unchanged immutable field references with ``newer_snapshot`` (copy-on-write)
        shared_updates: dict[str, Any] = {}
        changed_set = set(entry.changed_fields)
        for field_name in _SNAPSHOT_FIELD_NAMES:
            if field_name not in changed_set:
                shared_updates[field_name] = getattr(newer_snapshot, field_name)
        if shared_updates:
            rebuilt = rebuilt.model_copy(update=shared_updates)
        snapshots[entry.parent_rev] = rebuilt
        current_json = prev_json
        newer_snapshot = rebuilt

    return snapshots


class WorkspaceSnapshotStore:
    """Copy-on-write snapshot store maintaining ``rev=0..R`` plus compact delta journal."""

    def __init__(
        self,
        initial_snapshot: WorkspaceSnapshot,
        *,
        snapshots_by_rev: dict[int, WorkspaceSnapshot] | None = None,
        delta_journal: Sequence[WorkspaceDeltaEntry] = (),
    ) -> None:
        if snapshots_by_rev is not None:
            self._snapshots: dict[int, WorkspaceSnapshot] = dict(snapshots_by_rev)
            self._latest_rev: int = max(self._snapshots.keys())
            self._deltas: list[WorkspaceDeltaEntry] = list(delta_journal)
        else:
            if initial_snapshot.rev != 0:
                raise ValueError(
                    f"Initial snapshot must have rev=0, got {initial_snapshot.rev}"
                )
            self._snapshots = {0: initial_snapshot}
            self._latest_rev = 0
            self._deltas = []

    @classmethod
    def from_checkpoint(
        cls,
        latest_snapshot: WorkspaceSnapshot,
        delta_journal: Sequence[WorkspaceDeltaEntry],
    ) -> WorkspaceSnapshotStore:
        """Rebuild the full copy-on-write snapshot table from checkpoint persistence."""
        rebuilt = reconstruct_snapshots_from_journal(latest_snapshot, delta_journal)
        return cls(
            rebuilt[0],
            snapshots_by_rev=rebuilt,
            delta_journal=delta_journal,
        )

    @property
    def latest_rev(self) -> int:
        return self._latest_rev

    @property
    def latest(self) -> WorkspaceSnapshot:
        return self._snapshots[self._latest_rev]

    @property
    def delta_journal(self) -> tuple[WorkspaceDeltaEntry, ...]:
        return tuple(self._deltas)

    def get(self, rev: int) -> WorkspaceSnapshot:
        if rev not in self._snapshots:
            raise KeyError(
                f"Workspace snapshot rev={rev} not found (valid: 0..{self._latest_rev})"
            )
        return self._snapshots[rev]

    def record(self, new_snapshot: WorkspaceSnapshot) -> WorkspaceDeltaEntry:
        """Append ``new_snapshot`` at ``latest_rev + 1`` and record its compact delta."""
        previous = self.latest
        delta = compute_snapshot_delta(previous, new_snapshot)
        self._snapshots[new_snapshot.rev] = new_snapshot
        self._deltas.append(delta)
        self._latest_rev = new_snapshot.rev
        return delta

    def export_checkpoint_pair(
        self,
    ) -> tuple[WorkspaceSnapshot, tuple[WorkspaceDeltaEntry, ...]]:
        """Return ``(latest_snapshot, delta_journal)`` for ``FamilyCheckpoint`` v4.0."""
        return self.latest, tuple(self._deltas)


__all__ = [
    "WorkspaceSnapshotStore",
    "compute_snapshot_delta",
    "reconstruct_snapshots_from_journal",
]
