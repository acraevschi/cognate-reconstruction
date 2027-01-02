"""Atomic family-run checkpoints (v3.0 fixed-tree boundaries and v4.0 FamilyWorkspace sessions)."""

from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, NonNegativeFloat, field_validator, model_serializer, model_validator

from cognate_reconstruction.agent.compaction import (
    DEFAULT_CLOUD_COMPACTION_WATERMARK_TOKENS,
    ActiveRuntimeHandles,
    CompactionNotebook,
    CompactionTelemetry,
    ToolBptState,
)
from cognate_reconstruction.agent.schemas import LLMMessage, SessionUsageTotals
from cognate_reconstruction.alignment.short_ids import WorkspaceIdCounters
from cognate_reconstruction.schemas.common import NonEmptyStr, WorkbenchModel
from cognate_reconstruction.schemas.traversal import ReconstructionStep
from cognate_reconstruction.schemas.wordlist_input import WordlistInput
from cognate_reconstruction.schemas.workspace import (
    HumanInterventionMessage,
    PersistedNodeHypothesis,
    PersistedUnitsV3IdMap,
    WorkspaceDeltaEntry,
    WorkspaceSnapshot,
)

CHECKPOINT_SCHEMA_VERSION_V3 = "3.0"
CHECKPOINT_SCHEMA_VERSION_V4 = "4.0"
CHECKPOINT_SCHEMA_VERSION = CHECKPOINT_SCHEMA_VERSION_V4


class WorkspaceSessionCheckpoint(WorkbenchModel):
    """Full v4.0 continuous FamilyWorkspace session state for seamless resume & lazy Stage-2 drill-down."""

    mode: Literal["blind-workspace"] = "blind-workspace"
    dataset_id: NonEmptyStr
    wordlist_input: WordlistInput
    latest_snapshot: WorkspaceSnapshot
    delta_journal: tuple[WorkspaceDeltaEntry, ...] = ()
    id_counters: WorkspaceIdCounters = Field(default_factory=WorkspaceIdCounters)
    active_focus_node_ids: tuple[NonEmptyStr, ...] = Field(
        default=("Root",), min_length=1, max_length=4
    )
    prompt_messages: tuple[LLMMessage, ...] = ()
    audit_messages: tuple[LLMMessage, ...] = ()
    human_interventions_log: tuple[HumanInterventionMessage, ...] = ()
    compaction_notebooks: tuple[CompactionNotebook, ...] = ()
    tool_bpt_state: ToolBptState = Field(default_factory=ToolBptState)
    compaction_telemetry: CompactionTelemetry = Field(
        default_factory=CompactionTelemetry
    )
    active_runtime_handles: ActiveRuntimeHandles = Field(
        default_factory=ActiveRuntimeHandles
    )
    turn_count: int = Field(default=0, ge=0)
    tool_call_count: int = Field(default=0, ge=0)
    compaction_watermark_tokens: int = Field(
        default=DEFAULT_CLOUD_COMPACTION_WATERMARK_TOKENS, ge=16_384
    )
    human_reply_shield_active: bool = False
    finalized: bool = False
    finalize_rejection_count: int = Field(default=0, ge=0)
    ask_linguist_calls_used: int = Field(default=0, ge=0)
    last_ask_linguist_turn: int | None = None
    initial_survey_tools_called: tuple[NonEmptyStr, ...] = ()
    last_event_id: int = Field(default=0, ge=0)
    inbox_offset: int = Field(default=0, ge=0)
    stored_node_hypotheses: dict[NonEmptyStr, PersistedNodeHypothesis] = Field(
        default_factory=dict
    )
    units_v3_id_maps: dict[NonEmptyStr, PersistedUnitsV3IdMap] = Field(
        default_factory=dict
    )
    provider_thought_signatures: dict[str, str] = Field(default_factory=dict)
    provider_reasoning_history: dict[str, tuple[str, int]] = Field(
        default_factory=dict
    )
    provider_thinking_blocks: dict[str, list[dict[str, Any]]] = Field(
        default_factory=dict
    )
    cumulative_cost_usd: NonNegativeFloat = 0.0
    cumulative_elapsed_seconds: NonNegativeFloat = 0.0
    responses_without_cost: int = Field(default=0, ge=0)
    first_finalize_branch_exact_rates: dict[str, float] = Field(default_factory=dict)
    first_finalize_branch_residual_counts: dict[str, int] = Field(default_factory=dict)
    first_finalize_rev: int | None = None
    last_finalize_branch_exact_rates: dict[str, float] = Field(default_factory=dict)
    last_finalize_branch_residual_counts: dict[str, int] = Field(default_factory=dict)
    last_finalize_e2e_bled_rule_apps: dict[str, dict[str, int]] = Field(
        default_factory=dict
    )
    last_finalize_rev: int | None = None
    usage_totals: SessionUsageTotals = Field(default_factory=SessionUsageTotals)

    @field_validator("provider_thinking_blocks")
    @classmethod
    def _validate_provider_thinking_blocks(
        cls,
        value: dict[str, list[dict[str, Any]]],
    ) -> dict[str, list[dict[str, Any]]]:
        for call_id, blocks in value.items():
            if not call_id or not call_id.strip():
                raise ValueError("provider_thinking_blocks keys must be non-empty call IDs")
            for block in blocks:
                block_type = block.get("type")
                if not isinstance(block_type, str) or not block_type.strip():
                    raise ValueError(
                        "each persisted provider thinking block must include a non-empty string 'type'"
                    )
        return value


class FamilyCheckpoint(WorkbenchModel):
    schema_version: Literal["1.0", "2.0", "3.0", "4.0"] = CHECKPOINT_SCHEMA_VERSION
    compatibility_policy: Literal["strict-v1", "operational-retry-v1"] = "strict-v1"
    operational_settings: dict = Field(default_factory=dict)
    run_id: NonEmptyStr
    input_sha256: NonEmptyStr
    configuration_sha256: NonEmptyStr
    normalized_tree_sha256: NonEmptyStr
    configuration_components: dict[str, NonEmptyStr] = Field(
        default_factory=dict,
        description=(
            "Named digests of the configuration parts, so a resume can say "
            "which one changed. Defaulted and purely explanatory: "
            "'configuration_sha256' remains the decision, and a checkpoint "
            "written without these still resumes or refuses on it. Most "
            "components are parts of that hash; the advisory ones (see "
            "cli.ADVISORY_CONFIGURATION_COMPONENTS) are deliberately not, and "
            "are recorded here so a resume can report a change that does not "
            "block it."
        ),
    )
    completed_steps: tuple[ReconstructionStep, ...] = ()
    workspace_session: WorkspaceSessionCheckpoint | None = None

    @model_serializer(mode="wrap")
    def _omit_absent_workspace_session(self, handler: Any) -> Any:
        data = handler(self)
        if isinstance(data, dict) and data.get("workspace_session") is None:
            data.pop("workspace_session", None)
        return data

    @model_validator(mode="after")
    def validate_unique_nodes(self) -> FamilyCheckpoint:
        node_ids = [step.parent_node_id for step in self.completed_steps]
        if len(node_ids) != len(set(node_ids)):
            raise ValueError("checkpoint contains duplicate completed node IDs")
        return self

    def with_step(self, step: ReconstructionStep) -> FamilyCheckpoint:
        if step.parent_node_id in {
            item.parent_node_id for item in self.completed_steps
        }:
            raise ValueError(
                f"checkpoint already contains node {step.parent_node_id!r}"
            )
        return self.model_copy(
            update={"completed_steps": (*self.completed_steps, step)}
        )

    def with_workspace_session(
        self,
        workspace_session: WorkspaceSessionCheckpoint,
    ) -> FamilyCheckpoint:
        return self.model_copy(
            update={
                "schema_version": CHECKPOINT_SCHEMA_VERSION_V4,
                "workspace_session": workspace_session,
            }
        )

    @property
    def steps_by_node(self) -> dict[str, ReconstructionStep]:
        return {step.parent_node_id: step for step in self.completed_steps}


def _fsync_directory(directory: Path) -> None:
    """Best-effort directory fsync for POSIX filesystems."""
    if not hasattr(os, "O_RDONLY"):
        return
    try:
        dir_fd = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(dir_fd)
    except OSError:
        pass
    finally:
        os.close(dir_fd)


class CheckpointStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def load(self) -> FamilyCheckpoint:
        try:
            content = self.path.read_text(encoding="utf-8")
        except FileNotFoundError as error:
            raise ValueError(f"checkpoint does not exist: {self.path}") from error
        try:
            return FamilyCheckpoint.model_validate_json(
                content,
                context={"legacy_tolerant": True},
            )
        except Exception as error:
            raise ValueError(f"invalid checkpoint {self.path}: {error}") from error

    def save(self, checkpoint: FamilyCheckpoint) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(
            f".{self.path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
        )
        payload = (
            checkpoint.model_dump_json(
                indent=2,
                exclude_computed_fields=True,
            )
            + "\n"
        )
        try:
            with temporary.open("w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, self.path)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
        _fsync_directory(self.path.parent)


__all__ = [
    "CHECKPOINT_SCHEMA_VERSION",
    "CHECKPOINT_SCHEMA_VERSION_V3",
    "CHECKPOINT_SCHEMA_VERSION_V4",
    "CheckpointStore",
    "FamilyCheckpoint",
    "WorkspaceSessionCheckpoint",
]
