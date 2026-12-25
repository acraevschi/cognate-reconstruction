"""Rationale-first branch chronology & downward verification tools for ``FamilyWorkspace``.

Implements §5.2 and §8.5 contracts:
- ``edit_branch_rules`` (Class A2 mutator; ``rationale: MinLen12Str`` strictly key #1)
- ``verify_branch_derivation`` (Class C read-only; strictly omits ``rationale``; default ``failures_only=True``)
- ``verify_family_derivation`` (Class C read-only; strictly omits ``rationale``; default ``failures_only=True``)
- ``test_sound_law`` (workspace node/branch read-only preview via 10-op ``ForwardRuleEngine``; no ``rationale``)
- ``test_rule_cascade`` (workspace node/branch read-only preview via 10-op ``ForwardRuleEngine``; no ``rationale``)
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import ConfigDict, Field, model_validator

from cognate_reconstruction.agent.error_codes import ToolInputError
from cognate_reconstruction.agent.tools.registry import ToolRegistry, ToolSpec
from cognate_reconstruction.agent.tools.topology_tools import OrderedSoundRuleSpec
from cognate_reconstruction.alignment.short_ids import validate_branch_rule_id
from cognate_reconstruction.forward.synthesizer import resolve_node_forms
from cognate_reconstruction.forward.verifier import (
    verify_branch_derivation as run_verify_branch_derivation,
    verify_family_derivation as run_verify_family_derivation,
)
from cognate_reconstruction.rules.forward_engine import (
    ForwardRuleEngine,
    is_chao_tone_token,
)
from cognate_reconstruction.schemas.common import (
    MinLen12Str,
    NonEmptyStr,
    WorkbenchModel,
    order_json_schema_properties,
)
from cognate_reconstruction.schemas.forward import (
    ForwardRuleOperation,
    ProsodicTier,
    VerifyBranchDerivationResult,
    VerifyFamilyDerivationResult,
)
from cognate_reconstruction.schemas.workspace import (
    BoardDelta,
    OrderedSoundRule,
    VerifyBranchDerivationArgs,
    VerifyFamilyDerivationArgs,
)
from cognate_reconstruction.workspace.state import FamilyWorkspace


class EditBranchRulesArgs(WorkbenchModel):
    """Mutate the ordered sound-change list on branch ``(parent_id -> child_id)`` (rationale strictly key #1)."""

    model_config = ConfigDict(
        json_schema_extra=order_json_schema_properties(
            (
                "rationale",
                "parent_id",
                "child_id",
                "action",
                "insert_index",
                "target_rule_id",
                "new_rule_order",
                "rules",
            )
        )
    )

    rationale: MinLen12Str = Field(
        description=(
            "Why this branch rule addition, edit, removal, or relative-chronology reorder "
            "is warranted by the derivation evidence."
        ),
    )
    parent_id: NonEmptyStr = Field(
        description="Parent internal node_id of the directed branch.",
    )
    child_id: NonEmptyStr = Field(
        description="Direct child node_id of parent_id.",
    )
    action: Literal["append", "insert_at", "replace", "remove", "reorder", "batch_set"] = Field(
        description="Branch rule list mutation operation.",
    )
    insert_index: int | None = Field(
        default=None,
        ge=0,
        description="0-based index for action='insert_at'.",
    )
    target_rule_id: NonEmptyStr | None = Field(
        default=None,
        description="Existing rule_id targeted by action='replace' or action='remove'.",
    )
    new_rule_order: tuple[NonEmptyStr, ...] = Field(
        default=(),
        description="Exact permutation of existing rule IDs on this branch for action='reorder'.",
    )
    rules: tuple[OrderedSoundRuleSpec, ...] = Field(
        default=(),
        description="Rule specifications for action='append', 'insert_at', 'replace', or 'batch_set'.",
    )

    @model_validator(mode="after")
    def _validate_action_fields(self) -> EditBranchRulesArgs:
        if self.action == "append" and not self.rules:
            raise ValueError("action='append' requires at least one entry in rules")
        if self.action == "insert_at":
            if self.insert_index is None:
                raise ValueError("action='insert_at' requires insert_index")
            if not self.rules:
                raise ValueError("action='insert_at' requires at least one entry in rules")
        if self.action == "replace":
            if self.target_rule_id is None:
                raise ValueError("action='replace' requires target_rule_id")
            if len(self.rules) != 1:
                raise ValueError("action='replace' requires exactly one replacement rule in rules")
        if self.action == "remove" and self.target_rule_id is None:
            raise ValueError("action='remove' requires target_rule_id")
        if self.action == "reorder":
            if not self.new_rule_order:
                raise ValueError("action='reorder' requires new_rule_order")
            if len(set(self.new_rule_order)) != len(self.new_rule_order):
                raise ValueError("new_rule_order must not contain duplicate rule IDs")
        return self


class EditBranchRulesResult(WorkbenchModel):
    """Compact cache-safe result returned by ``edit_branch_rules``."""

    rev: int = Field(ge=0)
    status: Literal["committed"] = "committed"
    edge_key: NonEmptyStr
    action: Literal["append", "insert_at", "replace", "remove", "reorder", "batch_set"]
    rule_ids: tuple[NonEmptyStr, ...] = ()
    summary: NonEmptyStr
    board_delta: BoardDelta


class WorkspaceTestSoundLawArgs(WorkbenchModel):
    """Read-only workspace preview testing one 10-op forward rule on a node/branch (no rationale)."""

    node_id: NonEmptyStr = Field(
        description="Source node_id (leaf or internal node with drafted proto-lexicon) whose forms receive the rule.",
    )
    dsl: NonEmptyStr = Field(
        description="Forward sound-change DSL (supports all 10 operations).",
    )
    operation: ForwardRuleOperation | None = Field(
        default=None,
        description="Optional explicit ForwardRuleOperation (inferred from DSL when omitted).",
    )
    tier: ProsodicTier = Field(
        default=ProsodicTier.SEGMENTAL,
        description="Prosodic/segmental tier scope.",
    )
    concept_ids: tuple[NonEmptyStr, ...] = Field(
        default=(),
        description="Optional concept_id filter.",
    )
    max_samples: int = Field(default=15, ge=1, le=50)


class SoundLawSampleDiff(WorkbenchModel):
    concept_id: NonEmptyStr
    input_segments: tuple[str, ...]
    output_segments: tuple[str, ...]
    status: NonEmptyStr


class WorkspaceTestSoundLawResult(WorkbenchModel):
    """Compact read-only preview result for workspace ``test_sound_law``."""

    rev: int = Field(ge=0)
    node_id: NonEmptyStr
    operation: ForwardRuleOperation
    dsl: NonEmptyStr
    total_forms: int = Field(ge=0)
    applied_count: int = Field(ge=0)
    would_empty_count: int = Field(default=0, ge=0)
    changed_samples: tuple[SoundLawSampleDiff, ...] = ()


class WorkspaceCascadeRulePreviewSpec(WorkbenchModel):
    """Rule entry for read-only workspace ``test_rule_cascade`` preview (no rationale)."""

    rule_id: NonEmptyStr | None = None
    operation: ForwardRuleOperation | None = None
    dsl: NonEmptyStr
    tier: ProsodicTier = ProsodicTier.SEGMENTAL


class WorkspaceTestRuleCascadeArgs(WorkbenchModel):
    """Read-only workspace preview testing an ordered 10-op rule cascade on a node (no rationale)."""

    node_id: NonEmptyStr = Field(
        description="Source node_id whose active forms receive the ordered cascade.",
    )
    rules: tuple[WorkspaceCascadeRulePreviewSpec, ...] = Field(
        min_length=1,
        description="Ordered forward sound-change rules to preview.",
    )
    concept_ids: tuple[NonEmptyStr, ...] = ()
    max_samples: int = Field(default=15, ge=1, le=50)


class WorkspaceTestRuleCascadeResult(WorkbenchModel):
    """Compact read-only preview result for workspace ``test_rule_cascade``."""

    rev: int = Field(ge=0)
    node_id: NonEmptyStr
    rule_ids: tuple[NonEmptyStr, ...]
    total_forms: int = Field(ge=0)
    changed_form_count: int = Field(ge=0)
    applications_by_rule: dict[str, int] = Field(default_factory=dict)
    changed_samples: tuple[SoundLawSampleDiff, ...] = ()


def _resolve_workspace(context: Any) -> FamilyWorkspace:
    if isinstance(context, FamilyWorkspace):
        return context
    workspace = getattr(context, "workspace", None)
    if isinstance(workspace, FamilyWorkspace):
        return workspace
    raise TypeError(
        "Chronology tool requires a FamilyWorkspace or session context exposing .workspace"
    )


def _workspace_phoneme_classes(
    workspace: FamilyWorkspace,
) -> dict[str, tuple[str, ...]] | None:
    if workspace.wordlist_input.leaf_phoneme_classes is None:
        return None
    return {
        cls_spec.class_id: cls_spec.members
        for cls_spec in workspace.wordlist_input.leaf_phoneme_classes.resolved_classes()
    }


def edit_branch_rules(
    raw_arguments: WorkbenchModel,
    context: Any,
    call_id: str,
) -> EditBranchRulesResult:
    """Atomically mutate ordered sound rules on ``parent_id -> child_id`` in ``FamilyWorkspace``."""
    del call_id
    args = EditBranchRulesArgs.model_validate(raw_arguments)
    workspace = _resolve_workspace(context)
    snap = workspace.current_snapshot

    if args.parent_id not in snap.nodes:
        raise ToolInputError(
            f"Unknown parent_id {args.parent_id!r} in edit_branch_rules.",
            code="unknown-node",
            remediation=f"Choose a valid node from {sorted(snap.nodes)}.",
        )
    if args.child_id not in snap.nodes:
        raise ToolInputError(
            f"Unknown child_id {args.child_id!r} in edit_branch_rules.",
            code="unknown-node",
            remediation=f"Choose a valid node from {sorted(snap.nodes)}.",
        )
    if args.child_id not in snap.nodes[args.parent_id].children:
        raise ToolInputError(
            f"Branch '{args.parent_id}->{args.child_id}' does not exist in the current tree.",
            code="invalid-topology-operation",
            remediation=f"Children of {args.parent_id!r} are {list(snap.nodes[args.parent_id].children)}.",
        )

    edge_key = f"{args.parent_id}->{args.child_id}"
    # Validate every supplied DSL via ForwardRuleEngine BEFORE mutating state,
    # capturing resolved operation/tier so default "substitute" never hides structural DSL ops.
    engine = ForwardRuleEngine(phoneme_classes=_workspace_phoneme_classes(workspace))
    parsed_by_idx: dict[int, Any] = {}
    for idx, spec in enumerate(args.rules):
        if spec.rule_id is not None:
            try:
                validate_branch_rule_id(spec.rule_id)
            except ValueError as err:
                raise ToolInputError(
                    f"Invalid branch rule_id {spec.rule_id!r} on rules[{idx}]: {err}",
                    code="invalid-branch-rule-id",
                    remediation="Use compact IDs matching ^[A-Za-z][A-Za-z0-9_]{0,11}$ or omit rule_id.",
                ) from err
        try:
            parsed_by_idx[idx] = engine.parse(
                spec.dsl,
                operation=spec.operation,
                rule_id=spec.rule_id or f"check{idx}",
                tier=spec.tier,
                notes=spec.notes,
            )
        except ValueError as err:
            raise ToolInputError(
                f"Invalid forward rule DSL on rules[{idx}] ({spec.dsl!r}): {err}",
                code="dsl-parse-error",
                remediation="Fix the rule syntax (target > replacement / environment) and retry.",
            ) from err

    existing = list(snap.branch_rules.get(edge_key, ()))
    existing_ids = [r.rule_id for r in existing]
    other_branch_rule_ids = {
        r.rule_id
        for ek, rlist in snap.branch_rules.items()
        if ek != edge_key
        for r in rlist
    }

    if args.action == "insert_at" and args.insert_index is not None:
        if args.insert_index > len(existing):
            raise ToolInputError(
                f"insert_index={args.insert_index} out of bounds for branch {edge_key} (len={len(existing)}).",
                code="invalid-topology-operation",
                remediation=f"Choose insert_index in 0..{len(existing)}.",
            )
    if args.action in {"replace", "remove"} and args.target_rule_id not in existing_ids:
        raise ToolInputError(
            f"target_rule_id {args.target_rule_id!r} not found on branch {edge_key} (existing: {existing_ids}).",
            code="invalid-branch-rule-id",
            remediation=f"Choose target_rule_id from {existing_ids}.",
        )
    if args.action == "reorder":
        if set(args.new_rule_order) != set(existing_ids) or len(args.new_rule_order) != len(existing_ids):
            raise ToolInputError(
                f"new_rule_order {list(args.new_rule_order)} must be an exact permutation of "
                f"existing rule IDs {existing_ids} on {edge_key}.",
                code="invalid-branch-rule-id",
                remediation=f"Supply an exact permutation of {existing_ids}.",
            )

    refreshed_nodes_holder: list[str] = []

    def _delta(cur_snap: Any, alloc: Any) -> dict[str, Any]:
        # Pre-observe ALL explicit rule_ids in the batch before auto-minting None entries (#58 Note 1).
        for spec in args.rules:
            if spec.rule_id is not None:
                alloc.observe("branch_rule", spec.rule_id)

        cur_list = list(cur_snap.branch_rules.get(edge_key, ()))
        cur_by_id = {r.rule_id: r for r in cur_list}
        used_in_batch: set[str] = set()
        if args.action in {"append", "insert_at"}:
            used_in_batch.update(cur_by_id.keys())
        elif args.action == "replace" and args.target_rule_id is not None:
            used_in_batch.update(rid for rid in cur_by_id if rid != args.target_rule_id)

        def _materialize(spec_idx: int, spec: OrderedSoundRuleSpec) -> OrderedSoundRule:
            rid = spec.rule_id
            if rid is None:
                rid = alloc.next_branch_rule_id()
                while rid in other_branch_rule_ids or rid in used_in_batch:
                    rid = alloc.next_branch_rule_id()
            else:
                if rid in other_branch_rule_ids or rid in used_in_batch:
                    raise ToolInputError(
                        f"Duplicate branch rule_id {rid!r} already exists in workspace.",
                        code="invalid-branch-rule-id",
                        remediation="Choose a unique rule_id or omit it to auto-mint.",
                    )
            used_in_batch.add(rid)
            parsed = parsed_by_idx[spec_idx]
            return OrderedSoundRule(
                rule_id=rid,
                operation=parsed.operation.value,
                dsl=spec.dsl,
                tier=parsed.tier.value,
                rationale=spec.rationale,
                notes=spec.notes,
                status="active",
                created_at_rev=cur_snap.rev + 1,
            )

        if args.action == "append":
            new_list = cur_list + [_materialize(i, s) for i, s in enumerate(args.rules)]
        elif args.action == "insert_at":
            assert args.insert_index is not None
            inserted = [_materialize(i, s) for i, s in enumerate(args.rules)]
            new_list = cur_list[: args.insert_index] + inserted + cur_list[args.insert_index :]
        elif args.action == "replace":
            assert args.target_rule_id is not None
            rep_rule = _materialize(0, args.rules[0])
            new_list = [
                rep_rule if r.rule_id == args.target_rule_id else r
                for r in cur_list
            ]
        elif args.action == "remove":
            new_list = [r for r in cur_list if r.rule_id != args.target_rule_id]
        elif args.action == "reorder":
            new_list = [
                cur_by_id[rid].model_copy(update={"status": "active"})
                for rid in args.new_rule_order
            ]
        else:  # batch_set
            new_list = [_materialize(i, s) for i, s in enumerate(args.rules)]

        # Updating rules on a branch clears stale `needs_reorientation` status on that branch.
        cleaned_list = tuple(
            r.model_copy(update={"status": "active"}) if r.status == "needs_reorientation" else r
            for r in new_list
        )
        new_branch_rules = dict(cur_snap.branch_rules)
        new_branch_rules[edge_key] = cleaned_list

        # Sync TreeNodeState.defining_rule_ids on child_id cleanly (#58 Note 2).
        new_nodes = dict(cur_snap.nodes)
        child_node = new_nodes[args.child_id]
        new_nodes[args.child_id] = child_node.model_copy(
            update={"defining_rule_ids": tuple(r.rule_id for r in cleaned_list)}
        )

        # Clear any reorientation diagnostics for this edge.
        new_diags = tuple(
            d for d in cur_snap.open_diagnostics if edge_key not in d or "reorientation" not in d.lower()
        )
        updates: dict[str, Any] = {
            "branch_rules": new_branch_rules,
            "nodes": new_nodes,
            "open_diagnostics": new_diags,
        }

        # Re-evaluate all missing & previously backfilled intermediate proto slots against
        # the updated branch rule cascades (eliminates Phase-4 -> Phase-5 stale unshifted forms!).
        if len(cur_snap.node_proto_lexicons) >= 2:
            from cognate_reconstruction.agent.tools.node_assembly_tools import (
                backfill_ancestor_descendant_proto_gaps,
            )

            refreshed_lexicons, _refreshed_gaps = backfill_ancestor_descendant_proto_gaps(
                workspace,
                cur_snap.node_proto_lexicons,
                branch_rules_override=new_branch_rules,
                nodes_override=new_nodes,
            )
            if refreshed_lexicons != cur_snap.node_proto_lexicons:
                updates["node_proto_lexicons"] = refreshed_lexicons
                refreshed_nodes_holder.clear()
                refreshed_nodes_holder.extend(
                    sorted(
                        nid
                        for nid in set(refreshed_lexicons) | set(cur_snap.node_proto_lexicons)
                        if refreshed_lexicons.get(nid) != cur_snap.node_proto_lexicons.get(nid)
                    )
                )
        return updates

    before_count = len(existing)
    commit = workspace.commit_mutation(
        "edit_branch_rules",
        args.rationale,
        _delta,
        auto_focus_node_ids=(args.parent_id,) if args.parent_id in snap.nodes else None,
        summary=f"edit_branch_rules({args.action}) on {edge_key} (from {before_count} rule(s))",
    )
    if refreshed_nodes_holder:
        from cognate_reconstruction.agent.tools.node_assembly_tools import (
            _build_node_units_v3_map,
        )

        cur_snap = workspace.current_snapshot
        bf_parents = {
            cur_snap.nodes[bf_nid].parent_id
            for bf_nid in refreshed_nodes_holder
            if bf_nid in cur_snap.nodes
        }
        for bf_parent in sorted(p for p in bf_parents if p is not None):
            for ak in ("feature_msa", "syllable_tier"):
                ck = f"{bf_parent}:{ak}"
                if ck in workspace._node_alignment_maps:
                    _build_node_units_v3_map(
                        workspace, bf_parent, aligner_kind=ak, use_rebind_cache=True
                    )
    final_ids = tuple(
        r.rule_id for r in workspace.current_snapshot.branch_rules.get(edge_key, ())
    )
    return EditBranchRulesResult(
        rev=commit.rev,
        edge_key=edge_key,
        action=args.action,
        rule_ids=final_ids,
        summary=f"Branch {edge_key} updated via {args.action}: rule order = {list(final_ids)}",
        board_delta=commit.board_delta,
    )


def verify_branch_derivation_tool(
    raw_arguments: WorkbenchModel,
    context: Any,
    call_id: str,
) -> VerifyBranchDerivationResult:
    """Read-only handler for ``verify_branch_derivation`` (no rationale, default ``failures_only=True``)."""
    del call_id
    args = VerifyBranchDerivationArgs.model_validate(raw_arguments)
    workspace = _resolve_workspace(context)
    return run_verify_branch_derivation(
        workspace,
        args.parent_id,
        args.child_id,
        concept_ids=args.concept_ids,
        test_pairwise_order_swaps=args.test_pairwise_order_swaps,
        failures_only=args.failures_only,
        include_passing=args.include_passing,
        max_residuals=args.max_residuals,
    )


def verify_family_derivation_tool(
    raw_arguments: WorkbenchModel,
    context: Any,
    call_id: str,
) -> VerifyFamilyDerivationResult:
    """Read-only handler for ``verify_family_derivation`` (no rationale, default ``failures_only=True``)."""
    del call_id
    args = VerifyFamilyDerivationArgs.model_validate(raw_arguments)
    workspace = _resolve_workspace(context)
    return run_verify_family_derivation(
        workspace,
        concept_ids=args.concept_ids,
        failures_only=args.failures_only,
        include_passing=args.include_passing,
        max_residuals=args.max_residuals,
    )


def workspace_test_sound_law(
    raw_arguments: WorkbenchModel,
    context: Any,
    call_id: str,
) -> WorkspaceTestSoundLawResult:
    """Read-only preview of one 10-op forward rule on a workspace node's active forms."""
    del call_id
    args = WorkspaceTestSoundLawArgs.model_validate(raw_arguments)
    workspace = _resolve_workspace(context)
    if args.node_id not in workspace.current_snapshot.nodes:
        raise ToolInputError(
            f"Unknown node_id {args.node_id!r} in test_sound_law.",
            code="unknown-node",
            remediation=f"Choose a valid node from {sorted(workspace.current_snapshot.nodes)}.",
        )
    forms_by_c, _ = resolve_node_forms(
        workspace, args.node_id, concept_ids=args.concept_ids
    )
    if not forms_by_c:
        raise ToolInputError(
            f"Node {args.node_id!r} has no active forms to test.",
            code="empty-scope",
            remediation="Specify a leaf taxon or an internal node with a drafted proto-lexicon.",
        )
    attested_tones = sorted(
        {
            tok
            for flist in forms_by_c.values()
            for f in flist
            for tok in f.segments
            if is_chao_tone_token(tok)
        }
    )
    engine = ForwardRuleEngine(
        phoneme_classes=_workspace_phoneme_classes(workspace),
        tone_inventory=attested_tones or None,
    )
    try:
        parsed = engine.parse(args.dsl, operation=args.operation, rule_id="preview", tier=args.tier)
    except ValueError as err:
        raise ToolInputError(
            f"Invalid sound-law DSL {args.dsl!r}: {err}",
            code="dsl-parse-error",
            remediation="Fix the rule syntax and retry.",
        ) from err

    applied = 0
    would_empty = 0
    total = 0
    samples: list[SoundLawSampleDiff] = []
    for cid, flist in sorted(forms_by_c.items()):
        for f in flist:
            total += 1
            step = engine.apply_rule(parsed, f.segments, form_id=f.form_id)
            if step.applied:
                applied += 1
                if len(samples) < args.max_samples:
                    samples.append(
                        SoundLawSampleDiff(
                            concept_id=cid,
                            input_segments=step.input_segments,
                            output_segments=step.output_segments,
                            status=step.status.value,
                        )
                    )
            elif step.status.value == "would_empty_form":
                would_empty += 1

    return WorkspaceTestSoundLawResult(
        rev=workspace.rev,
        node_id=args.node_id,
        operation=parsed.operation,
        dsl=parsed.dsl,
        total_forms=total,
        applied_count=applied,
        would_empty_count=would_empty,
        changed_samples=tuple(samples),
    )


def workspace_test_rule_cascade(
    raw_arguments: WorkbenchModel,
    context: Any,
    call_id: str,
) -> WorkspaceTestRuleCascadeResult:
    """Read-only preview of an ordered 10-op forward rule cascade on a workspace node."""
    del call_id
    args = WorkspaceTestRuleCascadeArgs.model_validate(raw_arguments)
    workspace = _resolve_workspace(context)
    if args.node_id not in workspace.current_snapshot.nodes:
        raise ToolInputError(
            f"Unknown node_id {args.node_id!r} in test_rule_cascade.",
            code="unknown-node",
            remediation=f"Choose a valid node from {sorted(workspace.current_snapshot.nodes)}.",
        )
    forms_by_c, _ = resolve_node_forms(
        workspace, args.node_id, concept_ids=args.concept_ids
    )
    if not forms_by_c:
        raise ToolInputError(
            f"Node {args.node_id!r} has no active forms to test.",
            code="empty-scope",
            remediation="Specify a leaf taxon or an internal node with a drafted proto-lexicon.",
        )

    attested_tones = sorted(
        {
            tok
            for flist in forms_by_c.values()
            for f in flist
            for tok in f.segments
            if is_chao_tone_token(tok)
        }
    )
    engine = ForwardRuleEngine(
        phoneme_classes=_workspace_phoneme_classes(workspace),
        tone_inventory=attested_tones or None,
    )
    parsed_rules = []
    for idx, spec in enumerate(args.rules, start=1):
        rid = spec.rule_id or f"p{idx}"
        try:
            parsed_rules.append(
                engine.parse(spec.dsl, operation=spec.operation, rule_id=rid, tier=spec.tier)
            )
        except ValueError as err:
            raise ToolInputError(
                f"Invalid cascade rule DSL on rules[{idx - 1}] ({spec.dsl!r}): {err}",
                code="dsl-parse-error",
                remediation="Fix the rule syntax and retry.",
            ) from err

    apps_by_rule: dict[str, int] = {r.rule_id: 0 for r in parsed_rules}
    total = 0
    changed = 0
    samples: list[SoundLawSampleDiff] = []
    for cid, flist in sorted(forms_by_c.items()):
        for f in flist:
            total += 1
            trace = engine.apply_cascade(parsed_rules, f.segments, concept_id=cid, parent_form_id=f.form_id)
            for step in trace.steps:
                if step.applied:
                    apps_by_rule[step.rule_id] += 1
            if trace.predicted_segments != trace.input_segments:
                changed += 1
                if len(samples) < args.max_samples:
                    samples.append(
                        SoundLawSampleDiff(
                            concept_id=cid,
                            input_segments=trace.input_segments,
                            output_segments=trace.predicted_segments,
                            status="applied",
                        )
                    )

    return WorkspaceTestRuleCascadeResult(
        rev=workspace.rev,
        node_id=args.node_id,
        rule_ids=tuple(r.rule_id for r in parsed_rules),
        total_forms=total,
        changed_form_count=changed,
        applications_by_rule=apps_by_rule,
        changed_samples=tuple(samples),
    )


def chronology_tool_specs() -> tuple[ToolSpec, ...]:
    """Return ``ToolSpec``s for all 5 M4 branch chronology & forward verification tools."""
    return (
        ToolSpec(
            name="edit_branch_rules",
            description=(
                "Mutate the ordered 10-op sound-change rule list on branch (parent_id -> child_id): "
                "append, insert_at, replace, remove, reorder, or batch_set (rationale strictly first)."
            ),
            args_model=EditBranchRulesArgs,
            handler=edit_branch_rules,
        ),
        ToolSpec(
            name="verify_branch_derivation",
            description=(
                "Read-only downward verification along (parent_id -> child_id) using ForwardRuleEngine: "
                "reports exact_match_rate, 28-feature NED, vacuous rules, residual clusters, and "
                "feeding/bleeding/counterbleeding pairwise order swap diagnostics (default failures_only=True)."
            ),
            args_model=VerifyBranchDerivationArgs,
            handler=verify_branch_derivation_tool,
        ),
        ToolSpec(
            name="verify_family_derivation",
            description=(
                "Read-only Root-to-Leaves forward cascade across the entire tree in 1 call, "
                "reporting end-to-end exact match/NED and pinpointing which branch introduces each leaf residual."
            ),
            args_model=VerifyFamilyDerivationArgs,
            handler=verify_family_derivation_tool,
        ),
        ToolSpec(
            name="test_sound_law",
            description=(
                "Read-only preview applying a single 10-op ForwardRuleEngine rule to a workspace node's active forms."
            ),
            args_model=WorkspaceTestSoundLawArgs,
            handler=workspace_test_sound_law,
        ),
        ToolSpec(
            name="test_rule_cascade",
            description=(
                "Read-only preview applying an ordered sequence of 10-op ForwardRuleEngine rules to a workspace node."
            ),
            args_model=WorkspaceTestRuleCascadeArgs,
            handler=workspace_test_rule_cascade,
        ),
    )


def register_chronology_tools(registry: ToolRegistry) -> ToolRegistry:
    """Register all 5 branch chronology & forward verification tools into ``registry``."""
    for spec in chronology_tool_specs():
        registry.register(spec)
    return registry


__all__ = [
    "EditBranchRulesArgs",
    "EditBranchRulesResult",
    "SoundLawSampleDiff",
    "WorkspaceCascadeRulePreviewSpec",
    "WorkspaceTestRuleCascadeArgs",
    "WorkspaceTestRuleCascadeResult",
    "WorkspaceTestSoundLawArgs",
    "WorkspaceTestSoundLawResult",
    "chronology_tool_specs",
    "edit_branch_rules",
    "register_chronology_tools",
    "verify_branch_derivation_tool",
    "verify_family_derivation_tool",
    "workspace_test_rule_cascade",
    "workspace_test_sound_law",
]
