"""Session-local immutable inventory references; all execution uses the full contract."""
from __future__ import annotations

import json

from pydantic import Field, ValidationError, model_validator

from cognate_reconstruction.agent.schemas import (
    CommitReconstructionArgs,
    TestProtoAssemblyArgs,
    TestProtoAssemblyPreview,
    TestProtoAssemblyResult,
    ToolError,
)
from cognate_reconstruction.agent.tools.errors import ToolInputError
from cognate_reconstruction.agent.tools.inventory_evidence import (
    column_bindings,
    expand_shared_claims,
    node_inventory,
)
from cognate_reconstruction.schemas.common import NonEmptyStr, WorkbenchModel
from cognate_reconstruction.schemas.evidence import digest
from cognate_reconstruction.schemas.inventory import (
    AssemblyDetail,
    CorrespondenceCommitment,
    ProtoInventorySpec,
    ResiduePolicy,
    SharedCorrespondenceClaim,
)
from cognate_reconstruction.schemas.rules import RuleEnvironment


class LocalCorrespondenceChoice(WorkbenchModel):
    """Explicit linguistic decisions; the local ID supplies only reflexes/counts."""
    set_id: NonEmptyStr = Field(description="Exact local csu-* ID under the selected evidence/overlays; csp-* requires shared_claims.")
    proto_segment: NonEmptyStr | None = Field(description="Required value, including explicit null. Never inferred from evidence.")
    confidence: float = Field(gt=0.0, le=1.0, description="Required confidence in (0, 1]; never defaulted.")
    rationale: NonEmptyStr | None = Field(
        default=None,
        description="Required on every choice when multiple expanded sets are committed; explains why this correspondence supports proto_segment.",
    )
    directionality_rationale: NonEmptyStr | None = Field(
        default=None,
        description=(
            "Required when this choice deletes material (proto_segment=null) "
            "or participates in an unconditioned cross-set merger (two or more "
            "sets with differing child reflexes assigned the same "
            "proto_segment); state proposed direction, available outgroup or "
            "structural evidence (noting when at the root without outgroups), "
            "and uncertainty."
        ),
    )
    conditioning: RuleEnvironment | None = Field(
        default=None,
        description="Optional RuleEnvironment restricting this choice to specific reconstructed proto-neighbour contexts (left, right, word_initial, word_final).",
    )
    merges_with_set_id: NonEmptyStr | None = Field(
        default=None,
        description="Optional other committed set_id in complementary distribution with this set (requires conditioning; cannot equal set_id).",
    )


class StoredAssemblyArgs(TestProtoAssemblyArgs):
    """Preview flat local choices or compatible full commitments; explicitly state a claim list, including [] for identity."""
    # The one-of rule lives only in `explicit_claim_collection`: LiteLLM's
    # Gemini conversion keeps nothing but a top-level `anyOf`, which dropped
    # every argument of this tool from Gemini requests.
    commitments: tuple[CorrespondenceCommitment, ...] = Field(
        default=(),
        description=(
            "Optional exact full local commitments (with reflexes and harness "
            "support). You must explicitly pass at least one of choices, "
            "commitments, or shared_claims (e.g. choices=[] for deliberate "
            "identity)."
        ),
    )
    choices: tuple[LocalCorrespondenceChoice, ...] = Field(
        default=(),
        description=(
            "Top-level flat list: one local set_id/value/confidence/explanation "
            "per item, not per concept or whole form. Do not nest choices "
            "inside commitments. Resolves only reflexes/support. Explicitly "
            "pass choices=[] for deliberate identity when omitting commitments "
            "and shared_claims; overlapping claims are rejected."
        ),
    )

    @model_validator(mode="after")
    def explicit_claim_collection(self):
        if not self.model_fields_set & {"choices", "commitments", "shared_claims"}:
            raise ValueError("state choices, commitments or shared_claims explicitly; [] is deliberate identity, omission is not a decision")
        return self


class StoredCommitArgs(CommitReconstructionArgs):
    """Reference the exact inspected inventory; final reporting remains explicit."""
    hypothesis_id: NonEmptyStr | None = Field(default=None, description="Same-session test_proto_assembly handle with commit_ready=true. Commit it with node_id, summary and anomalies; omit inventory, rules and overlays. To change any choice or explanation, preview a new hypothesis.")

    @model_validator(mode="after")
    def exclusive_reference(self):
        if self.hypothesis_id is not None and self.model_fields_set & {
            "inventory", "rules", "segmentation_overlay_id", "cascade_validation_call_id"
        }:
            raise ValueError("hypothesis_id commits an immutable inventory; omit payload/overlay fields and preview any edits first")
        return self


class StoredInventoryHypothesis(WorkbenchModel):
    """Serialized snapshot avoids mutable nested mappings or unvalidated model_copy edits."""
    node_id: NonEmptyStr
    spec_json: NonEmptyStr
    segmentation_overlay_id: NonEmptyStr | None
    evidence_revision: NonEmptyStr
    hypothesis_digest: NonEmptyStr
    validation_call_id: NonEmptyStr
    commit_ready: bool
    witness_evidence_digest: NonEmptyStr
    allow_high_drop_residue: bool = False


def describe_inventory_input(context):
    """Shape guidance only; never flatten a rejected claim or supply linguistic values."""
    return (
        "test_proto_assembly takes a top-level flat choices list: each item names one exact local "
        "csu-* token-correspondence row, not a whole concept/form. Supply set_id, explicit "
        "proto_segment (value or null), confidence, and the required explanations. Do not nest "
        "choices inside commitments or group them by concept. Full commitments instead require "
        "one exact reflex per active child (including nulls), harness support and the same "
        "linguistic decisions. Shared claims explicitly select csp-* pattern members. "
        "Use the current local survey IDs under the same orders/overlays; inventing IDs or support "
        "does not select evidence. To abstain, explicitly supply choices=[] or commitments=[] "
        "with the intended residue policy. No missing values, IDs or explanations are inferred."
    )


def test_stored_assembly(raw_arguments, context, call_id):
    from cognate_reconstruction.agent.tools.proto_assembly import test_proto_assembly
    args = StoredAssemblyArgs.model_validate(raw_arguments)
    sets, _ = node_inventory(context, segmentation_overlay_id=args.segmentation_overlay_id,
        alignment_overlay_id=args.alignment_overlay_id, unit_orders=args.unit_orders)
    by_id = {s.set_id: s for s in sets.sets}
    resolved = list(args.commitments)
    for choice in args.choices:
        item = by_id.get(choice.set_id)
        if item is None:
            raise ToolInputError("choice names an unknown or nonlocal correspondence set",
                code="unknown-correspondence-set",
                remediation="Survey under these exact overlays/orders. Use local csu-* IDs for choices; csp-* patterns need shared_claims with explicit members.")
        resolved.append(CorrespondenceCommitment(reflexes=item.segments, support=item.support,
            **dict(choice)))
    data = dict(args)
    data.pop("choices")
    data["commitments"] = tuple(resolved)
    full = TestProtoAssemblyArgs(**data)
    result = test_proto_assembly(full, context, call_id)
    spec = ProtoInventorySpec(child_node_ids=context.child_ids,
        **{k: v for k, v in dict(full).items() if k not in {
            "concept_ids", "detail", "segmentation_overlay_id"}})
    snapshot = StoredInventoryHypothesis(node_id=context.node_id,
        spec_json=spec.model_dump_json(), segmentation_overlay_id=full.segmentation_overlay_id,
        evidence_revision=result.evidence_revision, hypothesis_digest=result.hypothesis_digest,
        validation_call_id=call_id, commit_ready=result.commit_ready,
        witness_evidence_digest=result.witness_evidence_digest)
    handle = "hyp-" + digest([context.node_id, context.child_ids,
        snapshot.hypothesis_digest, snapshot.evidence_revision, snapshot.witness_evidence_digest])
    # Identical reinspection is safe. The hypothesis bytes never change under a handle;
    # the latest exact validation is used, as on the existing full-payload path.
    context.inventory_hypotheses.setdefault(handle, snapshot)
    result = result.model_copy(update={"hypothesis_id": handle})
    context.assembly_validations[call_id] = result
    return result


def commit_stored_hypothesis(raw_arguments, context, call_id):
    from cognate_reconstruction.agent.tools.commit_reconstruction import commit_reconstruction
    from cognate_reconstruction.agent.tools.proto_assembly import hypothesis_digest, context_evidence_digest
    args = StoredCommitArgs.model_validate(raw_arguments)
    data = dict(args)
    handle = data.pop("hypothesis_id")
    if handle is not None:
        snapshot = context.inventory_hypotheses.get(handle)
        if snapshot is None:
            raise ToolInputError("unknown same-session inventory hypothesis", code="hypothesis-unknown",
                remediation="Use hypothesis_id returned by this node's successful test_proto_assembly; handles do not cross sessions or resumes.")
        spec = ProtoInventorySpec.model_validate_json(snapshot.spec_json)
        _, reading = node_inventory(context, segmentation_overlay_id=snapshot.segmentation_overlay_id,
            alignment_overlay_id=spec.alignment_overlay_id, unit_orders=spec.unit_orders)
        if (snapshot.node_id != context.node_id or spec.child_node_ids != context.child_ids
            or reading.evidence_revision != snapshot.evidence_revision
            or context_evidence_digest(context) != snapshot.witness_evidence_digest
            or hypothesis_digest(spec, snapshot.segmentation_overlay_id) != snapshot.hypothesis_digest):
            raise ToolInputError("stored hypothesis no longer matches the current evidence", code="hypothesis-stale",
                remediation="Re-survey and preview the exact decisions under current evidence; no linguistic values are inferred or migrated.")
        if not snapshot.commit_ready:
            raise ToolInputError("stored hypothesis is executable but missing commit explanations", code="hypothesis-not-ready",
                remediation="Read missing_commit_requirements in its preview. Supply the explanations in a new preview; summary alone cannot fill per-set reasoning.")
        # Reuse ordinary checks, including exact validation coverage, rationale,
        # directionality, restoration, anomaly references and evidence bindings.
        data["inventory"] = spec.model_copy(update={"assembly_validation_call_id": snapshot.validation_call_id})
        data["segmentation_overlay_id"] = snapshot.segmentation_overlay_id
    return commit_reconstruction(CommitReconstructionArgs(**data), context, call_id)


MAX_UNACKNOWLEDGED_DROP_RESIDUE_RATE: float = 0.05


def _conditioning_key(environment: RuleEnvironment | None) -> str | None:
    return environment.model_dump_json() if environment is not None else None


class StoredAssemblyV2Args(StoredAssemblyArgs):
    """Preview flat choices, full commitments, or an incremental patch over base_hypothesis_id."""

    commitments: tuple[CorrespondenceCommitment, ...] = Field(
        default=(),
        description=(
            "Optional exact full local commitments (with reflexes and harness "
            "support). When base_hypothesis_id is omitted, explicitly pass at "
            "least one of choices, commitments, or shared_claims (e.g. "
            "choices=[] for identity); when patching base_hypothesis_id, omit "
            "unless adding or replacing local commitments."
        ),
    )
    base_hypothesis_id: NonEmptyStr | None = Field(
        default=None,
        description=(
            "Optional same-session test_proto_assembly hypothesis_id to patch "
            "incrementally. Inherits its commitments, shared_claims, "
            "residue_policy, overlays, dispositions, restorations, and "
            "unit_orders unless overridden or dropped."
        ),
    )
    drop_set_ids: tuple[NonEmptyStr, ...] = Field(
        default=(),
        description=(
            "Local csu-* set_ids to remove from base_hypothesis_id commitments "
            "and shared_claims before applying new claims."
        ),
    )
    drop_pattern_ids: tuple[NonEmptyStr, ...] = Field(
        default=(),
        description=(
            "Recurrence csp-* pattern_ids whose shared_claims are removed from "
            "base_hypothesis_id before applying new claims."
        ),
    )
    residue_policy: ResiduePolicy | None = Field(
        default=None,
        description=(
            "Policy for unaccounted columns; required when base_hypothesis_id "
            "is omitted, otherwise inherited from base_hypothesis_id unless "
            "overridden. retain_from_witness also needs an active witness."
        ),
    )
    allow_high_drop_residue: bool = Field(
        default=False,
        description=(
            "Set true only when deliberately deleting >5% unaccounted columns "
            "or whole concepts as non-inherited innovations under "
            "residue_policy='drop'; otherwise prefer "
            "residue_policy='retain_from_witness' or cover the remaining sets."
        ),
    )

    @model_validator(mode="after")
    def explicit_claim_collection(self):
        if self.base_hypothesis_id is None:
            if self.drop_set_ids or self.drop_pattern_ids:
                return self
            if not self.model_fields_set & {"choices", "commitments", "shared_claims"}:
                raise ValueError(
                    "state choices, commitments or shared_claims explicitly; "
                    "[] is deliberate identity, omission is not a decision"
                )
            if self.residue_policy is None:
                raise ValueError(
                    "residue_policy is required when base_hypothesis_id is omitted"
                )
            return self
        if "residue_policy" in self.model_fields_set and self.residue_policy is None:
            raise ValueError(
                "residue_policy cannot be null; omit it to inherit from "
                "base_hypothesis_id or state an explicit policy"
            )
        if not (self.model_fields_set - {"base_hypothesis_id"}):
            raise ValueError(
                "supply at least one patch, policy, or scope field alongside "
                "base_hypothesis_id"
            )
        return self


def describe_inventory_input_v2(context):
    """Shape guidance for stored-hypothesis-v2, including incremental hypothesis patching."""
    return (
        describe_inventory_input(context)
        + " To revise or extend an earlier same-session preview incrementally "
        "without re-emitting unchanged claims, pass base_hypothesis_id with "
        "delta choices, shared_claims, drop_set_ids (local csu-* IDs), "
        "drop_pattern_ids (recurrence csp-* IDs), or policy/scope overrides "
        "under the same evidence_revision. Under residue_policy='drop', "
        "leaving >5% unaccounted columns or erasing concepts marks "
        "commit_ready=false unless allow_high_drop_residue=true is explicitly set."
    )


def _prior_witness_hypothesis(
    context,
) -> tuple[str, str | None] | None:
    """Return the most recent same-node hypothesis handle that used retain_from_witness."""
    found: tuple[str, str | None] | None = None
    for handle, snap in context.inventory_hypotheses.items():
        if snap.node_id != context.node_id:
            continue
        try:
            prior_spec = ProtoInventorySpec.model_validate_json(snap.spec_json)
        except Exception:
            continue
        if prior_spec.residue_policy is ResiduePolicy.RETAIN_FROM_WITNESS:
            found = (handle, prior_spec.residue_witness_child_id)
    return found


def _drop_residue_commit_issue(
    context,
    spec: ProtoInventorySpec,
    *,
    segmentation_overlay_id: str | None,
    scoped_result=None,
    allow_high_drop_residue: bool = False,
    prior_witness: tuple[str, str | None] | None = None,
) -> ToolError | None:
    """Return an excessive-unaccounted-residue-drop issue when drop silently amputates >5% columns or concepts."""
    from cognate_reconstruction.agent.tools.proto_assembly import assemble_node

    asserts_anything = bool(
        spec.commitments
        or spec.shared_claims
        or spec.residue_dispositions
        or spec.restorations
        or spec.unit_orders
    )
    if (
        not asserts_anything
        or spec.residue_policy is not ResiduePolicy.DROP
        or allow_high_drop_residue
    ):
        return None

    if scoped_result is not None:
        reports = scoped_result.concepts
        total_cols = sum(r.column_count for r in reports)
        unacc_cols = sum(r.unaccounted_column_count for r in reports)
        unacc_rate = float(scoped_result.unaccounted_column_rate or 0.0)
        surviving = {r.concept_id for r in reports if r.assembled_segments}
        covered_sets = set(scoped_result.covered_set_ids)
    else:
        full_step, committed_inv = assemble_node(
            context,
            spec,
            node_id=context.node_id,
            segmentation_overlay_id=segmentation_overlay_id,
            concept_ids=(),
            summary="full-node drop residue check",
        )
        reports = full_step.assembly_reports
        total_cols = sum(r.column_count for r in reports)
        unacc_cols = sum(r.unaccounted_column_count for r in reports)
        unacc_rate = float(full_step.diagnostics.unaccounted_column_rate or 0.0)
        surviving = {d.concept_id for d in full_step.output_beam.distributions}
        covered_sets = {c.set_id for c in committed_inv.request.commitments}

    if context.child_beams:
        available_concepts = {
            d.concept_id for b in context.child_beams for d in b.distributions
        }
    else:
        available_concepts = {
            f.concept_id for lex in context.child_lexicons for f in lex.forms
        }
    missing_concepts = available_concepts - surviving
    erased_concepts: list[str] = []
    if missing_concepts:
        from cognate_reconstruction.traversal.assembler import (
            AssemblyPlan,
            resolve_columns,
        )

        inv_sets, alignment_map = node_inventory(
            context,
            segmentation_overlay_id=segmentation_overlay_id,
            alignment_overlay_id=spec.alignment_overlay_id,
            unit_orders=spec.unit_orders,
        )
        expanded = expand_shared_claims(spec, inv_sets)
        bindings = column_bindings(alignment_map, context.child_ids)
        by_reflexes: dict[
            tuple[str | None, ...], list[CorrespondenceCommitment]
        ] = {}
        for item in expanded.commitments:
            by_reflexes.setdefault(tuple(item.reflexes), []).append(item)
        plan = AssemblyPlan(
            child_node_ids=context.child_ids,
            commitments=expanded.commitments,
            residue_policy=spec.residue_policy,
            residue_witness_index=None,
            dispositions={
                (item.concept_id, item.evidence_column_id or item.column_index): item
                for item in spec.residue_dispositions
            },
            restorations={},
            overrides={},
            by_reflexes={k: tuple(v) for k, v in by_reflexes.items()},
            column_bindings={b.column_id: b for b in bindings},
            unit_orders=spec.unit_orders,
            overlay_ids=(segmentation_overlay_id, spec.alignment_overlay_id),
            contract_version="units-v2",
        )
        alns_by_concept: dict[str, list] = {}
        for aln in alignment_map.alignments:
            if aln.concept_id in missing_concepts:
                alns_by_concept.setdefault(aln.concept_id, []).append(aln)
        for cid in sorted(missing_concepts):
            alns = alns_by_concept.get(cid, ())
            if not alns:
                erased_concepts.append(cid)
                continue
            has_unaccounted_col = False
            for aln in alns:
                by_var = {
                    m.variety_id: m.aligned_segments
                    for m in aln.members
                    if not m.is_anchor
                }
                width = max((len(r) for r in by_var.values()), default=0)
                rows = tuple(
                    by_var.get(ch_id, (None,) * width)
                    for ch_id in context.child_ids
                )
                _, col_stats = resolve_columns(
                    rows,
                    cid,
                    plan,
                    evidence_columns=aln.evidence_columns,
                )
                if col_stats.unaccounted > 0:
                    has_unaccounted_col = True
                    break
            if has_unaccounted_col:
                erased_concepts.append(cid)

    truncated_concepts = sorted(
        {r.concept_id for r in reports if r.unaccounted_column_count > 0}
        | set(erased_concepts)
    )
    if (
        unacc_rate <= MAX_UNACKNOWLEDGED_DROP_RESIDUE_RATE
        and not erased_concepts
    ):
        return None

    reversion_note = ""
    if prior_witness is not None:
        prior_handle, prior_child = prior_witness
        reversion_note = (
            f" Warning: earlier preview {prior_handle!r} at this node used "
            f"residue_policy='retain_from_witness' "
            f"(residue_witness_child_id={prior_child!r}), and this call "
            "reverted to residue_policy='drop'."
        )
    if unacc_rate > MAX_UNACKNOWLEDGED_DROP_RESIDUE_RATE:
        erased_note = (
            f" and completely erases {len(erased_concepts)} concept(s) ({erased_concepts[:8]})"
            if erased_concepts
            else ""
        )
        msg = (
            f"residue_policy='drop' leaves {unacc_cols}/{total_cols} assembled "
            f"column(s) ({unacc_rate:.1%}) unaccounted across "
            f"{len(truncated_concepts)} concept(s){erased_note}, exceeding the "
            f"{MAX_UNACKNOWLEDGED_DROP_RESIDUE_RATE:.0%} unacknowledged drop "
            f"threshold and truncating assembled proto-forms.{reversion_note}"
        )
    else:
        msg = (
            f"residue_policy='drop' completely erases {len(erased_concepts)} "
            f"concept(s) ({erased_concepts[:8]}) whose columns fell through "
            "to residue_policy='drop' without explicit acknowledgement, "
            f"truncating the proto-lexicon.{reversion_note}"
        )
    remediation = (
        "Patch this hypothesis via base_hypothesis_id with "
        "residue_policy='retain_from_witness' and an active "
        f"residue_witness_child_id ({list(context.child_ids)}), add "
        "shared_claims / choices / residue_dispositions so unaccounted "
        f"columns are <= {MAX_UNACKNOWLEDGED_DROP_RESIDUE_RATE:.0%} with 0 "
        "erased concepts, or set allow_high_drop_residue=true only if "
        "deleting all unexplained columns is deliberate."
    )
    return ToolError(
        error_type="ToolInputError",
        message=msg,
        code="excessive-unaccounted-residue-drop",
        remediation=remediation,
    )


def _finalize_v2_assembly_result(
    full: TestProtoAssemblyArgs,
    context,
    call_id: str,
    *,
    allow_high_drop_residue: bool,
    prior_witness: tuple[str, str | None] | None,
):
    from cognate_reconstruction.agent.tools.proto_assembly import test_proto_assembly

    result = test_proto_assembly(full, context, call_id)
    spec = ProtoInventorySpec(
        child_node_ids=context.child_ids,
        **{
            k: v
            for k, v in dict(full).items()
            if k not in {"concept_ids", "detail", "segmentation_overlay_id"}
        },
    )
    drop_issue = _drop_residue_commit_issue(
        context,
        spec,
        segmentation_overlay_id=full.segmentation_overlay_id,
        scoped_result=(result if not full.concept_ids else None),
        allow_high_drop_residue=allow_high_drop_residue,
        prior_witness=prior_witness,
    )
    if drop_issue is not None:
        result = result.model_copy(
            update={
                "commit_ready": False,
                "missing_commit_requirements": (
                    *result.missing_commit_requirements,
                    drop_issue,
                ),
            }
        )
    snapshot = StoredInventoryHypothesis(
        node_id=context.node_id,
        spec_json=spec.model_dump_json(),
        segmentation_overlay_id=full.segmentation_overlay_id,
        evidence_revision=result.evidence_revision,
        hypothesis_digest=result.hypothesis_digest,
        validation_call_id=call_id,
        commit_ready=result.commit_ready,
        witness_evidence_digest=result.witness_evidence_digest,
        allow_high_drop_residue=allow_high_drop_residue,
    )
    handle_material = [
        context.node_id,
        context.child_ids,
        snapshot.hypothesis_digest,
        snapshot.evidence_revision,
        snapshot.witness_evidence_digest,
    ]
    if allow_high_drop_residue:
        handle_material.append(True)
    handle = "hyp-" + digest(handle_material)
    existing = context.inventory_hypotheses.get(handle)
    if existing is None or (snapshot.commit_ready and not existing.commit_ready):
        context.inventory_hypotheses[handle] = snapshot
    result = result.model_copy(update={"hypothesis_id": handle})
    context.assembly_validations[call_id] = result
    if full.detail is AssemblyDetail.SUMMARY:
        return TestProtoAssemblyPreview.model_construct(
            **{
                field_name: getattr(result, field_name)
                for field_name in TestProtoAssemblyResult.model_fields
            }
        )
    return result


def _validate_v2_args(raw_arguments) -> StoredAssemblyV2Args:
    if isinstance(raw_arguments, StoredAssemblyV2Args):
        return raw_arguments
    if isinstance(raw_arguments, dict):
        try:
            return StoredAssemblyV2Args.model_validate(raw_arguments)
        except ValidationError:
            try:
                payload = json.dumps(raw_arguments)
            except TypeError:
                raise
            return StoredAssemblyV2Args.model_validate_json(payload)
    return StoredAssemblyV2Args.model_validate(raw_arguments)


def test_stored_assembly_v2(raw_arguments, context, call_id):
    from cognate_reconstruction.agent.tools.proto_assembly import (
        context_evidence_digest,
        hypothesis_digest,
    )

    args = _validate_v2_args(raw_arguments)
    prior_witness = _prior_witness_hypothesis(context)
    if args.base_hypothesis_id is None:
        if args.drop_set_ids or args.drop_pattern_ids:
            raise ToolInputError(
                "drop_set_ids and drop_pattern_ids require base_hypothesis_id",
                code="invalid-hypothesis-patch",
                remediation=(
                    "Pass base_hypothesis_id from an earlier same-session "
                    "test_proto_assembly call to drop sets or patterns "
                    "incrementally, or omit drop_set_ids and drop_pattern_ids "
                    "when starting a fresh hypothesis."
                ),
            )
        fresh_fields = {
            k: getattr(args, k)
            for k in args.model_fields_set
            if k
            not in {
                "base_hypothesis_id",
                "drop_set_ids",
                "drop_pattern_ids",
                "allow_high_drop_residue",
            }
        }
        v1_args = StoredAssemblyArgs(**fresh_fields)
        sets, _ = node_inventory(
            context,
            segmentation_overlay_id=v1_args.segmentation_overlay_id,
            alignment_overlay_id=v1_args.alignment_overlay_id,
            unit_orders=v1_args.unit_orders,
        )
        by_id = {s.set_id: s for s in sets.sets}
        resolved = list(v1_args.commitments)
        for choice in v1_args.choices:
            item = by_id.get(choice.set_id)
            if item is None:
                raise ToolInputError(
                    "choice names an unknown or nonlocal correspondence set",
                    code="unknown-correspondence-set",
                    remediation=(
                        "Survey under these exact overlays/orders. Use local "
                        "csu-* IDs for choices; csp-* patterns need "
                        "shared_claims with explicit members."
                    ),
                )
            resolved.append(
                CorrespondenceCommitment(
                    reflexes=item.segments, support=item.support, **dict(choice)
                )
            )
        data = dict(v1_args)
        data.pop("choices")
        data["commitments"] = tuple(resolved)
        return _finalize_v2_assembly_result(
            TestProtoAssemblyArgs(**data),
            context,
            call_id,
            allow_high_drop_residue=args.allow_high_drop_residue,
            prior_witness=prior_witness,
        )

    base_snapshot = context.inventory_hypotheses.get(args.base_hypothesis_id)
    if base_snapshot is None:
        raise ToolInputError(
            "unknown same-session base_hypothesis_id",
            code="hypothesis-unknown",
            remediation=(
                "Use a hypothesis_id returned by an earlier successful "
                "test_proto_assembly call at this node in the current session; "
                "handles do not cross nodes, sessions, or resumes."
            ),
        )
    base_spec = ProtoInventorySpec.model_validate_json(base_snapshot.spec_json)
    if (
        base_snapshot.node_id != context.node_id
        or tuple(base_spec.child_node_ids) != tuple(context.child_ids)
    ):
        raise ToolInputError(
            "base_hypothesis_id does not match the current node or active children",
            code="hypothesis-stale",
            remediation=(
                "Start a fresh test_proto_assembly hypothesis for this node; "
                "handles are scoped to one node and child order."
            ),
        )

    explicit = args.model_fields_set
    segmentation_overlay_id = (
        args.segmentation_overlay_id
        if "segmentation_overlay_id" in explicit
        else base_snapshot.segmentation_overlay_id
    )
    alignment_overlay_id = (
        args.alignment_overlay_id
        if "alignment_overlay_id" in explicit
        else base_spec.alignment_overlay_id
    )
    unit_orders = (
        args.unit_orders if "unit_orders" in explicit else base_spec.unit_orders
    )
    residue_policy = (
        args.residue_policy
        if "residue_policy" in explicit
        else base_spec.residue_policy
    )
    assert residue_policy is not None
    if "residue_witness_child_id" in explicit:
        residue_witness_child_id = args.residue_witness_child_id
    elif "residue_policy" in explicit and residue_policy is ResiduePolicy.DROP:
        residue_witness_child_id = None
    else:
        residue_witness_child_id = base_spec.residue_witness_child_id
    residue_dispositions = (
        args.residue_dispositions
        if "residue_dispositions" in explicit
        else base_spec.residue_dispositions
    )
    restorations = (
        args.restorations if "restorations" in explicit else base_spec.restorations
    )
    if "allow_high_drop_residue" in explicit:
        allow_high_drop_residue = args.allow_high_drop_residue
    elif (
        residue_policy is ResiduePolicy.DROP
        and base_spec.residue_policy is ResiduePolicy.DROP
    ):
        allow_high_drop_residue = base_snapshot.allow_high_drop_residue
    else:
        allow_high_drop_residue = False

    sets, current_reading = node_inventory(
        context,
        segmentation_overlay_id=segmentation_overlay_id,
        alignment_overlay_id=alignment_overlay_id,
        unit_orders=unit_orders,
    )
    if current_reading.evidence_revision != base_snapshot.evidence_revision:
        raise ToolInputError(
            "base_hypothesis_id belongs to an earlier evidence_revision; "
            "re-survey and start a fresh inventory when changing overlays or "
            "unit_orders",
            code="hypothesis-stale",
            remediation=(
                "Changing segmentation_overlay_id, alignment_overlay_id, "
                "unit_orders, or underlying forms creates a new "
                "evidence_revision with new local set_ids. Re-run "
                "summarize_correspondences and preview a fresh inventory "
                "without base_hypothesis_id."
            ),
        )
    if (
        context_evidence_digest(context) != base_snapshot.witness_evidence_digest
        or hypothesis_digest(base_spec, base_snapshot.segmentation_overlay_id)
        != base_snapshot.hypothesis_digest
    ):
        raise ToolInputError(
            "stored base hypothesis no longer matches the current evidence",
            code="hypothesis-stale",
            remediation=(
                "Re-survey and preview a fresh hypothesis under current "
                "evidence; no linguistic values are inferred or migrated."
            ),
        )

    by_id = {s.set_id: s for s in sets.sets}
    incoming_local: list[CorrespondenceCommitment] = list(args.commitments)
    for choice in args.choices:
        item = by_id.get(choice.set_id)
        if item is None:
            raise ToolInputError(
                "choice names an unknown or nonlocal correspondence set",
                code="unknown-correspondence-set",
                remediation=(
                    "Survey under these exact overlays/orders. Use local csu-* "
                    "IDs for choices; csp-* patterns need shared_claims with "
                    "explicit members."
                ),
            )
        incoming_local.append(
            CorrespondenceCommitment(
                reflexes=item.segments, support=item.support, **dict(choice)
            )
        )

    # Validate that incoming claims do not overlap with themselves in the same call.
    incoming_check_spec = ProtoInventorySpec(
        child_node_ids=context.child_ids,
        commitments=tuple(incoming_local),
        shared_claims=args.shared_claims,
        residue_policy=ResiduePolicy.DROP,
    )
    expand_shared_claims(incoming_check_spec, sets)

    patched_local: list[CorrespondenceCommitment] = list(base_spec.commitments)
    patched_shared: list[SharedCorrespondenceClaim] = list(base_spec.shared_claims)

    if args.drop_pattern_ids:
        dropped_patterns = set(args.drop_pattern_ids)
        patched_shared = [
            claim
            for claim in patched_shared
            if claim.pattern_id not in dropped_patterns
        ]

    if args.drop_set_ids:
        dropped_sets = set(args.drop_set_ids)
        patched_local = [
            item for item in patched_local if item.set_id not in dropped_sets
        ]
        next_shared: list[SharedCorrespondenceClaim] = []
        for claim in patched_shared:
            remaining = tuple(
                mid for mid in claim.member_set_ids if mid not in dropped_sets
            )
            if remaining:
                next_shared.append(
                    claim
                    if len(remaining) == len(claim.member_set_ids)
                    else claim.model_copy(update={"member_set_ids": remaining})
                )
        patched_shared = next_shared

    for incoming_claim in args.shared_claims:
        ckey = _conditioning_key(incoming_claim.conditioning)
        claimed_members = set(incoming_claim.member_set_ids)
        patched_local = [
            item
            for item in patched_local
            if not (
                item.set_id in claimed_members
                and _conditioning_key(item.conditioning) == ckey
            )
        ]
        next_shared = []
        for existing in patched_shared:
            existing_ckey = _conditioning_key(existing.conditioning)
            if (
                existing.pattern_id == incoming_claim.pattern_id
                and existing_ckey == ckey
            ):
                continue
            if existing_ckey == ckey:
                remaining = tuple(
                    mid
                    for mid in existing.member_set_ids
                    if mid not in claimed_members
                )
                if remaining:
                    next_shared.append(
                        existing
                        if len(remaining) == len(existing.member_set_ids)
                        else existing.model_copy(update={"member_set_ids": remaining})
                    )
            else:
                next_shared.append(existing)
        next_shared.append(incoming_claim)
        patched_shared = next_shared

    for incoming_item in incoming_local:
        ckey = _conditioning_key(incoming_item.conditioning)
        next_shared = []
        for existing in patched_shared:
            if _conditioning_key(existing.conditioning) == ckey:
                remaining = tuple(
                    mid
                    for mid in existing.member_set_ids
                    if mid != incoming_item.set_id
                )
                if remaining:
                    next_shared.append(
                        existing
                        if len(remaining) == len(existing.member_set_ids)
                        else existing.model_copy(update={"member_set_ids": remaining})
                    )
            else:
                next_shared.append(existing)
        patched_shared = next_shared

        replaced = False
        for idx, existing_local in enumerate(patched_local):
            if (
                existing_local.set_id == incoming_item.set_id
                and _conditioning_key(existing_local.conditioning) == ckey
            ):
                patched_local[idx] = incoming_item
                replaced = True
                break
        if not replaced:
            patched_local.append(incoming_item)

    full = TestProtoAssemblyArgs(
        unit_orders=unit_orders,
        shared_claims=tuple(patched_shared),
        commitments=tuple(patched_local),
        restorations=restorations,
        residue_policy=residue_policy,
        residue_witness_child_id=residue_witness_child_id,
        residue_dispositions=residue_dispositions,
        concept_ids=args.concept_ids,
        segmentation_overlay_id=segmentation_overlay_id,
        alignment_overlay_id=alignment_overlay_id,
        detail=args.detail,
    )
    return _finalize_v2_assembly_result(
        full,
        context,
        call_id,
        allow_high_drop_residue=allow_high_drop_residue,
        prior_witness=prior_witness,
    )


def commit_stored_hypothesis_v2(raw_arguments, context, call_id):
    from cognate_reconstruction.agent.tools.proto_assembly import (
        context_evidence_digest,
        hypothesis_digest,
    )

    args = StoredCommitArgs.model_validate(raw_arguments)
    if args.hypothesis_id is not None:
        snapshot = context.inventory_hypotheses.get(args.hypothesis_id)
        if snapshot is not None and not snapshot.commit_ready:
            prior_preview = context.assembly_validations.get(
                snapshot.validation_call_id
            )
            drop_reqs = [
                req
                for req in (
                    prior_preview.missing_commit_requirements
                    if prior_preview is not None
                    else ()
                )
                if req.code == "excessive-unaccounted-residue-drop"
            ]
            if drop_reqs:
                raise ToolInputError(
                    "stored hypothesis is not commit_ready: "
                    + drop_reqs[0].message,
                    code="hypothesis-not-ready",
                    remediation=drop_reqs[0].remediation,
                )
        return commit_stored_hypothesis(raw_arguments, context, call_id)
    if (
        args.inventory is not None
        and context.commit is None
        and args.node_id == context.node_id
        and tuple(args.inventory.child_node_ids) == tuple(context.child_ids)
    ):
        spec = args.inventory
        expected = hypothesis_digest(spec, args.segmentation_overlay_id)
        witnesses = context_evidence_digest(context)
        has_matching_preview = any(
            preview.hypothesis_digest == expected
            and preview.witness_evidence_digest == witnesses
            for preview in context.assembly_validations.values()
        )
        acknowledged = any(
            snap.node_id == context.node_id
            and snap.hypothesis_digest == expected
            and snap.witness_evidence_digest == witnesses
            and snap.allow_high_drop_residue
            for snap in context.inventory_hypotheses.values()
        )
        if has_matching_preview and not acknowledged:
            drop_issue = _drop_residue_commit_issue(
                context,
                spec,
                segmentation_overlay_id=args.segmentation_overlay_id,
                allow_high_drop_residue=False,
                prior_witness=_prior_witness_hypothesis(context),
            )
            if drop_issue is not None:
                raise ToolInputError(
                    drop_issue.message,
                    code=drop_issue.code,
                    remediation=drop_issue.remediation,
                )
    return commit_stored_hypothesis(raw_arguments, context, call_id)
