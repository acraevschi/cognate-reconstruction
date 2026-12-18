"""Session-local immutable inventory references; all execution uses the full contract."""
from __future__ import annotations

from collections.abc import Mapping
import json
from typing import Any

from pydantic import ConfigDict, Field, ValidationError, ValidationInfo, field_validator, model_validator

from cognate_reconstruction.agent.schemas import (
    CommitReconstructionArgs,
    TestProtoAssemblyArgs,
    TestProtoAssemblyDeltaPreview,
    TestProtoAssemblyPreview,
    TestProtoAssemblyResult,
    ToolError,
)
from cognate_reconstruction.agent.tools.errors import ToolInputError
from cognate_reconstruction.agent.tools.inventory_evidence import (
    column_bindings,
    desugar_conditioning_or_reject,
    expand_shared_claims,
    node_inventory,
    resolve_and_desugar_spec,
)
from cognate_reconstruction.alignment.short_ids import (
    is_local_set_id,
    is_pattern_id,
)
from cognate_reconstruction.schemas.common import (
    NonEmptyStr,
    WorkbenchModel,
    order_json_schema_properties,
)
from cognate_reconstruction.schemas.evidence import digest
from cognate_reconstruction.schemas.inventory import (
    AssemblyDetail,
    CorrespondenceCommitment,
    ProtoInventorySpec,
    ResidueDisposition,
    ResiduePolicy,
    SegmentRestoration,
    SharedCorrespondenceClaim,
    SpanDisposition,
    conditioning_to_env,
    normalize_conditioning_string,
    validate_live_proto_segment,
)
from cognate_reconstruction.schemas.phoneme_classes import (
    PhonemeClassDefinition,
    PhonemeClassRegistry,
)
from cognate_reconstruction.schemas.rules import RuleEnvironment


class LocalCorrespondenceChoice(WorkbenchModel):
    """Explicit linguistic decisions; the local ID supplies only reflexes/counts."""
    set_id: NonEmptyStr = Field(description="Exact local U* ID under the selected evidence/overlays; P* requires shared_claims.")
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
    proto_segment: NonEmptyStr | None = Field(description="Required value, including explicit null. Never inferred from evidence.")
    confidence: float = Field(gt=0.0, le=1.0, description="Required confidence in (0, 1]; never defaulted.")
    conditioning: NonEmptyStr | None = Field(
        default=None,
        description=(
            "Compact conditioning environment in reconstructed proto-space "
            "(e.g. 'ʔ _', '_ {i, e}', '{p, t, k, ʔ} _', '# _', '_ #', or '$CLASS_ID _'); "
            "null/omit for unconditioned elsewhere branch."
        ),
    )
    merges_with_set_id: NonEmptyStr | None = Field(
        default=None,
        description="Optional other committed set_id in complementary distribution with this set (requires conditioning; cannot equal set_id).",
    )

    @field_validator("proto_segment", mode="before")
    @classmethod
    def _validate_proto_segment(cls, value: object, info: ValidationInfo) -> object:
        return validate_live_proto_segment(value, info)

    @field_validator("conditioning", mode="before")
    @classmethod
    def _normalize_conditioning(cls, value: object, info: ValidationInfo) -> object:
        return normalize_conditioning_string(value, info)

    def model_copy(
        self,
        *,
        update: Mapping[str, Any] | None = None,
        deep: bool = False,
    ) -> LocalCorrespondenceChoice:
        if update is not None and "conditioning" in update:
            update = {
                **update,
                "conditioning": normalize_conditioning_string(update["conditioning"]),
            }
        return super().model_copy(update=update, deep=deep)


class StoredAssemblyArgs(TestProtoAssemblyArgs):
    """Preview flat choices, full commitments, or an incremental patch over base_hypothesis_id."""
    model_config = ConfigDict(
        json_schema_extra=order_json_schema_properties(
            (
                "base_hypothesis_id",
                "segmentation_overlay_id",
                "alignment_overlay_id",
                "concept_ids",
                "unit_orders",
                "phoneme_classes",
                "drop_phoneme_class_ids",
                "drop_pattern_ids",
                "drop_set_ids",
                "drop_span_disposition_ids",
                "drop_residue_disposition_keys",
                "drop_restoration_keys",
                "shared_claims",
                "choices",
                "commitments",
                "restorations",
                "residue_policy",
                "residue_witness_child_id",
                "residue_dispositions",
                "span_dispositions",
                "detail",
                "allow_high_drop_residue",
            )
        )
    )
    # The one-of rule lives only in `explicit_claim_collection`: LiteLLM's
    # Gemini conversion keeps nothing but a top-level `anyOf`, which dropped
    # every argument of this tool from Gemini requests.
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
    choices: tuple[LocalCorrespondenceChoice, ...] = Field(
        default=(),
        description=(
            "Top-level flat list: one local set_id/explanation/value/confidence "
            "per item, not per concept or whole form. Do not nest choices "
            "inside commitments. Resolves only reflexes/support. Explicitly "
            "pass choices=[] for deliberate identity when omitting commitments "
            "and shared_claims; overlapping claims are rejected."
        ),
    )
    drop_set_ids: tuple[NonEmptyStr, ...] = Field(
        default=(),
        description=(
            "Local U* set_ids to remove from base_hypothesis_id commitments "
            "and shared_claims before applying new claims."
        ),
    )
    drop_pattern_ids: tuple[NonEmptyStr, ...] = Field(
        default=(),
        description=(
            "Recurrence P* pattern_ids whose shared_claims are removed from "
            "base_hypothesis_id before applying new claims."
        ),
    )
    span_dispositions: tuple[SpanDisposition, ...] = Field(
        default=(),
        description=(
            "Optional atomic retain/drop dispositions for peripheral single-witness "
            "spans identified by peripheral_span_id. When patching base_hypothesis_id, "
            "entries are merged incrementally by (concept_id, peripheral_span_id) "
            "instead of replacing prior span_dispositions."
        ),
    )
    drop_span_disposition_ids: tuple[NonEmptyStr, ...] = Field(
        default=(),
        description="Peripheral span IDs (pspan-* or '<concept_id>:<pspan-*>') to remove from base_hypothesis_id's span_dispositions.",
    )
    drop_residue_disposition_keys: tuple[NonEmptyStr, ...] = Field(
        default=(),
        description="Residue disposition keys ('<concept_id>:<evidence_column_id>' or '<concept_id>:<column_index>') to remove from base_hypothesis_id's residue_dispositions.",
    )
    drop_restoration_keys: tuple[NonEmptyStr, ...] = Field(
        default=(),
        description="Restoration keys ('<concept_id>:<before_evidence_column_id>' or '<concept_id>:<before_column_index>') to remove from base_hypothesis_id's restorations.",
    )
    drop_phoneme_class_ids: tuple[NonEmptyStr, ...] = Field(
        default=(),
        description="Class IDs to remove from base_hypothesis_id's phoneme_classes in model mode.",
    )
    residue_policy: ResiduePolicy | None = Field(
        default=None,
        description=(
            "Policy for unaccounted columns; required when base_hypothesis_id "
            "is omitted, otherwise inherited from base_hypothesis_id unless "
            "overridden. retain_from_witness also needs an active witness."
        ),
    )

    @model_validator(mode="after")
    def explicit_claim_collection(self):
        if self.base_hypothesis_id is None:
            if (
                self.drop_set_ids
                or self.drop_pattern_ids
                or self.drop_span_disposition_ids
                or self.drop_residue_disposition_keys
                or self.drop_restoration_keys
                or self.drop_phoneme_class_ids
            ):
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


StoredAssemblyV2Args = StoredAssemblyArgs


class StoredCommitArgs(CommitReconstructionArgs):
    """Reference the exact inspected inventory; final reporting remains explicit."""
    model_config = ConfigDict(
        json_schema_extra=order_json_schema_properties(
            (
                "node_id",
                "summary",
                "hypothesis_id",
                "segmentation_overlay_id",
                "cascade_validation_call_id",
                "rules",
                "inventory",
                "anomalies",
            )
        )
    )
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
    raw_spec_json: NonEmptyStr | None = None
    segmentation_overlay_id: NonEmptyStr | None
    evidence_revision: NonEmptyStr
    hypothesis_digest: NonEmptyStr
    validation_call_id: NonEmptyStr
    commit_ready: bool
    witness_evidence_digest: NonEmptyStr
    allow_high_drop_residue: bool = False


def describe_inventory_input(context):
    """Shape guidance for stored-hypothesis, including incremental hypothesis patching."""
    return (
        "test_proto_assembly takes a top-level flat choices list: each item names one exact local "
        "U* token-correspondence row, not a whole concept/form. Supply set_id, the required "
        "explanations, explicit proto_segment (value or null), and confidence. Do not nest "
        "choices inside commitments or group them by concept. Full commitments instead require "
        "one exact reflex per active child (including nulls), harness support and the same "
        "linguistic decisions. Shared claims cover P* pattern members: omit member_set_ids "
        "to auto-expand all current U* members of pattern_id (optionally passing "
        "exclude_set_ids), or supply an explicit member_set_ids subset. "
        "Use the current local survey IDs under the same orders/overlays; inventing IDs or support "
        "does not select evidence. To abstain, explicitly supply choices=[] or commitments=[] "
        "with the intended residue policy. No missing values, IDs or explanations are inferred."
        " To revise or extend an earlier same-session preview incrementally "
        "without re-emitting unchanged claims, pass base_hypothesis_id with "
        "delta choices, shared_claims, drop_set_ids (local U* IDs), "
        "drop_pattern_ids (recurrence P* IDs), or policy/scope overrides "
        "under the same evidence_revision. Under residue_policy='drop', "
        "leaving >5% unaccounted columns or erasing concepts marks "
        "commit_ready=false unless allow_high_drop_residue=true is explicitly set."
    )


describe_inventory_input_v2 = describe_inventory_input


MAX_UNACKNOWLEDGED_DROP_RESIDUE_RATE: float = 0.05


def _raw_conditioning_of(item: object) -> RuleEnvironment | str | None:
    deferred = getattr(item, "_deferred_conditioning", None)
    if deferred is not None:
        return deferred
    return getattr(item, "conditioning", None)


def _conditioning_key(
    environment: RuleEnvironment | str | None,
    *,
    registry: PhonemeClassRegistry | None = None,
    mode: str = "off",
) -> str | None:
    if environment is None:
        return None
    if isinstance(environment, str) and "$" in environment:
        if registry is not None and mode != "off":
            try:
                env = conditioning_to_env(
                    environment,
                    phoneme_classes=registry.as_parser_map(),
                    phoneme_class_mode=mode,
                )
                return env.model_dump_json() if env is not None else None
            except ValueError:
                return environment
        return environment
    env = conditioning_to_env(environment)
    return env.model_dump_json() if env is not None else None


def _choice_to_commitment(
    choice: LocalCorrespondenceChoice,
    item,
    *,
    registry: PhonemeClassRegistry | None = None,
    mode: str = "off",
    preserve_symbolic: bool = False,
) -> CorrespondenceCommitment:
    choice_data = dict(choice)
    active_registry = registry if registry is not None else PhonemeClassRegistry(())
    env = desugar_conditioning_or_reject(
        choice.conditioning,
        registry=active_registry,
        mode=mode,
        fallback_code="dsl-parse-error",
    )
    if (
        preserve_symbolic
        and isinstance(choice.conditioning, str)
        and "$" in choice.conditioning
    ):
        choice_data["conditioning"] = choice.conditioning
    else:
        choice_data["conditioning"] = env
    try:
        return CorrespondenceCommitment(
            reflexes=item.segments,
            support=item.support,
            **choice_data,
        )
    except ValidationError as error:
        msg = str(error)
        is_split_error = (
            "conditioned split" in msg or "merge with itself" in msg
        )
        raise ToolInputError(
            msg,
            code=(
                "non-complementary-split"
                if is_split_error
                else "invalid-correspondence-choice"
            ),
            remediation=(
                "A choice with merges_with_set_id must specify a non-empty "
                "conditioning environment (not '_' or null) and name a "
                "distinct partner set_id."
                if is_split_error
                else "Check set_id, proto_segment, confidence, and conditioning on the choice."
            ),
        ) from error


def _resolved_shared_members(
    claim: SharedCorrespondenceClaim,
    patterns_by_id: dict,
) -> set[str]:
    if claim.member_set_ids is not None:
        return set(claim.member_set_ids)
    pattern = patterns_by_id.get(claim.pattern_id)
    if pattern is None:
        return set()
    return set(pattern.member_set_ids) - set(claim.exclude_set_ids)


def _carve_shared_claim(
    claim: SharedCorrespondenceClaim,
    remove_ids: set[str],
    patterns_by_id: dict,
) -> SharedCorrespondenceClaim | None:
    """Remove `remove_ids` from `claim`, returning `None` if no members remain."""
    if claim.member_set_ids is not None:
        remaining = tuple(
            mid for mid in claim.member_set_ids if mid not in remove_ids
        )
        if not remaining:
            return None
        return (
            claim
            if len(remaining) == len(claim.member_set_ids)
            else claim.model_copy(update={"member_set_ids": remaining})
        )
    pattern = patterns_by_id.get(claim.pattern_id)
    pattern_members = set(pattern.member_set_ids) if pattern is not None else set()
    to_exclude = remove_ids & pattern_members
    existing_excludes = set(claim.exclude_set_ids)
    new_excludes = existing_excludes | to_exclude
    if pattern_members <= new_excludes:
        return None
    if new_excludes == existing_excludes:
        return claim
    return claim.model_copy(update={"exclude_set_ids": tuple(sorted(new_excludes))})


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
        or spec.span_dispositions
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
        span_kwargs = (
            {
                "span_dispositions": {
                    (item.concept_id, item.peripheral_span_id): item
                    for item in spec.span_dispositions
                }
            }
            if "span_dispositions" in getattr(AssemblyPlan, "__dataclass_fields__", {})
            else {}
        )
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
            **span_kwargs,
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


def _finalize_stored_assembly_result(
    full: TestProtoAssemblyArgs,
    context,
    call_id: str,
    *,
    allow_high_drop_residue: bool,
    prior_witness: tuple[str, str | None] | None,
    base_result: TestProtoAssemblyResult | None = None,
    base_hypothesis_id: str | None = None,
):
    from cognate_reconstruction.agent.tools.proto_assembly import test_proto_assembly

    full_with_flag = (
        full
        if full.allow_high_drop_residue == allow_high_drop_residue
        else full.model_copy(update={"allow_high_drop_residue": allow_high_drop_residue})
    )
    # Run test_proto_assembly to populate full validation state in context.assembly_validations[call_id]
    _ = test_proto_assembly(full_with_flag, context, call_id)
    result = context.assembly_validations[call_id]
    raw_spec = ProtoInventorySpec(
        child_node_ids=context.child_ids,
        **{
            k: v
            for k, v in dict(full_with_flag).items()
            if k not in {"concept_ids", "detail", "segmentation_overlay_id", "allow_high_drop_residue"}
        },
    )
    spec, _registry, _warnings = resolve_and_desugar_spec(
        context,
        raw_spec,
        segmentation_overlay_id=full_with_flag.segmentation_overlay_id,
        allow_locked_file_match=True,
    )
    if not any(
        req.code == "excessive-unaccounted-residue-drop"
        for req in result.missing_commit_requirements
    ):
        drop_issue = _drop_residue_commit_issue(
            context,
            spec,
            segmentation_overlay_id=full_with_flag.segmentation_overlay_id,
            scoped_result=(result if not full_with_flag.concept_ids else None),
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
        raw_spec_json=raw_spec.model_dump_json(),
        segmentation_overlay_id=full_with_flag.segmentation_overlay_id,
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
    handle = context.allocate_hypothesis_id(digest(handle_material))
    existing = context.inventory_hypotheses.get(handle)
    if existing is None or (snapshot.commit_ready and not existing.commit_ready):
        context.inventory_hypotheses[handle] = snapshot
    result = result.model_copy(update={"hypothesis_id": handle})
    context.assembly_validations[call_id] = result
    if full.detail is AssemblyDetail.DELTA_AND_RESIDUALS:
        preview = TestProtoAssemblyDeltaPreview.model_construct(
            **{
                field_name: getattr(result, field_name)
                for field_name in TestProtoAssemblyResult.model_fields
            }
        )
        preview._delta_base_data = (
            base_result.model_dump(mode="json") if base_result is not None else None
        )
        preview._delta_base_hypothesis_id = base_hypothesis_id
        return preview
    if full.detail is AssemblyDetail.SUMMARY:
        return TestProtoAssemblyPreview.model_construct(
            **{
                field_name: getattr(result, field_name)
                for field_name in TestProtoAssemblyResult.model_fields
            }
        )
    return result


_finalize_v2_assembly_result = _finalize_stored_assembly_result


def _residue_disposition_key(item: ResidueDisposition) -> tuple[str, str | int]:
    return (
        item.concept_id,
        item.evidence_column_id if item.evidence_column_id is not None else item.column_index,
    )


def _patch_residue_dispositions(
    base: tuple[ResidueDisposition, ...],
    incoming: tuple[ResidueDisposition, ...],
    drop_keys: tuple[str, ...],
) -> tuple[ResidueDisposition, ...]:
    patched = list(base)
    if drop_keys:
        drop_set = set(drop_keys)
        matched_drops: set[str] = set()
        kept: list[ResidueDisposition] = []
        for item in patched:
            candidates = {f"{item.concept_id}:{item.column_index}"}
            if item.evidence_column_id is not None:
                candidates.add(f"{item.concept_id}:{item.evidence_column_id}")
            hits = candidates & drop_set
            if hits:
                matched_drops.update(hits)
                continue
            kept.append(item)
        missing_drops = [key for key in drop_keys if key not in matched_drops]
        if missing_drops:
            valid_keys = [
                (
                    f"{item.concept_id}:{item.evidence_column_id}"
                    if item.evidence_column_id is not None
                    else f"{item.concept_id}:{item.column_index}"
                )
                for item in base
            ]
            raise ToolInputError(
                f"unknown residue disposition drop key(s): {missing_drops}",
                code="unknown-disposition",
                remediation=(
                    "Use exact '<concept_id>:<evidence_column_id>' or "
                    "'<concept_id>:<column_index>' keys from base_hypothesis_id. "
                    + (
                        f"Valid keys: {valid_keys}"
                        if valid_keys
                        else "base_hypothesis_id has no residue_dispositions."
                    )
                ),
            )
        patched = kept
    for item in incoming:
        key = _residue_disposition_key(item)
        replaced = False
        for idx, existing in enumerate(patched):
            same_column = existing.concept_id == item.concept_id and (
                _residue_disposition_key(existing) == key
                or (
                    existing.column_index == item.column_index
                    and (
                        existing.evidence_column_id is None
                        or item.evidence_column_id is None
                    )
                )
            )
            if same_column:
                patched[idx] = item
                replaced = True
                break
        if not replaced:
            patched.append(item)
    return tuple(patched)


def _patch_span_dispositions(
    base: tuple[SpanDisposition, ...],
    incoming: tuple[SpanDisposition, ...],
    drop_ids: tuple[str, ...],
) -> tuple[SpanDisposition, ...]:
    patched = list(base)
    if drop_ids:
        drop_set = set(drop_ids)
        matched_drops: set[str] = set()
        kept: list[SpanDisposition] = []
        for item in patched:
            candidates = {
                item.peripheral_span_id,
                f"{item.concept_id}:{item.peripheral_span_id}",
            }
            hits = candidates & drop_set
            if hits:
                matched_drops.update(hits)
                continue
            kept.append(item)
        missing_drops = [sid for sid in drop_ids if sid not in matched_drops]
        if missing_drops:
            valid_ids = [
                f"{item.concept_id}:{item.peripheral_span_id}"
                for item in base
            ]
            raise ToolInputError(
                f"unknown span disposition drop ID(s): {missing_drops}",
                code="unknown-disposition",
                remediation=(
                    "Use exact pspan-* or '<concept_id>:<pspan-*>' IDs from "
                    "base_hypothesis_id. "
                    + (
                        f"Valid IDs: {valid_ids}"
                        if valid_ids
                        else "base_hypothesis_id has no span_dispositions."
                    )
                ),
            )
        patched = kept
    for item in incoming:
        key = (item.concept_id, item.peripheral_span_id)
        replaced = False
        for idx, existing in enumerate(patched):
            if (existing.concept_id, existing.peripheral_span_id) == key:
                patched[idx] = item
                replaced = True
                break
        if not replaced:
            patched.append(item)
    return tuple(patched)


def _restoration_key(item: SegmentRestoration) -> tuple[str, str | None, str | int]:
    return (
        item.concept_id,
        item.unit_id,
        item.before_evidence_column_id
        if item.before_evidence_column_id is not None
        else item.before_column_index,
    )


def _patch_restorations(
    base: tuple[SegmentRestoration, ...],
    incoming: tuple[SegmentRestoration, ...],
    drop_keys: tuple[str, ...],
) -> tuple[SegmentRestoration, ...]:
    patched = list(base)
    if drop_keys:
        drop_set = set(drop_keys)
        matched_drops: set[str] = set()
        kept: list[SegmentRestoration] = []
        for item in patched:
            pos_id = (
                item.before_evidence_column_id
                if item.before_evidence_column_id is not None
                else item.before_column_index
            )
            candidates = {
                f"{item.concept_id}:{item.before_column_index}",
                f"{item.concept_id}:{pos_id}:{item.proto_segment}",
            }
            if item.before_evidence_column_id is not None:
                candidates.add(f"{item.concept_id}:{item.before_evidence_column_id}")
            if item.unit_id is not None:
                candidates.add(f"{item.concept_id}:{item.unit_id}:{pos_id}")
            hits = candidates & drop_set
            if hits:
                matched_drops.update(hits)
                continue
            kept.append(item)
        missing_drops = [key for key in drop_keys if key not in matched_drops]
        if missing_drops:
            valid_keys = [
                (
                    f"{item.concept_id}:{item.before_evidence_column_id}"
                    if item.before_evidence_column_id is not None
                    else f"{item.concept_id}:{item.before_column_index}"
                )
                for item in base
            ]
            raise ToolInputError(
                f"unknown restoration drop key(s): {missing_drops}",
                code="unknown-restoration",
                remediation=(
                    "Use exact '<concept_id>:<before_evidence_column_id>' or "
                    "'<concept_id>:<before_column_index>' keys from base_hypothesis_id. "
                    + (
                        f"Valid keys: {valid_keys}"
                        if valid_keys
                        else "base_hypothesis_id has no restorations."
                    )
                ),
            )
        patched = kept
    for item in incoming:
        key = _restoration_key(item)
        replaced = False
        for idx, existing in enumerate(patched):
            same_unit = (
                existing.unit_id == item.unit_id
                or (
                    existing.before_evidence_column_id is not None
                    and item.before_evidence_column_id is not None
                    and existing.before_evidence_column_id == item.before_evidence_column_id
                )
            )
            same_position = (
                existing.concept_id == item.concept_id
                and same_unit
                and (
                    _restoration_key(existing) == key
                    or (
                        existing.before_column_index == item.before_column_index
                        and (
                            existing.before_evidence_column_id is None
                            or item.before_evidence_column_id is None
                        )
                    )
                    or (
                        existing.before_evidence_column_id is not None
                        and existing.before_evidence_column_id == item.before_evidence_column_id
                    )
                )
            )
            if same_position:
                patched[idx] = item
                replaced = True
                break
        if not replaced:
            patched.append(item)
    return tuple(patched)


def _patch_phoneme_classes(
    base: tuple[PhonemeClassDefinition, ...],
    incoming: tuple[PhonemeClassDefinition, ...],
    drop_ids: tuple[str, ...],
) -> tuple[PhonemeClassDefinition, ...]:
    incoming_ids = [defn.class_id for defn in incoming]
    if len(incoming_ids) != len(set(incoming_ids)):
        raise ToolInputError(
            "phoneme_classes contains duplicate class_id entries",
            code="invalid-phoneme-class",
            remediation="Define each class_id at most once per call.",
        )
    by_id: dict[str, PhonemeClassDefinition] = {
        defn.class_id: defn for defn in base
    }
    if drop_ids:
        missing = [cid for cid in drop_ids if cid not in by_id]
        if missing:
            raise ToolInputError(
                f"unknown phoneme class ID(s) in drop_phoneme_class_ids: {missing}",
                code="invalid-phoneme-class",
                remediation=(
                    f"Valid class_ids on base_hypothesis_id: {sorted(by_id)}."
                    if by_id
                    else "base_hypothesis_id defines no phoneme_classes."
                ),
            )
        for cid in drop_ids:
            by_id.pop(cid, None)
    for defn in incoming:
        by_id[defn.class_id] = defn
    return tuple(by_id[cid] for cid in sorted(by_id))


def _validate_stored_assembly_args(raw_arguments) -> StoredAssemblyArgs:
    if isinstance(raw_arguments, StoredAssemblyArgs):
        return raw_arguments
    if isinstance(raw_arguments, dict):
        try:
            return StoredAssemblyArgs.model_validate(raw_arguments)
        except ValidationError:
            try:
                payload = json.dumps(raw_arguments)
            except TypeError:
                raise
            return StoredAssemblyArgs.model_validate_json(payload)
    return StoredAssemblyArgs.model_validate(raw_arguments)


_validate_v2_args = _validate_stored_assembly_args


def test_stored_assembly(raw_arguments, context, call_id):
    from cognate_reconstruction.agent.tools.proto_assembly import (
        context_evidence_digest,
        hypothesis_digest,
    )

    args = _validate_stored_assembly_args(raw_arguments)
    prior_witness = _prior_witness_hypothesis(context)
    mode = context.phoneme_class_mode
    if mode == "off" and (args.phoneme_classes or args.drop_phoneme_class_ids):
        raise ToolInputError(
            "phoneme_classes and drop_phoneme_class_ids cannot be supplied when "
            "phoneme classes are disabled (--phoneme-class-mode off)",
            code="phoneme-classes-disabled",
            remediation=(
                "Remove phoneme_classes / drop_phoneme_class_ids and write "
                "explicit segment disjunctions like '{p, t, k, ʔ} _', or enable "
                "--phoneme-class-mode model."
            ),
        )
    if mode == "file" and (args.phoneme_classes or args.drop_phoneme_class_ids):
        raise ToolInputError(
            "phoneme_classes are locked by --phoneme-class-mode=file and cannot "
            "be redefined or dropped by the model",
            code="phoneme-class-locked",
            remediation=(
                "Omit phoneme_classes and drop_phoneme_class_ids; reference the "
                "read-only active phoneme classes supplied by "
                "--phoneme-classes-file via $CLASS_ID."
            ),
        )
    if args.base_hypothesis_id is None:
        if (
            args.drop_set_ids
            or args.drop_pattern_ids
            or args.drop_span_disposition_ids
            or args.drop_residue_disposition_keys
            or args.drop_restoration_keys
            or args.drop_phoneme_class_ids
        ):
            raise ToolInputError(
                "drop_set_ids, drop_pattern_ids, drop_span_disposition_ids, "
                "drop_residue_disposition_keys, drop_restoration_keys, and "
                "drop_phoneme_class_ids require base_hypothesis_id",
                code="invalid-hypothesis-patch",
                remediation=(
                    "Pass base_hypothesis_id from an earlier same-session "
                    "test_proto_assembly call to drop sets, patterns, "
                    "dispositions, restorations, or phoneme classes incrementally, "
                    "or omit drop_* fields when starting a fresh hypothesis."
                ),
            )
        assert args.residue_policy is not None
        if mode == "model":
            fresh_ids = [defn.class_id for defn in args.phoneme_classes]
            if len(fresh_ids) != len(set(fresh_ids)):
                raise ToolInputError(
                    "phoneme_classes contains duplicate class_id entries",
                    code="invalid-phoneme-class",
                    remediation="Define each class_id at most once per call.",
                )
            full_phoneme_classes = tuple(
                sorted(args.phoneme_classes, key=lambda c: c.class_id)
            )
            active_registry = PhonemeClassRegistry(
                full_phoneme_classes,
                node_id=context.node_id,
                child_ids=context.child_ids,
            )
        elif mode == "file":
            full_phoneme_classes = ()
            active_registry = context.active_phoneme_class_registry()
        else:
            full_phoneme_classes = ()
            active_registry = PhonemeClassRegistry(
                (),
                node_id=context.node_id,
                child_ids=context.child_ids,
            )
        if active_registry.definitions:
            try:
                active_registry.validate_against_glyphs(
                    context.attested_glyphs(args.segmentation_overlay_id)
                )
            except ValueError as error:
                raise ToolInputError(
                    str(error),
                    code="invalid-phoneme-class",
                    remediation=(
                        "Rename the colliding phoneme class_id so '$CLASS_ID' "
                        "does not match any literal attested glyph."
                    ),
                ) from error
        sets, _ = node_inventory(
            context,
            segmentation_overlay_id=args.segmentation_overlay_id,
            alignment_overlay_id=args.alignment_overlay_id,
            unit_orders=args.unit_orders,
        )
        by_id = {s.set_id: s for s in sets.sets}
        resolved = list(args.commitments)
        for choice in args.choices:
            item = by_id.get(choice.set_id)
            if item is None:
                raise ToolInputError(
                    "choice names an unknown or nonlocal correspondence set",
                    code="unknown-correspondence-set",
                    remediation=(
                        "Survey under these exact overlays/orders. Use local "
                        "U* IDs for choices; P* patterns belong in "
                        "shared_claims."
                    ),
                )
            resolved.append(
                _choice_to_commitment(
                    choice,
                    item,
                    registry=active_registry,
                    mode=mode,
                    preserve_symbolic=True,
                )
            )
        full = TestProtoAssemblyArgs(
            unit_orders=args.unit_orders,
            shared_claims=args.shared_claims,
            commitments=tuple(resolved),
            restorations=args.restorations,
            residue_policy=args.residue_policy,
            residue_witness_child_id=args.residue_witness_child_id,
            residue_dispositions=args.residue_dispositions,
            span_dispositions=args.span_dispositions,
            phoneme_classes=full_phoneme_classes,
            concept_ids=args.concept_ids,
            segmentation_overlay_id=context.resolve_overlay_id(args.segmentation_overlay_id),
            alignment_overlay_id=context.resolve_alignment_overlay_id(args.alignment_overlay_id),
            detail=args.detail,
            allow_high_drop_residue=args.allow_high_drop_residue,
        )
        return _finalize_stored_assembly_result(
            full,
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
    base_raw_spec = (
        ProtoInventorySpec.model_validate_json(base_snapshot.raw_spec_json)
        if base_snapshot.raw_spec_json is not None
        else base_spec
    )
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
        context.resolve_overlay_id(args.segmentation_overlay_id)
        if "segmentation_overlay_id" in explicit
        else base_snapshot.segmentation_overlay_id
    )
    alignment_overlay_id = (
        context.resolve_alignment_overlay_id(args.alignment_overlay_id)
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
    residue_dispositions = _patch_residue_dispositions(
        base_raw_spec.residue_dispositions,
        args.residue_dispositions if "residue_dispositions" in explicit else (),
        args.drop_residue_disposition_keys,
    )
    span_dispositions = _patch_span_dispositions(
        base_raw_spec.span_dispositions,
        args.span_dispositions if "span_dispositions" in explicit else (),
        args.drop_span_disposition_ids,
    )
    restorations = _patch_restorations(
        base_raw_spec.restorations,
        args.restorations if "restorations" in explicit else (),
        args.drop_restoration_keys,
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

    if mode == "model":
        patched_phoneme_classes = _patch_phoneme_classes(
            base_raw_spec.phoneme_classes,
            args.phoneme_classes if "phoneme_classes" in explicit else (),
            args.drop_phoneme_class_ids,
        )
        active_registry = PhonemeClassRegistry(
            patched_phoneme_classes,
            node_id=context.node_id,
            child_ids=context.child_ids,
        )
        full_phoneme_classes = patched_phoneme_classes
    elif mode == "file":
        active_registry = context.active_phoneme_class_registry()
        full_phoneme_classes = ()
    else:
        active_registry = PhonemeClassRegistry(
            (),
            node_id=context.node_id,
            child_ids=context.child_ids,
        )
        full_phoneme_classes = ()

    if active_registry.definitions:
        try:
            active_registry.validate_against_glyphs(
                context.attested_glyphs(segmentation_overlay_id)
            )
        except ValueError as error:
            raise ToolInputError(
                str(error),
                code="invalid-phoneme-class",
                remediation=(
                    "Rename the colliding phoneme class_id so '$CLASS_ID' does "
                    "not match any literal attested glyph."
                ),
            ) from error

    by_id = {s.set_id: s for s in sets.sets}
    incoming_local: list[CorrespondenceCommitment] = []
    desugared_incoming_local: list[CorrespondenceCommitment] = []
    for item in args.commitments:
        raw_deferred = getattr(item, "_deferred_conditioning", None)
        if raw_deferred is not None:
            env = desugar_conditioning_or_reject(
                raw_deferred,
                registry=active_registry,
                mode=mode,
                fallback_code="dsl-parse-error",
            )
            updated = item.model_copy(update={"conditioning": env})
            object.__setattr__(updated, "_deferred_conditioning", None)
            incoming_local.append(item)
            desugared_incoming_local.append(updated)
        else:
            incoming_local.append(item)
            desugared_incoming_local.append(item)
    for choice in args.choices:
        item = by_id.get(choice.set_id)
        if item is None:
            raise ToolInputError(
                "choice names an unknown or nonlocal correspondence set",
                code="unknown-correspondence-set",
                remediation=(
                    "Survey under these exact overlays/orders. Use local U* "
                    "IDs for choices; P* patterns belong in shared_claims."
                ),
            )
        incoming_local.append(
            _choice_to_commitment(
                choice,
                item,
                registry=active_registry,
                mode=mode,
                preserve_symbolic=True,
            )
        )
        desugared_incoming_local.append(
            _choice_to_commitment(
                choice,
                item,
                registry=active_registry,
                mode=mode,
                preserve_symbolic=False,
            )
        )

    incoming_shared: list[SharedCorrespondenceClaim] = []
    desugared_incoming_shared: list[SharedCorrespondenceClaim] = []
    for claim in args.shared_claims:
        if isinstance(claim.conditioning, str) and "$" in claim.conditioning:
            env = desugar_conditioning_or_reject(
                claim.conditioning,
                registry=active_registry,
                mode=mode,
                fallback_code="invalid-shared-claim",
            )
            canon_dsl = env.to_dsl() if env is not None else None
            incoming_shared.append(claim)
            desugared_incoming_shared.append(
                claim.model_copy(update={"conditioning": canon_dsl})
            )
        else:
            incoming_shared.append(claim)
            desugared_incoming_shared.append(claim)

    # Validate that incoming claims do not overlap with themselves in the same call.
    incoming_check_spec = ProtoInventorySpec(
        child_node_ids=context.child_ids,
        commitments=tuple(desugared_incoming_local),
        shared_claims=tuple(desugared_incoming_shared),
        residue_dispositions=args.residue_dispositions,
        span_dispositions=args.span_dispositions,
        residue_policy=ResiduePolicy.DROP,
    )
    expand_shared_claims(incoming_check_spec, sets)

    patched_local: list[CorrespondenceCommitment] = list(base_raw_spec.commitments)
    patched_shared: list[SharedCorrespondenceClaim] = list(base_raw_spec.shared_claims)
    patterns_by_id = {p.set_id: p for p in sets.recurrence_patterns}

    if args.drop_pattern_ids:
        existing_pattern_ids = {claim.pattern_id for claim in patched_shared}
        missing_patterns = [
            pid for pid in args.drop_pattern_ids if pid not in existing_pattern_ids
        ]
        if missing_patterns:
            wrong_prefix = [pid for pid in missing_patterns if is_local_set_id(pid)]
            hint = (
                " Local U* IDs belong in drop_set_ids, not drop_pattern_ids."
                if wrong_prefix
                else ""
            )
            raise ToolInputError(
                f"unknown or unreferenced pattern ID(s) in drop_pattern_ids: {missing_patterns}",
                code="invalid-hypothesis-patch",
                remediation=(
                    f"Use exact P* pattern_ids currently present on base_hypothesis_id.{hint} "
                    + (
                        f"Valid pattern_ids: {sorted(existing_pattern_ids)}"
                        if existing_pattern_ids
                        else "base_hypothesis_id has no shared_claims."
                    )
                ),
            )
        dropped_patterns = set(args.drop_pattern_ids)
        patched_shared = [
            claim
            for claim in patched_shared
            if claim.pattern_id not in dropped_patterns
        ]

    if args.drop_set_ids:
        existing_set_ids = {item.set_id for item in base_raw_spec.commitments} | {
            mid
            for claim in base_raw_spec.shared_claims
            for mid in _resolved_shared_members(claim, patterns_by_id)
        }
        missing_sets = [
            sid for sid in args.drop_set_ids if sid not in existing_set_ids
        ]
        if missing_sets:
            wrong_prefix = [sid for sid in missing_sets if is_pattern_id(sid)]
            hint = (
                " Recurrence P* pattern IDs belong in drop_pattern_ids, not drop_set_ids."
                if wrong_prefix
                else ""
            )
            raise ToolInputError(
                f"unknown or unreferenced set ID(s) in drop_set_ids: {missing_sets}",
                code="invalid-hypothesis-patch",
                remediation=(
                    f"Use exact local U* set_ids currently present on base_hypothesis_id.{hint} "
                    + (
                        f"Valid set_ids count: {len(existing_set_ids)} (sample: {sorted(existing_set_ids)[:8]})."
                        if existing_set_ids
                        else "base_hypothesis_id has no committed local sets."
                    )
                ),
            )
        dropped_sets = set(args.drop_set_ids)
        patched_local = [
            item for item in patched_local if item.set_id not in dropped_sets
        ]
        next_shared: list[SharedCorrespondenceClaim] = []
        for claim in patched_shared:
            carved = _carve_shared_claim(claim, dropped_sets, patterns_by_id)
            if carved is not None:
                next_shared.append(carved)
        patched_shared = next_shared

    for incoming_claim in incoming_shared:
        ckey = _conditioning_key(
            incoming_claim.conditioning, registry=active_registry, mode=mode
        )
        claimed_members = _resolved_shared_members(incoming_claim, patterns_by_id)
        patched_local = [
            item
            for item in patched_local
            if not (
                item.set_id in claimed_members
                and _conditioning_key(
                    _raw_conditioning_of(item), registry=active_registry, mode=mode
                )
                == ckey
            )
        ]
        next_shared = []
        for existing in patched_shared:
            existing_ckey = _conditioning_key(
                existing.conditioning, registry=active_registry, mode=mode
            )
            if (
                existing.pattern_id == incoming_claim.pattern_id
                and existing_ckey == ckey
                and incoming_claim.member_set_ids is None
            ):
                continue
            if existing_ckey == ckey:
                carved = _carve_shared_claim(
                    existing, claimed_members, patterns_by_id
                )
                if carved is not None:
                    next_shared.append(carved)
            else:
                next_shared.append(existing)
        next_shared.append(incoming_claim)
        patched_shared = next_shared

    for incoming_item in incoming_local:
        ckey = _conditioning_key(
            _raw_conditioning_of(incoming_item), registry=active_registry, mode=mode
        )
        next_shared = []
        for existing in patched_shared:
            if (
                _conditioning_key(
                    existing.conditioning, registry=active_registry, mode=mode
                )
                == ckey
            ):
                carved = _carve_shared_claim(
                    existing, {incoming_item.set_id}, patterns_by_id
                )
                if carved is not None:
                    next_shared.append(carved)
            else:
                next_shared.append(existing)
        patched_shared = next_shared

        replaced = False
        for idx, existing_local in enumerate(patched_local):
            if (
                existing_local.set_id == incoming_item.set_id
                and _conditioning_key(
                    _raw_conditioning_of(existing_local),
                    registry=active_registry,
                    mode=mode,
                )
                == ckey
            ):
                patched_local[idx] = incoming_item
                replaced = True
                break
        if not replaced:
            patched_local.append(incoming_item)

    effective_detail = (
        args.detail
        if "detail" in explicit
        else AssemblyDetail.DELTA_AND_RESIDUALS
    )
    base_result = context.assembly_validations.get(base_snapshot.validation_call_id)
    full = TestProtoAssemblyArgs(
        unit_orders=unit_orders,
        shared_claims=tuple(patched_shared),
        commitments=tuple(patched_local),
        restorations=restorations,
        residue_policy=residue_policy,
        residue_witness_child_id=residue_witness_child_id,
        residue_dispositions=residue_dispositions,
        span_dispositions=span_dispositions,
        phoneme_classes=full_phoneme_classes,
        concept_ids=args.concept_ids,
        segmentation_overlay_id=segmentation_overlay_id,
        alignment_overlay_id=alignment_overlay_id,
        detail=effective_detail,
        allow_high_drop_residue=allow_high_drop_residue,
    )
    return _finalize_stored_assembly_result(
        full,
        context,
        call_id,
        allow_high_drop_residue=allow_high_drop_residue,
        prior_witness=prior_witness,
        base_result=base_result,
        base_hypothesis_id=args.base_hypothesis_id,
    )


test_stored_assembly_v2 = test_stored_assembly


def commit_stored_hypothesis(raw_arguments, context, call_id):
    from cognate_reconstruction.agent.tools.commit_reconstruction import (
        commit_reconstruction,
    )
    from cognate_reconstruction.agent.tools.proto_assembly import (
        context_evidence_digest,
        hypothesis_digest,
    )

    args = StoredCommitArgs.model_validate(raw_arguments)
    data = dict(args)
    handle = data.pop("hypothesis_id")
    if handle is not None:
        snapshot = context.inventory_hypotheses.get(handle)
        if snapshot is None:
            raise ToolInputError(
                "unknown same-session inventory hypothesis",
                code="hypothesis-unknown",
                remediation=(
                    "Use hypothesis_id returned by this node's successful "
                    "test_proto_assembly; handles do not cross sessions or resumes."
                ),
            )
        spec = ProtoInventorySpec.model_validate_json(snapshot.spec_json)
        _, reading = node_inventory(
            context,
            segmentation_overlay_id=snapshot.segmentation_overlay_id,
            alignment_overlay_id=spec.alignment_overlay_id,
            unit_orders=spec.unit_orders,
        )
        if (
            snapshot.node_id != context.node_id
            or spec.child_node_ids != context.child_ids
            or reading.evidence_revision != snapshot.evidence_revision
            or context_evidence_digest(context) != snapshot.witness_evidence_digest
            or hypothesis_digest(spec, snapshot.segmentation_overlay_id)
            != snapshot.hypothesis_digest
        ):
            raise ToolInputError(
                "stored hypothesis no longer matches the current evidence",
                code="hypothesis-stale",
                remediation=(
                    "Re-survey and preview the exact decisions under current "
                    "evidence; no linguistic values are inferred or migrated."
                ),
            )
        if not snapshot.commit_ready:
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
                    "stored hypothesis is not commit_ready: " + drop_reqs[0].message,
                    code="hypothesis-not-ready",
                    remediation=drop_reqs[0].remediation,
                )
            raise ToolInputError(
                "stored hypothesis is executable but missing commit explanations",
                code="hypothesis-not-ready",
                remediation=(
                    "Read missing_commit_requirements in its preview. Supply the "
                    "explanations in a new preview; summary alone cannot fill "
                    "per-set reasoning."
                ),
            )
        # Reuse ordinary checks, including exact validation coverage, rationale,
        # directionality, restoration, anomaly references and evidence bindings.
        data["inventory"] = spec.model_copy(
            update={"assembly_validation_call_id": snapshot.validation_call_id}
        )
        data["segmentation_overlay_id"] = snapshot.segmentation_overlay_id
        return commit_reconstruction(CommitReconstructionArgs(**data), context, call_id)

    if (
        args.inventory is not None
        and context.commit is None
        and args.node_id == context.node_id
        and tuple(args.inventory.child_node_ids) == tuple(context.child_ids)
    ):
        spec, _registry, _warnings = resolve_and_desugar_spec(
            context,
            args.inventory,
            segmentation_overlay_id=args.segmentation_overlay_id,
            allow_locked_file_match=True,
        )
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
    return commit_reconstruction(CommitReconstructionArgs(**data), context, call_id)


commit_stored_hypothesis_v2 = commit_stored_hypothesis
