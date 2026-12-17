"""Preview an ordered, branch-scoped rule cascade over the full selected data."""

from __future__ import annotations

from cognate_reconstruction.agent.context import AgentContext
from cognate_reconstruction.agent.schemas import (
    MAX_CASCADE_CHANGED_SAMPLES,
    MAX_CASCADE_UNCHANGED_SAMPLES,
    CascadeFinalForm,
    CascadeFormDiff,
    CascadeRuleSummary,
    TestRuleCascadeArgs,
    TestRuleCascadeResult,
)
from cognate_reconstruction.agent.tools.contrast import (
    contrast_reduction_reports,
)
from cognate_reconstruction.agent.tools.convergence import (
    cascade_convergence_from_forms,
)
from cognate_reconstruction.agent.tools.errors import (
    ToolInputError,
    parse_rule_or_reject,
)
from cognate_reconstruction.agent.tools.heldout import held_out_evaluation
from cognate_reconstruction.schemas.common import WorkbenchModel
from cognate_reconstruction.schemas.inventory import AssemblyDetail
from cognate_reconstruction.schemas.rules import ReconstructionRule


def test_rule_cascade(
    raw_arguments: WorkbenchModel,
    context: AgentContext,
    call_id: str,
) -> TestRuleCascadeResult:
    arguments = TestRuleCascadeArgs.model_validate(raw_arguments)
    resolved_seg = context.resolve_overlay_id(arguments.segmentation_overlay_id)
    if resolved_seg != arguments.segmentation_overlay_id:
        arguments = arguments.model_copy(
            update={"segmentation_overlay_id": resolved_seg}
        )
    active_children = set(context.child_ids)
    parser_classes = context.parser_phoneme_classes()
    parsed = tuple(
        ReconstructionRule(
            rule=parse_rule_or_reject(
                spec.dsl,
                rule_id=spec.rule_id,
                phoneme_classes=parser_classes,
                phoneme_class_mode=context.phoneme_class_mode,
            ),
            source_child_ids=spec.source_child_ids,
            # Preview is mechanical; confidence belongs to the later commit.
            confidence=1.0,
        )
        for spec in arguments.rules
    )
    for rule in parsed:
        unknown = sorted(set(rule.source_child_ids) - active_children)
        if unknown:
            raise ToolInputError(
                f"cascade rule {rule.rule.rule_id!r} targets inactive children: "
                f"{unknown}",
                code="inactive-children",
            )

    selected_concepts = set(arguments.concept_ids)
    anchors_by_concept: dict[str, dict[str, tuple[str, ...]]] = {}
    for anchor in context.active_anchors:
        anchors_by_concept.setdefault(anchor.concept_id, {})[
            anchor.form_id
        ] = anchor.segments

    reports = []
    all_final_forms: list[CascadeFinalForm] = []
    form_diffs: list[CascadeFormDiff] = []
    for child_id in context.child_ids:
        child_rules = tuple(
            rule.rule for rule in parsed if child_id in rule.source_child_ids
        )
        forms = tuple(
            form
            for form in context.lexicon(
                child_id,
                arguments.segmentation_overlay_id,
            ).forms
            if not selected_concepts or form.concept_id in selected_concepts
        )
        if not forms:
            continue
        anchor_expected = {
            form.form_id: anchors_by_concept.get(form.concept_id, {})
            for form in forms
        }
        transformed, child_reports = context.rule_engine.apply_rules(
            child_rules,
            forms,
            anchor_expected=anchor_expected,
        )
        reports.extend(child_reports)
        for original_form, transformed_form in zip(forms, transformed, strict=True):
            all_final_forms.append(
                CascadeFinalForm(child_id=child_id, form=transformed_form)
            )
            form_diffs.append(
                CascadeFormDiff(
                    child_id=child_id,
                    concept_id=transformed_form.concept_id,
                    form_id=transformed_form.form_id,
                    input_segments=original_form.segments,
                    output_segments=transformed_form.segments,
                    changed=original_form.segments != transformed_form.segments,
                )
            )
    if not all_final_forms:
        raise ToolInputError(
            "no forms matched the requested cascade scope",
            code="empty-scope",
        )
    # §7.22 item 4 & Wave 1 P1: under `summary`, drop both per-form successful
    # rule results and the bulky full `final_forms` list, while preserving
    # convergence (computed over all transformed forms), every exception,
    # commit-compatible `applied_form_ids`, and bounded deterministic diff samples.
    summaries = tuple(
        CascadeRuleSummary(
            rule=report.rule,
            words_applied=report.words_applied,
            anchors_matched=report.anchors_matched,
            forms_evaluated=len(report.results),
            exceptions=report.exceptions,
            applied_form_ids=tuple(
                result.form_id for result in report.results if result.locations
            ),
        )
        for report in reports
    )
    changed_diffs = sorted(
        (diff for diff in form_diffs if diff.changed),
        key=lambda item: (item.concept_id, item.child_id, item.form_id),
    )
    unchanged_diffs = sorted(
        (diff for diff in form_diffs if not diff.changed),
        key=lambda item: (item.concept_id, item.child_id, item.form_id),
    )
    convergence = cascade_convergence_from_forms(all_final_forms)
    full = arguments.detail is AssemblyDetail.FULL
    result = TestRuleCascadeResult(
        validation_call_id=call_id,
        rules=parsed,
        segmentation_overlay_id=arguments.segmentation_overlay_id,
        reports=tuple(reports) if full else (),
        report_summaries=() if full else summaries,
        final_forms=tuple(all_final_forms) if full else (),
        total_form_count=len(form_diffs),
        changed_form_count=len(changed_diffs),
        unchanged_form_count=len(unchanged_diffs),
        changed_form_samples=(
            () if full else tuple(changed_diffs[:MAX_CASCADE_CHANGED_SAMPLES])
        ),
        unchanged_form_samples=(
            () if full else tuple(unchanged_diffs[:MAX_CASCADE_UNCHANGED_SAMPLES])
        ),
        final_forms_truncated=(not full) and bool(all_final_forms),
        convergence=convergence,
        contrast_reductions=contrast_reduction_reports(
            context,
            parsed,
            segmentation_overlay_id=arguments.segmentation_overlay_id,
        ),
        held_out=held_out_evaluation(
            context,
            parsed,
            segmentation_overlay_id=arguments.segmentation_overlay_id,
        ),
        scoped_concept_ids=tuple(sorted(selected_concepts)),
    )
    context.cascade_validations[call_id] = result
    return result
