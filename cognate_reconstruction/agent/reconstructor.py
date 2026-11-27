"""Agentic NodeReconstructor wrapper keeping the deterministic core LLM-free."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import replace
from datetime import UTC, datetime
import json
import math
from pathlib import Path
from typing import Literal

from cognate_reconstruction.agent.context import (
    ALLOWED_REPORT_EXTENSIONS,
    AgentContext,
)
from cognate_reconstruction.agent.orchestrator import (
    NODE_TRAJECTORY_ATTRIBUTE,
    AgentOrchestrator,
    RunBudgetExceeded,
    RunCancelled,
    failed_node_trajectory,
)
from cognate_reconstruction.agent.providers import ProviderError
from cognate_reconstruction.agent.request_journal import RequestJournalError
from cognate_reconstruction.agent.schemas import (
    MessageRole,
    PriorNodeInventory,
    PriorNodeReconstruction,
    ProtoInventorySpec,
)
from cognate_reconstruction.agent.tools import summarize_commit
from cognate_reconstruction.agent.trajectory import AgentRunResult, AgentTrajectory
from cognate_reconstruction.alignment.lingpy_adapter import LingPyAligner
from cognate_reconstruction.alignment.protocol import AlignmentProvider
from cognate_reconstruction.alignment.units import source_analyses
from cognate_reconstruction.schemas.beam import CandidateDerivation, NodeBeamState
from cognate_reconstruction.schemas.evidence import merge_compatible_analyses
from cognate_reconstruction.schemas.lexicon import LanguageLexicon, LexicalForm
from cognate_reconstruction.schemas.rules import (
    AnomalyReport,
    ParsedSoundRule,
    ReconstructionRule,
)
from cognate_reconstruction.schemas.traversal import EvidenceKind, ReconstructionStep
from cognate_reconstruction.schemas.traversal import (
    NodeFailureRecord,
    NodeReconstructionContext,
)
from cognate_reconstruction.schemas.inventory import (
    CommittedProtoInventory,
    conditioning_to_env,
)
from cognate_reconstruction.schemas.phoneme_classes import (
    PHONEME_CLASS_MODES,
    PhonemeClassFileSpec,
    PhonemeClassRegistry,
    PhonemeClassReviewHook,
    serialize_proposed_phoneme_classes,
)
from cognate_reconstruction.agent.tools.segment_morphemes import remap_analysis
from cognate_reconstruction.traversal.assembler import (
    ProtoInventoryAssembler,
    derive_branch_rules,
)
from cognate_reconstruction.traversal.beam import (
    DEFAULT_SURVEY_CHILD_BEAM_TOP_K,
    BeamPolicy,
    beam_to_lexicon,
    normalize_and_prune,
)
from cognate_reconstruction.traversal.reconstructor import RuleBasedReconstructor

_UNSET = object()


def _source_forms_for_candidate(
    candidate,
    concept_id: str,
    original: LanguageLexicon,
    original_ids: set[str],
) -> tuple[LexicalForm, ...]:
    source_ids = (
        {
            source.form_id
            for piece in candidate.analysis.pieces
            for source in piece.sources
        }
        if candidate.analysis is not None
        else set()
    )
    matched_source_ids = source_ids & original_ids
    if matched_source_ids:
        matched = tuple(
            form
            for form in original.forms
            if form.form_id in matched_source_ids
            and form.concept_id == concept_id
            and form.segments == candidate.segments
        )
        if matched:
            return matched
    return tuple(
        form
        for form in original.forms
        if form.concept_id == concept_id and form.segments == candidate.segments
    )


def _apply_overlay(
    beam: NodeBeamState,
    context: AgentContext,
    overlay_id: str | None,
) -> NodeBeamState:
    if overlay_id is None:
        return beam
    original = context.lexicon(beam.node_id)
    overlaid = context.lexicon(beam.node_id, overlay_id)
    overlaid_by_id = {form.form_id: form for form in overlaid.forms}
    original_ids = {form.form_id for form in original.forms}
    updated_distributions = []
    required_beam_width = beam.beam_width
    for distribution in beam.distributions:
        concept_id = distribution.concept_id
        simple_candidates = []
        raw_candidates = []
        needs_renormalize = False
        for candidate in distribution.candidates:
            if candidate.candidate_id in overlaid_by_id:
                form = overlaid_by_id[candidate.candidate_id]
                new_segments = form.segments
                new_analysis = form.analysis
                updated_cand = candidate.model_copy(
                    update={"segments": new_segments, "analysis": new_analysis}
                )
                simple_candidates.append(updated_cand)
                deriv = (
                    candidate.derivations[0].model_copy(update={"analysis": new_analysis})
                    if candidate.derivations
                    else CandidateDerivation(
                        derivation_id=f"overlay:{beam.node_id}:{concept_id}:{candidate.candidate_id}",
                        child_candidate_ids=(),
                        analysis=new_analysis,
                        note="overlaid candidate",
                    )
                )
                raw_candidates.append((new_segments, candidate.log_score, deriv))
                continue

            source_forms = _source_forms_for_candidate(
                candidate, concept_id, original, original_ids
            )
            if not source_forms:
                raise ValueError(
                    f"segmentation overlay cannot resolve beam candidate {candidate.candidate_id!r}"
                )
            overlaid_forms = tuple(overlaid_by_id[form.form_id] for form in source_forms)
            groups: dict[tuple[tuple[str, ...], str], list[tuple[LexicalForm, object]]] = defaultdict(list)
            for overlaid_form in overlaid_forms:
                if overlaid_form.analysis is not None:
                    form_analysis = overlaid_form.analysis
                elif candidate.analysis is not None:
                    if len(overlaid_forms) == 1:
                        form_analysis = remap_analysis(
                            LexicalForm(
                                form_id=candidate.candidate_id,
                                variety_id=beam.node_id,
                                concept_id=concept_id,
                                segments=candidate.segments,
                                analysis=candidate.analysis,
                            ),
                            overlaid_form.segments,
                        )
                    else:
                        leaf_analyses = source_analyses(overlaid_form)
                        form_analysis = leaf_analyses[0] if leaf_analyses else None
                else:
                    form_analysis = None
                compat_key = form_analysis.compatibility_key() if form_analysis is not None else ""
                groups[(overlaid_form.segments, compat_key)].append((overlaid_form, form_analysis))

            if len(groups) == 1:
                (new_segments, _), entries = next(iter(groups.items()))
                explicit = [
                    overlaid_form.analysis
                    for overlaid_form, _ in entries
                    if overlaid_form.analysis is not None
                ]
                if explicit:
                    new_analysis = merge_compatible_analyses(explicit)
                else:
                    new_analysis = remap_analysis(
                        LexicalForm(
                            form_id=candidate.candidate_id,
                            variety_id=beam.node_id,
                            concept_id=concept_id,
                            segments=candidate.segments,
                            analysis=candidate.analysis,
                        ),
                        new_segments,
                    )
                updated_cand = candidate.model_copy(
                    update={"segments": new_segments, "analysis": new_analysis}
                )
                simple_candidates.append(updated_cand)
                deriv = (
                    candidate.derivations[0].model_copy(update={"analysis": new_analysis})
                    if candidate.derivations
                    else CandidateDerivation(
                        derivation_id=f"overlay:{beam.node_id}:{concept_id}:{candidate.candidate_id}",
                        child_candidate_ids=(),
                        analysis=new_analysis,
                        note="overlaid leaf candidate",
                    )
                )
                raw_candidates.append((new_segments, candidate.log_score, deriv))
            else:
                needs_renormalize = True
                total_sources = len(overlaid_forms)
                for group_index, ((new_segments, _), entries) in enumerate(
                    sorted(groups.items(), key=lambda item: item[0])
                ):
                    group_analyses = [analysis for _, analysis in entries if analysis is not None]
                    new_analysis = (
                        merge_compatible_analyses(group_analyses)
                        if group_analyses
                        else None
                    )
                    group_log_score = candidate.log_score + math.log(
                        len(entries) / total_sources
                    )
                    base_deriv = (
                        candidate.derivations[0]
                        if candidate.derivations
                        else CandidateDerivation(
                            derivation_id=f"overlay:{beam.node_id}:{concept_id}:{candidate.candidate_id}",
                            child_candidate_ids=(),
                            note="overlaid split leaf candidate",
                        )
                    )
                    deriv = base_deriv.model_copy(
                        update={
                            "derivation_id": f"{base_deriv.derivation_id}:split:{group_index}",
                            "analysis": new_analysis,
                        }
                    )
                    raw_candidates.append((new_segments, group_log_score, deriv))

        if not needs_renormalize:
            seen_keys = [
                (c.segments, c.analysis.compatibility_key() if c.analysis else None)
                for c in simple_candidates
            ]
            seen_ids = [c.candidate_id for c in simple_candidates]
            if len(seen_keys) != len(set(seen_keys)) or len(seen_ids) != len(set(seen_ids)):
                needs_renormalize = True

        if not needs_renormalize:
            updated_dist = distribution.model_copy(
                update={"candidates": tuple(simple_candidates)}
            )
        else:
            distinct_group_count = len(
                {
                    (segments, deriv.analysis.compatibility_key() if deriv.analysis else "")
                    for segments, _, deriv in raw_candidates
                }
            )
            target_width = max(beam.beam_width, distinct_group_count)
            updated_dist = normalize_and_prune(
                beam.node_id,
                concept_id,
                raw_candidates,
                beam_width=target_width,
            )
            required_beam_width = max(required_beam_width, len(updated_dist.candidates))
        updated_distributions.append(updated_dist)
    return beam.model_copy(
        update={
            "distributions": tuple(updated_distributions),
            "beam_width": required_beam_width,
        }
    )


def _overlay_candidate_analysis(candidate, concept_id, node_id, original, overlaid_by_id):
    if candidate.candidate_id in overlaid_by_id:
        return overlaid_by_id[candidate.candidate_id].analysis
    original_ids = {form.form_id for form in original.forms}
    source_forms = _source_forms_for_candidate(candidate, concept_id, original, original_ids)
    selected = [overlaid_by_id[form.form_id] for form in source_forms]
    explicit = [f.analysis for f in selected if f.analysis is not None]
    if explicit:
        values = {a.model_dump_json() for a in explicit}
        if len(values) != 1:
            raise ValueError("segmentation overlay has incompatible candidate analyses; select an exact form")
        return explicit[0]
    segments = _overlay_candidate_segments(
        concept_id,
        candidate.candidate_id,
        candidate.segments,
        original,
        overlaid_by_id,
        candidate=candidate,
    )
    return remap_analysis(
        LexicalForm(
            form_id=candidate.candidate_id,
            variety_id=node_id,
            concept_id=concept_id,
            segments=candidate.segments,
            analysis=candidate.analysis,
        ),
        segments,
    )


def _overlay_candidate_segments(
    concept_id: str,
    candidate_id: str,
    candidate_segments: tuple[str, ...],
    original: LanguageLexicon,
    overlaid_by_id: dict[str, LexicalForm],
    *,
    candidate=None,
) -> tuple[str, ...]:
    # Reconstructed-node lexicons already use candidate IDs directly.
    if candidate_id in overlaid_by_id:
        return overlaid_by_id[candidate_id].segments
    original_ids = {form.form_id for form in original.forms}
    if candidate is not None:
        source_forms = _source_forms_for_candidate(
            candidate, concept_id, original, original_ids
        )
    else:
        source_forms = tuple(
            form
            for form in original.forms
            if form.concept_id == concept_id and form.segments == candidate_segments
        )
    if not source_forms:
        raise ValueError(
            f"segmentation overlay cannot resolve beam candidate {candidate_id!r}"
        )
    outputs = {
        overlaid_by_id[form.form_id].segments for form in source_forms
    }
    if len(outputs) != 1:
        raise ValueError(
            f"segmentation overlay is ambiguous for merged beam candidate "
            f"{candidate_id!r}; source forms produced different segmentations"
        )
    return next(iter(outputs))


DEFAULT_MAX_FAILED_NODES = 3
"""Dead nodes a family run tolerates before it stops.

A bound rather than a policy: one node that stalls should not discard the work
of the nodes that succeeded, but a run failing everywhere is producing an
identity tree, not a reconstruction, and should say so by stopping. Small and
fixed because the number that matters is "how many nodes am I willing to read
as unreconstructed", which does not scale with the tree.
"""


class TooManyNodeFailuresError(RuntimeError):
    """More nodes failed than the run was willing to fall back over.

    Carries the records so a caller does not have to re-read the event log to
    say which nodes died.
    """

    def __init__(
        self,
        message: str,
        failures: Sequence[NodeFailureRecord] = (),
    ) -> None:
        super().__init__(message)
        self.failures = tuple(failures)


class AgenticNodeReconstructor:
    """Run one hypothesis-manager session, then invoke deterministic scoring.

    A node session that fails does not, by default, end the family run. The
    failure is recorded, an identity reconstruction is committed for the node so
    the parent beam is defined, and the walk continues — the alternative being a
    build that deletes every object file because one translation unit failed.
    Set `fail_fast` to restore propagation, and `max_failed_nodes` to bound how
    far a run that is failing everywhere gets.
    """

    def __init__(
        self,
        orchestrator: AgentOrchestrator,
        *,
        deterministic: RuleBasedReconstructor | None = None,
        assembler: ProtoInventoryAssembler | None = None,
        aligner: AlignmentProvider | None = None,
        fail_fast: bool = False,
        max_failed_nodes: int | None = DEFAULT_MAX_FAILED_NODES,
        tied_confidence_threshold: float | None = None,
        survey_child_beam_top_k: int | None | object = _UNSET,
        peripheral_residue_policy: Literal["witness_default", "cladistic_tie"] | object = _UNSET,
        beam_policy: BeamPolicy | None = None,
        report_extensions: Iterable[str] = (),
        phoneme_class_mode: str = "off",
        phoneme_classes_spec: PhonemeClassFileSpec | None = None,
        phoneme_class_review_hook: PhonemeClassReviewHook | None = None,
        proposed_phoneme_classes_dir: Path | str | None = None,
    ) -> None:
        if max_failed_nodes is not None and max_failed_nodes < 0:
            raise ValueError("max_failed_nodes must be non-negative")
        if phoneme_class_mode not in PHONEME_CLASS_MODES:
            raise ValueError(
                f"phoneme_class_mode must be one of {PHONEME_CLASS_MODES}; "
                f"got {phoneme_class_mode!r}"
            )
        if phoneme_class_mode == "file" and phoneme_classes_spec is None:
            raise ValueError(
                "phoneme_classes_spec is required when phoneme_class_mode='file'"
            )
        if phoneme_class_mode != "file" and phoneme_classes_spec is not None:
            raise ValueError(
                "phoneme_classes_spec is only valid when phoneme_class_mode='file'"
            )
        if isinstance(report_extensions, (str, bytes)):
            raise ValueError(
                "report_extensions must be a collection of extension names, not a bare string"
            )
        resolved_extensions = frozenset(report_extensions)
        unknown_extensions = sorted(resolved_extensions - ALLOWED_REPORT_EXTENSIONS)
        if unknown_extensions:
            raise ValueError(
                f"unknown report extensions: {unknown_extensions}; "
                f"allowed: {sorted(ALLOWED_REPORT_EXTENSIONS)}"
            )
        assembler_tied_threshold = (
            None
            if tied_confidence_threshold == 0.0
            else tied_confidence_threshold
        )
        explicit_top_k = survey_child_beam_top_k is not _UNSET
        if explicit_top_k and survey_child_beam_top_k is not None:
            if (
                isinstance(survey_child_beam_top_k, bool)
                or not isinstance(survey_child_beam_top_k, int)
                or survey_child_beam_top_k < 1
            ):
                raise ValueError(
                    "survey_child_beam_top_k must be a positive integer or None"
                )
        explicit_peripheral_policy = peripheral_residue_policy is not _UNSET
        if explicit_peripheral_policy and peripheral_residue_policy not in (
            "witness_default",
            "cladistic_tie",
        ):
            raise ValueError(
                "peripheral_residue_policy must be 'witness_default' or 'cladistic_tie'"
            )
        if beam_policy is not None:
            if not isinstance(beam_policy, BeamPolicy):
                raise ValueError("beam_policy must be a BeamPolicy instance")
            if (
                tied_confidence_threshold is not None
                and beam_policy.tied_confidence_threshold != assembler_tied_threshold
            ):
                raise ValueError(
                    "AgenticNodeReconstructor tied_confidence_threshold disagrees with "
                    "supplied beam_policy"
                )
            resolved_policy = beam_policy
            if explicit_top_k:
                if (
                    beam_policy.survey_child_beam_top_k is not None
                    and beam_policy.survey_child_beam_top_k != survey_child_beam_top_k
                ):
                    raise ValueError(
                        "AgenticNodeReconstructor survey_child_beam_top_k disagrees with "
                        "supplied beam_policy"
                    )
                if beam_policy.survey_child_beam_top_k != survey_child_beam_top_k:
                    resolved_policy = replace(
                        resolved_policy,
                        survey_child_beam_top_k=survey_child_beam_top_k,  # type: ignore[arg-type]
                    )
            if explicit_peripheral_policy:
                if (
                    beam_policy.peripheral_residue_policy != "witness_default"
                    and beam_policy.peripheral_residue_policy != peripheral_residue_policy
                ):
                    raise ValueError(
                        "AgenticNodeReconstructor peripheral_residue_policy disagrees with "
                        "supplied beam_policy"
                    )
                if resolved_policy.peripheral_residue_policy != peripheral_residue_policy:
                    resolved_policy = replace(
                        resolved_policy,
                        peripheral_residue_policy=peripheral_residue_policy,  # type: ignore[arg-type]
                    )
            if assembler is not None and assembler.beam_policy != resolved_policy:
                raise ValueError(
                    "supplied assembler beam_policy disagrees with "
                    "AgenticNodeReconstructor beam_policy"
                )
        elif assembler is not None:
            if (
                tied_confidence_threshold is not None
                and assembler.tied_confidence_threshold != assembler_tied_threshold
            ):
                raise ValueError(
                    "supplied assembler tied_confidence_threshold disagrees with "
                    "AgenticNodeReconstructor tied_confidence_threshold"
                )
            if (
                explicit_top_k
                and assembler.beam_policy.survey_child_beam_top_k != survey_child_beam_top_k
            ):
                raise ValueError(
                    "supplied assembler survey_child_beam_top_k disagrees with "
                    "AgenticNodeReconstructor survey_child_beam_top_k"
                )
            if (
                explicit_peripheral_policy
                and assembler.beam_policy.peripheral_residue_policy != peripheral_residue_policy
            ):
                raise ValueError(
                    "supplied assembler peripheral_residue_policy disagrees with "
                    "AgenticNodeReconstructor peripheral_residue_policy"
                )
            resolved_policy = assembler.beam_policy
        else:
            resolved_top_k: int | None = (
                survey_child_beam_top_k  # type: ignore[assignment]
                if explicit_top_k
                else DEFAULT_SURVEY_CHILD_BEAM_TOP_K
            )
            resolved_peripheral_policy: Literal["witness_default", "cladistic_tie"] = (
                peripheral_residue_policy  # type: ignore[assignment]
                if explicit_peripheral_policy
                else "witness_default"
            )
            resolved_policy = BeamPolicy(
                tied_confidence_threshold=assembler_tied_threshold,
                survey_child_beam_top_k=resolved_top_k,
                peripheral_residue_policy=resolved_peripheral_policy,
            )
        self.orchestrator = orchestrator
        self.deterministic = deterministic or RuleBasedReconstructor()
        self.aligner = aligner or LingPyAligner()
        # Same beam width, anchor policy and anchor factor as the rule path, so
        # which protocol a node committed under changes what is assembled and
        # nothing about how the beam is scored or pruned.
        self.assembler = assembler or ProtoInventoryAssembler(
            beam_width=self.deterministic.beam_width,
            anchor_policy=self.deterministic.anchor_policy,
            anchor_match_factor=self.deterministic.anchor_match_factor,
            aligner=self.aligner,
            engine=self.deterministic.engine,
            beam_policy=resolved_policy,
        )
        self.anchor_match_factor = (
            self.assembler.anchor_match_factor
            if deterministic is None and assembler is not None
            else self.deterministic.anchor_match_factor
        )
        self.beam_policy = self.assembler.beam_policy
        self.survey_child_beam_top_k = self.beam_policy.survey_child_beam_top_k
        self.peripheral_residue_policy = self.beam_policy.peripheral_residue_policy
        self.report_extensions = resolved_extensions
        self.phoneme_class_mode = phoneme_class_mode
        self.phoneme_classes_spec = phoneme_classes_spec
        self.phoneme_class_review_hook = phoneme_class_review_hook
        self.proposed_phoneme_classes_dir = (
            Path(proposed_phoneme_classes_dir)
            if proposed_phoneme_classes_dir is not None
            else None
        )
        self.tied_confidence_threshold = (
            tied_confidence_threshold
            if tied_confidence_threshold is not None
            else self.assembler.tied_confidence_threshold
        )
        self.fail_fast = fail_fast
        self.max_failed_nodes = max_failed_nodes
        self.run_results: list[AgentRunResult] = []
        # Every attempted node in traversal order, failures included. The
        # successes are also in `run_results`; this is what a run artifact
        # reports, and a node that died belongs in it.
        self.trajectories: list[AgentTrajectory] = []
        self.node_failures: list[NodeFailureRecord] = []
        # Committed hypotheses from nodes already completed in this family run.
        # Each node still gets a fresh conversation; this is retrieved through a
        # bounded tool, not merged into the prompt. Both commit shapes are kept,
        # because a run walks nodes committed under whichever protocol was
        # current when each of them ran.
        self.prior_reconstructions: dict[
            str, PriorNodeReconstruction | PriorNodeInventory
        ] = {}

    def clear_run_results(self) -> None:
        self.run_results.clear()
        self.trajectories.clear()
        self.node_failures.clear()
        self.prior_reconstructions.clear()

    def seed_prior_reconstructions(
        self,
        trajectories: Iterable[AgentTrajectory],
    ) -> int:
        """Restore hypotheses for nodes this process did not run itself.

        Reconstructed lexicons survive a `--resume` because they come from the
        checkpoint's `ReconstructionStep`s; committed hypotheses lived only in
        this dictionary, so a resumed run silently lost half of what crosses a
        node boundary. Trajectories already store the full commit, so replaying
        them through the same `summarize_commit` the live path uses restores
        exactly the record a live node would have produced — nothing is
        reconstructed twice and no new conversion exists to drift.

        Whether a seeded node is *visible* to a later node is still decided by
        the traverser's reconstructed-evidence set, exactly as for a live one.
        Returns the number of nodes seeded. Ordering matters: seeds written
        before `clear_run_results` are wiped, so callers seed after it — which
        is why `ReconstructionService` takes the trajectories rather than
        letting a caller sequence the two itself.
        """
        seeded: set[str] = set()
        for trajectory in trajectories:
            commit = trajectory.committed_reconstruction
            if not trajectory.completed or commit is None:
                continue
            # A node re-run after a failed resume appears more than once; the
            # last record is the one the checkpoint's step came from.
            self.prior_reconstructions[trajectory.node_id] = summarize_commit(
                trajectory.node_id, commit
            )
            seeded.add(trajectory.node_id)
        return len(seeded)

    def reconstruct(
        self,
        parent_node_id: str,
        children: Sequence[NodeBeamState],
        *,
        rules: Sequence[ReconstructionRule | ParsedSoundRule] = (),
        anomalies: Sequence[AnomalyReport] = (),
        anchors: Sequence[LexicalForm] = (),
        evidence_context: NodeReconstructionContext | None = None,
    ) -> ReconstructionStep:
        if rules or anomalies:
            raise ValueError(
                "AgenticNodeReconstructor does not accept precommitted rules or anomalies"
            )
        child_beams = tuple(children)
        active_evidence = (
            {
                item.node_id: item.lexicon
                for item in evidence_context.available_nodes
                if item.node_id in evidence_context.active_child_ids
            }
            if evidence_context is not None
            else {}
        )
        context = AgentContext(
            node_id=parent_node_id,
            child_beams=child_beams,
            child_lexicons=tuple(
                beam_to_lexicon(child)
                for child in child_beams
            ),
            aligner=self.aligner,
            # Keep supplied anchors in the prompt and trajectory for audit even
            # under IGNORE. The deterministic scorer still enforces the policy.
            anchors=tuple(anchors),
            anchor_policy=self.deterministic.anchor_policy,
            anchor_match_factor=self.anchor_match_factor,
            evidence=evidence_context.available_nodes if evidence_context else (),
            concepts=evidence_context.concepts if evidence_context else (),
            tree=evidence_context.tree if evidence_context else None,
            prior_reconstructions=tuple(
                item
                for item in self._visible_prior_reconstructions(evidence_context)
                if isinstance(item, PriorNodeReconstruction)
            ),
            prior_inventories=tuple(
                item
                for item in self._visible_prior_reconstructions(evidence_context)
                if isinstance(item, PriorNodeInventory)
            ),
            tied_confidence_threshold=self.tied_confidence_threshold,
            survey_child_beam_top_k=self.survey_child_beam_top_k,
            beam_policy=self.beam_policy,
            report_extensions=self.report_extensions,
            phoneme_class_mode=self.phoneme_class_mode,
            file_phoneme_classes=self.phoneme_classes_spec,
        )
        run_result: AgentRunResult | None = None
        trajectory_written = False
        try:
            run_result = self.orchestrator.run(context)
            committed = run_result.reconstruction
            scored_children = tuple(
                _apply_overlay(
                    child,
                    context,
                    committed.request.segmentation_overlay_id,
                )
                for child in child_beams
            )
            if isinstance(committed, CommittedProtoInventory):
                reviewed_committed = self._finalize_node_phoneme_classes(
                    parent_node_id,
                    committed,
                    context=context,
                    trajectory=run_result.trajectory,
                )
                if reviewed_committed is not committed:
                    committed = reviewed_committed
                    run_result = AgentRunResult(
                        reconstruction=committed,
                        trajectory=run_result.trajectory.model_copy(
                            update={"committed_reconstruction": committed}
                        ),
                        inspected_concept_ids=run_result.inspected_concept_ids,
                    )
                overrides = context.alignment_overrides(
                    committed.request.alignment_overlay_id
                )
                step = self.assembler.reconstruct(
                    parent_node_id,
                    scored_children,
                    inventory=committed,
                    anomalies=committed.request.anomalies,
                    anchors=anchors,
                    evidence_context=evidence_context,
                    inspected_concept_ids=run_result.inspected_concept_ids,
                    overrides=overrides,
                    override_singleton_sets_created=sum(
                        override.joins_set_id is None for override in overrides
                    ),
                    held_out_unaccounted_column_rate=(
                        _held_out_unaccounted_rate(context, committed)
                    ),
                )
            else:
                step = self.deterministic.reconstruct(
                    parent_node_id,
                    scored_children,
                    rules=committed.parsed_rules,
                    anomalies=committed.request.anomalies,
                    anchors=anchors,
                    evidence_context=evidence_context,
                    # Only this layer knows what the session looked at; the step is
                    # where a reader goes looking for it.
                    inspected_concept_ids=run_result.inspected_concept_ids,
                )
            if step.input_beams != child_beams:
                # Preserve the pre-overlay child_beams on the persisted step so
                # traversal and `--resume` verify against the exact tree inputs
                # while `committed.request.segmentation_overlay_id` records the
                # overlay used for faithful replay.
                step = step.model_copy(update={"input_beams": child_beams})
            tainted_descendants = (
                tuple(evidence_context.fallback_tainted_descendants)
                if evidence_context is not None
                else ()
            )
            if tainted_descendants:
                step = step.model_copy(
                    update={
                        "diagnostics": step.diagnostics.model_copy(
                            update={
                                "fallback_tainted": True,
                                "fallback_tainted_descendants": tainted_descendants,
                            }
                        )
                    }
                )
            self._report_degraded_correspondence_maps(step)
            finalized = self.orchestrator.finalize(run_result, step)
            trajectory_written = True
            self.run_results.append(finalized)
            self.trajectories.append(finalized.trajectory)
            self.prior_reconstructions[parent_node_id] = summarize_commit(
                parent_node_id, committed
            )
            return step
        except (RunBudgetExceeded, RunCancelled, ProviderError, RequestJournalError) as error:
            # A budget is a statement about the whole run, not about this node,
            # and so is a journal that cannot be written. Falling back over it
            # would spend the rest of the tree fabricating identity nodes and
            # report a stopped run as a completed one.
            trajectory = self._preserve_post_run_trajectory(
                run_result,
                error,
                trajectory_written=trajectory_written,
            ) or failed_node_trajectory(error)
            if trajectory is not None and trajectory not in self.trajectories:
                self.trajectories.append(trajectory)
            raise
        except Exception as error:
            failed_traj = self._preserve_post_run_trajectory(
                run_result,
                error,
                trajectory_written=trajectory_written,
            )
            return self._fallback_step(
                parent_node_id,
                child_beams,
                error,
                anchors=anchors,
                evidence_context=evidence_context,
                fallback_trajectory=failed_traj,
            )

    def _preserve_post_run_trajectory(
        self,
        run_result: AgentRunResult | None,
        error: BaseException,
        *,
        trajectory_written: bool,
    ) -> AgentTrajectory | None:
        """Preserve the session trajectory if a post-`run()` stage raises."""
        if run_result is None or trajectory_written:
            return None
        base_trajectory = run_result.trajectory
        now = datetime.now(UTC)
        starts = getattr(self.orchestrator, "_trajectory_starts", None)
        clock_fn = getattr(self.orchestrator, "clock_fn", None)
        duration = base_trajectory.metrics.duration_seconds
        if isinstance(starts, dict) and callable(clock_fn):
            started = starts.pop(base_trajectory.trajectory_id, None)
            if started is not None:
                duration = max(0.0, clock_fn() - started)
        metrics = base_trajectory.metrics.model_copy(
            update={"finished_at": now, "duration_seconds": duration}
        )
        failed_traj = base_trajectory.model_copy(
            update={
                "completed": False,
                "failure": f"{type(error).__name__}: {error}",
                "reconstruction_step": None,
                "metrics": metrics,
            }
        )
        sink = getattr(self.orchestrator, "trajectory_sink", None)
        if sink is not None:
            try:
                sink.write(failed_traj)
            except Exception:
                pass
        try:
            setattr(error, NODE_TRAJECTORY_ATTRIBUTE, failed_traj)
        except Exception:
            pass
        return failed_traj

    def _finalize_node_phoneme_classes(
        self,
        node_id: str,
        committed: CommittedProtoInventory,
        *,
        context: AgentContext | None = None,
        trajectory: AgentTrajectory | None = None,
    ) -> CommittedProtoInventory:
        """Persist proposed model-mode phoneme classes and invoke any configured review hook."""
        if self.phoneme_class_mode != "model":
            return committed
        committed_classes = committed.phoneme_classes or committed.request.phoneme_classes
        if not committed_classes:
            return committed
        if (
            self.proposed_phoneme_classes_dir is None
            and self.phoneme_class_review_hook is None
        ):
            return committed
        proposed = PhonemeClassFileSpec(classes=committed_classes)
        artifact_path: Path | None = None
        if self.proposed_phoneme_classes_dir is not None:
            artifact_path = serialize_proposed_phoneme_classes(
                proposed,
                self.proposed_phoneme_classes_dir
                / f"{node_id}_proposed_phoneme_classes.json",
            )
        if self.phoneme_class_review_hook is None:
            return committed
        approved = self.phoneme_class_review_hook.review_proposed_classes(
            node_id=node_id,
            proposed=proposed,
            artifact_path=artifact_path,
        )
        approved_classes = approved.resolved_classes()
        return _redesugar_committed_inventory(
            node_id=node_id,
            committed=committed,
            proposed_classes=committed_classes,
            approved_classes=approved_classes,
            context=context,
            trajectory=trajectory,
        )

    def _report_degraded_correspondence_maps(
        self,
        step: ReconstructionStep,
    ) -> None:
        """Surface a node that kept its beam but lost its alignment report.

        The deterministic core has no event sink by design, so it records the
        refusal in the step's diagnostics and this layer turns that into an
        event. Nothing here changes the step.
        """
        reason = step.diagnostics.correspondence_map_failure
        if reason is None:
            return
        self.orchestrator.emit_correspondence_map_degraded(
            step.parent_node_id,
            reason=reason,
        )

    def _fallback_step(
        self,
        parent_node_id: str,
        child_beams: tuple[NodeBeamState, ...],
        error: Exception,
        *,
        anchors: Sequence[LexicalForm],
        evidence_context: NodeReconstructionContext | None,
        fallback_trajectory: AgentTrajectory | None = None,
    ) -> ReconstructionStep:
        """Record a dead node and keep the walk going over an identity parent.

        The fallback is deterministic and claims nothing: no rule is applied, so
        the parent beam is the combination of the children as they stand. It is
        marked `failure_fallback` in the step's diagnostics precisely so nothing
        downstream can mistake it for a reconstruction that concluded identity.

        No hypothesis is recorded for the node, so a later node asking
        `get_node_reconstruction` about it is truthfully told there is none.
        """
        if self.fail_fast:
            raise error
        trajectory = fallback_trajectory or failed_node_trajectory(error)
        record = NodeFailureRecord(
            node_id=parent_node_id,
            child_node_ids=tuple(beam.node_id for beam in child_beams),
            error_type=type(error).__name__,
            reason=str(error) or type(error).__name__,
            trajectory_id=trajectory.trajectory_id if trajectory else None,
        )
        self.node_failures.append(record)
        if trajectory is not None and trajectory not in self.trajectories:
            self.trajectories.append(trajectory)
        if (
            self.max_failed_nodes is not None
            and len(self.node_failures) > self.max_failed_nodes
        ):
            raise TooManyNodeFailuresError(
                f"{len(self.node_failures)} nodes failed, more than the "
                f"{self.max_failed_nodes} this run tolerates: "
                + ", ".join(
                    f"{item.node_id} ({item.error_type})"
                    for item in self.node_failures
                ),
                self.node_failures,
            ) from error
        self.orchestrator.emit_node_fallback(
            parent_node_id,
            error_type=record.error_type,
            reason=record.reason,
            failed_node_count=len(self.node_failures),
            max_failed_nodes=self.max_failed_nodes,
        )
        step = self.deterministic.reconstruct(
            parent_node_id,
            child_beams,
            evidence_context=evidence_context,
            anchors=anchors,
        )
        self._report_degraded_correspondence_maps(step)
        tainted_descendants = (
            tuple(evidence_context.fallback_tainted_descendants)
            if evidence_context is not None
            else ()
        )
        return step.model_copy(
            update={
                "diagnostics": step.diagnostics.model_copy(
                    update={
                        "failure_fallback": True,
                        "fallback_tainted": True,
                        "fallback_tainted_descendants": tainted_descendants,
                    }
                )
            }
        )

    def _visible_prior_reconstructions(
        self,
        evidence_context: NodeReconstructionContext | None,
    ) -> tuple[PriorNodeReconstruction | PriorNodeInventory, ...]:
        """Prior hypotheses for nodes this node is already allowed to see.

        Gated on the traverser's own reconstructed-evidence set, which post-order
        populates only after a node completes, so nothing can leak from a node
        that has not been reconstructed yet.
        """
        if evidence_context is None:
            return ()
        return tuple(
            self.prior_reconstructions[item.node_id]
            for item in evidence_context.available_nodes
            if item.kind is EvidenceKind.RECONSTRUCTED
            and item.node_id in self.prior_reconstructions
        )


def _collect_symbolic_conditionings(
    committed: CommittedProtoInventory,
    proposed_parser_map: dict[str, tuple[str, ...]],
    *,
    context: AgentContext | None,
    trajectory: AgentTrajectory | None,
) -> tuple[dict[tuple[str, str | None], str], dict[tuple[str, str | None], str]]:
    """Collect `(pattern_id, desugared_dsl) -> symbolic` and `(set_id, desugared_dsl) -> symbolic`."""
    shared_symbolic: dict[tuple[str, str | None], str] = {}
    commit_symbolic: dict[tuple[str, str | None], str] = {}

    def _record_raw_conditioning(
        target: dict[tuple[str, str | None], str],
        key_id: object,
        raw_cond: object,
    ) -> None:
        if not isinstance(key_id, str) or not isinstance(raw_cond, str):
            return
        if "$" not in raw_cond:
            try:
                env = conditioning_to_env(
                    raw_cond,
                    phoneme_classes=proposed_parser_map,
                    phoneme_class_mode="model",
                )
            except ValueError:
                return
            desugared_dsl = env.to_dsl() if env is not None else None
            target.pop((key_id, desugared_dsl), None)
            return
        try:
            env = conditioning_to_env(
                raw_cond,
                phoneme_classes=proposed_parser_map,
                phoneme_class_mode="model",
            )
        except ValueError:
            return
        desugared_dsl = env.to_dsl() if env is not None else None
        target[(key_id, desugared_dsl)] = raw_cond

    def _ingest_spec_dict(spec_obj: object) -> None:
        if not isinstance(spec_obj, dict):
            return
        for entry in spec_obj.get("shared_claims") or ():
            if isinstance(entry, dict):
                _record_raw_conditioning(
                    shared_symbolic, entry.get("pattern_id"), entry.get("conditioning")
                )
        for field_name in ("choices", "commitments"):
            for entry in spec_obj.get(field_name) or ():
                if isinstance(entry, dict):
                    _record_raw_conditioning(
                        commit_symbolic, entry.get("set_id"), entry.get("conditioning")
                    )

    # Check if the final successful commit_reconstruction was a full-payload commit
    # (carrying an explicit `inventory` dict). In full-payload mode, that final
    # inventory is authoritative — earlier abandoned `test_proto_assembly` calls or
    # snapshots must not re-introduce symbolic `$CLASS_ID` entries that the final
    # commit replaced with literal tokens.
    ok_call_ids: set[str] = set()
    final_commit_inventory: dict | None = None
    if trajectory is not None:
        for message in trajectory.messages:
            if message.role is MessageRole.TOOL and message.tool_call_id and message.content:
                try:
                    body = json.loads(message.content)
                except ValueError:
                    continue
                if isinstance(body, dict) and body.get("ok") is True:
                    ok_call_ids.add(message.tool_call_id)
        for message in trajectory.messages:
            for call in message.tool_calls:
                if call.call_id not in ok_call_ids:
                    continue
                if call.name == "commit_reconstruction":
                    inv_arg = call.arguments.get("inventory")
                    if isinstance(inv_arg, dict):
                        final_commit_inventory = inv_arg

    if final_commit_inventory is not None:
        _ingest_spec_dict(final_commit_inventory)
        return shared_symbolic, commit_symbolic

    # 1. Inspect stored hypothesis snapshots (including any raw symbolic spec field).
    found_authoritative_raw_snapshot = False
    if context is not None and context.inventory_hypotheses:
        validation_call_id = committed.request.assembly_validation_call_id
        matching_snapshots = [
            snap
            for snap in context.inventory_hypotheses.values()
            if getattr(snap, "node_id", None) == committed.request.node_id
            and (
                validation_call_id is None
                or getattr(snap, "validation_call_id", None) == validation_call_id
            )
        ]
        for snap in matching_snapshots:
            raw_spec_json = getattr(snap, "raw_spec_json", None)
            if isinstance(raw_spec_json, str):
                try:
                    _ingest_spec_dict(json.loads(raw_spec_json))
                    found_authoritative_raw_snapshot = True
                    continue
                except ValueError:
                    pass
            for attr in ("symbolic_spec_json", "spec_json"):
                raw_json = getattr(snap, attr, None)
                if isinstance(raw_json, str) and "$" in raw_json:
                    try:
                        _ingest_spec_dict(json.loads(raw_json))
                    except ValueError:
                        pass

    if found_authoritative_raw_snapshot:
        return shared_symbolic, commit_symbolic

    # 2. Fallback: inspect session tool calls in chronological order (covers
    #    stored-hypothesis patch chains when snapshots lack raw_spec_json).
    if trajectory is not None:
        for message in trajectory.messages:
            for call in message.tool_calls:
                if call.call_id not in ok_call_ids:
                    continue
                if call.name == "test_proto_assembly":
                    _ingest_spec_dict(call.arguments)
                elif call.name == "commit_reconstruction":
                    _ingest_spec_dict(call.arguments.get("inventory"))

    return shared_symbolic, commit_symbolic


def _redesugar_committed_inventory(
    *,
    node_id: str,
    committed: CommittedProtoInventory,
    proposed_classes: tuple,
    approved_classes: tuple,
    context: AgentContext | None = None,
    trajectory: AgentTrajectory | None = None,
) -> CommittedProtoInventory:
    """Re-desugar symbolic `$CLASS_ID` commitments/claims against reviewer-approved classes."""
    proposed_registry = PhonemeClassRegistry(
        proposed_classes,
        node_id=node_id,
        child_ids=committed.request.child_node_ids,
    )
    approved_registry = PhonemeClassRegistry(
        approved_classes,
        node_id=node_id,
        child_ids=committed.request.child_node_ids,
    )
    if context is not None and approved_registry.definitions:
        approved_registry.validate_against_glyphs(
            context.attested_glyphs(committed.request.segmentation_overlay_id)
        )
    proposed_map = proposed_registry.as_parser_map()
    approved_map = approved_registry.as_parser_map()
    shared_symbolic, commit_symbolic = _collect_symbolic_conditionings(
        committed,
        proposed_map,
        context=context,
        trajectory=trajectory,
    )

    updated_shared = []
    expanded_member_updates: dict[
        tuple[str, str | None, str | None, float, str | None, str | None],
        object,
    ] = {}
    for claim in committed.approved_shared_claims:
        old_cond = claim.conditioning
        symbolic = (
            old_cond
            if isinstance(old_cond, str) and "$" in old_cond
            else shared_symbolic.get((claim.pattern_id, old_cond))
        )
        if symbolic is not None:
            new_env = conditioning_to_env(
                symbolic,
                phoneme_classes=approved_map,
                phoneme_class_mode="model",
            )
            new_dsl = new_env.to_dsl() if new_env is not None else None
            updated_claim = claim.model_copy(update={"conditioning": new_dsl})
            updated_shared.append(updated_claim)
            old_env_dsl = (
                old_cond
                if not (isinstance(old_cond, str) and "$" in old_cond)
                else (
                    conditioning_to_env(
                        old_cond,
                        phoneme_classes=proposed_map,
                        phoneme_class_mode="model",
                    ).to_dsl()
                    if conditioning_to_env(
                        old_cond,
                        phoneme_classes=proposed_map,
                        phoneme_class_mode="model",
                    )
                    is not None
                    else None
                )
            )
            for member_set_id in claim.member_set_ids or ():
                expanded_member_updates[
                    (
                        member_set_id,
                        old_env_dsl,
                        claim.proto_segment,
                        claim.confidence,
                        claim.rationale,
                        claim.directionality_rationale,
                    )
                ] = new_env
        else:
            updated_shared.append(claim)

    updated_commitments = []
    for item in committed.request.commitments:
        old_deferred = getattr(item, "_deferred_conditioning", None)
        old_dsl = item.conditioning.to_dsl() if item.conditioning is not None else None
        member_key = (
            item.set_id,
            old_dsl,
            item.proto_segment,
            item.confidence,
            item.rationale,
            item.directionality_rationale,
        )
        if old_deferred is not None:
            new_env = conditioning_to_env(
                old_deferred,
                phoneme_classes=approved_map,
                phoneme_class_mode="model",
            )
            updated_item = item.model_copy(update={"conditioning": new_env})
            object.__setattr__(updated_item, "_deferred_conditioning", None)
            updated_commitments.append(updated_item)
        elif member_key in expanded_member_updates:
            new_env = expanded_member_updates[member_key]
            updated_item = item.model_copy(update={"conditioning": new_env})
            object.__setattr__(updated_item, "_deferred_conditioning", None)
            updated_commitments.append(updated_item)
        elif (item.set_id, old_dsl) in commit_symbolic:
            new_env = conditioning_to_env(
                commit_symbolic[(item.set_id, old_dsl)],
                phoneme_classes=approved_map,
                phoneme_class_mode="model",
            )
            updated_item = item.model_copy(update={"conditioning": new_env})
            object.__setattr__(updated_item, "_deferred_conditioning", None)
            updated_commitments.append(updated_item)
        else:
            updated_commitments.append(item)

    commitments_tuple = tuple(updated_commitments)
    derived = derive_branch_rules(commitments_tuple, committed.request.child_node_ids)
    updated_request = committed.request.model_copy(
        update={
            "commitments": commitments_tuple,
            "phoneme_classes": approved_classes,
        }
    )
    return CommittedProtoInventory.model_validate(
        {
            **{
                name: getattr(committed, name)
                for name in CommittedProtoInventory.model_fields
            },
            "request": updated_request,
            "approved_shared_claims": tuple(updated_shared),
            "phoneme_classes": approved_classes,
            "derived_rules": derived.rules,
            "non_invertible_child_ids": derived.non_invertible_child_ids,
        }
    )


def _held_out_unaccounted_rate(
    context: AgentContext,
    committed: CommittedProtoInventory,
) -> float | None:
    """Recompute the held-out column rate from the commit, for the step.

    Recomputed rather than lifted out of the tool result, exactly as
    `held_out_convergence_rate` is: a trajectory has to carry the number even
    when the result message was truncated or compacted away.
    """
    from cognate_reconstruction.agent.tools.proto_assembly import (
        held_out_unaccounted_column_rate,
    )

    spec = ProtoInventorySpec(
        child_node_ids=committed.request.child_node_ids,
        alignment_overlay_id=committed.request.alignment_overlay_id,
        assembly_validation_call_id=(
            committed.request.assembly_validation_call_id
        ),
        commitments=committed.request.commitments,
        residue_policy=committed.request.residue_policy,
        residue_witness_child_id=committed.request.residue_witness_child_id,
        residue_dispositions=committed.request.residue_dispositions,
        span_dispositions=committed.request.span_dispositions,
        restorations=committed.request.restorations,
        unit_orders=committed.request.unit_orders,
        phoneme_classes=committed.phoneme_classes or committed.request.phoneme_classes,
    )
    return held_out_unaccounted_column_rate(
        context,
        spec,
        node_id=committed.request.node_id,
        segmentation_overlay_id=committed.request.segmentation_overlay_id,
    )
