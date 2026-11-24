"""Agentic NodeReconstructor wrapper keeping the deterministic core LLM-free."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Literal

from cognate_reconstruction.agent.context import (
    ALLOWED_REPORT_EXTENSIONS,
    AgentContext,
)
from cognate_reconstruction.agent.orchestrator import (
    AgentOrchestrator,
    RunBudgetExceeded,
    RunCancelled,
    failed_node_trajectory,
)
from cognate_reconstruction.agent.providers import ProviderError
from cognate_reconstruction.agent.request_journal import RequestJournalError
from cognate_reconstruction.agent.schemas import (
    PriorNodeInventory,
    PriorNodeReconstruction,
    ProtoInventorySpec,
)
from cognate_reconstruction.agent.tools import summarize_commit
from cognate_reconstruction.agent.trajectory import AgentRunResult, AgentTrajectory
from cognate_reconstruction.alignment.lingpy_adapter import LingPyAligner
from cognate_reconstruction.alignment.protocol import AlignmentProvider
from cognate_reconstruction.schemas.beam import NodeBeamState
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
from cognate_reconstruction.schemas.inventory import CommittedProtoInventory
from cognate_reconstruction.schemas.phoneme_classes import (
    PHONEME_CLASS_MODES,
    PhonemeClassFileSpec,
    PhonemeClassReviewHook,
    serialize_proposed_phoneme_classes,
)
from cognate_reconstruction.agent.tools.segment_morphemes import remap_analysis
from cognate_reconstruction.traversal.assembler import ProtoInventoryAssembler
from cognate_reconstruction.traversal.beam import (
    DEFAULT_SURVEY_CHILD_BEAM_TOP_K,
    BeamPolicy,
    beam_to_lexicon,
)
from cognate_reconstruction.traversal.reconstructor import RuleBasedReconstructor

_UNSET = object()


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
    distributions = tuple(
        distribution.model_copy(
            update={
                "candidates": tuple(
                    candidate.model_copy(
                        update={
                            "segments": _overlay_candidate_segments(
                                distribution.concept_id,
                                candidate.candidate_id,
                                candidate.segments,
                                original,
                                overlaid_by_id,
                            ),
                            "analysis": _overlay_candidate_analysis(candidate, distribution.concept_id,
                                beam.node_id, original, overlaid_by_id),
                        }
                    )
                    for candidate in distribution.candidates
                )
            }
        )
        for distribution in beam.distributions
    )
    return beam.model_copy(update={"distributions": distributions})



def _overlay_candidate_analysis(candidate, concept_id, node_id, original, overlaid_by_id):
    if candidate.candidate_id in overlaid_by_id:
        return overlaid_by_id[candidate.candidate_id].analysis
    source_ids = {source.form_id for piece in candidate.analysis.pieces for source in piece.sources} if candidate.analysis else set()
    selected = [overlaid_by_id[f.form_id] for f in original.forms
                if f.concept_id == concept_id and f.segments == candidate.segments
                and (not source_ids or f.form_id in source_ids)]
    explicit = [f.analysis for f in selected if f.analysis is not None]
    if explicit:
        values = {a.model_dump_json() for a in explicit}
        if len(values) != 1:
            raise ValueError("segmentation overlay has incompatible candidate analyses; select an exact form")
        return explicit[0]
    segments = _overlay_candidate_segments(concept_id, candidate.candidate_id,
                                          candidate.segments, original, overlaid_by_id)
    return remap_analysis(LexicalForm(form_id=candidate.candidate_id, variety_id=node_id,
        concept_id=concept_id, segments=candidate.segments, analysis=candidate.analysis), segments)

def _overlay_candidate_segments(
    concept_id: str,
    candidate_id: str,
    candidate_segments: tuple[str, ...],
    original: LanguageLexicon,
    overlaid_by_id: dict[str, LexicalForm],
) -> tuple[str, ...]:
    # Reconstructed-node lexicons already use candidate IDs directly.
    if candidate_id in overlaid_by_id:
        return overlaid_by_id[candidate_id].segments
    # Observed leaf beams merge forms by concept and segment sequence, so map
    # the candidate back to every source form it represents.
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
            evidence=evidence_context.available_nodes if evidence_context else (),
            concepts=evidence_context.concepts if evidence_context else (),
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
        try:
            run_result = self.orchestrator.run(context)
        except (RunBudgetExceeded, RunCancelled, ProviderError, RequestJournalError) as error:
            # A budget is a statement about the whole run, not about this node,
            # and so is a journal that cannot be written. Falling back over it
            # would spend the rest of the tree fabricating identity nodes and
            # report a stopped run as a completed one.
            trajectory = failed_node_trajectory(error)
            if trajectory is not None:
                self.trajectories.append(trajectory)
            raise
        except Exception as error:
            return self._fallback_step(
                parent_node_id,
                child_beams,
                error,
                anchors=anchors,
                evidence_context=evidence_context,
            )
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
        self._report_degraded_correspondence_maps(step)
        finalized = self.orchestrator.finalize(run_result, step)
        self.run_results.append(finalized)
        self.trajectories.append(finalized.trajectory)
        self.prior_reconstructions[parent_node_id] = summarize_commit(
            parent_node_id, committed
        )
        return step

    def _finalize_node_phoneme_classes(
        self,
        node_id: str,
        committed: CommittedProtoInventory,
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
        return committed.model_copy(
            update={
                "phoneme_classes": approved_classes,
                "request": committed.request.model_copy(
                    update={"phoneme_classes": approved_classes}
                ),
            }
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
        trajectory = failed_node_trajectory(error)
        record = NodeFailureRecord(
            node_id=parent_node_id,
            child_node_ids=tuple(beam.node_id for beam in child_beams),
            error_type=type(error).__name__,
            reason=str(error) or type(error).__name__,
            trajectory_id=trajectory.trajectory_id if trajectory else None,
        )
        self.node_failures.append(record)
        if trajectory is not None:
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
        return step.model_copy(
            update={
                "diagnostics": step.diagnostics.model_copy(
                    update={"failure_fallback": True}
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
