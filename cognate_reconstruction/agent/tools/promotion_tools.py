"""Stage-3 Epistemic Promotion Tools & Stage-1 Macro-Triage Commit Tool.

Implements §7.4, §8.5 rows 32–33, and §9.2–§9.4:
- ``inspect_clade_witnesses`` (read-only Class C; NO ``rationale``): lazily loads
  ``TaxonSpec.subsession_checkpoint_ref`` (cached read-only in RAM after first load)
  at 0 standing prompt cost, returning top-K Stage-2 candidates, ``ambiguous_slots``,
  attested daughter leaf forms, Stage-2 branch derivations, and pre-quarantined loans.
- ``revise_promoted_proto_form`` (Class A2 mutation; ``rationale: MinLen16Str``
  STRICTLY KEY #1): strictly restricted to ``origin == "llm_reconstructed"`` taxa,
  mints compact ``pr*`` ``PromotedProtoRevision``, non-destructively updates active
  Stage-3 segments & clears ``ambiguous_slots``, and triggers localized ``units-v3``
  Merkle re-binding on ``concept_id`` only.
- ``commit_macro_triage`` (Stage-1 terminal Class B tool; ``rationale: MinLen16Str``
  STRICTLY KEY #1): commits a validated disjoint ``MacroTriagePartition``.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Sequence
from typing import Any, Literal

from pydantic import ConfigDict, Field, field_validator, model_validator

from cognate_reconstruction.agent.error_codes import ToolInputError
from cognate_reconstruction.agent.tools.node_assembly_tools import (
    rebind_affected_units_v3_maps,
    sanitize_assembled_boundaries,
    snapshot_affected_units_v3_maps,
)
from cognate_reconstruction.agent.tools.registry import ToolRegistry, ToolSpec
from cognate_reconstruction.forward.synthesizer import (
    ResolvedNodeForm,
    render_form_with_ambiguous_slots,
    resolve_leaf_active_forms,
)
from cognate_reconstruction.phonology.features import (
    expand_stress_for_display,
    reattach_standalone_stress_tokens,
)
from cognate_reconstruction.rules.forward_engine import ForwardRuleEngine, ParsedForwardRule
from cognate_reconstruction.schemas.common import (
    MinLen16Str,
    NonEmptyStr,
    WorkbenchModel,
    order_json_schema_properties,
)
from cognate_reconstruction.schemas.promotion import (
    MacroTriageCladeSpec,
    MacroTriagePartition,
    PromotedCladeDossier,
)
from cognate_reconstruction.schemas.wordlist_input import InputForm, WordlistInput
from cognate_reconstruction.schemas.workspace import (
    BoardDelta,
    OverlayRebindSummary,
    PromotedProtoRevision,
)
from cognate_reconstruction.workspace.promotion import (
    load_subsession_workspace_and_dossier,
)
from cognate_reconstruction.workspace.state import FamilyWorkspace


def _resolve_workspace(context: Any) -> FamilyWorkspace:
    if isinstance(context, FamilyWorkspace):
        return context
    ws = getattr(context, "workspace", None)
    if isinstance(ws, FamilyWorkspace):
        return ws
    raise TypeError(
        "Promotion tool requires a FamilyWorkspace or session context exposing .workspace"
    )


def _norm_segments(segments: Sequence[str]) -> tuple[str, ...]:
    return reattach_standalone_stress_tokens(segments)


def _render_candidate_segments(
    segments: tuple[str, ...],
    ambiguous_slots: dict[int, tuple[str, ...]],
    witness_role: Literal["primary_proto", "relic_archaism"] | None = None,
    witness_support_count: int | None = None,
) -> str:
    rf = ResolvedNodeForm(
        form_id="preview",
        taxon_id="preview",
        concept_id="preview",
        segments=segments,
        origin="llm_reconstructed",
        ambiguous_slots=ambiguous_slots,
        witness_role=witness_role,
        witness_support_count=witness_support_count,
    )
    return render_form_with_ambiguous_slots(rf)


def _collect_stage2_candidates_for_concept(
    workspace: FamilyWorkspace,
    taxon_id: str,
    concept_id: str,
    *,
    sub_ws: FamilyWorkspace | None,
    dossier: PromotedCladeDossier | None,
) -> list[InputForm]:
    """Merge Stage-3 active forms, PromotedCladeDossier candidates, and Stage-2 Root beam."""
    candidates: list[InputForm] = []
    seen_ranks: set[int] = set()
    seen_form_ids: set[str] = set()
    seen_seqs: set[tuple[str, ...]] = set()

    def _add(form: InputForm) -> None:
        if form.form_id in seen_form_ids:
            return
        seen_form_ids.add(form.form_id)
        if form.candidate_rank is not None:
            seen_ranks.add(form.candidate_rank)
        seen_seqs.add(_norm_segments(form.segments))
        candidates.append(form)

    if dossier is not None:
        for form in dossier.all_candidates_for_concept(concept_id):
            _add(form)

    # Include any Stage-3 InputForms (primary_proto + relic_archaism) not already from dossier
    for form in workspace.wordlist_input.forms:
        if form.taxon_id == taxon_id and form.concept_id == concept_id:
            _add(form)

    # Fill any additional Stage-2 Root beam runner-ups directly from the lazy checkpoint
    if sub_ws is not None:
        root_lex = sub_ws.current_snapshot.node_proto_lexicons.get("Root")
        if root_lex is not None:
            beam = root_lex.beam_candidates_by_concept.get(concept_id, ())
            next_rank = (max(seen_ranks) + 1) if seen_ranks else 1
            support = max(
                1,
                sum(
                    1
                    for f in sub_ws.wordlist_input.forms
                    if f.concept_id == concept_id
                    and not (
                        f.form_id in sub_ws.current_snapshot.borrowings
                        and sub_ws.current_snapshot.borrowings[f.form_id].status == "borrowed"
                    )
                ),
            )
            for b_segs_raw, b_prob in beam:
                b_segs = _norm_segments(b_segs_raw)
                if not b_segs or b_segs in seen_seqs:
                    continue
                while next_rank in seen_ranks:
                    next_rank += 1
                _add(
                    InputForm(
                        form_id=f"{taxon_id}:{concept_id}:k{next_rank}",
                        taxon_id=taxon_id,
                        concept_id=concept_id,
                        segments=b_segs,
                        origin="llm_reconstructed",
                        candidate_rank=next_rank,
                        confidence=max(0.01, min(1.0, round(float(b_prob), 4))),
                        ambiguous_slots={},
                        witness_role="primary_proto",
                        witness_support_count=support,
                    )
                )
                next_rank += 1

    candidates.sort(
        key=lambda f: (
            f.candidate_rank if f.candidate_rank is not None else 999,
            0 if f.witness_role == "primary_proto" else 1,
            f.form_id,
        )
    )
    return candidates


# ---------------------------------------------------------------------------
# Tool 1: inspect_clade_witnesses (read-only, NO rationale, Class C)
# ---------------------------------------------------------------------------


class InspectCladeWitnessesArgs(WorkbenchModel):
    """Pure read-only lazy drill-down into a promoted clade's Stage-2 checkpoint (no rationale)."""

    taxon_id: NonEmptyStr = Field(
        description="Promoted clade taxon_id (MUST have TaxonSpec.origin == 'llm_reconstructed').",
    )
    concept_id: NonEmptyStr = Field(
        description="Concept ID to drill into (e.g. 'C052').",
    )
    include_quarantined_loans: bool = True
    include_branch_derivations: bool = True
    max_candidates: int = Field(default=5, ge=1, le=12)


class PromotedCandidateRecord(WorkbenchModel):
    """One Stage-2 promoted proto candidate or relic_archaism witness."""

    form_id: NonEmptyStr
    candidate_rank: int = Field(ge=1)
    segments: tuple[NonEmptyStr, ...] = Field(min_length=1)
    rendered_with_slots: NonEmptyStr
    confidence: float = Field(gt=0.0, le=1.0)
    witness_role: Literal["primary_proto", "relic_archaism"]
    witness_support_count: int = Field(ge=1)
    ambiguous_slots: dict[int, tuple[NonEmptyStr, ...]] = Field(default_factory=dict)


class DaughterWitnessRecord(WorkbenchModel):
    """Raw attested daughter leaf form inside the Stage-2 clade sub-session."""

    form_id: NonEmptyStr
    taxon_id: NonEmptyStr
    segments: tuple[NonEmptyStr, ...] = Field(min_length=1)
    cognate_cluster_id: str | None = None
    borrowing_status: Literal["inherited", "suspect", "borrowed"] = "inherited"
    donor: str | None = None


class DaughterBranchDerivationTrace(WorkbenchModel):
    """Forward derivation from Stage-2 Root proto-form down to one attested daughter leaf."""

    leaf_taxon_id: NonEmptyStr
    path_edges: tuple[NonEmptyStr, ...] = ()
    applied_rule_ids: tuple[NonEmptyStr, ...] = ()
    root_proto_segments: tuple[NonEmptyStr, ...] = ()
    predicted_segments: tuple[NonEmptyStr, ...] = ()
    observed_segments: tuple[NonEmptyStr, ...] = ()
    exact_match: bool = False


class QuarantinedLoanWitness(WorkbenchModel):
    """Pre-quarantined intra-clade borrowing record preserved inside Stage-2 checkpoint."""

    borrowing_id: NonEmptyStr
    form_id: NonEmptyStr
    taxon_id: NonEmptyStr
    segments: tuple[NonEmptyStr, ...] = Field(min_length=1)
    donor: NonEmptyStr
    after_rule: str | None = None
    before_rule: str | None = None
    stratum_label: str | None = None
    rationale: NonEmptyStr


class InspectCladeWitnessesResult(WorkbenchModel):
    """Read-only lazy drill-down payload for one promoted clade and concept."""

    rev: int = Field(ge=0)
    taxon_id: NonEmptyStr
    subsession_id: NonEmptyStr
    concept_id: NonEmptyStr
    member_leaf_ids: tuple[NonEmptyStr, ...]
    subsession_checkpoint_ref: str | None = None
    loaded_from_cache: bool = False
    active_segments: tuple[NonEmptyStr, ...] = ()
    active_rendered_with_slots: str = ""
    active_revision_id: NonEmptyStr | None = None
    ambiguous_slots: dict[int, tuple[NonEmptyStr, ...]] = Field(default_factory=dict)
    clade_internal_merger_summary: tuple[str, ...] = ()
    candidates: tuple[PromotedCandidateRecord, ...] = ()
    attested_daughter_forms: tuple[DaughterWitnessRecord, ...] = ()
    branch_derivations: tuple[DaughterBranchDerivationTrace, ...] = ()
    quarantined_intra_clade_loans: tuple[QuarantinedLoanWitness, ...] = ()
    summary: NonEmptyStr


def inspect_clade_witnesses(
    raw_arguments: WorkbenchModel,
    context: Any,
    call_id: str,
) -> InspectCladeWitnessesResult:
    """Pure read-only lazy drill-down into a promoted clade's Stage-2 checkpoint."""
    del call_id
    args = InspectCladeWitnessesArgs.model_validate(raw_arguments)
    workspace = _resolve_workspace(context)
    snap = workspace.current_snapshot

    taxon = workspace.taxa_by_id.get(args.taxon_id)
    if taxon is None:
        raise ToolInputError(
            f"Unknown taxon_id {args.taxon_id!r} for inspect_clade_witnesses.",
            code="unknown-node",
            remediation="Specify one of the Stage-3 llm_reconstructed clade taxon_ids shown on WorkingBoard.",
        )
    if taxon.origin != "llm_reconstructed":
        raise ToolInputError(
            f"inspect_clade_witnesses is restricted strictly to origin='llm_reconstructed' "
            f"promoted clade taxa; {args.taxon_id!r} has origin={taxon.origin!r} "
            "(target is attested, not a promoted sub-session proto-form).",
            code="promotion-tool-forbidden-origin",
            remediation="Inspect attested taxa directly with get_alignments or survey_node_dossier.",
        )
    if args.concept_id not in set(workspace.wordlist_input.concept_ids):
        raise ToolInputError(
            f"Unknown concept_id {args.concept_id!r} for inspect_clade_witnesses.",
            code="invalid-promotion-target",
            remediation="Specify a valid concept_id from WordlistInput.concept_ids.",
        )

    sub_ws, dossier, loaded_from_cache = load_subsession_workspace_and_dossier(
        workspace, args.taxon_id
    )

    # Resolve current Stage-3 active form & any active PromotedProtoRevision
    active_map, _ = resolve_leaf_active_forms(
        workspace,
        args.taxon_id,
        concept_ids=(args.concept_id,),
        exclude_borrowed=False,
        include_relic_archaisms=False,
    )
    active_list = active_map.get(args.concept_id, [])
    pr_key = f"{args.taxon_id}:{args.concept_id}"
    active_pr = snap.promoted_proto_revisions.get(pr_key)
    if active_list:
        active_segs = active_list[0].segments
        active_amb = dict(active_list[0].ambiguous_slots)
        active_rendered = render_form_with_ambiguous_slots(active_list[0])
    elif active_pr is not None:
        active_segs = active_pr.revised_segments
        active_amb = {}
        active_rendered = " ".join(expand_stress_for_display(active_segs))
    else:
        active_segs = ()
        active_amb = {}
        active_rendered = ""

    # Collect candidates (primary_proto rank 1, runner-ups rank 2..K, relic_archaism witnesses)
    raw_candidates = _collect_stage2_candidates_for_concept(
        workspace,
        args.taxon_id,
        args.concept_id,
        sub_ws=sub_ws,
        dossier=dossier,
    )
    candidate_records: list[PromotedCandidateRecord] = []
    for cand in raw_candidates[: args.max_candidates]:
        candidate_records.append(
            PromotedCandidateRecord(
                form_id=cand.form_id,
                candidate_rank=cand.candidate_rank or 1,
                segments=cand.segments,
                rendered_with_slots=_render_candidate_segments(
                    cand.segments,
                    cand.ambiguous_slots,
                    cand.witness_role,
                    cand.witness_support_count,
                ),
                confidence=cand.confidence if cand.confidence is not None else 0.5,
                witness_role=cand.witness_role or "primary_proto",
                witness_support_count=cand.witness_support_count or 1,
                ambiguous_slots=dict(cand.ambiguous_slots),
            )
        )

    attested_daughters: list[DaughterWitnessRecord] = []
    branch_derivations: list[DaughterBranchDerivationTrace] = []
    quarantined_loans: list[QuarantinedLoanWitness] = []

    if sub_ws is not None:
        sub_snap = sub_ws.current_snapshot
        cg_by_fid: dict[str, str] = {}
        for cg_id, cg in sorted(sub_snap.cognate_clusters.items()):
            for fid in cg.form_ids:
                cg_by_fid.setdefault(fid, cg_id)

        for f in sub_ws.wordlist_input.forms:
            if f.concept_id != args.concept_id:
                continue
            b_ann = sub_snap.borrowings.get(f.form_id)
            b_status: Literal["inherited", "suspect", "borrowed"] = (
                b_ann.status if b_ann is not None else "inherited"
            )
            attested_daughters.append(
                DaughterWitnessRecord(
                    form_id=f.form_id,
                    taxon_id=f.taxon_id,
                    segments=f.segments,
                    cognate_cluster_id=cg_by_fid.get(f.form_id),
                    borrowing_status=b_status,
                    donor=b_ann.donor if b_ann is not None else None,
                )
            )
            if (
                args.include_quarantined_loans
                and b_ann is not None
                and b_ann.status == "borrowed"
            ):
                quarantined_loans.append(
                    QuarantinedLoanWitness(
                        borrowing_id=b_ann.borrowing_id,
                        form_id=f.form_id,
                        taxon_id=f.taxon_id,
                        segments=f.segments,
                        donor=b_ann.donor,
                        after_rule=b_ann.after_rule,
                        before_rule=b_ann.before_rule,
                        stratum_label=b_ann.stratum_label,
                        rationale=b_ann.rationale,
                    )
                )

        if args.include_branch_derivations:
            root_lex = sub_snap.node_proto_lexicons.get("Root")
            root_segs = (
                tuple(root_lex.proto_forms_by_concept[args.concept_id])
                if root_lex is not None and args.concept_id in root_lex.proto_forms_by_concept
                else ()
            )
            if root_segs:
                engine = ForwardRuleEngine()
                compiled_edges: dict[str, tuple[ParsedForwardRule, ...]] = {}
                for ek, rules in sub_snap.branch_rules.items():
                    parsed_list: list[ParsedForwardRule] = []
                    for r in rules:
                        try:
                            parsed_list.append(
                                engine.parse(
                                    r.dsl,
                                    operation=r.operation,
                                    rule_id=r.rule_id,
                                    tier=r.tier,
                                    notes=r.notes,
                                )
                            )
                        except Exception:
                            continue
                    compiled_edges[ek] = tuple(parsed_list)

                for leaf_id in sub_ws.wordlist_input.taxon_ids:
                    if leaf_id not in sub_snap.nodes:
                        continue
                    path_edges: list[str] = []
                    cur = leaf_id
                    while cur != "Root":
                        parent = sub_snap.nodes[cur].parent_id
                        if parent is None:
                            break
                        path_edges.append(f"{parent}->{cur}")
                        cur = parent
                    path_edges.reverse()

                    cur_segs = root_segs
                    applied_ids: list[str] = []
                    for ek in path_edges:
                        e_rules = compiled_edges.get(ek, ())
                        if e_rules:
                            res = engine.apply_cascade(
                                e_rules, cur_segs, concept_id=args.concept_id
                            )
                            cur_segs = res.predicted_segments
                            for step in res.steps:
                                if step.applied and step.rule_id:
                                    applied_ids.append(step.rule_id)

                    leaf_forms = [
                        f
                        for f in sub_ws.wordlist_input.forms
                        if f.taxon_id == leaf_id and f.concept_id == args.concept_id
                    ]
                    obs_segs = leaf_forms[0].segments if leaf_forms else ()
                    exact = bool(obs_segs) and any(
                        tuple(cur_segs) == tuple(f.segments) for f in leaf_forms
                    )
                    branch_derivations.append(
                        DaughterBranchDerivationTrace(
                            leaf_taxon_id=leaf_id,
                            path_edges=tuple(path_edges),
                            applied_rule_ids=tuple(applied_ids),
                            root_proto_segments=root_segs,
                            predicted_segments=tuple(cur_segs),
                            observed_segments=tuple(obs_segs),
                            exact_match=exact,
                        )
                    )

    merger_summary = (
        dossier.clade_internal_merger_summary if dossier is not None else ()
    )
    summary = (
        f"Inspected {args.taxon_id} ({taxon.subsession_id}, {len(taxon.member_leaf_ids)} lgs) "
        f"for {args.concept_id}: {len(candidate_records)} candidate(s), "
        f"{len(attested_daughters)} daughter witness(es), "
        f"{len(quarantined_loans)} quarantined loan(s)."
    )
    return InspectCladeWitnessesResult(
        rev=workspace.rev,
        taxon_id=args.taxon_id,
        subsession_id=taxon.subsession_id or "s?",
        concept_id=args.concept_id,
        member_leaf_ids=taxon.member_leaf_ids,
        subsession_checkpoint_ref=taxon.subsession_checkpoint_ref,
        loaded_from_cache=loaded_from_cache,
        active_segments=active_segs,
        active_rendered_with_slots=active_rendered,
        active_revision_id=active_pr.revision_id if active_pr is not None else None,
        ambiguous_slots=active_amb,
        clade_internal_merger_summary=merger_summary,
        candidates=tuple(candidate_records),
        attested_daughter_forms=tuple(attested_daughters),
        branch_derivations=tuple(branch_derivations),
        quarantined_intra_clade_loans=tuple(quarantined_loans),
        summary=summary,
    )


# ---------------------------------------------------------------------------
# Tool 2: revise_promoted_proto_form (Class A2, rationale MinLen16Str KEY #1)
# ---------------------------------------------------------------------------


class RevisePromotedProtoFormArgs(WorkbenchModel):
    """Revise an llm_reconstructed promoted clade proto-form when sister-clade evidence disambiguates or refutes rank-1."""

    model_config = ConfigDict(
        json_schema_extra=order_json_schema_properties(
            (
                "rationale",
                "taxon_id",
                "concept_id",
                "selected_candidate_rank",
                "revised_segments",
                "witness_form_ids_cited",
            )
        )
    )

    rationale: MinLen16Str = Field(
        description=(
            "Cross-clade comparative justification citing sister/isolate and daughter "
            "evidence (STRICTLY key #1, min_length=16)."
        ),
    )
    taxon_id: NonEmptyStr = Field(
        description="Promoted clade taxon_id (MUST have TaxonSpec.origin == 'llm_reconstructed').",
    )
    concept_id: NonEmptyStr = Field(
        description="Concept ID whose promoted proto-form is being revised (e.g. 'C052').",
    )
    selected_candidate_rank: int | None = Field(
        default=None,
        ge=1,
        description="Optional Stage-2 runner-up candidate or relic_archaism rank to elevate.",
    )
    revised_segments: tuple[NonEmptyStr, ...] | None = Field(
        default=None,
        description="Optional explicit revised segments (e.g. disambiguating ambiguous_slots).",
    )
    witness_form_ids_cited: tuple[NonEmptyStr, ...] = Field(
        default=(),
        description="Daughter or sister witness form_ids cited in support of the revision.",
    )

    @field_validator("revised_segments", mode="after")
    @classmethod
    def _normalize_revised_segments(
        cls, value: tuple[str, ...] | None
    ) -> tuple[str, ...] | None:
        if value is None:
            return None
        if len(value) == 0:
            raise ValueError("revised_segments must be non-empty when provided")
        clean = sanitize_assembled_boundaries(reattach_standalone_stress_tokens(value))
        if not clean:
            raise ValueError(
                "revised_segments must be non-empty after boundary sanitization "
                "(cannot consist solely of '-' or '+')"
            )
        return clean

    @model_validator(mode="after")
    def _validate_revision_target(self) -> RevisePromotedProtoFormArgs:
        if self.selected_candidate_rank is None and self.revised_segments is None:
            raise ValueError(
                "Must specify selected_candidate_rank and/or revised_segments"
            )
        if self.revised_segments is not None and len(self.revised_segments) == 0:
            raise ValueError("revised_segments must be non-empty when provided")
        return self


class RevisePromotedProtoFormResult(WorkbenchModel):
    """Audited result of revising a promoted Stage-2 proto-form in Stage 3."""

    rev: int = Field(ge=0)
    revision_id: NonEmptyStr
    taxon_id: NonEmptyStr
    concept_id: NonEmptyStr
    original_segments: tuple[NonEmptyStr, ...] = Field(min_length=1)
    revised_segments: tuple[NonEmptyStr, ...] = Field(min_length=1)
    selected_candidate_rank: int | None = Field(default=None, ge=1)
    cleared_ambiguous_slots: dict[int, tuple[NonEmptyStr, ...]] = Field(
        default_factory=dict
    )
    witness_form_ids_cited: tuple[NonEmptyStr, ...] = ()
    rebind_summary: OverlayRebindSummary | None = None
    board_delta: BoardDelta
    summary: NonEmptyStr


def revise_promoted_proto_form(
    raw_arguments: WorkbenchModel,
    context: Any,
    call_id: str,
) -> RevisePromotedProtoFormResult:
    """Revise an ``llm_reconstructed`` promoted clade proto-form and trigger localized ``units-v3`` re-binding."""
    del call_id
    args = RevisePromotedProtoFormArgs.model_validate(raw_arguments)
    workspace = _resolve_workspace(context)
    snap = workspace.current_snapshot

    taxon = workspace.taxa_by_id.get(args.taxon_id)
    if taxon is None:
        raise ToolInputError(
            f"Unknown taxon_id {args.taxon_id!r} for revise_promoted_proto_form.",
            code="unknown-node",
            remediation="Specify one of the Stage-3 llm_reconstructed clade taxon_ids shown on WorkingBoard.",
        )
    if taxon.origin != "llm_reconstructed":
        raise ToolInputError(
            f"revise_promoted_proto_form is restricted strictly to origin='llm_reconstructed' "
            f"promoted clade taxa; {args.taxon_id!r} has origin={taxon.origin!r} "
            "(target is attested, not a promoted sub-session proto-form).",
            code="promotion-tool-forbidden-origin",
            remediation=(
                "For origin='attested' forms, never call revise_promoted_proto_form; "
                "use mark_borrowing, apply_morpheme_pattern, or last-resort emend_form_orthography."
            ),
        )

    primary_form: InputForm | None = None
    for form in workspace.wordlist_input.forms:
        if (
            form.taxon_id == args.taxon_id
            and form.concept_id == args.concept_id
            and form.origin == "llm_reconstructed"
            and form.witness_role == "primary_proto"
        ):
            primary_form = form
            break
    if primary_form is None:
        raise ToolInputError(
            f"No primary_proto form found for ({args.taxon_id!r}, {args.concept_id!r}).",
            code="invalid-promotion-target",
            remediation="Check available concepts via inspect_clade_witnesses or get_alignments.",
        )

    resolved_segments: tuple[str, ...] | None = None
    if args.selected_candidate_rank is not None:
        sub_ws, dossier, _ = load_subsession_workspace_and_dossier(
            workspace, args.taxon_id
        )
        candidates = _collect_stage2_candidates_for_concept(
            workspace,
            args.taxon_id,
            args.concept_id,
            sub_ws=sub_ws,
            dossier=dossier,
        )
        matched_cand = next(
            (c for c in candidates if c.candidate_rank == args.selected_candidate_rank),
            None,
        )
        if matched_cand is None and args.revised_segments is None:
            avail = [c.candidate_rank for c in candidates if c.candidate_rank is not None]
            raise ToolInputError(
                f"No Stage-2 candidate with rank={args.selected_candidate_rank} for "
                f"({args.taxon_id!r}, {args.concept_id!r}); available ranks: {avail}.",
                code="unknown-promoted-candidate",
                remediation=(
                    f"Call inspect_clade_witnesses(taxon_id={args.taxon_id!r}, "
                    f"concept_id={args.concept_id!r}) to inspect valid candidate ranks, "
                    "or pass explicit revised_segments."
                ),
            )
        if matched_cand is not None:
            norm_cand = _norm_segments(matched_cand.segments)
            resolved_segments = sanitize_assembled_boundaries(norm_cand) or norm_cand

    if args.revised_segments is not None:
        final_segments = sanitize_assembled_boundaries(
            _norm_segments(args.revised_segments)
        )
        if not final_segments:
            raise ValueError(
                "revised_segments must be non-empty after boundary sanitization "
                "(cannot consist solely of '-' or '+')"
            )
    else:
        assert resolved_segments is not None
        final_segments = resolved_segments

    pr_key = f"{args.taxon_id}:{args.concept_id}"
    existing_pr = snap.promoted_proto_revisions.get(pr_key)
    original_segments = (
        existing_pr.original_segments
        if existing_pr is not None
        else _norm_segments(primary_form.segments)
    )
    cleared_amb = dict(primary_form.ambiguous_slots)

    # Snapshot affected units-v3 maps BEFORE mutation so localized Merkle re-binding pins unaffected sets!
    pre_maps = snapshot_affected_units_v3_maps(workspace, {args.taxon_id})

    revision_id_holder: list[str] = []

    def _apply(cur_snap: Any, alloc: Any) -> dict[str, Any]:
        updated = dict(cur_snap.promoted_proto_revisions)
        rev_id = (
            existing_pr.revision_id
            if existing_pr is not None
            else alloc.next_promoted_revision_id()
        )
        revision_id_holder.append(rev_id)
        updated[pr_key] = PromotedProtoRevision(
            revision_id=rev_id,
            taxon_id=args.taxon_id,
            concept_id=args.concept_id,
            original_segments=original_segments,
            revised_segments=final_segments,
            selected_candidate_rank=args.selected_candidate_rank,
            witness_form_ids_cited=tuple(args.witness_form_ids_cited),
            rationale=args.rationale,
            revised_at_rev=cur_snap.rev + 1,
        )
        return {"promoted_proto_revisions": updated}

    commit = workspace.commit_mutation(
        "revise_promoted_proto_form",
        args.rationale,
        _apply,
        summary=(
            f"Revised promoted proto-form {args.taxon_id}:{args.concept_id} "
            f"{' '.join(expand_stress_for_display(original_segments))} -> "
            f"{' '.join(expand_stress_for_display(final_segments))}"
        ),
    )
    rebind_summary = rebind_affected_units_v3_maps(workspace, pre_maps)
    rev_id = revision_id_holder[0]

    return RevisePromotedProtoFormResult(
        rev=commit.rev,
        revision_id=rev_id,
        taxon_id=args.taxon_id,
        concept_id=args.concept_id,
        original_segments=original_segments,
        revised_segments=final_segments,
        selected_candidate_rank=args.selected_candidate_rank,
        cleared_ambiguous_slots=cleared_amb,
        witness_form_ids_cited=tuple(args.witness_form_ids_cited),
        rebind_summary=rebind_summary,
        board_delta=commit.board_delta,
        summary=(
            f"Committed {rev_id} on {args.taxon_id}:{args.concept_id} "
            f"({' '.join(expand_stress_for_display(original_segments))} -> "
            f"{' '.join(expand_stress_for_display(final_segments))})"
            + (
                f"; cleared ambiguous_slots={cleared_amb}"
                if cleared_amb
                else ""
            )
        ),
    )


# ---------------------------------------------------------------------------
# Tool 3: Stage-1 commit_macro_triage (Class B, rationale MinLen16Str KEY #1)
# ---------------------------------------------------------------------------


class CommitMacroTriageArgs(WorkbenchModel):
    """Commit a Stage-1 coarse partition into disjoint Fat Clades + untouched isolates."""

    model_config = ConfigDict(
        json_schema_extra=order_json_schema_properties(
            (
                "rationale",
                "fat_clades",
                "untouched_isolates",
            )
        )
    )

    rationale: MinLen16Str = Field(
        description=(
            "Comparative macro-triage justification explaining Fat Clade groupings "
            "and why divergent/uncertain isolates remain flat (STRICTLY key #1)."
        ),
    )
    fat_clades: tuple[MacroTriageCladeSpec, ...] = Field(
        default=(),
        description=(
            "Disjoint high-confidence Fat Clades (each 2..hierarchical_threshold taxa) "
            "to reconstruct in isolated Stage-2 sub-sessions."
        ),
    )
    untouched_isolates: tuple[NonEmptyStr, ...] = Field(
        default=(),
        description=(
            "Divergent or uncertain taxa kept flat as untouched origin='attested' "
            "anchors passing directly to Stage 3."
        ),
    )


class CommitMacroTriageResult(WorkbenchModel):
    """Validated result of committing a Stage-1 ``MacroTriagePartition``."""

    accepted: bool
    partition: MacroTriagePartition
    summary: NonEmptyStr


class MacroTriageContext:
    """Lightweight Stage-1 triage tool context holding the macro ``WordlistInput`` and threshold."""

    def __init__(
        self,
        wordlist_input: WordlistInput,
        *,
        hierarchical_threshold: int = 15,
    ) -> None:
        self.wordlist_input = wordlist_input
        self.hierarchical_threshold = hierarchical_threshold
        self.committed_partition: MacroTriagePartition | None = None


def commit_macro_triage(
    raw_arguments: WorkbenchModel,
    context: Any,
    call_id: str,
) -> CommitMacroTriageResult:
    """Validate and commit a Stage-1 ``MacroTriagePartition`` covering 100% of input taxa."""
    del call_id
    args = CommitMacroTriageArgs.model_validate(raw_arguments)
    wordlist_input: WordlistInput | None = getattr(context, "wordlist_input", None)
    if wordlist_input is None:
        raise TypeError(
            "commit_macro_triage requires a MacroTriageContext exposing .wordlist_input"
        )
    threshold = int(getattr(context, "hierarchical_threshold", 15))
    try:
        partition = MacroTriagePartition(
            rationale=args.rationale,
            dataset_id=wordlist_input.dataset_id,
            hierarchical_threshold=threshold,
            fat_clades=args.fat_clades,
            untouched_isolates=args.untouched_isolates,
        )
        partition.validate_covers_taxa(wordlist_input.taxon_ids)
        if (
            len(wordlist_input.taxa) > threshold
            and partition.stage3_taxon_count >= len(wordlist_input.taxa)
        ):
            raise ValueError(
                f"Partition did not reduce taxon count ({partition.stage3_taxon_count} >= "
                f"{len(wordlist_input.taxa)}); when taxon count exceeds "
                f"hierarchical_threshold={threshold}, at least one Fat Clade of 2..{threshold} "
                "taxa must be formed."
            )
    except Exception as exc:
        raise ToolInputError(
            f"Invalid MacroTriagePartition: {exc}",
            code="invalid-macro-triage",
            remediation=(
                f"Ensure fat_clades (each 2..{threshold} taxa) and untouched_isolates form an "
                "exact disjoint cover of all input taxa with unique clade_id and subsession_id."
            ),
        ) from exc

    context.committed_partition = partition
    return CommitMacroTriageResult(
        accepted=True,
        partition=partition,
        summary=(
            f"Committed Stage-1 MacroTriagePartition: {len(partition.fat_clades)} Fat Clade(s) "
            f"+ {len(partition.untouched_isolates)} untouched isolate(s) -> "
            f"{partition.stage3_taxon_count} Stage-3 taxa."
        ),
    )


# ---------------------------------------------------------------------------
# ToolSpecs & Registries
# ---------------------------------------------------------------------------


def promotion_tool_specs() -> tuple[ToolSpec, ...]:
    """Return ToolSpecs for the 2 Stage-3 epistemic promotion tools."""
    return (
        ToolSpec(
            name="inspect_clade_witnesses",
            description=(
                "Pure read-only lazy drill-down into a promoted clade's Stage-2 checkpoint "
                "(0 standing prompt cost): returns top-K candidates, ambiguous_slots merger "
                "derivations, raw attested daughter leaf forms, Stage-2 branch derivations, "
                "and pre-quarantined intra-clade loans. Strictly for origin='llm_reconstructed' taxa."
            ),
            args_model=InspectCladeWitnessesArgs,
            handler=inspect_clade_witnesses,
        ),
        ToolSpec(
            name="revise_promoted_proto_form",
            description=(
                "Revise an origin='llm_reconstructed' promoted clade proto-form when sister-clade "
                "evidence disambiguates ambiguous_slots or elevates a Stage-2 runner-up/relic_archaism "
                "(rationale strictly first; triggers localized units-v3 re-binding; rejects attested taxa)."
            ),
            args_model=RevisePromotedProtoFormArgs,
            handler=revise_promoted_proto_form,
        ),
    )


def register_promotion_tools(registry: ToolRegistry) -> ToolRegistry:
    """Register ``inspect_clade_witnesses`` and ``revise_promoted_proto_form`` into ``registry``."""
    for spec in promotion_tool_specs():
        registry.register(spec)
    return registry


def commit_macro_triage_tool_spec() -> ToolSpec:
    """Return the Stage-1 Class-B ``ToolSpec`` for ``commit_macro_triage``."""
    return ToolSpec(
        name="commit_macro_triage",
        description=(
            "Commit the Stage-1 MacroTriagePartition grouping high-confidence Fat Clades "
            "(2..hierarchical_threshold taxa each) while leaving divergent/uncertain isolates "
            "flat as untouched origin='attested' anchors (rationale strictly first)."
        ),
        args_model=CommitMacroTriageArgs,
        handler=commit_macro_triage,
    )


def macro_triage_tool_registry() -> ToolRegistry:
    """Create a minimal Stage-1 Macro-Triage ``ToolRegistry`` exposing ``commit_macro_triage``."""
    registry = ToolRegistry()
    registry.register(commit_macro_triage_tool_spec())
    return registry


__all__ = [
    "CommitMacroTriageArgs",
    "CommitMacroTriageResult",
    "DaughterBranchDerivationTrace",
    "DaughterWitnessRecord",
    "InspectCladeWitnessesArgs",
    "InspectCladeWitnessesResult",
    "MacroTriageContext",
    "PromotedCandidateRecord",
    "QuarantinedLoanWitness",
    "RevisePromotedProtoFormArgs",
    "RevisePromotedProtoFormResult",
    "commit_macro_triage",
    "commit_macro_triage_tool_spec",
    "inspect_clade_witnesses",
    "macro_triage_tool_registry",
    "promotion_tool_specs",
    "register_promotion_tools",
    "revise_promoted_proto_form",
]
