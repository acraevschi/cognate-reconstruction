"""Strict provider-neutral schemas for the hypothesis-manager layer."""

from __future__ import annotations

import hashlib
import json
from enum import StrEnum
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from pydantic import (
    Field,
    NonNegativeInt,
    PrivateAttr,
    ValidationInfo,
    field_serializer,
    field_validator,
    model_serializer,
    model_validator,
)

from cognate_reconstruction.schemas.alignment import (
    ComplementaryCandidate,
    ContextAssociationPair,
    CorrespondenceDetail,
    CorrespondenceSet,
    MultipleAlignmentMap,
)
from cognate_reconstruction.schemas.evidence import UnitOrderClaim, AssemblyWork, PieceAnalysisClaim, PieceSource
from cognate_reconstruction.schemas.common import NonEmptyStr, WorkbenchModel
from cognate_reconstruction.schemas.inventory import (
    AlignmentOverride,
    AssemblyDetail,
    ColumnResolution,
    CommitProtoInventoryArgs,
    CommittedProtoInventory,
    ConceptAssemblyReport,
    CorrespondenceCommitment, SharedCorrespondenceClaim,
    ProtoInventorySpec,
    ResidueDisposition,
    ResiduePolicy,
    SegmentRestoration,
    SpanDisposition,
    normalize_written_gaps,
)
from cognate_reconstruction.schemas.lexicon import (
    CognateMembership,
    CognateMembershipInterpretation,
    CognateMembershipScope,
    LexicalForm,
)
from cognate_reconstruction.schemas.lexicon import ConceptMetadata
from cognate_reconstruction.schemas.phoneme_classes import PhonemeClassDefinition
from cognate_reconstruction.schemas.rules import (
    AnomalyReport,
    AnchorPolicy,
    FormRuleResult,
    ParsedSoundRule,
    ReconstructionRule,
    RuleApplicationReport,
)
from cognate_reconstruction.schemas.traversal import (
    EvidenceKind,
    EvidenceRelation,
)


def derive_rule_id(dsl: str, source_child_ids: Sequence[str]) -> str:
    """The stable label a rule gets when the model supplies none.

    Derived from the exact DSL and child scope, so the same rule proposed by
    `test_sound_law`, previewed inside `test_rule_cascade`, and committed all
    carry one ID. That matters now that a rejection can name a `rule_id` the
    model has to find in an earlier tool result: the parser's own fallback is
    derived from the DSL alone, and two rules differing only in scope would
    collide under it.
    """
    material = dsl.strip() + "\0" + "\0".join(map(str, source_child_ids))
    return "rule-" + hashlib.sha256(material.encode()).hexdigest()[:12]


class MessageRole(StrEnum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class LLMToolCall(WorkbenchModel):
    call_id: NonEmptyStr
    name: NonEmptyStr
    arguments: dict[str, Any]


class LLMMessage(WorkbenchModel):
    role: MessageRole
    content: str | None = None
    tool_calls: tuple[LLMToolCall, ...] = ()
    tool_call_id: NonEmptyStr | None = None
    name: NonEmptyStr | None = None

    @model_validator(mode="after")
    def validate_role_fields(self) -> LLMMessage:
        if self.role is MessageRole.ASSISTANT:
            if self.content is None and not self.tool_calls:
                raise ValueError("assistant messages need content or tool calls")
        elif self.tool_calls:
            raise ValueError("only assistant messages may contain tool calls")
        if self.role is MessageRole.TOOL:
            if self.tool_call_id is None or self.name is None or self.content is None:
                raise ValueError("tool messages require call ID, name, and content")
        elif self.tool_call_id is not None or self.name is not None:
            raise ValueError("tool_call_id and name are only valid on tool messages")
        if self.role in {MessageRole.SYSTEM, MessageRole.USER} and self.content is None:
            raise ValueError("system and user messages require content")
        return self


class ProviderUsage(WorkbenchModel):
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)
    cached_input_tokens: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Prompt tokens the provider served from its cache. A SUBSET of "
            "input_tokens, never an addition to them: the provider counts a "
            "cached token as prompt input and discounts its price. Every call "
            "in a node session repeats one prefix — the agent instructions and "
            "the tool schemas — so a run where this stays null or zero is "
            "paying full price for the same preamble on every turn, which is "
            "worth knowing before a sweep rather than after one. Defaulted, so "
            "records written before it existed read as 'not recorded' rather "
            "than as a run that cached nothing."
        ),
    )
    reasoning_output_tokens: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Completion tokens the model spent thinking before it answered. A "
            "SUBSET of output_tokens, never an addition: providers bill "
            "reasoning at the output rate and count it there. Recorded because "
            "reasoning effort is a hashed setting the operator chooses — a run "
            "at 'low' and a run at 'high' are different experiments, and "
            "without this the difference is visible only in the bill. Null "
            "means the provider reported nothing, which is not zero: a model "
            "that does not reason and a backend that does not report both read "
            "as null."
        ),
    )
    cost_usd: float | None = Field(default=None, ge=0.0)
    cost_source: Literal["provider_reported", "price_table"] | None = Field(
        default=None,
        description=(
            "Where cost_usd came from: the provider adapter's reported cost, or "
            "the operator's explicit price table applied to the token counts. "
            "Null on records written before the field existed."
        ),
    )
    provider_reported_cost_usd: float | None = Field(
        default=None,
        ge=0.0,
        description=(
            "The adapter's own reported cost, kept beside a price-table cost "
            "so the two can be compared; never added to cost_usd."
        ),
    )


def _accumulate_optional_nonneg_int(
    current: int | None,
    delta: int | None,
) -> int | None:
    """Accumulate an optional non-negative token counter keeping None distinct from 0."""
    if delta is None:
        return current
    return (0 if current is None else current) + int(delta)


class SessionUsageTotals(WorkbenchModel):
    """Cumulative provider token counts across a workspace or hierarchical session.

    ``None`` means the provider never reported the metric on any turn; ``0``
    means the provider explicitly reported ``0``.
    """

    provider_turn_count: NonNegativeInt = 0
    input_tokens: NonNegativeInt | None = None
    cached_input_tokens: NonNegativeInt | None = Field(
        default=None,
        description=(
            "Cumulative prompt tokens served from provider cache. A SUBSET of "
            "input_tokens — NEVER added to input_tokens."
        ),
    )
    output_tokens: NonNegativeInt | None = None
    reasoning_output_tokens: NonNegativeInt | None = Field(
        default=None,
        description=(
            "Cumulative completion tokens spent on reasoning/thinking. A "
            "SUBSET of output_tokens — NEVER added to output_tokens."
        ),
    )
    total_tokens: NonNegativeInt | None = None

    def record_turn(self, usage: ProviderUsage | None) -> SessionUsageTotals:
        """Return updated totals incorporating one completed provider turn."""
        if usage is None:
            return self.model_copy(
                update={"provider_turn_count": self.provider_turn_count + 1}
            )
        return SessionUsageTotals(
            provider_turn_count=self.provider_turn_count + 1,
            input_tokens=_accumulate_optional_nonneg_int(
                self.input_tokens, usage.input_tokens
            ),
            cached_input_tokens=_accumulate_optional_nonneg_int(
                self.cached_input_tokens, usage.cached_input_tokens
            ),
            output_tokens=_accumulate_optional_nonneg_int(
                self.output_tokens, usage.output_tokens
            ),
            reasoning_output_tokens=_accumulate_optional_nonneg_int(
                self.reasoning_output_tokens, usage.reasoning_output_tokens
            ),
            total_tokens=_accumulate_optional_nonneg_int(
                self.total_tokens, usage.total_tokens
            ),
        )

    def merge(self, other: SessionUsageTotals) -> SessionUsageTotals:
        """Combine two ``SessionUsageTotals`` preserving ``None`` vs ``0`` semantics."""
        return SessionUsageTotals(
            provider_turn_count=self.provider_turn_count + other.provider_turn_count,
            input_tokens=_accumulate_optional_nonneg_int(
                self.input_tokens, other.input_tokens
            ),
            cached_input_tokens=_accumulate_optional_nonneg_int(
                self.cached_input_tokens, other.cached_input_tokens
            ),
            output_tokens=_accumulate_optional_nonneg_int(
                self.output_tokens, other.output_tokens
            ),
            reasoning_output_tokens=_accumulate_optional_nonneg_int(
                self.reasoning_output_tokens, other.reasoning_output_tokens
            ),
            total_tokens=_accumulate_optional_nonneg_int(
                self.total_tokens, other.total_tokens
            ),
        )


class ProviderResponseMetadata(WorkbenchModel):
    provider_id: NonEmptyStr | None = None
    model_id: NonEmptyStr | None = None
    response_id: NonEmptyStr | None = None
    finish_reason: NonEmptyStr | None = None
    usage: ProviderUsage | None = None


class ProviderResponse(WorkbenchModel):
    message: LLMMessage
    metadata: ProviderResponseMetadata = Field(
        default_factory=ProviderResponseMetadata
    )

    # Convenience accessors retain a compact adapter experience while the
    # orchestrator consumes explicit response metadata.
    @property
    def role(self) -> MessageRole:
        return self.message.role

    @property
    def content(self) -> str | None:
        return self.message.content

    @property
    def tool_calls(self) -> tuple[LLMToolCall, ...]:
        return self.message.tool_calls


class LLMToolDefinition(WorkbenchModel):
    name: NonEmptyStr
    description: NonEmptyStr
    parameters: dict[str, Any]


class ToolError(WorkbenchModel):
    error_type: NonEmptyStr
    message: NonEmptyStr
    code: NonEmptyStr | None = Field(
        default=None,
        description=(
            "Stable structural identifier for this rejection, used for counting "
            "and matching only. The full explanation stays in 'message'."
        ),
    )
    remediation: NonEmptyStr | None = Field(
        default=None,
        description=(
            "Deterministic guidance derived from recorded session state, "
            "explaining how to construct an accepted call."
        ),
    )
    subject: NonEmptyStr | None = Field(
        default=None,
        exclude=True,
        description=(
            "Which items this rejection is about, as a stable digest, when the "
            "check could identify them. Read only by the stall detector, which "
            "counts a repeat only when the same offenders come back. "
            "exclude=True on purpose: it is harness bookkeeping, so it must not "
            "reach the model in the tool result and must not change a "
            "trajectory byte. It is recoverable from 'message', which names the "
            "offenders in full."
        ),
    )
    offender_count: int | None = Field(
        default=None,
        exclude=True,
        ge=0,
        description=(
            "How many items this rejection is about, when the check could "
            "count them. The stall detector compares it against the previous "
            "rejection of the same (tool, code): a strict decrease is repair, "
            "and a repair does not count toward window saturation. Excluded "
            "from serialization for the same reason as 'subject' — harness "
            "bookkeeping that must not reach the model or change a trajectory."
        ),
    )


class ToolExecutionResult(WorkbenchModel):
    ok: bool
    result: dict[str, Any] | None = None
    error: ToolError | None = None

    @model_validator(mode="after")
    def validate_result_shape(self) -> ToolExecutionResult:
        if self.ok == (self.error is not None):
            raise ValueError("successful results cannot contain errors and failures must")
        if self.ok != (self.result is not None):
            raise ValueError("successful tool calls must contain a result")
        return self


MAX_ALIGNMENT_CONCEPTS = 24
"""Concept IDs one `get_alignments` call may request.

Raised from 12 once the default payload stopped carrying the aligner's working
trace, and measured rather than guessed. On the ten-daughter Polynesian
benchmark, `detail="summary"` costs 41 KB for 24 concepts across two nodes and
82 KB across three — the widths a node session actually aligns, since a rule is
committed against active children.

What the cap does *not* bound is bytes. The payload also carries one pairwise
view per node pair, so cost grows quadratically in the node count: the same
24-concept request across ten nodes is 782 KB. Doubling the cap costs 42% there
(551 KB at 12 concepts) because the pairwise segment inventory saturates long
before the concept list does, which is exactly why the concept count is the
wrong lever for that call — `summarize_correspondences` covers all 46 concepts
across all ten nodes in 22 KB and is what a wide survey should use.
"""

MAX_ALIGNMENT_FORMS = 48
"""Exact form IDs one `get_alignments` call may request."""

MAX_ALIGNMENT_COGNATE_SETS = 24
"""Distinct cognate set IDs one `get_alignments` call may request."""

MAX_SPLIT_COGNATE_CONCEPTS = 25
"""Split-cognate concepts reported before truncation in survey/preview summaries."""


class GetAlignmentsArgs(WorkbenchModel):
    """One bounded alignment request over two or more evidence nodes.

    `detail` decides how much of the aligner's trace comes back and defaults to
    the compact rendering; see `CorrespondenceDetail`.
    """

    unit_orders: tuple[UnitOrderClaim, ...] = Field(
        default=(),
        description=(
            "Optional explicit morpheme/unit orderings to resolve multi-unit "
            "alignment conflicts; match the unit_orders used in survey and "
            "assembly calls."
        ),
    )
    reading: Literal["local", "recurrence"] = Field(
        default="recurrence",
        description=(
            "Accepted for interface symmetry with summarize_correspondences "
            "(default 'recurrence'); get_alignments returns n-way unit "
            "alignments independent of reading."
        ),
    )

    node_ids: tuple[NonEmptyStr, ...] = Field(
        min_length=2,
        description=(
            "Distinct node IDs to align (at least 2, from active children or "
            "available tree nodes)."
        ),
    )
    concept_ids: tuple[NonEmptyStr, ...] = Field(
        default=(),
        max_length=MAX_ALIGNMENT_CONCEPTS,
        description=(
            "Distinct concept IDs to align (at most 24; required unless "
            "form_ids or cognate_set_ids is provided). Prefer small batches; "
            "select from summarize_correspondences or "
            "search_forms.matched_concept_ids."
        ),
    )
    form_ids: tuple[NonEmptyStr, ...] = Field(
        default=(),
        max_length=MAX_ALIGNMENT_FORMS,
        description=(
            "Distinct exact form IDs to align (at most 48; required unless "
            "concept_ids or cognate_set_ids is provided)."
        ),
    )
    cognate_set_ids: tuple[NonEmptyStr, ...] = Field(
        default=(),
        max_length=MAX_ALIGNMENT_COGNATE_SETS,
        description=(
            "Distinct cognate set IDs to align (at most 24; accepts bare "
            "'<id>' or 'cog:<id>'; required unless concept_ids or form_ids is "
            "provided). Combine with respect_cognate_sets=false to inspect "
            "split cognate sets side by side."
        ),
    )
    detail: CorrespondenceDetail = Field(
        default=CorrespondenceDetail.SUMMARY,
        description=(
            "Summary (default) returns n-way unit alignments without pairwise "
            "correspondence tables; full adds pairwise_correspondences with "
            "per-pair counts, column pointers, and observations."
        ),
    )
    segmentation_overlay_id: NonEmptyStr | None = Field(
        default=None,
        description=(
            "Optional segmentation_overlay_id returned by segment_morphemes "
            "under which forms are read."
        ),
    )
    alignment_overlay_id: NonEmptyStr | None = Field(
        default=None,
        description=(
            "Optional alignment_overlay_id returned by realign under which "
            "aligned columns are read."
        ),
    )
    respect_cognate_sets: bool = Field(
        default=True,
        description=(
            "When true (default), align cognate units via the evidence map; "
            "when false, align whole forms directly without cognate-unit grouping."
        ),
    )
    include_anchors: bool = Field(
        default=False,
        description=(
            "When true, include parent anchor forms in the alignment output "
            "(bypasses cognate-unit alignment)."
        ),
    )
    candidate_mode: Literal["top1", "beam"] = Field(
        default="top1",
        description=(
            "Which reconstructed child-beam candidates to align when form_ids is "
            "omitted: 'top1' (default) aligns only rank-1 candidates per "
            "reconstructed child; 'beam' includes up to the configured child-beam "
            "survey cap. Observed leaf synonyms are never filtered, and explicit "
            "form_ids always bypass this filter."
        ),
    )

    @model_validator(mode="after")
    def validate_nodes(self) -> GetAlignmentsArgs:
        if len(set(self.node_ids)) != len(self.node_ids):
            raise ValueError("get_alignments requires distinct node IDs")
        if not self.concept_ids and not self.form_ids and not self.cognate_set_ids:
            raise ValueError(
                "get_alignments requires an explicit bounded concept_ids, "
                "form_ids, or cognate_set_ids selection; inspect evidence in "
                "small batches"
            )
        if len(set(self.concept_ids)) != len(self.concept_ids):
            raise ValueError("get_alignments concept IDs must be unique")
        if len(set(self.form_ids)) != len(self.form_ids):
            raise ValueError("get_alignments form IDs must be unique")
        if len(set(self.cognate_set_ids)) != len(self.cognate_set_ids):
            raise ValueError("get_alignments cognate_set_ids must be unique")
        return self


class GetAlignmentsResult(WorkbenchModel):
    alignment_map: MultipleAlignmentMap
    segmentation_overlay_id: NonEmptyStr | None = None
    alignment_overlay_id: NonEmptyStr | None = None
    filtered_candidate_count: int = Field(
        default=0,
        ge=0,
        description=(
            "Number of lower-ranked reconstructed child candidates omitted by "
            "candidate_mode (omitted when 0; pass candidate_mode='beam' or "
            "explicit form_ids to inspect them)."
        ),
    )

    @model_serializer(mode="wrap")
    def _omit_zero_filtered_count(self, handler: Any) -> Any:
        data = handler(self)
        if isinstance(data, dict):
            if data.get("filtered_candidate_count", 0) == 0:
                data.pop("filtered_candidate_count", None)
            if data.get("alignment_overlay_id") is None:
                data.pop("alignment_overlay_id", None)
        return data


class EvidenceScope(StrEnum):
    """Scope of tree nodes visible to a query: 'active_children' (direct children only) or 'available_tree' (active children, descendants, and outgroups)."""

    ACTIVE_CHILDREN = "active_children"
    AVAILABLE_TREE = "available_tree"


class SegmentPosition(StrEnum):
    """Where segment_pattern must sit in a form's token sequence: 'initial' (prefix), 'final' (suffix), 'contains' (contiguous slice anywhere), or 'exact' (entire sequence)."""

    INITIAL = "initial"
    FINAL = "final"
    CONTAINS = "contains"
    EXACT = "exact"


class ListConceptsArgs(WorkbenchModel):
    """List searchable concept metadata and form counts across active children or the available tree."""

    query: str | None = Field(
        default=None,
        description=(
            "Optional plain-text case-insensitive substring filter (not regex) "
            "matched against concept_id, gloss, concepticon_id, "
            "semantic_field, and aliases."
        ),
    )
    scope: EvidenceScope = Field(
        default=EvidenceScope.ACTIVE_CHILDREN,
        description=(
            "Node scope to count forms across: 'active_children' (default) or "
            "'available_tree'."
        ),
    )
    node_ids: tuple[NonEmptyStr, ...] = Field(
        default=(),
        description=(
            "Optional node IDs to restrict concept counts to; every ID must "
            "belong to the selected scope."
        ),
    )
    offset: int = Field(
        default=0,
        ge=0,
        description="Zero-based pagination offset into the sorted concept list.",
    )
    limit: int = Field(
        default=50,
        ge=1,
        le=200,
        description="Maximum number of concepts to return per page (1 to 200, default 50).",
    )


class ConceptListing(WorkbenchModel):
    concept: ConceptMetadata
    form_count: int = Field(ge=1)
    node_ids: tuple[NonEmptyStr, ...]


class ListConceptsResult(WorkbenchModel):
    concepts: tuple[ConceptListing, ...]
    next_offset: int | None = Field(default=None, ge=0)


class SearchFormsArgs(WorkbenchModel):
    """Search active-child or available-tree forms by concept, segment pattern, position, node, or cognate set."""

    scope: EvidenceScope | None = Field(
        default=None,
        description=(
            "Node scope: 'active_children' or 'available_tree'. Omit to "
            "auto-resolve: searches 'active_children' by default, or "
            "automatically widens to 'available_tree' when node_ids names any "
            "available outgroup or descendant node."
        ),
    )
    node_ids: tuple[NonEmptyStr, ...] = Field(
        default=(),
        description=(
            "Optional node IDs to restrict hits to (empty = all nodes in "
            "scope). Naming any outgroup or descendant node automatically "
            "widens scope when scope is omitted."
        ),
    )
    concept_ids: tuple[NonEmptyStr, ...] = Field(
        default=(),
        description=(
            "Optional exact concept IDs to match (empty = all concepts). Batch "
            "every concept you need to check into one call rather than "
            "querying one concept per call."
        ),
    )
    concept_query: str | None = Field(
        default=None,
        description=(
            "Optional plain-text case-insensitive substring filter matched "
            "against concept_id, gloss, concepticon_id, semantic_field, and "
            "aliases."
        ),
    )
    segment_pattern: tuple[NonEmptyStr, ...] = Field(
        default=(),
        description=(
            "Ordered list of segment tokens to match (one token per element, "
            "e.g. ['m', 'j'], ['³¹'], ['kʰ', '*', '⁵⁵']). '*' matches any "
            "single token; a pattern containing only '*' tokens is rejected. "
            "Do not include '#' word-edge markers — use position='initial'/"
            "'final'/'exact' instead. Not a regex string."
        ),
    )
    position: SegmentPosition = Field(
        default=SegmentPosition.CONTAINS,
        description=(
            "Where segment_pattern must sit: 'initial' (prefix), 'final' "
            "(suffix), 'exact' (whole form), or 'contains' (contiguous slice "
            "anywhere; default)."
        ),
    )
    token_match: Literal["exact", "contains"] = Field(
        default="exact",
        description=(
            "Per-token matching mode: 'exact' (default, NFC-normalized token "
            "equality) or 'contains' (NFD-normalized substring and "
            "combining-mark cluster match per token, matching diacritics/"
            "features such as creaky '\\u0331', voiceless '\\u0325', breve "
            "'ă' even on stacked 'ă̱', aspiration 'ʰ', length 'ː', or tone digits)."
        ),
    )
    cognate_set_ids: tuple[NonEmptyStr, ...] = Field(
        default=(),
        description=(
            "Optional cognate set IDs (bare '<id>' or 'cog:<id>'); matches "
            "forms carrying any listed cognate set in their active analysis."
        ),
    )
    include_boundaries: bool | None = Field(
        default=None,
        description=(
            "Whether '+'/'-' morphological boundary tokens remain visible "
            "during pattern matching. Omit to auto-enable when "
            "segment_pattern contains '+' or '-' and hide them otherwise. "
            "Explicit false with '+' or '-' in segment_pattern is rejected."
        ),
    )
    segmentation_overlay_id: NonEmptyStr | None = Field(
        default=None,
        description=(
            "Optional segmentation_overlay_id returned by segment_morphemes "
            "under which active-child forms are searched."
        ),
    )
    offset: int = Field(
        default=0,
        ge=0,
        description="Zero-based pagination offset into the sorted hits.",
    )
    limit: int = Field(
        default=50,
        ge=1,
        le=200,
        description="Maximum number of hits returned per page (1 to 200, default 50).",
    )


def _shorthand_describes(form: LexicalForm) -> bool:
    """Whether `cognate_set_id` says everything the memberships would."""
    return form.cognate_set_id is not None and all(
        membership.scope is CognateMembershipScope.WHOLE_FORM
        and membership.interpretation is CognateMembershipInterpretation.ASSERTED
        and not membership.provenance.doubt
        and membership.provenance.comment is None
        for membership in form.cognate_memberships
    )


def _membership_view(membership: CognateMembership) -> dict[str, Any]:
    view: dict[str, Any] = membership.model_dump(
        mode="json", exclude={"provenance"}, exclude_defaults=True
    )
    if membership.provenance.doubt is not None:
        view["doubt"] = membership.provenance.doubt
    if membership.provenance.comment is not None:
        view["comment"] = membership.provenance.comment
    return view


def model_facing_form(form: LexicalForm) -> dict[str, Any]:
    """A form as a tool result shows it to the model: the evidence, not its source.

    Dropped: `provenance` (dataset row, source reference, compatibility rules)
    on the form and on each cognate membership. Across 267 recorded
    `search_forms` calls those two were 55% of the tool's characters, and no
    tool takes any of it as input. `cognate_memberships` is dropped too when the
    `cognate_set_id` shorthand already says all of it; partial, alternative or
    doubtful judgements keep their membership, without its provenance.

    Only what is serialized changes. The harness keeps and reads the full form.
    """
    view = form.model_dump(mode="json", exclude={"provenance", "beam_log_score"})
    view.pop("beam_log_score", None)
    if not form.cognate_memberships or _shorthand_describes(form):
        del view["cognate_memberships"]
    else:
        view["cognate_memberships"] = [
            _membership_view(membership) for membership in form.cognate_memberships
        ]
    return view


class FormSearchHit(WorkbenchModel):
    node_id: NonEmptyStr
    evidence_kind: EvidenceKind
    relation: EvidenceRelation
    concept: ConceptMetadata
    form: LexicalForm

    @field_serializer("form", when_used="json")
    def serialize_form(self, form: LexicalForm) -> dict[str, Any]:
        return model_facing_form(form)


class SearchFormsResult(WorkbenchModel):
    hits: tuple[FormSearchHit, ...]
    next_offset: int | None = Field(default=None, ge=0)
    total_match_count: int = Field(
        default=0,
        ge=0,
        description="Total matching forms across all pages before offset/limit slicing.",
    )
    match_counts_by_node: dict[str, int] = Field(
        default_factory=dict,
        description=(
            "Matching form counts per node_id (for nodes with at least one "
            "match) before pagination."
        ),
    )
    matched_concept_ids: tuple[NonEmptyStr, ...] = Field(
        default=(),
        description=(
            "Sorted distinct concept IDs across all matching forms, capped at "
            "24 so they can be passed directly to get_alignments."
        ),
    )
    matched_concept_ids_truncated: bool = Field(
        default=False,
        description=(
            "True when distinct matching concepts exceeded 24 and "
            "matched_concept_ids was truncated."
        ),
    )
    segmentation_overlay_id: NonEmptyStr | None = None

    @model_serializer(mode="wrap")
    def _omit_absent_overlay(self, handler: Any) -> Any:
        data = handler(self)
        if isinstance(data, dict) and data.get("segmentation_overlay_id") is None:
            data.pop("segmentation_overlay_id", None)
        return data


DEFAULT_MIN_CORRESPONDENCE_SUPPORT = 2
"""Default inspection threshold; singleton scope is sparse evidence, not a verdict.

Suppressed rows remain counted and can be inspected with min_support=1.
"""


DEFAULT_CORRESPONDENCE_LIMIT = 25
MAX_CORRESPONDENCE_LIMIT = 50
MAX_INLINE_PATTERN_MEMBER_SET_IDS = 10
DEFAULT_V2_CORRESPONDENCE_LIMIT = DEFAULT_CORRESPONDENCE_LIMIT
MAX_V2_CORRESPONDENCE_LIMIT = MAX_CORRESPONDENCE_LIMIT


class SummarizeCorrespondencesArgs(WorkbenchModel):
    """Request the correspondence-set inventory over the whole evidence set."""

    unit_orders: tuple[UnitOrderClaim, ...] = Field(
        default=(),
        description=(
            "Optional explicit morpheme/unit orderings to resolve multi-unit "
            "alignment conflicts; enters every returned set_id."
        ),
    )
    reading: Literal["local", "recurrence"] = Field(
        default="recurrence",
        description=(
            "Default descriptive P* recurrence; local gives executable "
            "U* scopes. Shared choices require explicit pattern/member selection."
        ),
    )

    node_ids: tuple[NonEmptyStr, ...] = Field(
        default=(),
        description=(
            "Distinct nodes to compare (empty = every node in scope; otherwise "
            "at least 2), in the order their segments appear in every returned "
            "set. Naming outgroups or descendants requires scope='available_tree'."
        ),
    )
    scope: EvidenceScope = Field(
        default=EvidenceScope.ACTIVE_CHILDREN,
        description=(
            "Node scope: 'active_children' (default) or 'available_tree' "
            "(required when node_ids includes outgroups or descendants)."
        ),
    )
    concept_ids: tuple[NonEmptyStr, ...] = Field(
        default=(),
        description=(
            "Optional distinct concept IDs to narrow the survey. Omit it: the "
            "point of this tool is the inventory over every concept at once."
        ),
    )
    include_outgroup: bool = Field(
        default=True,
        description=(
            "Report what nodes outside the active children show in each "
            "returned set's columns. On by default: this is evidence about "
            "directionality that you would otherwise have to ask for one "
            "correspondence at a time. Set it false only to make the result "
            "smaller."
        ),
    )
    min_support: int = Field(
        default=DEFAULT_MIN_CORRESPONDENCE_SUPPORT,
        ge=1,
        description=(
            "Least measured support a row must show to be returned. units-v2 separates supplied etyma and unresolved concept/unit opportunities from source columns and alternatives. "
            "Sets below it are counted in 'suppressed_below_min_support' rather "
            "than dropped silently. Use 1 to inspect sparse material, which may be committed with justification."
        ),
    )
    segment: NonEmptyStr | None = Field(
        default=None,
        description=(
            "Return only sets containing this segment. Use 'Ø' or '∅' for an "
            "alignment gap. With 'segment_node_id' the segment must appear in "
            "that node; without it, in any node in scope."
        ),
    )
    segment_node_id: NonEmptyStr | None = Field(
        default=None,
        description=(
            "Restrict the 'segment' filter to one node, for example every set "
            "in which Tongan shows 'ʔ'. Requires 'segment' and must belong to "
            "the selected nodes."
        ),
    )
    segmentation_overlay_id: NonEmptyStr | None = Field(
        default=None,
        description=(
            "Optional segmentation_overlay_id from segment_morphemes; enters "
            "every returned set_id."
        ),
    )
    alignment_overlay_id: NonEmptyStr | None = Field(
        default=None,
        description=(
            "The alignment_overlay_id returned by realign, to survey the "
            "columns as you re-laid them. It is part of every returned set_id, "
            "so a commit must cite IDs derived under the overlay it names."
        ),
    )
    respect_cognate_sets: bool = Field(
        default=True,
        description=(
            "When true (default), align cognate units separately; when false, "
            "align whole forms ignoring cognate-set partitions."
        ),
    )
    offset: int = Field(
        default=0,
        ge=0,
        description="Zero-based pagination offset into the matched correspondence rows.",
    )
    limit: int = Field(
        default=DEFAULT_CORRESPONDENCE_LIMIT,
        ge=1,
        le=MAX_CORRESPONDENCE_LIMIT,
        description=(
            "Maximum correspondence rows returned per page (default 25, at most 50). "
            "Paginate with offset/next_offset or narrow with segment, min_support, "
            "or min_attested_children."
        ),
    )
    min_attested_children: int = Field(
        default=1,
        ge=1,
        description=(
            "Minimum number of selected child nodes with a non-null segment in the "
            "correspondence row (default 1; set >=2 with min_support=1 to inspect "
            "multi-daughter singleton correspondences while excluding 1-daughter "
            "compound/affix singletons)."
        ),
    )
    exclude_singleton_boundaries: bool = Field(
        default=True,
        description=(
            "Exclude 1-daughter morphological boundary rows (+ or - attested in "
            "only one compared child against gaps) unless segment explicitly "
            "filters for a boundary or gap token or set false."
        ),
    )
    pattern_id: NonEmptyStr | None = Field(
        default=None,
        description=(
            "Optional exact P* recurrence pattern ID (or U* local set ID) "
            "to retrieve directly; expands full member_set_ids unless "
            "include_member_set_ids=false is explicitly passed."
        ),
    )
    include_member_set_ids: bool = Field(
        default=False,
        description=(
            "When true, return full uncapped member_set_ids on every returned "
            "recurrence pattern instead of capping inline member_set_ids to "
            f"{MAX_INLINE_PATTERN_MEMBER_SET_IDS} IDs."
        ),
    )
    context_test_mode: Literal[
        "tokens_and_classes", "tokens_only", "classes_only"
    ] = Field(
        default="tokens_and_classes",
        description=(
            "How context_association_pairs screens flanking contexts when the "
            "context_association extension is active: 'tokens_and_classes' "
            "(default, tests single neighbor tokens and merged natural classes, "
            "preferring a single token on exact p-value ties), 'tokens_only' "
            "(single neighbor tokens only), or 'classes_only' (merged natural "
            "classes only)."
        ),
    )
    context_classes: tuple[PhonemeClassDefinition, ...] = Field(
        default=(),
        description=(
            "Optional inline phoneme/grapheme class definitions to test in "
            "context_association_pairs for this survey call; overrides active "
            "file/model phoneme_classes and built-in IPA natural classes of "
            "the same class_id."
        ),
    )
    # There is deliberately no include_anchors. An anchor is a form attached to
    # the parent, not one of the compared nodes, so it can never be a column of a
    # correspondence set; admitting one would only perturb how the columns align
    # while contributing nothing a caller could read. Anchors stay visible
    # through get_alignments.

    @model_validator(mode="before")
    @classmethod
    def _coerce_legacy_reading(cls, value: Any, info: ValidationInfo) -> Any:
        """Accept `reading="legacy"` pointers emitted by `ContextAssociationQuery`.

        Runs before field validation without altering `model_json_schema()`.
        Under `strict=True`, a `mode="before"` validator receives decoded Python
        objects in `model_validate_json`, so re-coerce JSON array/enum fields
        (`node_ids`, `concept_ids`, `unit_orders`, `context_classes`, `scope`)
        when `info.mode == "json"` (or when coercing a `reading="legacy"` dict).
        """
        if not isinstance(value, dict):
            return value
        is_legacy = value.get("reading") == "legacy"
        if not is_legacy and info.mode != "json":
            return value
        updated = dict(value)
        if is_legacy:
            updated["reading"] = "recurrence"
            updated.setdefault("respect_cognate_sets", False)
        for tuple_key in ("node_ids", "concept_ids"):
            if isinstance(updated.get(tuple_key), list):
                updated[tuple_key] = tuple(updated[tuple_key])
        if isinstance(updated.get("unit_orders"), list):
            updated["unit_orders"] = tuple(
                UnitOrderClaim.model_validate_json(json.dumps(item))
                if isinstance(item, dict)
                else item
                for item in updated["unit_orders"]
            )
        if isinstance(updated.get("context_classes"), list):
            updated["context_classes"] = tuple(
                PhonemeClassDefinition.model_validate_json(json.dumps(item))
                if isinstance(item, dict)
                else item
                for item in updated["context_classes"]
            )
        if isinstance(updated.get("scope"), str) and not isinstance(
            updated.get("scope"), EvidenceScope
        ):
            try:
                updated["scope"] = EvidenceScope(updated["scope"])
            except ValueError:
                pass
        return updated

    @model_validator(mode="after")
    def validate_selection(self) -> SummarizeCorrespondencesArgs:
        if len(set(self.node_ids)) != len(self.node_ids):
            raise ValueError("summarize_correspondences node IDs must be unique")
        if len(set(self.concept_ids)) != len(self.concept_ids):
            raise ValueError("summarize_correspondences concept IDs must be unique")
        if self.node_ids and len(self.node_ids) < 2:
            raise ValueError(
                "a correspondence inventory compares at least two nodes; omit "
                "node_ids to use every node in scope"
            )
        if self.segment_node_id is not None and self.segment is None:
            raise ValueError("segment_node_id requires a segment to filter on")
        class_ids = [defn.class_id for defn in self.context_classes]
        if len(set(class_ids)) != len(class_ids):
            raise ValueError(
                "summarize_correspondences context_classes class_ids must be unique"
            )
        return self


SummarizeCorrespondencesV2Args = SummarizeCorrespondencesArgs


class OutgroupReflex(WorkbenchModel):
    """What one node outside the group shows where this correspondence occurs.

    Presence only, and that asymmetry is the whole technique rather than a
    simplification — `polarize`'s docstring records it, and
    `tools/outgroup_probe.py` measured it: a node *showing* a segment puts that
    segment outside the group under study, while a node *lacking* it has no
    distinctive segment to attest, and scoring the empty set as trivially
    supported drops the measured result below alphabetical tie-breaking."""

    segment: NonEmptyStr = Field(
        description=(
            "A segment attested outside the active children. Never a gap: a "
            "node showing nothing attests nothing."
        )
    )
    node_ids: tuple[NonEmptyStr, ...] = Field(
        min_length=1,
        description="The nodes outside the active children that show it.",
    )
    columns: int = Field(
        ge=1,
        description=(
            "Aligned columns of this correspondence where it was seen, summed "
            "over those nodes."
        ),
    )
    node_relations: dict[str, EvidenceRelation] = Field(
        default_factory=dict,
        description=(
            "Tree relation ('outgroup' or 'descendant') for each node in "
            "node_ids; only 'outgroup' nodes can polarize."
        ),
    )

    @model_serializer(mode="wrap")
    def _omit_empty_relations(self, handler: Any) -> Any:
        data = handler(self)
        if isinstance(data, dict) and not data.get("node_relations"):
            data.pop("node_relations", None)
        return data


class LocalOutgroupWitness(WorkbenchModel):
    concept_id: NonEmptyStr
    unit_id: NonEmptyStr
    evidence_column_id: NonEmptyStr
    node_id: NonEmptyStr
    segment: NonEmptyStr
    source_positions: tuple[PieceSource, ...] = ()


class SetOutgroupProfile(WorkbenchModel):
    """One returned set's out-group reading, keyed by its own `set_id`.

    Carried beside the sets rather than inside `CorrespondenceSet` because that
    schema is shared with `tools/correspondence_inventory.py` and with every
    record already written; a set built by anything but this tool has no
    out-group to report and should not grow a field for one."""

    set_id: NonEmptyStr
    reading: Literal["local", "recurrence", "legacy"] = "legacy"
    scope_id: NonEmptyStr | None = None
    witnesses: tuple[LocalOutgroupWitness, ...] = ()
    witness_count: int = Field(default=0, ge=0)
    witnesses_truncated: bool = False
    reflexes: tuple[OutgroupReflex, ...] = ()


class DisjointUnitComponent(WorkbenchModel):
    """One connected unit co-occurrence component within a split-cognate concept."""

    unit_ids: tuple[NonEmptyStr, ...] = Field(
        min_length=1,
        description=(
            "Sorted unit_ids belonging to this connected co-occurrence component."
        ),
    )
    cognate_set_ids: tuple[NonEmptyStr, ...] = Field(
        default=(),
        description=(
            "Sorted explicit cognate_set_ids attested within this component's forms."
        ),
    )
    node_ids: tuple[NonEmptyStr, ...] = Field(
        min_length=1,
        description=(
            "Compared node_ids attesting at least one form in this component."
        ),
    )
    form_count: int = Field(
        ge=1,
        description="Total candidate forms falling in this component.",
    )


class SplitCognateConceptSummary(WorkbenchModel):
    """Descriptive summary of one concept whose forms partition into >= 2 disjoint unit co-occurrence components.

    Disjoint unit components are assembled as separate competing etymon
    candidates rather than concatenated; disjoint unit_ids may reflect
    distinct lexemes, lexical replacement, or split cognate annotations.
    """

    concept_id: NonEmptyStr = Field(
        description=(
            "Concept ID whose forms partition into >= 2 disjoint unit components."
        )
    )
    component_count: int = Field(
        ge=2,
        description=(
            "Number of disjoint unit co-occurrence components in this concept."
        ),
    )
    components: tuple[DisjointUnitComponent, ...] = Field(
        min_length=2,
        description=(
            "Disjoint unit components ordered by descending attesting node "
            "count, then sorted unit_ids."
        ),
    )


class ChildSegmentInventory(WorkbenchModel):
    """Sorted distinct attested non-boundary segment/grapheme tokens for one active child."""

    node_id: NonEmptyStr = Field(description="Active child node_id.")
    segments: tuple[NonEmptyStr, ...] = Field(
        description=(
            "Sorted distinct attested non-boundary segment/grapheme tokens in "
            "this child's active lexicon."
        )
    )


class SurveyCorrespondenceSet(CorrespondenceSet):
    """CorrespondenceSet with bounded inline pattern member lists and optional scoped support."""

    scoped_support: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Independent support within the requested concept_ids subset when "
            "concept_ids was passed; 'support' always reports the full-node count."
        ),
    )
    member_set_count: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Total number of local U* member sets belonging to this "
            "recurrence pattern before inline truncation."
        ),
    )
    member_set_ids_truncated: bool = Field(
        default=False,
        description=(
            "True when inline member_set_ids was capped; re-call "
            "summarize_correspondences with pattern_id=<P*> (or "
            "include_member_set_ids=true) to inspect the full member list."
        ),
    )

    @model_serializer(mode="wrap")
    def _omit_survey_defaults(self, handler: Any) -> Any:
        data = handler(self)
        if isinstance(data, dict):
            if data.get("top1_support") is None:
                data.pop("top1_support", None)
            if data.get("scoped_support") is None:
                data.pop("scoped_support", None)
            if data.get("member_set_count") is None:
                data.pop("member_set_count", None)
            if not data.get("member_set_ids_truncated"):
                data.pop("member_set_ids_truncated", None)
        return data


class SummarizeCorrespondencesResult(WorkbenchModel):
    reading: Literal["local", "recurrence", "legacy"] = "legacy"
    count_semantics: str | None = None
    local_set_count: int | None = None
    recurrence_pattern_count: int | None = None
    evidence_revision: NonEmptyStr | None = None
    work: AssemblyWork | None = None
    node_ids: tuple[NonEmptyStr, ...] = Field(
        description="Column order of every returned set's 'segments'."
    )
    alignment_count: int = Field(
        ge=0,
        description="Cognate-set alignments the inventory was built from.",
    )
    total_set_count: int = Field(
        ge=0,
        description="Distinct correspondence sets found, before any filtering.",
    )
    suppressed_below_min_support: int = Field(
        ge=0,
        description=(
            "Sets that passed the segment filter but fell below min_support. "
            "Counted inspection filtering; sparse support is not proof of innovation."
        ),
    )
    matched_set_count: int = Field(
        ge=0,
        description=(
            "Sets satisfying both min_support and the segment filter. Those "
            "beyond 'limit' are reachable through 'next_offset'."
        ),
    )
    min_support: int = Field(ge=1)
    sets: tuple[SurveyCorrespondenceSet, ...]
    next_offset: int | None = Field(default=None, ge=0)
    segmentation_overlay_id: NonEmptyStr | None = None
    alignment_overlay_id: NonEmptyStr | None = Field(
        default=None,
        description=(
            "The alignment overlay these sets were derived under, if any. It is "
            "part of every set_id, so a set cited under a different overlay is "
            "a set the harness cannot reproduce."
        ),
    )
    outgroup_reflexes: tuple[SetOutgroupProfile, ...] = Field(
        default=(),
        description=(
            "For each returned set, what every node outside the active "
            "children shows in the same aligned columns. This is what "
            "'polarize' answers for one correspondence, computed once for the "
            "whole survey instead of one call at a time. Presence only: a node "
            "that shows nothing is absent here, because absence is equally "
            "consistent with independent loss and is not evidence. It bears on "
            "directionality — a segment attested outside the group was there "
            "before the group split — and on nothing else. These nodes are not "
            "a reconstruction target, they never enter the assembled parent "
            "form, and no residue policy has to explain them."
        ),
    )
    outgroup_work: dict[str, int] | None = None
    outgroup_note: str = Field(
        default="",
        description=(
            "Which nodes were read, and whether any of them can polarize "
            "anything at all. At the root none can: nothing lies outside it, "
            "so every available node is a descendant and shows what these "
            "children became, which is the proposition under test rather than "
            "evidence about it."
        ),
    )
    complementary_candidates: tuple[ComplementaryCandidate, ...] = Field(
        default=(),
        description=(
            "Page-scoped pairs among the returned sets on this page whose "
            "occurrences have strictly disjoint contexts (shared_environment_count == 0), "
            "with the tokens observed beside each. A fact about the distribution, "
            "not a proposal: whether the pair is one phoneme with a conditioned "
            "split or simply two phonemes is your judgement, and you assert it "
            "with merges_with_set_id."
        ),
    )
    complementary_candidate_count: int = Field(
        default=0,
        ge=0,
        description=(
            "Strict-disjointness complementary pairs found among the returned "
            "sets on this page. Larger than the sample when the list was truncated."
        ),
    )
    context_association_pairs: tuple[ContextAssociationPair, ...] | None = Field(
        default=None,
        description=(
            "Optional report extension: unpaged recurrence-pattern pairs sharing "
            "at least one non-null reflex whose flanking-token counts differ."
        ),
    )
    context_association_pair_count: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Optional report extension: total unpaged recurrence-pattern pairs "
            "matching the context-association screen before truncation."
        ),
    )
    filter_note: str | None = Field(
        default=None,
        description=(
            "Deterministic note emitted when filters return zero rows while "
            "rows were suppressed below min_support; omitted when absent."
        ),
    )
    split_cognate_concepts: tuple[SplitCognateConceptSummary, ...] | None = Field(
        default=None,
        description=(
            "Optional descriptive summary of concepts whose forms partition "
            "into >= 2 disjoint unit co-occurrence components (assembled as "
            "separate competing etymon candidates). Disjoint unit_ids may "
            "reflect distinct lexemes, lexical replacement, or split cognate "
            "annotations; omitted when zero split concepts exist."
        ),
    )
    split_cognate_concept_count: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Total concepts in scope partitioning into >= 2 disjoint unit "
            "components before truncation; omitted when zero."
        ),
    )
    attested_inventories: tuple[ChildSegmentInventory, ...] | None = Field(
        default=None,
        description=(
            "Per-active-child sorted distinct attested segment/grapheme tokens "
            "(exact CLDF/beam glyphs)."
        ),
    )
    union_attested_segments: tuple[NonEmptyStr, ...] | None = Field(
        default=None,
        description=(
            "Sorted union of distinct attested non-boundary segment/grapheme "
            "tokens across active children."
        ),
    )
    phoneme_class_mode: Literal["off", "model", "file"] | None = Field(
        default=None,
        description=(
            "Active phoneme-class mode ('model' or 'file') when enabled on "
            "offset=0; omitted when 'off' or unset."
        ),
    )
    active_phoneme_classes: tuple[PhonemeClassDefinition, ...] | None = Field(
        default=None,
        description=(
            "Node-active phoneme/grapheme class definitions loaded from "
            "--phoneme-classes-file (file mode) or defined so far by the model "
            "(model mode), populated on offset=0; omitted otherwise."
        ),
    )

    @model_validator(mode="after")
    def validate_context_association_extension(self) -> SummarizeCorrespondencesResult:
        if (self.context_association_pairs is None) != (
            self.context_association_pair_count is None
        ):
            raise ValueError(
                "context_association_pairs and context_association_pair_count "
                "must either both be populated or both be None"
            )
        if (
            self.context_association_pairs is not None
            and self.context_association_pair_count is not None
            and self.context_association_pair_count < len(self.context_association_pairs)
        ):
            raise ValueError(
                "context_association_pair_count cannot be smaller than "
                "len(context_association_pairs)"
            )
        if (self.split_cognate_concepts is None) != (
            self.split_cognate_concept_count is None
        ):
            raise ValueError(
                "split_cognate_concepts and split_cognate_concept_count "
                "must either both be populated or both be None"
            )
        if (
            self.split_cognate_concepts is not None
            and self.split_cognate_concept_count is not None
            and self.split_cognate_concept_count < len(self.split_cognate_concepts)
        ):
            raise ValueError(
                "split_cognate_concept_count cannot be smaller than "
                "len(split_cognate_concepts)"
            )
        return self

    @model_serializer(mode="wrap")
    def _omit_absent_extensions(self, handler: Any) -> Any:
        data = handler(self)
        if isinstance(data, dict):
            if data.get("context_association_pairs") is None:
                data.pop("context_association_pairs", None)
            if data.get("context_association_pair_count") is None:
                data.pop("context_association_pair_count", None)
            if data.get("filter_note") is None:
                data.pop("filter_note", None)
            if data.get("split_cognate_concepts") is None:
                data.pop("split_cognate_concepts", None)
            if data.get("split_cognate_concept_count") is None:
                data.pop("split_cognate_concept_count", None)
            if data.get("attested_inventories") is None:
                data.pop("attested_inventories", None)
            if data.get("union_attested_segments") is None:
                data.pop("union_attested_segments", None)
            if data.get("phoneme_class_mode") in (None, "off"):
                data.pop("phoneme_class_mode", None)
            if not data.get("active_phoneme_classes"):
                data.pop("active_phoneme_classes", None)
        return data


class ListAvailableNodesArgs(WorkbenchModel):
    """Filter observed leaves and completed reconstructed internal nodes available in this session."""

    kinds: tuple[EvidenceKind, ...] = Field(
        default=(),
        description=(
            "Optional node kind filter ('observed' or 'reconstructed'); empty "
            "returns all kinds."
        ),
    )
    relations: tuple[EvidenceRelation, ...] = Field(
        default=(),
        description=(
            "Optional tree-relation filter ('active_child', 'descendant', or "
            "'outgroup'); empty returns all relations."
        ),
    )


class AvailableNodeSummary(WorkbenchModel):
    node_id: NonEmptyStr
    kind: EvidenceKind
    relation: EvidenceRelation
    descendant_leaf_ids: tuple[NonEmptyStr, ...] = ()
    form_count: int = Field(ge=0)
    concept_count: int = Field(ge=0)
    has_committed_hypothesis: bool = Field(
        default=False,
        description=(
            "True when this node was reconstructed earlier in this run and its "
            "committed inventory or rules can be retrieved with "
            "get_node_reconstruction."
        ),
    )


class ListAvailableNodesResult(WorkbenchModel):
    nodes: tuple[AvailableNodeSummary, ...]


class ColumnPosition(StrEnum):
    """Where in the word a matching alignment column has to sit."""

    ANY = "any"
    INITIAL = "initial"
    FINAL = "final"


class PolarizeArgs(WorkbenchModel):
    """Ask what the rest of the tree shows where the active children disagree.

    Not a prior and not a verdict: this is data retrieval. The evidence that
    settles the direction of a change is already in the payload — every
    observed node outside the active children, plus any node already
    reconstructed in this run — and the deterministic layer has never looked at
    it.

    Give it one correspondence, as `child_ids` plus the segment each of those
    children shows, which is a row of `summarize_correspondences` pasted back —
    including its nulls, since a child that shows nothing in a column is the
    ordinary case this tool is asked about. Naming a single child is legal and
    means "columns where this child shows this segment".
    """

    set_id: NonEmptyStr | None = Field(
        default=None,
        description=(
            "Local U* set ID or descriptive P* recurrence pattern ID "
            "under these overlays and unit_orders; omit for a labelled tuple "
            "aggregate. Local set lookup applies when respect_cognate_sets=true "
            "and len(child_ids)>=2 with child_ids and correspondence matching "
            "the surveyed set."
        ),
    )
    alignment_overlay_id: NonEmptyStr | None = Field(
        default=None,
        description=(
            "Optional alignment_overlay_id from realign under which columns "
            "and set_id are read."
        ),
    )
    unit_orders: tuple[UnitOrderClaim, ...] = Field(
        default=(),
        description=(
            "Optional morpheme/unit orderings matching the survey that "
            "produced set_id."
        ),
    )

    child_ids: tuple[NonEmptyStr, ...] = Field(
        min_length=1,
        description=(
            "Distinct active child node IDs whose segments define the "
            "correspondence, in the exact order 'correspondence' gives them "
            "(must equal len(correspondence))."
        ),
    )
    correspondence: tuple[NonEmptyStr | None, ...] = Field(
        min_length=1,
        description=(
            "One segment per entry of 'child_ids', positionally. A child that "
            "shows nothing in this column is null — which is what a "
            "summarize_correspondences row carries, so a row can be pasted "
            "back unchanged. 'Ø', '∅' and 'null' are also accepted for null."
        ),
    )
    concept_ids: tuple[NonEmptyStr, ...] = Field(
        default=(),
        description=(
            "Optional distinct concept IDs to restrict polarization to. Omit "
            "it to use every concept."
        ),
    )
    node_ids: tuple[NonEmptyStr, ...] = Field(
        default=(),
        description=(
            "Optional distinct non-active-child node IDs (outgroups or "
            "descendants) to consult; passing an active child ID is rejected. "
            "Omit it to consult every available outside node."
        ),
    )
    position: ColumnPosition = Field(
        default=ColumnPosition.ANY,
        description=(
            "Restrict to columns that are word-initial or word-final for every "
            "named child, which is how a change conditioned by a word edge is "
            "polarized without pulling alignments."
        ),
    )
    segmentation_overlay_id: NonEmptyStr | None = Field(
        default=None,
        description=(
            "Optional segmentation_overlay_id from segment_morphemes under "
            "which forms are read."
        ),
    )
    respect_cognate_sets: bool = Field(
        default=True,
        description=(
            "When true (default), align cognate units via the evidence map; "
            "when false, align whole forms and bypass local set_id lookup."
        ),
    )

    @field_validator("correspondence", mode="before")
    @classmethod
    def accept_gap_spellings(cls, value):
        """The same writing vocabulary a commitment's `reflexes` accepts.

        `WRITTEN_GAP_SPELLINGS` and `normalize_written_gaps` are shared with
        `CorrespondenceCommitment` rather than restated, because the model is
        told to paste one row of `summarize_correspondences` from the survey
        into the commitment and the same row into this tool. Two vocabularies
        for one row is the contradiction this removes: a survey row containing
        a gap carries `None`, which the previous `tuple[NonEmptyStr, ...]`
        refused outright — 5 `schema:correspondence[]=string_type` rejections
        on the Polynesian sweep of 2026-08-24 — while the docstring above told
        the model to paste it back.

        A *field* validator rather than the model-level one the two inventory
        models use, for the reason `normalize_written_gaps` documents: a
        `mode="before"` model validator hands every other field on in strict
        python mode, and `child_ids`, `concept_ids` and `node_ids` arrive from
        the tool boundary as JSON lists. Scoping it to the one field it is
        about leaves them alone.
        """
        return normalize_written_gaps(value)

    @model_validator(mode="after")
    def validate_selection(self) -> PolarizeArgs:
        if len(set(self.child_ids)) != len(self.child_ids):
            raise ValueError("polarize child IDs must be unique")
        if len(self.correspondence) != len(self.child_ids):
            raise ValueError(
                "polarize needs exactly one segment per child: "
                f"{len(self.child_ids)} child_ids against "
                f"{len(self.correspondence)} correspondence entries"
            )
        if len(set(self.node_ids)) != len(self.node_ids):
            raise ValueError("polarize node IDs must be unique")
        if len(set(self.concept_ids)) != len(self.concept_ids):
            raise ValueError("polarize concept IDs must be unique")
        return self


class PolarizeSegmentObservation(WorkbenchModel):
    """What one node shows in the matched columns, and how often."""

    segment: str | None = Field(
        description="The aligned segment, or null for an alignment gap."
    )
    count: int = Field(ge=1, description="Matched columns in which it appears.")
    example_concept_ids: tuple[NonEmptyStr, ...] = ()


class PolarizeNodeReport(WorkbenchModel):
    """One node outside the active children, and what it shows."""

    node_id: NonEmptyStr
    relation: EvidenceRelation = Field(
        description=(
            "'outgroup' lies outside this node's subtree and can therefore "
            "witness a state predating the split. 'descendant' lies inside it "
            "and cannot."
        ),
    )
    kind: EvidenceKind
    is_attestation: bool = Field(
        description=(
            "False for a reconstructed node. A reconstructed form is a prior "
            "hypothesis from another session, carries no independent evidential "
            "weight, and must not be cited as support."
        ),
    )
    descendant_leaf_ids: tuple[NonEmptyStr, ...] = Field(
        default=(),
        description=(
            "The leaves this node covers, so several nodes belonging to one "
            "clade can be recognised as one witness rather than counted "
            "separately."
        ),
    )
    columns_covered: int = Field(
        ge=0,
        description="Matched columns in which this node attests the concept at all.",
    )
    observations: tuple[PolarizeSegmentObservation, ...] = ()


class PolarizeCandidateSummary(WorkbenchModel):
    """One of the competing segments, and which outside nodes show it.

    Presence only. A node that lacks the segment is not listed as evidence
    against it: lacking a segment is equally consistent with never having had it
    and with having lost it, while showing it puts the segment outside the node
    under study."""

    segment: NonEmptyStr
    observed_node_ids: tuple[NonEmptyStr, ...] = ()
    reconstructed_node_ids: tuple[NonEmptyStr, ...] = ()


class PolarizeResult(WorkbenchModel):
    reading: Literal["local", "recurrence", "legacy"] = "legacy"
    set_id: NonEmptyStr | None = None
    witnesses: tuple[LocalOutgroupWitness, ...] = ()
    witness_count: int = Field(default=0, ge=0)
    witnesses_truncated: bool = False
    """A distributional summary, deliberately without a verdict.

    Nothing here says which value is original. That judgement is yours, it
    depends on how the change would have to have run, and the place it is
    recorded is the committed rule's `directionality_rationale`.

    Two limits this cannot report around. The argument inherits the supplied
    classification: it is only as good as the tree, and it is circular if the
    tree was induced from the same distance data. And **the root has no
    out-group** — nothing lies outside it — so the technique is unavailable
    exactly where the reported reconstruction is made.

    That second limit does not show up as an empty `nodes` list. At the root
    every available node is a `descendant`: it lies inside this node's subtree
    and shows what these children became, which is the proposition under test
    rather than evidence about it. Read `relation` on every entry, and read
    `note`, which counts out-groups and descendants separately for this reason.
    """

    child_ids: tuple[NonEmptyStr, ...]
    correspondence: tuple[NonEmptyStr | None, ...] = Field(
        description=(
            "The correspondence as the harness read it, with every accepted "
            "gap spelling normalized to null. Echoed so a request written with "
            "'Ø' and one written with null are visibly the same request."
        ),
    )
    columns_matched: int = Field(
        ge=0,
        description="Aligned columns in which the named children show this correspondence.",
    )
    matched_concept_count: int = Field(ge=0)
    matched_concept_ids: tuple[NonEmptyStr, ...] = Field(
        default=(),
        description="A bounded sample; 'matched_concept_count' is authoritative.",
    )
    nodes: tuple[PolarizeNodeReport, ...] = ()
    candidates: tuple[PolarizeCandidateSummary, ...] = ()
    segmentation_overlay_id: NonEmptyStr | None = None
    note: NonEmptyStr = Field(
        description="The same counts in one deterministic sentence, with no verdict."
    )


MAX_POLARIZE_EXAMPLE_CONCEPTS = 12
"""Matched concept IDs echoed on a polarize result before truncation."""


class PriorCommittedRule(WorkbenchModel):
    """One rule from an already-completed node session, exposed read-only."""

    dsl: NonEmptyStr
    source_child_ids: tuple[NonEmptyStr, ...]
    confidence: float = Field(gt=0.0, le=1.0)


class PriorNodeReconstruction(WorkbenchModel):
    node_id: NonEmptyStr
    rules: tuple[PriorCommittedRule, ...]
    anomalies: tuple[AnomalyReport, ...] = ()
    summary: NonEmptyStr
    identity_reconstruction: bool


class PriorCommittedSet(WorkbenchModel):
    """One correspondence set from an already-completed node, read-only.

    `set_id` is deliberately stripped. A set ID is derived from a reflex tuple
    over *that* node's children under *that* node's overlays, so it is
    meaningless anywhere else and citing one here would be citing a set this
    node's data cannot reproduce."""

    reflexes: tuple[str | None, ...] = Field(min_length=2)
    proto_segment: NonEmptyStr | None = None
    support: int = Field(ge=1)
    confidence: float = Field(gt=0.0, le=1.0)


class PriorNodeInventory(WorkbenchModel):
    """The inventory committed at one already-reconstructed node.

    Mirrors `PriorNodeReconstruction` and carries the same framing: a prior
    node's inventory is another session's hypothesis, carries no independent
    evidential weight, and must never appear as support for a commitment here.
    It carries `child_node_ids` beside the reflex tuples because without them
    another node cannot interpret a single column."""

    node_id: NonEmptyStr
    child_node_ids: tuple[NonEmptyStr, ...] = Field(min_length=2)
    proto_phonemes: tuple[NonEmptyStr, ...] = ()
    sets: tuple[PriorCommittedSet, ...] = ()
    derived_rules: tuple[PriorCommittedRule, ...] = ()
    anomalies: tuple[AnomalyReport, ...] = ()
    summary: NonEmptyStr
    identity_reconstruction: bool


class GetNodeReconstructionArgs(WorkbenchModel):
    """Retrieve one completed internal node's committed inventory or rule cascade (read-only)."""

    node_id: NonEmptyStr = Field(
        description=(
            "One already-reconstructed internal node ID, as reported by "
            "list_available_nodes with has_committed_hypothesis true."
        ),
    )


class GetNodeReconstructionResult(WorkbenchModel):
    reconstruction: PriorNodeReconstruction | None = None
    """The prior node's rules, when it committed under the branch-cascade shape."""
    inventory: PriorNodeInventory | None = None
    """The prior node's inventory, when it committed under the per-set shape.

    Exactly one of the two is present. Both shapes stay readable during the
    migration, because a run walks nodes committed under whichever protocol was
    current when each of them ran.
    """
    provenance: Literal["prior_node_hypothesis"] = "prior_node_hypothesis"

    @model_validator(mode="after")
    def validate_one_shape(self) -> GetNodeReconstructionResult:
        if (self.reconstruction is None) == (self.inventory is None):
            raise ValueError(
                "a prior node hypothesis is either a rule set or an inventory"
            )
        return self


class ConceptConvergenceReport(WorkbenchModel):
    concept_id: NonEmptyStr
    converged: bool
    parent_forms: tuple[tuple[NonEmptyStr, ...], ...]
    """Distinct parent forms the children produced, sorted. One means agreement."""
    child_count: int = Field(ge=0)


class ChildConvergenceSummary(WorkbenchModel):
    """Did this cascade make the children agree on a parent form?

    Reported, never enforced. A hypothesis under which some children still
    disagree can be entirely legitimate — an unexplained residue is a normal
    state of a comparative argument — so no tool rejects a commit for diverging.
    The model previously had to work this out by eyeballing intermediate forms."""

    concepts_evaluated: int = Field(ge=0)
    converged_concepts: int = Field(ge=0)
    child_convergence_rate: float = Field(ge=0.0, le=1.0)
    divergent_concept_ids: tuple[NonEmptyStr, ...] = ()
    """A bounded sample; `concepts_evaluated - converged_concepts` is the count."""
    concepts: tuple[ConceptConvergenceReport, ...] = ()
    """Per-concept detail, omitted on the commit summary to keep the result small."""


MAX_REPORTED_HELD_OUT_CONCEPTS = 12
"""Held-out concept IDs echoed in a tool result before the list is truncated.

The full list is already in the prompt payload, so this is a reminder rather
than the record; the counts beside it are authoritative.
"""


class HeldOutEvaluation(WorkbenchModel):
    """What a hypothesis does on the concepts this node held out.

    The node's concepts are split once, deterministically, from the node ID;
    see `agent/holdout.py`. The rest of a rule report is computed over the
    concepts the session selected, which is exactly the evidence a rule was
    fitted to — so a rule generalized from one word scores perfectly there and
    says nothing. This block is the same rule measured somewhere it was not
    fitted.

    Nothing here rejects. A rule that applies to no held-out form may be
    perfectly correct and narrowly conditioned; a low held-out convergence rate
    may be an honest residue. It is a report, and a poor one is meant to
    *look* poor rather than to be forbidden.

    Anchors are deliberately not applied, exactly as in the commit-time
    convergence summary: this measures the rules against the children's own
    forms."""

    concept_count: int = Field(
        ge=0,
        description="Held-out concepts at this node, whatever the call's scope.",
    )
    concepts_evaluated: int = Field(
        ge=0,
        description="Held-out concepts at least one active child attests.",
    )
    forms_evaluated: int = Field(ge=0)
    applications: int = Field(
        ge=0,
        description="Rule results that changed a held-out form.",
    )
    target_absent: int = Field(ge=0)
    context_mismatches: int = Field(
        ge=0,
        description=(
            "Held-out forms containing the target but never in the rule's "
            "environment. A rule conditioned to fit the development set shows "
            "up here."
        ),
    )
    convergence: ChildConvergenceSummary | None = None
    """Whether the children agree on a parent over the held-out concepts alone."""
    held_out_concept_ids: tuple[NonEmptyStr, ...] = ()
    """A bounded sample; `concept_count` is authoritative."""


MAX_REPORTED_ATTESTING_NODES = 10
"""Attesting node IDs listed on a contrast report before the list is truncated."""


class ContrastReductionReport(WorkbenchModel):
    """A rule that removes a distinction, and who else still shows it.

    Detected mechanically by applying the rule to the forms it is scoped to and
    asking whether the induced mapping deletes material or sends two distinct
    inputs to one output. Both are arithmetic over the forms and carry no
    linguistic claim; see `rules/contrast.py`.

    The attestation counts are a count over the available evidence, not an
    argument: "this rule removes `ʔ`, attested in 3 of 10 available nodes" says
    what the tree still shows, and says nothing about whether the parent had it.
    Reconstructed nodes are counted separately because a reconstructed form is a
    prior hypothesis, not attestation.

    A rule reported here requires a `directionality_rationale` when it is
    committed. Nothing here rejects on its own: contrast loss is ordinary sound
    change, and a harness that forbade it would be wrong."""

    rule_id: NonEmptyStr
    dsl: NonEmptyStr
    source_child_ids: tuple[NonEmptyStr, ...]
    deletes: bool = Field(
        description="The rule's replacement is empty, so it removes material."
    )
    merges: bool = Field(
        description=(
            "Two distinct segment sequences in the scoped children end up as "
            "one, so a contrast those children make is gone from the parent."
        ),
    )
    discarded_segments: tuple[NonEmptyStr, ...] = Field(
        description="The rule's target: the material that stops surfacing."
    )
    merged_into: tuple[NonEmptyStr, ...] = Field(
        default=(),
        description="What the target became, empty for a deletion.",
    )
    attesting_node_ids: tuple[NonEmptyStr, ...] = Field(
        default=(),
        description=(
            "Available nodes whose forms still contain the discarded material. "
            "A bounded sample; the counts are authoritative."
        ),
    )
    attesting_node_count: int = Field(ge=0)
    observed_attesting_node_count: int = Field(
        ge=0,
        description=(
            "Of those, the nodes that are observed rather than reconstructed. "
            "Only these are attestation."
        ),
    )
    available_node_count: int = Field(ge=0)
    note: NonEmptyStr = Field(
        description="The same counts in one deterministic sentence."
    )


class TestSoundLawArgs(WorkbenchModel):
    """Parse and test one literal child-to-parent sound rule on active child forms."""

    source_child_ids: tuple[NonEmptyStr, ...] = Field(
        min_length=1,
        description=(
            "Distinct active direct child node IDs of this node to apply the "
            "rule to (descendant leaves are not accepted)."
        ),
    )
    concept_ids: tuple[NonEmptyStr, ...] = Field(
        default=(),
        description=(
            "Optional concept IDs to evaluate; empty tests all forms of "
            "source_child_ids."
        ),
    )
    segmentation_overlay_id: NonEmptyStr | None = Field(
        default=None,
        description=(
            "Optional segmentation_overlay_id from segment_morphemes under "
            "which forms are read."
        ),
    )
    dsl: NonEmptyStr = Field(
        description=(
            "Child-to-parent sound-law DSL: 'target > replacement' or "
            "'target > replacement / left _ right'. Space-separate multi-token "
            "sequences; 'Ø'/'∅' is allowed only in replacement (forbidden in "
            "target); '#' anchors the focus directly at word start ('#_' with "
            "empty left context) or word end ('_#' with empty right context — "
            "combining '#' with tokens on the same side of '_' never matches); "
            "'+'/'-' boundaries are allowed in environment only; identity "
            "rules (target == replacement) are rejected."
        ),
    )

    @model_validator(mode="after")
    def validate_scope(self) -> TestSoundLawArgs:
        if len(set(self.source_child_ids)) != len(self.source_child_ids):
            raise ValueError("source_child_ids must be unique")
        return self


class TestSoundLawResult(WorkbenchModel):
    validation_call_id: NonEmptyStr
    parsed_rule: ParsedSoundRule
    source_child_ids: tuple[NonEmptyStr, ...]
    segmentation_overlay_id: NonEmptyStr | None = None
    report: RuleApplicationReport
    supporting_form_ids: tuple[NonEmptyStr, ...]
    # Both defaulted so validations recorded before these existed stay loadable
    # inside older trajectories.
    contrast_reduction: ContrastReductionReport | None = None
    """Set when this rule deletes or merges a distinction the children make."""
    held_out: HeldOutEvaluation | None = None
    """The same rule on the concepts this node held out, whatever was selected."""


class CascadeRuleSpec(WorkbenchModel):
    """One rule in an ordered cascade preview (accepts only rule_id, source_child_ids, and dsl).

    A cascade spec carries no validation ID, confidence, rationale, or
    directionality_rationale — those belong only to commit_reconstruction, and
    sending any extra field here is rejected.
    """

    rule_id: NonEmptyStr | None = Field(
        default=None,
        description=(
            "Optional stable label (must be unique across the cascade). When "
            "omitted, the harness deterministically derives one from the exact "
            "DSL and child scope."
        ),
    )
    source_child_ids: tuple[NonEmptyStr, ...] = Field(
        min_length=1,
        description=(
            "Distinct active direct child node IDs this rule is applied to "
            "(descendant leaves are not accepted)."
        ),
    )
    dsl: NonEmptyStr = Field(
        description=(
            "One child-to-parent rule in the sound-law DSL ('target > repl' or "
            "'target > repl / left _ right', e.g. 'f > p / #_'; empty target "
            "and identity rules are rejected). Rules run in the order given."
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def supply_rule_id(cls, value):
        if isinstance(value, dict):
            value = dict(value)
            children = value.get("source_child_ids")
            if isinstance(children, list):
                children = tuple(children)
                value["source_child_ids"] = children
            dsl = value.get("dsl")
            if (
                not value.get("rule_id")
                and isinstance(dsl, str)
                and isinstance(children, tuple)
            ):
                value["rule_id"] = derive_rule_id(dsl, children)
        return value

    @model_validator(mode="after")
    def validate_scope(self) -> CascadeRuleSpec:
        if self.rule_id is None:
            raise ValueError("rule_id could not be derived without DSL and child scope")
        if len(set(self.source_child_ids)) != len(self.source_child_ids):
            raise ValueError("cascade source_child_ids must be unique")
        return self


class TestRuleCascadeArgs(WorkbenchModel):
    """Preview an ordered cascade of child-to-parent sound rules on active child forms."""

    concept_ids: tuple[NonEmptyStr, ...] = Field(
        default=(),
        description="Optional concept IDs to evaluate; empty evaluates all concepts at this node.",
    )
    segmentation_overlay_id: NonEmptyStr | None = Field(
        default=None,
        description=(
            "Optional segmentation_overlay_id from segment_morphemes under "
            "which forms are read."
        ),
    )
    detail: AssemblyDetail = Field(
        default=AssemblyDetail.SUMMARY,
        description=(
            "Summary (default) retains convergence, every exception, application "
            "counts/IDs, and bounded changed/unchanged form diff samples while "
            "omitting full final_forms; full adds complete per-form rule reports "
            "and full final_forms (prefer bounded concept_ids)."
        ),
    )
    rules: tuple[CascadeRuleSpec, ...] = Field(
        min_length=1,
        description=(
            "Non-empty ordered list of CascadeRuleSpec objects (strictly optional "
            "unique rule_id, source_child_ids, and dsl; confidence, "
            "rationale, directionality_rationale, and validation_call_id are "
            "forbidden here)."
        ),
    )

    @model_validator(mode="after")
    def validate_rule_ids(self) -> TestRuleCascadeArgs:
        rule_ids = [rule.rule_id for rule in self.rules]
        if len(rule_ids) != len(set(rule_ids)):
            raise ValueError("cascade rule IDs must be unique")
        return self


MAX_CASCADE_CHANGED_SAMPLES = 15
"""Maximum changed form diffs sampled in a summary `test_rule_cascade` result."""

MAX_CASCADE_UNCHANGED_SAMPLES = 10
"""Maximum unchanged form diffs sampled in a summary `test_rule_cascade` result."""


class CascadeFormDiff(WorkbenchModel):
    """Compact input/output segment diff for one form in a rule-cascade summary."""

    child_id: NonEmptyStr = Field(description="Active child node ID owning the form.")
    concept_id: NonEmptyStr = Field(description="Concept ID of the form.")
    form_id: NonEmptyStr = Field(description="Exact form ID evaluated by the cascade.")
    input_segments: tuple[NonEmptyStr, ...] = Field(
        description="Segment sequence before running the cascade."
    )
    output_segments: tuple[NonEmptyStr, ...] = Field(
        description="Segment sequence after running the cascade."
    )
    changed: bool = Field(
        description="Whether the cascade modified the form's segment sequence."
    )


class CascadeFinalForm(WorkbenchModel):
    child_id: NonEmptyStr
    form: LexicalForm

    @field_serializer("form", when_used="json")
    def serialize_form(self, form: LexicalForm) -> dict[str, Any]:
        # `convergence` reads the full form from the stored result; only the
        # model's copy loses the source metadata. See `model_facing_form`.
        return model_facing_form(form)


class CascadeRuleSummary(WorkbenchModel):
    """One rule's effect, without the per-form record of what simply worked.

    §7.22 item 4. `test_rule_cascade` was to be deleted at stage 4 and its
    context cost was tolerated because it was leaving. It stays, so the cost is
    now permanent and worth bounding. Measured on a banked Polynesian call:
    208,268 characters, of which `reports[].results` is 78,480 and the
    `exceptions` computed *from those same results* is another 62,494 — the
    exceptions are re-serialized in full beside the results they are drawn
    from, so two thirds of the call is one list and a copy of part of it.

    This carries the counts and the exceptions and drops the rest. What is lost
    is the per-form record of applications that succeeded, which is the part a
    reader almost never reads: a preview is consulted for what did *not* work.
    `detail="full"` still returns everything."""

    rule: ParsedSoundRule
    words_applied: int = Field(ge=0)
    anchors_matched: int = Field(ge=0)
    forms_evaluated: int = Field(
        ge=0,
        description="Forms the rule was tried against, applied or not.",
    )
    exceptions: tuple[FormRuleResult, ...] = Field(
        default=(),
        description=(
            "Every form the target occurs in that the rule did not apply "
            "cleanly to. Not a sample: the exceptions are the reason to read a "
            "preview, so they are complete even in the summary. Forms without "
            "the target are not exceptions; forms_evaluated counts them."
        ),
    )
    applied_form_ids: tuple[NonEmptyStr, ...] = Field(
        default=(),
        description=(
            "Forms this rule actually changed. The IDs alone, not the results."
        ),
    )
    """Kept because the harness needs it, not because a reader does.

    `commit_reconstruction` resolves a cascade's `supporting_form_ids` by
    walking `reports[].results` for the entries that recorded a location. Drop
    the applied results without carrying their IDs and a commit validated
    against a summary preview silently records no supporting forms — the suite
    caught exactly that. So the summary drops the *results* and keeps the one
    thing computed from them.
    """


class TestRuleCascadeResult(WorkbenchModel):
    validation_call_id: NonEmptyStr
    rules: tuple[ReconstructionRule, ...]
    segmentation_overlay_id: NonEmptyStr | None = None
    reports: tuple[RuleApplicationReport, ...]
    # Defaulted, and populated instead of `reports` under detail="summary".
    # Additive rather than a replacement so every cascade result recorded before
    # 2026-08-31 still loads, and so `detail="full"` is unchanged byte for byte.
    report_summaries: tuple[CascadeRuleSummary, ...] = ()
    final_forms: tuple[CascadeFinalForm, ...] = ()
    total_form_count: int | None = Field(default=None, ge=0)
    changed_form_count: int | None = Field(default=None, ge=0)
    unchanged_form_count: int | None = Field(default=None, ge=0)
    changed_form_samples: tuple[CascadeFormDiff, ...] = ()
    unchanged_form_samples: tuple[CascadeFormDiff, ...] = ()
    final_forms_truncated: bool = False
    # Defaulted so cascade results recorded before convergence was reported stay
    # loadable inside older trajectories.
    convergence: ChildConvergenceSummary | None = None
    contrast_reductions: tuple[ContrastReductionReport, ...] = ()
    """Rules of this order that delete or merge a distinction, in order.

    Each one will need a `directionality_rationale` when it is committed.
    """
    held_out: HeldOutEvaluation | None = None
    scoped_concept_ids: tuple[NonEmptyStr, ...] = ()

    @model_serializer(mode="wrap")
    def _omit_empty_scoped_concepts(self, handler: Any) -> Any:
        data = handler(self)
        if isinstance(data, dict) and not data.get("scoped_concept_ids"):
            data.pop("scoped_concept_ids", None)
        return data


class TestProtoAssemblyArgs(WorkbenchModel):
    """Preview what a proposed inventory assembles, before committing it."""

    segmentation_overlay_id: NonEmptyStr | None = Field(
        default=None,
        description=(
            "Optional segmentation_overlay_id from segment_morphemes; must "
            "match the overlay used when surveying set_ids."
        ),
    )
    alignment_overlay_id: NonEmptyStr | None = Field(
        default=None,
        description=(
            "Optional alignment_overlay_id from realign; must match the "
            "overlay used when surveying set_ids."
        ),
    )
    concept_ids: tuple[NonEmptyStr, ...] = Field(
        default=(),
        description=(
            'Empty reports all concepts. Batches may combine only for identical hypotheses/evidence; changing reporting detail or selection does not change choices.'
        ),
    )
    unit_orders: tuple[UnitOrderClaim, ...] = Field(
        default=(),
        description=(
            "Optional explicit morpheme/unit orderings to resolve multi-unit "
            "alignment conflicts; changing unit_orders changes "
            "evidence_revision and invalidates prior set_ids."
        ),
    )
    phoneme_classes: tuple[PhonemeClassDefinition, ...] = Field(
        default=(),
        description=(
            "Model-authored phoneme/grapheme class definitions (allowed when "
            "--phoneme-class-mode=model; referenced as $CLASS_ID in "
            "conditioning and sound rules)."
        ),
    )
    shared_claims: tuple[SharedCorrespondenceClaim, ...] = Field(
        default=(),
        description=(
            "Descriptive recurrence P* pattern claims assigning one "
            "proto_segment, confidence, and rationale across pattern members. "
            "Omit member_set_ids to auto-expand all current local U* members "
            "of pattern_id (optionally carving exceptions via exclude_set_ids), "
            "or supply an explicit member_set_ids subset; expanded members must "
            "not overlap choices or commitments under the same conditioning."
        ),
    )
    commitments: tuple[CorrespondenceCommitment, ...] = Field(
        description=(
            'Exact full local commitments to execute; shared_claims selects descriptive pattern members. Commitment order has no meaning.'
        ),
    )
    restorations: tuple[SegmentRestoration, ...] = Field(
        default=(),
        description=(
            "Optional outgroup-attested proto segments to insert before an "
            "alignment column where all active children lost the segment."
        ),
    )
    residue_policy: ResiduePolicy = Field(
        description=(
            'Required policy for unaccounted columns; must equal the committed policy. retain_from_witness also needs an active witness.'
        ),
    )
    residue_witness_child_id: NonEmptyStr | None = Field(
        default=None,
        description=(
            "Active child node ID whose reflexes fill unaccounted columns; "
            "required when residue_policy='retain_from_witness' and forbidden "
            "when residue_policy='drop'."
        ),
    )
    residue_dispositions: tuple[ResidueDisposition, ...] = Field(
        default=(),
        description=(
            "Optional per-column exceptions to residue_policy naming a "
            "specific concept_id and column_index or evidence_column_id."
        ),
    )
    span_dispositions: tuple[SpanDisposition, ...] = Field(
        default=(),
        description=(
            "Optional atomic retain/drop dispositions for peripheral single-witness "
            "spans identified by peripheral_span_id."
        ),
    )
    detail: AssemblyDetail = Field(
        default=AssemblyDetail.SUMMARY,
        description=(
            'Summary reports forms, counts and bounded unmatched-column pointers; '
            'delta_and_residuals (default when patching base_hypothesis_id) reports only changed '
            'concepts, delta summary metrics, and active residuals; full adds exact per-column '
            'resolutions and provenance.'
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


class PeripheralSpanSummary(WorkbenchModel):
    """Summary-visible descriptor and outgroup attestation metadata for one peripheral single-witness span."""

    peripheral_span_id: NonEmptyStr = Field(
        description="Stable pspan-* identifier surfaced for atomic SpanDisposition targeting.",
    )
    position: Literal["prefix", "suffix"] = Field(
        description="Edge of the concept's attested core where the peripheral span sits ('prefix' or 'suffix').",
    )
    witness_child_id: NonEmptyStr = Field(
        description="Active child node ID that uniquely attests this peripheral span.",
    )
    column_indices: tuple[int, ...] = Field(
        description="0-based alignment column indices belonging to this span (including any enclosing '+'/'-' boundary).",
    )
    segments: tuple[NonEmptyStr, ...] = Field(
        description="Segment tokens across column_indices (including any enclosing '+'/'-' boundary).",
    )
    currently_emitted: bool = Field(
        description="Whether this span's material columns are currently emitted under the active residue policy/dispositions.",
    )
    outgroup_available: bool = Field(
        default=False,
        description="Whether non-descendant outgroup evidence lexicons are available at this node.",
    )
    outgroup_attested: bool | None = Field(
        default=None,
        description="True if an available outgroup attests the peripheral material, False if outgroups exist without attestation, or null when no outgroups are available.",
    )
    outgroup_matching_node_ids: tuple[NonEmptyStr, ...] = Field(
        default=(),
        description="Sorted outgroup node IDs attesting the peripheral span's material.",
    )
    outgroup_matching_forms: tuple[NonEmptyStr, ...] = Field(
        default=(),
        description="Compact outgroup form examples ('<node_id>:<segments>') attesting the peripheral span.",
    )


class AssemblyProvenanceConceptSummary(WorkbenchModel):
    """Per-concept structural provenance over emitted, uncommitted, and single-witness columns."""

    concept_id: NonEmptyStr
    emitted_column_count: int = Field(ge=0)
    active_child_count: int = Field(ge=0)
    uncommitted_emitted_columns: tuple[int, ...] = ()
    single_witness_columns: tuple[int, ...] = ()
    peripheral_single_witness_columns: tuple[int, ...] = ()
    peripheral_spans: tuple[PeripheralSpanSummary, ...] = Field(
        default=(),
        description="Detected peripheral single-witness spans with stable pspan-* IDs and outgroup attestation metadata.",
    )
    best_witness_coverage: tuple[NonEmptyStr, int] | None = None


class UncommittedPatternSummary(WorkbenchModel):
    """Recurrence count for one uncommitted reflex tuple across assembled concepts."""

    reflexes: tuple[str | None, ...]
    set_id: NonEmptyStr | None = None
    concept_count: int = Field(ge=1)
    column_count: int = Field(ge=1)
    emitted_column_count: int = Field(default=0, ge=0)
    example_concept_ids: tuple[NonEmptyStr, ...] = ()


class SlicedPeripheralSpanSummary(WorkbenchModel):
    """An attestation-geometric peripheral span with >=1 column claimed by a commitment."""

    concept_id: NonEmptyStr
    peripheral_span_id: NonEmptyStr
    position: Literal["prefix", "suffix"]
    witness_child_id: NonEmptyStr
    span_column_indices: tuple[int, ...]
    committed_column_indices: tuple[int, ...]
    uncommitted_column_indices: tuple[int, ...] = ()
    committed_set_ids: tuple[NonEmptyStr, ...] = ()
    segments: tuple[NonEmptyStr, ...]


class AssemblyProvenanceSummary(WorkbenchModel):
    """Bounded summary of witness coverage and uncommitted pattern counts."""

    concepts: tuple[AssemblyProvenanceConceptSummary, ...] = ()
    concept_total: int = Field(default=0, ge=0)
    uncommitted_patterns: tuple[UncommittedPatternSummary, ...] = ()
    pattern_total: int = Field(default=0, ge=0)
    sliced_peripheral_spans: tuple[SlicedPeripheralSpanSummary, ...] = Field(
        default=(),
        description=(
            "Attestation-geometric peripheral spans with >=1 column claimed by a "
            "commitment; omitted when empty."
        ),
    )

    @model_serializer(mode="wrap")
    def _omit_empty_sliced_spans(self, handler: Any) -> Any:
        data = handler(self)
        if isinstance(data, dict) and not data.get("sliced_peripheral_spans"):
            data.pop("sliced_peripheral_spans", None)
        return data


class MissedProtoNeighborCount(WorkbenchModel):
    """Count of conditioned-claim rejections attributed to one proto-neighbor token on one side."""

    side: Literal["left", "right"] = Field(
        description="Side of the target column where the failing proto-neighbor token occurred ('left' or 'right')."
    )
    proto_token: NonEmptyStr = Field(
        description="Reconstructed proto-segment (or '#' at word edge) observed on `side` when the conditioning environment evaluated to False."
    )
    count: int = Field(
        ge=1,
        description="Number of pattern columns where this `proto_token` on `side` failed the conditioning check.",
    )


class CyclicColumnCoordinate(WorkbenchModel):
    """Coordinate of a column that remained undecided when conditioned fixed-point resolution stalled."""

    concept_id: NonEmptyStr = Field(
        description="Concept ID containing the mutually cyclic conditioned column."
    )
    column_index: int = Field(
        ge=0,
        description="Zero-based aligned column index within `concept_id`.",
    )


class ConditionedClaimDiagnostic(WorkbenchModel):
    """Factual firing counts and missed proto-neighbors for one conditioned claim or commitment."""

    target_id: NonEmptyStr = Field(
        description=(
            "Target correspondence pattern ID (`P*`) when originated from `shared_claims`, "
            "or local correspondence set ID (`U*`) for standalone `commitments`."
        )
    )
    conditioning: NonEmptyStr = Field(
        description="Canonical DSL conditioning environment evaluated for this claim."
    )
    proto_segment: NonEmptyStr | None = Field(
        default=None,
        description="Reconstructed proto-segment claimed when `conditioning` holds (null for conditioned deletion).",
    )
    matched_columns: int = Field(
        ge=0,
        description="Number of columns of `target_id` where `conditioning` evaluated to True.",
    )
    total_pattern_columns: int = Field(
        ge=0,
        description="Total columns of `target_id` where this conditioned claim was evaluated.",
    )
    missed_proto_neighbors: tuple[MissedProtoNeighborCount, ...] = Field(
        default=(),
        description=(
            "Top 8 failing reconstructed proto-neighbor tokens on checked sides across "
            "columns where `conditioning` evaluated to False, sorted by descending count."
        ),
    )
    cyclic_columns: tuple[CyclicColumnCoordinate, ...] = Field(
        default=(),
        description="Aligned column coordinates that hit a mutual conditioning cycle during resolution.",
    )


class TestProtoAssemblyResult(WorkbenchModel):
    """What a proposed inventory assembles, split at the compaction line."""

    hypothesis_id: NonEmptyStr | None = None
    executable: bool | None = None
    commit_ready: bool | None = None
    missing_commit_requirements: tuple[ToolError, ...] = ()
    witness_evidence_digest: NonEmptyStr | None = None
    hypothesis_digest: NonEmptyStr | None = None
    evidence_revision: NonEmptyStr | None = None
    work: AssemblyWork | None = None

    derived_rules_scope: Literal["global", "unscoped_view"] = "global"
    # --- the part a commit is checked against; never compactable, tiny ---
    validation_call_id: NonEmptyStr
    covered_set_ids: tuple[NonEmptyStr, ...] = ()
    unaccounted_column_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    cross_branch_assembly_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    ambiguous_columns: tuple[ColumnResolution, ...] = Field(
        default=(),
        description=(
            "Columns where more than one distinct committed choice (set, "
            "conditioning and value) applied; competing_choices lists the "
            "others. Disambiguate them by conditioning one of the sets, by "
            "splitting a set, or by saying in your summary that the evidence "
            "does not decide; otherwise the beam picks by mass and then by an "
            "arbitrary segment order."
        ),
    )
    assembled_concept_count: int = Field(default=0, ge=0)
    segmentation_overlay_id: NonEmptyStr | None = None
    alignment_overlay_id: NonEmptyStr | None = None
    residue_policy: ResiduePolicy | None = None
    # --- the bulky, re-derivable part ---
    concepts: tuple[ConceptAssemblyReport, ...] = ()
    derived_rules: tuple[ReconstructionRule, ...] = ()
    non_invertible_child_ids: tuple[NonEmptyStr, ...] = ()
    """Children some committed set assigns a gap against a reconstructed segment.

    Not an error. It is the insertion the DSL cannot write, recorded rather than
    rejected: the parent segment comes from the set, so the form assembles
    anyway and only the *derived view* for that child cannot be spelled.
    """
    unconditioned_context_child_ids: tuple[NonEmptyStr, ...] = ()
    """Children whose derived rule lost its conditioning environment."""
    boundary_change_child_ids: tuple[NonEmptyStr, ...] = ()
    """Children a committed set makes rewrite a morphological boundary.

    Also not an error, and the same shape as the two above: the form assembles
    from its columns either way, and it is only the derived per-branch cascade
    that cannot spell the change, because `+` and `-` are refused as rule
    targets and as insertions on purpose.
    """
    unspellable_reflex_child_ids: tuple[NonEmptyStr, ...] = ()
    """Children a committed set gives a segment the DSL cannot name.

    The fourth of the same shape. A segment carrying `>`, `/`, `_`, `#` or
    whitespace cannot be written into a rule — `pylexibank` spells a
    grapheme/phoneme pair with a literal slash, as in `ṅ/ŋ` — so the derived
    rule is dropped and the child recorded. The assembly is unaffected.
    """
    assembly_provenance: AssemblyProvenanceSummary | None = Field(
        default=None,
        description=(
            "Optional report extension: bounded summary of witness coverage and "
            "uncommitted reflex patterns computed from unstripped column resolutions."
        ),
    )
    split_cognate_concepts: tuple[SplitCognateConceptSummary, ...] | None = Field(
        default=None,
        description=(
            "Optional descriptive summary of concepts whose forms partition "
            "into >= 2 disjoint unit co-occurrence components (assembled as "
            "separate competing etymon candidates). Disjoint unit_ids may "
            "reflect distinct lexemes, lexical replacement, or split cognate "
            "annotations; omitted when zero split concepts exist."
        ),
    )
    split_cognate_concept_count: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Total concepts in scope partitioning into >= 2 disjoint unit "
            "components before truncation; omitted when zero."
        ),
    )
    conditioned_claim_diagnostics: tuple[ConditionedClaimDiagnostic, ...] | None = Field(
        default=None,
        description=(
            "Optional report extension: per-conditioned-claim firing counts, missed "
            "proto-neighbor tokens, and cyclic column coordinates; omitted when no "
            "conditioned claims or cyclic columns are present."
        ),
    )
    active_phoneme_classes: tuple[PhonemeClassDefinition, ...] | None = Field(
        default=None,
        description=(
            "Node-active phoneme/grapheme class definitions used to desugar "
            "$CLASS_ID references in this assembly; omitted when none are active."
        ),
    )
    phoneme_class_warnings: tuple[NonEmptyStr, ...] | None = Field(
        default=None,
        description=(
            "Non-fatal deterministic warnings for phoneme class members absent "
            "from attested child lexicons and committed proto-segments; omitted "
            "when none."
        ),
    )

    @model_validator(mode="after")
    def validate_split_cognate_extension(self) -> TestProtoAssemblyResult:
        if (self.split_cognate_concepts is None) != (
            self.split_cognate_concept_count is None
        ):
            raise ValueError(
                "split_cognate_concepts and split_cognate_concept_count "
                "must either both be populated or both be None"
            )
        if (
            self.split_cognate_concepts is not None
            and self.split_cognate_concept_count is not None
            and self.split_cognate_concept_count < len(self.split_cognate_concepts)
        ):
            raise ValueError(
                "split_cognate_concept_count cannot be smaller than "
                "len(split_cognate_concepts)"
            )
        return self

    @model_serializer(mode="wrap")
    def _omit_absent_extensions(self, handler: Any) -> Any:
        data = handler(self)
        if isinstance(data, dict):
            if data.get("assembly_provenance") is None:
                data.pop("assembly_provenance", None)
            if data.get("split_cognate_concepts") is None:
                data.pop("split_cognate_concepts", None)
            if data.get("split_cognate_concept_count") is None:
                data.pop("split_cognate_concept_count", None)
            if data.get("conditioned_claim_diagnostics") is None:
                data.pop("conditioned_claim_diagnostics", None)
            if not data.get("active_phoneme_classes"):
                data.pop("active_phoneme_classes", None)
            if not data.get("phoneme_class_warnings"):
                data.pop("phoneme_class_warnings", None)
        return data


DEFAULT_UNMATCHED_REASON = "no commitment for this exact evidence column"
DEFAULT_UNMATCHED_RESOLVED_BY = "residue_policy"
MAX_SINGLE_WITNESS_UNMATCHED_PATTERNS = 15
MAX_SINGLE_WITNESS_EXAMPLE_CONCEPTS = 4

_UNMATCHED_SEQUENCE_DEFAULT_KEYS: frozenset[str] = frozenset(
    {"source_positions", "competing_set_ids", "competing_choices"}
)
_UNMATCHED_SCALAR_DEFAULTS: dict[str, Any] = {
    "decided_by_equal_confidence": False,
    "set_id": None,
    "proto_segment": None,
}
_SUMMARY_ONLY_CONCEPT_KEYS: frozenset[str] = frozenset(
    {"single_witness_unmatched_columns", "single_witness_emitted_columns"}
)


def _is_default_unmatched_value(key: str, value: Any) -> bool:
    if key in _UNMATCHED_SEQUENCE_DEFAULT_KEYS:
        return isinstance(value, (list, tuple)) and len(value) == 0
    if key in _UNMATCHED_SCALAR_DEFAULTS:
        return value == _UNMATCHED_SCALAR_DEFAULTS[key] and type(value) is type(
            _UNMATCHED_SCALAR_DEFAULTS[key]
        )
    return False


def model_facing_assembly_summary(data: dict[str, Any]) -> dict[str, Any]:
    """Slim a `detail='summary'` assembly preview for the model without altering stored validation state.

    Pure dict transform applied only at serialization time by
    `TestProtoAssemblyPreview`. Keeps `ConceptAssemblyReport`, `ColumnResolution`,
    `assembly_provenance`, and all compaction-stub fields intact while removing
    duplicated `derived_rules` payloads, constant unmatched-column boilerplate,
    and per-concept single-witness unmatched column bloat.
    """
    out = dict(data)

    if "derived_rules" in out:
        raw_rules = out.pop("derived_rules", None) or ()
        grouped_rules: dict[tuple[str, Any], list[str]] = {}
        for entry in raw_rules:
            if not isinstance(entry, dict):
                continue
            rule_obj = entry.get("rule")
            source = (
                rule_obj.get("source")
                if isinstance(rule_obj, dict)
                else entry.get("source")
            )
            confidence = entry.get("confidence")
            if source is None:
                continue
            children = grouped_rules.setdefault((str(source), confidence), [])
            for child_id in entry.get("source_child_ids") or ():
                if child_id not in children:
                    children.append(child_id)
        out["derived_rules_compact"] = [
            {
                "source": source,
                "confidence": confidence,
                "source_child_ids": child_ids,
            }
            for (source, confidence), child_ids in grouped_rules.items()
        ]
        out["derived_rule_count"] = len(raw_rules)

    if "concepts" not in out:
        return out

    pattern_counts: dict[tuple[str | None, ...], int] = {}
    pattern_emitted: dict[tuple[str | None, ...], int] = {}
    pattern_concepts: dict[tuple[str | None, ...], set[str]] = {}
    any_multi_witness_unmatched = False
    slimmed_concepts: list[dict[str, Any]] = []

    for concept in out.get("concepts") or ():
        if not isinstance(concept, dict):
            slimmed_concepts.append(concept)
            continue
        concept_id = str(concept.get("concept_id", ""))
        c2 = {
            k: v
            for k, v in concept.items()
            if not (k in ("columns", "matched_anchor_ids") and not v)
        }
        slim_unmatched: list[dict[str, Any]] = []
        single_witness_indices: list[int] = []
        single_witness_emitted_indices: list[int] = []
        for col in concept.get("unmatched_columns") or ():
            if not isinstance(col, dict):
                continue
            reflexes = col.get("reflexes") or ()
            non_null_count = sum(1 for r in reflexes if r is not None)
            if non_null_count <= 1 and col.get("set_id") is None:
                col_idx = col.get("column_index")
                is_emitted = col.get("proto_segment") is not None
                if isinstance(col_idx, int):
                    single_witness_indices.append(col_idx)
                    if is_emitted:
                        single_witness_emitted_indices.append(col_idx)
                key = tuple(reflexes)
                pattern_counts[key] = pattern_counts.get(key, 0) + 1
                if is_emitted:
                    pattern_emitted[key] = pattern_emitted.get(key, 0) + 1
                if concept_id:
                    pattern_concepts.setdefault(key, set()).add(concept_id)
                continue
            any_multi_witness_unmatched = True
            u2 = {
                k: v
                for k, v in col.items()
                if not _is_default_unmatched_value(k, v)
            }
            if u2.get("unmatched_reason") == DEFAULT_UNMATCHED_REASON:
                u2.pop("unmatched_reason", None)
            if u2.get("resolved_by") == DEFAULT_UNMATCHED_RESOLVED_BY:
                u2.pop("resolved_by", None)
            slim_unmatched.append(u2)
        c2["unmatched_columns"] = slim_unmatched
        if single_witness_indices:
            c2["single_witness_unmatched_columns"] = single_witness_indices
        if single_witness_emitted_indices:
            c2["single_witness_emitted_columns"] = single_witness_emitted_indices
        slimmed_concepts.append(c2)

    out["concepts"] = slimmed_concepts
    if any_multi_witness_unmatched:
        out["unmatched_column_legend"] = {
            "default_unmatched_reason": DEFAULT_UNMATCHED_REASON,
            "default_resolved_by": DEFAULT_UNMATCHED_RESOLVED_BY,
            "omitted_defaults": {
                "set_id": None,
                "proto_segment": None,
                "competing_set_ids": [],
                "competing_choices": [],
                "decided_by_equal_confidence": False,
            },
        }

    ranked_patterns = sorted(
        pattern_counts.items(),
        key=lambda item: (
            -pattern_emitted.get(item[0], 0),
            -item[1],
            tuple("" if r is None else r for r in item[0]),
        ),
    )
    out["single_witness_unmatched_patterns"] = [
        {
            "reflexes": list(reflexes),
            "column_count": count,
            "emitted_column_count": pattern_emitted.get(reflexes, 0),
            "example_concept_ids": sorted(pattern_concepts.get(reflexes, ()))[
                :MAX_SINGLE_WITNESS_EXAMPLE_CONCEPTS
            ],
        }
        for reflexes, count in ranked_patterns[:MAX_SINGLE_WITNESS_UNMATCHED_PATTERNS]
    ]
    out["single_witness_unmatched_pattern_total"] = len(ranked_patterns)
    return out


def rehydrate_assembly_summary(data: Mapping[str, Any]) -> dict[str, Any]:
    """Restore slimmed `TestProtoAssemblyPreview` concept dicts so `ConceptAssemblyReport` validates cleanly.

    Idempotent on unslimmed (`v1` or `detail='full'`) assembly payloads. Strips
    summary-only concept keys (`single_witness_unmatched_columns`,
    `single_witness_emitted_columns`) and restores omitted `ColumnResolution`
    defaults (including required `resolved_by` and hoisted `unmatched_reason`)
    from `unmatched_column_legend`.
    """
    out = dict(data)
    raw_concepts = out.get("concepts")
    if not isinstance(raw_concepts, Sequence) or isinstance(raw_concepts, (str, bytes)):
        return out
    legend = out.get("unmatched_column_legend")
    legend_map = legend if isinstance(legend, Mapping) else {}
    default_reason = str(
        legend_map.get("default_unmatched_reason") or DEFAULT_UNMATCHED_REASON
    )
    default_resolved_by = str(
        legend_map.get("default_resolved_by") or DEFAULT_UNMATCHED_RESOLVED_BY
    )
    rehydrated_concepts: list[Any] = []
    for concept in raw_concepts:
        if not isinstance(concept, Mapping):
            rehydrated_concepts.append(concept)
            continue
        c2 = {
            k: v
            for k, v in concept.items()
            if k not in _SUMMARY_ONLY_CONCEPT_KEYS
        }
        c2.setdefault("columns", [])
        c2.setdefault("matched_anchor_ids", [])
        raw_unmatched = c2.get("unmatched_columns")
        if isinstance(raw_unmatched, Sequence) and not isinstance(
            raw_unmatched, (str, bytes)
        ):
            restored_cols: list[Any] = []
            for col in raw_unmatched:
                if not isinstance(col, Mapping):
                    restored_cols.append(col)
                    continue
                u2 = dict(col)
                u2.setdefault("resolved_by", default_resolved_by)
                if (
                    "unmatched_reason" not in u2
                    and u2.get("resolved_by") == default_resolved_by
                ):
                    u2["unmatched_reason"] = default_reason
                u2.setdefault("source_positions", [])
                u2.setdefault("competing_set_ids", [])
                u2.setdefault("competing_choices", [])
                u2.setdefault("decided_by_equal_confidence", False)
                u2.setdefault("set_id", None)
                u2.setdefault("proto_segment", None)
                restored_cols.append(u2)
            c2["unmatched_columns"] = restored_cols
        rehydrated_concepts.append(c2)
    out["concepts"] = rehydrated_concepts
    return out


class TestProtoAssemblyPreview(TestProtoAssemblyResult):
    """Model-facing `detail='summary'` preview view over a full `TestProtoAssemblyResult`.

    Only serialized output is slimmed via `model_facing_assembly_summary`; all
    Python attributes and the full object stored in `context.assembly_validations`
    remain untouched.
    """

    @model_serializer(mode="wrap")
    def _omit_absent_extensions(self, handler: Any) -> Any:
        data = handler(self)
        if isinstance(data, dict):
            if data.get("assembly_provenance") is None:
                data.pop("assembly_provenance", None)
            if data.get("split_cognate_concepts") is None:
                data.pop("split_cognate_concepts", None)
            if data.get("split_cognate_concept_count") is None:
                data.pop("split_cognate_concept_count", None)
            if data.get("conditioned_claim_diagnostics") is None:
                data.pop("conditioned_claim_diagnostics", None)
            if not data.get("active_phoneme_classes"):
                data.pop("active_phoneme_classes", None)
            if not data.get("phoneme_class_warnings"):
                data.pop("phoneme_class_warnings", None)
            return model_facing_assembly_summary(data)
        return data


def _concept_delta_signature(concept: Mapping[str, Any]) -> str:
    """Stable signature capturing a concept's assembled forms and active residuals."""
    key_payload = {
        "candidates": concept.get("candidates") or (),
        "proto_forms": concept.get("proto_forms") or (),
        "unmatched_columns": concept.get("unmatched_columns") or (),
        "single_witness_unmatched_columns": concept.get("single_witness_unmatched_columns") or (),
        "single_witness_emitted_columns": concept.get("single_witness_emitted_columns") or (),
        "unaccounted_column_count": concept.get("unaccounted_column_count"),
        "ambiguous_column_count": concept.get("ambiguous_column_count"),
    }
    return json.dumps(key_payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _concept_has_active_residual(concept: Mapping[str, Any]) -> bool:
    if concept.get("unmatched_columns"):
        return True
    if concept.get("single_witness_unmatched_columns"):
        return True
    unaccounted = concept.get("unaccounted_column_count")
    if isinstance(unaccounted, int) and unaccounted > 0:
        return True
    ambiguous = concept.get("ambiguous_column_count")
    if isinstance(ambiguous, int) and ambiguous > 0:
        return True
    return False


def model_facing_assembly_delta(
    data: dict[str, Any],
    *,
    base_data: Mapping[str, Any] | None = None,
    base_hypothesis_id: str | None = None,
) -> dict[str, Any]:
    """Slim a `detail='delta_and_residuals'` preview to changed concepts, delta metrics, and active residuals."""
    out = model_facing_assembly_summary(data)
    all_concepts = list(out.get("concepts") or ())

    base_summary = (
        model_facing_assembly_summary(dict(base_data))
        if base_data is not None
        else None
    )
    base_by_concept: dict[str, str] = {}
    if base_summary is not None:
        for base_concept in base_summary.get("concepts") or ():
            if isinstance(base_concept, Mapping) and base_concept.get("concept_id"):
                cid = str(base_concept["concept_id"])
                base_by_concept[cid] = _concept_delta_signature(base_concept)

    changed_concept_ids: list[str] = []
    residual_concept_ids: list[str] = []
    filtered_concepts: list[Any] = []

    for concept in all_concepts:
        if not isinstance(concept, Mapping):
            filtered_concepts.append(concept)
            continue
        cid = str(concept.get("concept_id") or "")
        sig = _concept_delta_signature(concept)
        is_changed = base_summary is not None and base_by_concept.get(cid) != sig
        is_residual = _concept_has_active_residual(concept)
        if is_changed:
            changed_concept_ids.append(cid)
        if is_residual:
            residual_concept_ids.append(cid)
        if is_changed or is_residual:
            filtered_concepts.append(concept)

    out["concepts"] = filtered_concepts
    delta_summary: dict[str, Any] = {
        "detail_mode": AssemblyDetail.DELTA_AND_RESIDUALS.value,
        "base_hypothesis_id": base_hypothesis_id,
        "total_assembled_concepts": len(all_concepts),
        "returned_concept_count": len(filtered_concepts),
        "unchanged_passing_omitted_count": max(0, len(all_concepts) - len(filtered_concepts)),
        "changed_concept_count": len(changed_concept_ids),
        "changed_concept_ids": changed_concept_ids,
        "residual_concept_count": len(residual_concept_ids),
        "residual_concept_ids": residual_concept_ids,
    }
    if base_data is not None:
        curr_rate = float(out.get("unaccounted_column_rate") or 0.0)
        base_rate = float(base_data.get("unaccounted_column_rate") or 0.0)
        curr_covered = len(out.get("covered_set_ids") or ())
        base_covered = len(base_data.get("covered_set_ids") or ())
        delta_summary["delta_unaccounted_column_rate"] = round(curr_rate - base_rate, 6)
        delta_summary["delta_covered_set_count"] = curr_covered - base_covered
        delta_summary["commit_ready_changed"] = bool(out.get("commit_ready")) != bool(
            base_data.get("commit_ready")
        )
    out["delta_summary"] = delta_summary
    return out


class TestProtoAssemblyDeltaPreview(TestProtoAssemblyPreview):
    """Model-facing `detail='delta_and_residuals'` preview view over a full `TestProtoAssemblyResult`."""

    _delta_base_data: Mapping[str, Any] | None = PrivateAttr(default=None)
    _delta_base_hypothesis_id: str | None = PrivateAttr(default=None)

    @model_serializer(mode="wrap")
    def _omit_absent_extensions(self, handler: Any) -> Any:
        data = handler(self)
        if isinstance(data, dict):
            if data.get("assembly_provenance") is None:
                data.pop("assembly_provenance", None)
            if data.get("split_cognate_concepts") is None:
                data.pop("split_cognate_concepts", None)
            if data.get("split_cognate_concept_count") is None:
                data.pop("split_cognate_concept_count", None)
            if data.get("conditioned_claim_diagnostics") is None:
                data.pop("conditioned_claim_diagnostics", None)
            if not data.get("active_phoneme_classes"):
                data.pop("active_phoneme_classes", None)
            if not data.get("phoneme_class_warnings"):
                data.pop("phoneme_class_warnings", None)
            return model_facing_assembly_delta(
                data,
                base_data=self._delta_base_data,
                base_hypothesis_id=self._delta_base_hypothesis_id,
            )
        return data


class RealignArgs(WorkbenchModel):
    """Re-lay the aligner's columns for concepts it got wrong.

    For the case where SCA has misaligned a form — a compound against a simplex,
    two lexemes in one concept — and not a routine step. The default is to
    accept the aligner's output.
    """

    base_alignment_overlay_id: NonEmptyStr | None = Field(
        default=None,
        description=(
            "Optional earlier alignment_overlay_id from realign to stack these "
            "overrides on top of."
        ),
    )
    segmentation_overlay_id: NonEmptyStr | None = Field(
        default=None,
        description=(
            "Optional segmentation_overlay_id from segment_morphemes under "
            "which forms and units are read."
        ),
    )
    rationale: NonEmptyStr = Field(
        description=(
            "Required linguistic justification explaining why the aligner's "
            "columns are being overridden."
        ),
    )
    unit_orders: tuple[UnitOrderClaim, ...] = Field(
        default=(),
        description=(
            "Optional explicit morpheme/unit orderings matching the current "
            "evidence reading."
        ),
    )
    overrides: tuple[AlignmentOverride, ...] = Field(
        min_length=1,
        description=(
            "Non-empty list of per-concept (or per-unit) alignment overrides "
            "with rows in active child_node_ids order; (concept_id, unit_id) "
            "pairs must be unique."
        ),
    )

    @field_validator("overrides", mode="before")
    @classmethod
    def _normalize_null_analysis_ids(cls, value: Any) -> Any:
        if not isinstance(value, (list, tuple)):
            return value
        cleaned = []
        for item in value:
            if (
                isinstance(item, dict)
                and "analysis_ids" in item
                and item.get("analysis_ids") is None
            ):
                item = {**item, "analysis_ids": ()}
            cleaned.append(item)
        return tuple(cleaned)


class RealignResult(WorkbenchModel):
    count_semantics: str | None = None
    joined_source_column_delta: dict[str, int] = Field(default_factory=dict)
    alignment_overlay_id: NonEmptyStr
    joined_set_support_delta: dict[str, int] = Field(
        default_factory=dict,
        description=(
            "Per named joins_set_id, how much support it actually gained. The "
            "claim is verified: a realignment whose named set does not gain the "
            "columns claimed for it is refused."
        ),
    )
    invalidated_set_ids: tuple[NonEmptyStr, ...] = Field(
        default=(),
        description=(
            "Set IDs derived under the previous alignment overlay that no "
            "longer exist. A realignment changes which columns exist, so it "
            "changes what a set is; cite IDs from a survey taken under the new "
            "overlay."
        ),
    )
    override_concept_count: int = Field(default=0, ge=0)
    node_concept_count: int = Field(default=0, ge=0)
    new_set_override_count: int = Field(
        default=0,
        ge=0,
        description=(
            "Overrides that named no set to join. Legal — the first attestation "
            "of a real correspondence has to be expressible — and counted "
            "separately, because it is the mode that bypasses the join check."
        ),
    )
    advisory: NonEmptyStr
    """How much of this node now carries an override. Never a refusal.

    Modelled on `contrast_reduction`: this is legitimate, common, and worth your
    attention before you commit. A session realigning a large share of its
    concepts is fitting the evidence rather than reading it.
    """


class MorphemeSegmentation(WorkbenchModel):
    """Boundary-only segmentation edit for one form (add, move, or remove '+'/'-' boundaries while preserving every phonetic token identically in order)."""

    form_id: NonEmptyStr = Field(
        description="Exact form_id of the lexical form to re-segment (each form_id may appear at most once per call)."
    )
    segments: tuple[NonEmptyStr, ...] = Field(
        min_length=1,
        description=(
            "Full updated token sequence for the form; non-boundary phonetic "
            "tokens must match the base form identically in order, editing "
            "only '+' or '-' morphological boundaries."
        ),
    )
    analysis_claim: tuple[PieceAnalysisClaim, ...] | None = Field(
        default=None,
        description=(
            "Optional explicit cognate-unit analysis in surface order covering "
            "every position 0..len(segments)-1. Null preserves known analysis. "
            "To unify split cognate annotations on a form (keeping segments "
            "unchanged), supply BOTH unit_id='cog:<target>' and "
            "cognate_set_id='<target>'. This is a recorded model claim; "
            "cognacy is never inferred from spelling."
        ),
    )


class SegmentMorphemesArgs(WorkbenchModel):
    """Create a temporary boundary-only segmentation overlay over forms at this node."""

    base_overlay_id: NonEmptyStr | None = Field(
        default=None,
        description="Optional prior segmentation_overlay_id to build incrementally upon.",
    )
    rationale: NonEmptyStr = Field(
        description="Required linguistic justification for the proposed morpheme boundary edits."
    )
    segmentations: tuple[MorphemeSegmentation, ...] = Field(
        min_length=1,
        description=(
            "Non-empty list of MorphemeSegmentation edits (unique form_id per "
            "entry; only '+' and '-' boundaries may be added, moved, or removed)."
        ),
    )


class SegmentMorphemesResult(WorkbenchModel):
    segmentation_overlay_id: NonEmptyStr
    forms: tuple[LexicalForm, ...]
    rationale: NonEmptyStr


class ValidationKind(StrEnum):
    """Which kind of same-session call applied a committed rule to real forms.

    Recorded on the committed rule so a trajectory says what backed it. A
    cascade preview is not a weaker record than a standalone test: it applied
    the rule to the same forms *and* in its committed order.
    """

    SOUND_LAW = "test_sound_law"
    RULE_CASCADE = "test_rule_cascade"


class CommittedSoundRule(WorkbenchModel):
    """One validated child-to-parent sound rule in a rule-cascade commit."""
    rule_id: NonEmptyStr | None = Field(
        default=None,
        description=(
            "Optional stable label. When omitted, the harness deterministically "
            "derives one from the exact DSL and child scope."
        ),
    )
    source_child_ids: tuple[NonEmptyStr, ...] = Field(
        min_length=1,
        description=(
            "Active child node IDs this rule is applied to. Must equal the "
            "source_child_ids of the test_sound_law call that validated it."
        ),
    )
    rationale: NonEmptyStr | None = Field(
        default=None,
        description=(
            'Required on every rule when there is more than one; a single-rule commit may use summary.'
        ),
    )
    directionality_rationale: NonEmptyStr | None = Field(
        default=None,
        description=(
            'Required for mechanically detected deletion/merger. State proposed history, available evidence and uncertainty; unavailable outgroups are not a reason to invent evidence. The harness checks presence, not historical truth.'
        ),
    )
    dsl: NonEmptyStr = Field(
        description=(
            'Literal child-to-parent DSL tested under this scope/overlay. Equivalent parsed spelling is resolved mechanically.'
        ),
    )
    direction: Literal["child_to_parent"] = Field(
        default="child_to_parent",
        description=(
            "Fixed. Rules are operational child-to-parent transformations; the "
            "harness never inverts a conventional forward historical law."
        ),
    )
    confidence: float = Field(
        gt=0.0,
        le=1.0,
        description=(
            'Required explicit confidence in (0,1], used as a beam weight.'
        ),
    )
    validation_call_id: NonEmptyStr | None = Field(
        default=None,
        description=(
            'Optional exact same-session test_sound_law or test_rule_cascade validation; cascade_validation_call_id separately names the whole order. Omission resolves identical parsed DSL, scope and overlay; supply an ID when matching validations disagree on supporting forms.'
        ),
    )
    validation_kind: ValidationKind | None = Field(
        default=None,
        description=(
            'Harness-resolved validation kind; optional for old records and ignored on input.'
        ),
    )
    supporting_form_ids: tuple[NonEmptyStr, ...] = Field(
        default=(),
        description=(
            'Optional supported form subset; omission uses the resolved validation forms.'
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def supply_rule_id(cls, value):
        if isinstance(value, dict):
            value = dict(value)
            children = value.get("source_child_ids")
            if isinstance(children, list):
                children = tuple(children)
                value["source_child_ids"] = children
            supporting = value.get("supporting_form_ids")
            if isinstance(supporting, list):
                value["supporting_form_ids"] = tuple(supporting)
            dsl = value.get("dsl")
            if (
                not value.get("rule_id")
                and isinstance(dsl, str)
                and isinstance(children, tuple)
            ):
                value["rule_id"] = derive_rule_id(dsl, children)
        return value

    @model_validator(mode="after")
    def validate_references(self) -> CommittedSoundRule:
        if self.rule_id is None:
            raise ValueError("rule_id could not be derived without DSL and child scope")
        if len(set(self.source_child_ids)) != len(self.source_child_ids):
            raise ValueError("source_child_ids must be unique")
        if len(set(self.supporting_form_ids)) != len(self.supporting_form_ids):
            raise ValueError("supporting_form_ids must be unique")
        return self


class CommitReconstructionArgs(WorkbenchModel):
    """Commit the validated reconstruction hypothesis (inventory or ordered rules) for this node."""

    node_id: NonEmptyStr = Field(
        description=(
            "The node_id of the node being reconstructed, exactly as given in "
            "the prompt payload."
        ),
    )
    summary: NonEmptyStr = Field(
        description=(
            "A concise statement of the reconstruction and the evidence "
            "supporting it."
        ),
    )
    segmentation_overlay_id: NonEmptyStr | None = Field(
        default=None,
        description=(
            "Exact segmentation overlay used by this hypothesis; omit if none "
            "(or when committing via a stored hypothesis_id handle)."
        ),
    )
    cascade_validation_call_id: NonEmptyStr | None = Field(
        default=None,
        description=(
            'Optional whole-order test_rule_cascade ID, never a single test_sound_law ID. Parsed rules, order, scope and overlay must match.'
        ),
    )
    rules: tuple[CommittedSoundRule, ...] = Field(
        default=(),
        description=(
            'Ordered validated rules; mutually exclusive with inventory. Omit both or use [] for explicit identity.'
        ),
    )
    inventory: ProtoInventorySpec | None = Field(
        default=None,
        description=(
            'Full proto-inventory exactly as previewed; mutually exclusive with nonempty rules.'
        ),
    )
    anomalies: tuple[AnomalyReport, ...] = Field(
        description=(
            "Every unresolved irregularity, each naming a form_id or "
            "concept_id. Use an empty list when none remain."
        ),
    )

    @model_validator(mode="after")
    def validate_unique_rule_ids(self) -> CommitReconstructionArgs:
        ids = [rule.rule_id for rule in self.rules]
        if len(ids) != len(set(ids)):
            raise ValueError("committed rule IDs must be unique")
        if self.rules and self.inventory is not None:
            raise ValueError(
                "a commit carries either 'rules' or 'inventory', never both: "
                "they are two protocols for the same claim and the harness "
                "cannot tell which one you meant"
            )
        if self.inventory is not None and self.cascade_validation_call_id is not None:
            raise ValueError(
                "cascade_validation_call_id has no meaning for an inventory "
                "commit: correspondence sets are independent and there is no "
                "order to preview"
            )
        return self


class CommittedReconstruction(WorkbenchModel):
    commit_shape: Literal["rules"] = "rules"
    """Which protocol this commit was made under.

    Defaulted, so every record written before the per-set protocol existed reads
    as what it is. It is what lets a reader of a mixed archive branch without
    probing which request shape is present.
    """
    request: CommitReconstructionArgs
    parsed_rules: tuple[ReconstructionRule, ...]

    @property
    def identity_reconstruction(self) -> bool:
        return not self.parsed_rules

    @property
    def anomalies(self) -> tuple[AnomalyReport, ...]:
        return self.request.anomalies


CommittedHypothesis = CommittedReconstruction | CommittedProtoInventory
"""What a node committed, under either protocol.

A plain union rather than a tagged one, deliberately. A discriminated union
requires its tag in the input, and every 2.0 record on disk was written before
`commit_shape` existed — tagging would make the whole existing archive
unloadable to buy a dispatch the two shapes' disjoint required fields already
give unambiguously. `CommittedReconstruction` is first so an old record matches
first.
"""


class CommitReconstructionResult(WorkbenchModel):
    status: Literal["committed"] = "committed"
    reconstruction: CommittedHypothesis
    # The session's last observation should be what its hypothesis actually
    # produced, not just that the commit parsed. Defaulted for older records.
    convergence: ChildConvergenceSummary | None = None
    """Did the children agree, under a committed cascade?

    `None` on an inventory commit, and not because it was not computed: one
    candidate tuple assembles into exactly one parent form, so branch divergence
    about the parent is structurally impossible and the measure has no subject.
    `assembly` carries what replaced it.
    """
    contrast_reductions: tuple[ContrastReductionReport, ...] = ()
    """What this commit gave up, and how much of the tree still shows it."""
    held_out: HeldOutEvaluation | None = None
    """The committed cascade on the concepts the node held out."""
    assembly: TestProtoAssemblyResult | None = None
    """What the committed inventory assembles, over every concept at this node.

    Recomputed from the commit rather than lifted out of the preview: a preview
    may have been scoped to a subset of concepts, and the last thing a session
    sees should be what its hypothesis produced over the whole node.
    """
    held_out_unaccounted_column_rate: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description=(
            "The committed inventory on the concepts this node withheld: the "
            "share of *their* columns no committed set explains. Reported, "
            "never enforced — an inventory fitted to five concepts is meant to "
            "look poor here, not to be forbidden."
        ),
    )


class NodeLexiconSummary(WorkbenchModel):
    node_id: NonEmptyStr
    name: NonEmptyStr
    form_count: int = Field(ge=0)
    concept_count: int = Field(ge=0)


class ConceptHoldout(WorkbenchModel):
    """This node's concepts, split once and reproducibly.

    Shown rather than hidden. The split is a discipline device, not an
    adversarial test set: inspecting a held-out concept is comparative work, not
    cheating, and a split the session could not see would only produce a number
    it could not act on. What it buys is that every rule report carries a second
    column measured somewhere the rule was not fitted."""

    development_concept_ids: tuple[NonEmptyStr, ...] = ()
    held_out_concept_ids: tuple[NonEmptyStr, ...] = ()
    held_out_share: float = Field(default=0.0, ge=0.0, lt=1.0)


class NodePromptPayload(WorkbenchModel):
    node_id: NonEmptyStr
    active_children: tuple[NodeLexiconSummary, ...] = Field(min_length=2)
    anchor_policy: AnchorPolicy = AnchorPolicy.ADVISORY
    anchors: tuple[LexicalForm, ...] = ()
    # Both defaulted so payloads stored in trajectories written before they
    # existed stay loadable.
    concept_holdout: ConceptHoldout | None = None
    concept_ids_omitted: bool = Field(
        default=False,
        description=(
            "True when large concept ID lists were omitted from concept_holdout "
            "to keep Turn-1 prompts compact; use list_concepts to inspect them."
        ),
    )
    concept_ids_note: str | None = Field(
        default=None,
        description=(
            "Optional guidance note emitted when concept_ids_omitted is true."
        ),
    )
    commit_requirements: tuple[NonEmptyStr, ...] = Field(
        default=(),
        description=(
            "Requirements the harness enforces at commit time, stated before "
            "the session starts rather than discovered through a rejection."
        ),
    )
    phoneme_class_mode: Literal["off", "model", "file"] | None = Field(
        default=None,
        description=(
            "Active phoneme-class mode for this run ('model' or 'file' when "
            "enabled; omitted when 'off' or unset)."
        ),
    )
    phoneme_classes: tuple[PhonemeClassDefinition, ...] | None = Field(
        default=None,
        description=(
            "Read-only node-active phoneme/grapheme class definitions loaded "
            "from --phoneme-classes-file (populated in file mode; omitted otherwise)."
        ),
    )

    @model_serializer(mode="wrap")
    def _omit_absent_phoneme_classes(self, handler: Any) -> Any:
        data = handler(self)
        if isinstance(data, dict):
            if not data.get("phoneme_classes"):
                data.pop("phoneme_classes", None)
            if data.get("phoneme_class_mode") in (None, "off"):
                data.pop("phoneme_class_mode", None)
            if not data.get("concept_ids_omitted"):
                data.pop("concept_ids_omitted", None)
            if data.get("concept_ids_note") is None:
                data.pop("concept_ids_note", None)
        return data


COMMIT_REQUIREMENT_NOTES: tuple[str, ...] = (
    "Commit inventory or rules. Literal rules can emit new tokens/sequences; empty targets are forbidden. Operational inverse rewrites do not establish forward historical change.",
    "Proto values/nulls and confidence are explicit. Full commitments retain every reflex position and exact harness support; compact choices resolve only harness-owned data. Pattern collections need explicit shared member selection.",
    "Preview exact values, confidence, explanations, conditioning, residue, restorations, orders and overlays. Executable and commit-ready differ; complete missing explanations in a new preview. Handles, when offered, are immutable and session-local.",
    "Multiple expanded sets/rules need individual rationale. Deletions and actual differing-reflex reductions need directionality_rationale. Explain available evidence and uncertainty; the harness records reasoning without grading historical truth.",
    "Each rule needs exact same-session DSL/scope/overlay validation. Empty identity hypotheses and qualified sparse choices are allowed. Use scoped polarize when outgroups are available and informative; gaps or singleton scope alone do not establish innovation.",
    "Final summary and anomalies are required. Reported residue, ambiguity and visible held-out diagnostics do not force a claim or constitute unseen-word evaluation.",
)
"""Compact node checklist; schema details and workflow live in their own surfaces."""
