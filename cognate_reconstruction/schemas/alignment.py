"""LingPy-independent alignment and correspondence schemas."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import Field, PrivateAttr, model_serializer, model_validator

from cognate_reconstruction.schemas.common import NonEmptyStr, WorkbenchModel
from cognate_reconstruction.schemas.evidence import EvidenceColumn
from cognate_reconstruction.schemas.lexicon import (
    CognateMembershipInterpretation,
    CognateMembershipScope,
)

MAX_CORRESPONDENCE_EXAMPLES = 3
"""Example references one compact correspondence record carries.

Small on purpose. An example is a pointer for a follow-up call, not the
evidence: the count says how often the correspondence recurs, and the aligned
material it points into is already present once at the top of the payload.
"""

GAP_SEGMENT_TOKENS: frozenset[str] = frozenset({"Ø", "∅"})
"""Spellings a caller may use to mean "the gap" when filtering segments.

An alignment gap is `None` in these models, which no tool argument can express.
These are the same two characters the sound-law DSL accepts for deletion, so a
model that knows the DSL already knows how to ask for a gap.
"""


class CorrespondenceDetail(StrEnum):
    """How much of the aligner's working trace a correspondence view carries."""

    SUMMARY = "summary"
    FULL = "full"


class AlignmentMember(WorkbenchModel):
    analysis_id: NonEmptyStr | None = None
    form_id: NonEmptyStr
    variety_id: NonEmptyStr
    concept_id: NonEmptyStr
    cognate_set_id: NonEmptyStr | None = None
    membership_id: NonEmptyStr | None = None
    membership_scope: CognateMembershipScope | None = None
    membership_interpretation: CognateMembershipInterpretation | None = None
    source_segment_indices: tuple[int, ...] = ()
    source_slice_unit: Literal["segment", "morpheme"] | None = None
    aligned_segments: tuple[str | None, ...]
    is_anchor: bool = False
    beam_rank: int | None = Field(
        default=None,
        ge=1,
        description="1-indexed rank in a reconstructed child beam (omitted for observed leaves).",
    )

    @model_serializer(mode="wrap")
    def _omit_absent_beam_rank(self, handler: Any) -> Any:
        data = handler(self)
        if isinstance(data, dict) and data.get("beam_rank") is None:
            data.pop("beam_rank", None)
        return data

    @model_validator(mode="after")
    def validate_membership_metadata(self) -> AlignmentMember:
        details_present = (
            self.membership_scope is not None
            or self.membership_interpretation is not None
            or bool(self.source_segment_indices)
            or self.source_slice_unit is not None
        )
        if details_present != (self.membership_id is not None):
            raise ValueError(
                "alignment membership metadata requires a membership ID"
            )
        return self


class AlignmentResult(WorkbenchModel):
    evidence_columns: tuple[EvidenceColumn, ...] = ()
    alignment_id: NonEmptyStr
    concept_id: NonEmptyStr
    members: tuple[AlignmentMember, ...] = Field(min_length=2)
    cognate_set_id: NonEmptyStr | None = None
    alignment_score: float | None = None
    method: Literal["sca", "feature_msa", "syllable_tier"] = "sca"
    mode: Literal["global", "local", "overlap", "dialign"] = "global"

    @model_validator(mode="after")
    def validate_width(self) -> AlignmentResult:
        widths = {len(member.aligned_segments) for member in self.members}
        if len(widths) != 1:
            raise ValueError("all alignment members must have equal width")
        if self.evidence_columns and len(self.evidence_columns) != next(iter(widths)):
            raise ValueError("evidence columns must cover the alignment width")
        return self


class CorrespondenceObservation(WorkbenchModel):
    alignment_id: NonEmptyStr
    column_index: int = Field(ge=0)
    left_segment: str | None
    right_segment: str | None
    left_context: tuple[str | None, str | None]
    right_context: tuple[str | None, str | None]
    anchor_supported: bool = False


class CorrespondenceExample(WorkbenchModel):
    """A resolvable pointer to one aligned column.

    `alignment_id` names an entry of the `MultipleAlignmentMap.alignments` that
    carries this record and `column_index` a column inside it, so a compact
    summary can cite its evidence without copying it. The full
    `CorrespondenceObservation` is derivable from the pair.
    """

    alignment_id: NonEmptyStr
    column_index: int = Field(ge=0)


class CorrespondenceSummary(WorkbenchModel):
    """How often one segment pair corresponds, with an optional trace.

    `count` is always the true number of aligned column occurrences.
    The two example fields are *samples* and may be shorter than `count` or
    empty; neither is named `observations` precisely because neither is
    required to be complete:

    - `example_observations` carries whole occurrences with their contexts, and
      is populated only for `CorrespondenceDetail.FULL`;
    - `example_columns` carries bounded references into the enclosing map's
      alignments, and is the compact rendering.
    """

    left_segment: str | None
    right_segment: str | None
    count: int = Field(ge=1)
    anchor_count: int = Field(ge=0)
    example_observations: tuple[CorrespondenceObservation, ...] = ()
    example_columns: tuple[CorrespondenceExample, ...] = ()

    @model_validator(mode="after")
    def validate_counts(self) -> CorrespondenceSummary:
        if self.anchor_count > self.count:
            raise ValueError(
                "anchor-supported occurrences cannot exceed the total count"
            )
        if len(self.example_observations) > self.count:
            raise ValueError(
                "sampled observations cannot exceed the occurrence count"
            )
        if len(self.example_columns) > self.count:
            raise ValueError("sampled columns cannot exceed the occurrence count")
        return self


class CorrespondenceMap(WorkbenchModel):
    """One pairwise view over alignments held elsewhere.

    The n-way alignments belong to the enclosing `MultipleAlignmentMap` and are
    serialized once there. This map references the ones it covers by ID: with N
    nodes there are N·(N−1)/2 of these, and embedding a copy of the alignments
    in each is what made a ten-language alignment call larger than most context
    windows.
    """

    left_variety_id: NonEmptyStr
    right_variety_id: NonEmptyStr
    alignment_ids: tuple[NonEmptyStr, ...] = ()
    correspondences: tuple[CorrespondenceSummary, ...]


class MultipleAlignmentMap(WorkbenchModel):
    """N-way alignment plus derived pairwise correspondence views."""

    evidence_revision: NonEmptyStr | None = None

    variety_ids: tuple[NonEmptyStr, ...] = Field(min_length=2)
    alignments: tuple[AlignmentResult, ...]
    pairwise_correspondences: tuple[CorrespondenceMap, ...]
    detail: CorrespondenceDetail = CorrespondenceDetail.FULL
    _id_revision_tag: str = PrivateAttr(default="")
    _id_base_revision_tag: str | None = PrivateAttr(default=None)
    _canonical_unit_set_ids: dict[tuple[tuple[str, ...], str], dict[tuple[tuple[str | None, ...], str | None], str]] = PrivateAttr(default_factory=dict)
    _canonical_pattern_ids: dict[tuple[tuple[str, ...], str], dict[tuple[tuple[str | None, ...], str], str]] = PrivateAttr(default_factory=dict)
    _concept_revisions: dict[str, str] = PrivateAttr(default_factory=dict)
    _contract_version: str = PrivateAttr(default="units-v2")

    @property
    def concept_revisions(self) -> dict[str, str]:
        """Per-concept Merkle revisions populated under ``units-v3``."""
        return dict(self._concept_revisions)

    @property
    def contract_version(self) -> str:
        """Evidence contract version (``units-v2`` default or ``units-v3``)."""
        return self._contract_version

    @model_validator(mode="after")
    def validate_varieties(self) -> MultipleAlignmentMap:
        if len(set(self.variety_ids)) != len(self.variety_ids):
            raise ValueError("multiple-alignment variety IDs must be unique")
        return self

    @model_validator(mode="after")
    def validate_references(self) -> MultipleAlignmentMap:
        """Keep every ID in a pairwise view resolvable against `alignments`.

        Pairwise maps stopped carrying their own copy of the alignments, so a
        dangling ID would leave a reader with a reference and nothing to resolve
        it against. Checking it here is what makes the reference honest.
        """
        known = {alignment.alignment_id for alignment in self.alignments}
        for correspondence_map in self.pairwise_correspondences:
            referenced = set(correspondence_map.alignment_ids)
            for summary in correspondence_map.correspondences:
                referenced.update(
                    example.alignment_id for example in summary.example_columns
                )
                referenced.update(
                    observation.alignment_id
                    for observation in summary.example_observations
                )
            if unknown := sorted(referenced - known):
                raise ValueError(
                    "pairwise correspondences reference unknown alignment IDs: "
                    f"{unknown}"
                )
        return self


class CorrespondenceSet(WorkbenchModel):
    """One correspondence set: aligned segments across every selected node.

    This is the object the comparative method operates on. `segments` is
    positional against the `node_ids` of the inventory carrying it, with `None`
    for a gap, and `support` counts the aligned columns showing exactly this
    n-tuple.

    Examples are concept IDs rather than form IDs because a concept ID is the
    handle every other evidence tool accepts: the follow-up call from a row of
    this inventory is `get_alignments` or `search_forms` over those concepts.
    """

    count_semantics: NonEmptyStr | None = None
    etymon_count: int | None = Field(default=None, ge=0)
    unresolved_unit_count: int | None = Field(default=None, ge=0)
    source_column_count: int | None = Field(default=None, ge=1)
    occurrence_count: int | None = Field(default=None, ge=1)
    # Only recurrence rows carry members; these are descriptive, not cognacy.
    member_set_ids: tuple[NonEmptyStr, ...] = ()
    left_context_tokens: tuple[str, ...] = ()
    right_context_tokens: tuple[str, ...] = ()
    scope_id: NonEmptyStr | None = None
    example_column_ids: tuple[NonEmptyStr, ...] = ()

    set_id: NonEmptyStr | Literal[""] = ""
    """This set's deterministic ID, or "" when nobody derived one.

    Defaulted and additive: `tools/correspondence_inventory.py` and every other
    caller predating the proto-inventory protocol build sets without it, and
    records written before it existed still load. A commitment cites this ID and
    the harness re-derives the set from the node's own forms to check the
    citation, so an empty one is a set nothing can commit against rather than a
    set with an unknown name. See `schemas/inventory.py::derive_set_id`.
    """
    segments: tuple[str | None, ...] = Field(min_length=2)
    support: int = Field(ge=1)
    top1_support: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Count of supplied etyma plus unresolved units attested in at least "
            "one alignment tuple where every participating reconstructed child "
            "uses its rank-1 candidate (observed leaves are always top-1 eligible)."
        ),
    )
    concept_count: int = Field(ge=1)
    example_concept_ids: tuple[NonEmptyStr, ...] = ()

    @model_serializer(mode="wrap")
    def _omit_absent_top1_support(self, handler: Any) -> Any:
        data = handler(self)
        if isinstance(data, dict) and data.get("top1_support") is None:
            data.pop("top1_support", None)
        return data

    @model_validator(mode="after")
    def validate_support(self) -> CorrespondenceSet:
        if self.top1_support is not None and self.top1_support > self.support:
            raise ValueError("top1_support cannot exceed support")
        if self.count_semantics is not None:
            if self.etymon_count is None or self.unresolved_unit_count is None or self.support != self.etymon_count + self.unresolved_unit_count:
                raise ValueError("unit support must equal supplied etyma plus unresolved concept/unit opportunities")
            if self.occurrence_count is None or self.source_column_count is None or self.source_column_count > self.occurrence_count:
                raise ValueError("source columns must not exceed alternative-dependent occurrences")
        if self.count_semantics is None and self.concept_count > self.support:
            raise ValueError(
                "a correspondence set cannot occur in more concepts than columns"
            )
        if len(self.example_concept_ids) > self.concept_count:
            raise ValueError(
                "sampled concept IDs cannot exceed the concept count"
            )
        return self


class ComplementaryCandidate(WorkbenchModel):
    """Two sets whose occurrences never share an environment. A report.

    The harness reports the pair and never proposes the collapse: deciding that
    two correspondences are one phoneme with a conditioned split is
    phonemicising, which is the model's job. The asymmetry is the same one that
    governs `polarize` — retrieve the distribution, never name the value.

    It fires on correct runs constantly. Two sets in complementary distribution
    are frequently just two phonemes, so this is printed and never counted.
    """

    set_ids: tuple[NonEmptyStr, NonEmptyStr]
    distinguishing_node_ids: tuple[NonEmptyStr, ...] = ()
    """Nodes whose reflex differs between the two sets."""
    shared_environment_count: Literal[0] = 0

    left_context_tokens: tuple[tuple[str, ...], tuple[str, ...]] = ((), ())
    right_context_tokens: tuple[tuple[str, ...], tuple[str, ...]] = ((), ())
    """Distinct tokens observed adjacent to each set's occurrences.

    Sorted, and positional against `set_ids`. A word edge is reported as `#`,
    which cannot collide with a segment because `rules/parser.py::_tokens`
    refuses `#` inside a segment expression.

    Without these the report states a conclusion — "these two are in
    complementary distribution" — while withholding the evidence for it, and a
    model would have to go pull alignments to find out what distinguishes them
    before it could write the `conditioning`. This is retrieval, not phonology:
    the tokens are present in this node's own data, no feature table is
    imported, no natural class is named, and nothing is ranked. A reader may see
    `("e", "i")` as "front vowels"; the harness must not, and does not say so.

    Adjacency here is the definition in `alignment/environments.py`, which is
    the same one `non-complementary-split` rejects under and the same one the
    assembler resolves a conditioned column with. That is deliberate: a model
    handed these tokens must not then be refused for using them.
    """

    @model_validator(mode="after")
    def validate_pair(self) -> ComplementaryCandidate:
        if self.set_ids[0] == self.set_ids[1]:
            raise ValueError("a complementary candidate needs two distinct sets")
        return self


class ContextAssociationQuery(WorkbenchModel):
    """Compact survey pointer that retrieves both patterns in one call."""

    reading: Literal["recurrence", "legacy"] = "recurrence"
    segment: NonEmptyStr
    segment_node_id: NonEmptyStr
    node_ids: tuple[NonEmptyStr, ...] | None = None
    segmentation_overlay_id: str | None = None
    alignment_overlay_id: str | None = None
    min_support: int | None = Field(default=None, ge=1)
    limit: int | None = Field(default=None, ge=1)

    @model_serializer(mode="wrap")
    def _omit_absent_filters(self, handler: Any) -> Any:
        data = handler(self)
        if isinstance(data, dict):
            for key in (
                "node_ids",
                "segmentation_overlay_id",
                "alignment_overlay_id",
                "min_support",
                "limit",
            ):
                if data.get(key) is None:
                    data.pop(key, None)
        return data


class NeighborTupleCount(WorkbenchModel):
    """Aligned per-daughter neighbor tuple count for one pattern in a ContextAssociationPair."""

    set_id: NonEmptyStr = Field(
        description=(
            "Pattern or correspondence set ID (from ContextAssociationPair.set_ids) "
            "where this aligned per-daughter neighbor tuple occurs."
        )
    )
    neighbors: tuple[str | None, ...] = Field(
        description=(
            "Aligned immediate non-gap neighbor token on `side` for each active "
            "child in `columns` order ('#' at word edge, null if child form is "
            "absent or has no segment there)."
        )
    )
    count: int = Field(
        ge=1,
        description=(
            "Number of independent support units (etyma or cognate units) of "
            "`set_id` exhibiting this neighbor tuple."
        ),
    )


class ContextAssociationPair(WorkbenchModel):
    """Two recurrence patterns with a shared reflex whose flanking-token or class counts differ."""

    set_ids: tuple[NonEmptyStr, NonEmptyStr]
    segments: tuple[tuple[str | None, ...], tuple[str | None, ...]]
    supports: tuple[int, int]
    side: Literal["left", "right"]
    token: NonEmptyStr = Field(
        description=(
            "Winning flanking context label: a literal surface neighbor token "
            "(e.g. 'i', '#') when `context_kind == 'token'`, or a '$CLASS_ID' "
            "natural-class reference (e.g. '$STOP') when `context_kind == 'class'`."
        ),
    )
    context_kind: Literal["token", "class"] = Field(
        default="token",
        description=(
            "Whether `token` names a single surface neighbor token ('token') "
            "or a natural class ('$CLASS_ID', 'class')."
        ),
    )
    context_class_members: tuple[NonEmptyStr, ...] | None = Field(
        default=None,
        description=(
            "Sorted distinct neighbor tokens attested in this pair that matched "
            "the winning natural class when `context_kind == 'class'`; omitted "
            "when `context_kind == 'token'`."
        ),
    )
    with_token: tuple[int, int]
    tested_token_count: int = Field(ge=1)
    query: ContextAssociationQuery | None = None
    contributing_node_ids: tuple[NonEmptyStr, ...] = Field(
        default=(),
        description=(
            "Active child node_ids in `columns` order that actually carry "
            "`token` (or a member of `context_class_members` when "
            "`context_kind == 'class'`) on `side` in at least one occurrence "
            "of `set_ids`."
        ),
    )
    top_neighbor_tuples: tuple[NeighborTupleCount, ...] = Field(
        default=(),
        description=(
            "Top aligned per-daughter neighbor tuples on `side` for each "
            "pattern in `set_ids` (up to 5 per pattern, sorted by descending "
            "support unit count)."
        ),
    )

    @model_serializer(mode="wrap")
    def _omit_absent_class_members(self, handler: Any) -> Any:
        data = handler(self)
        if isinstance(data, dict) and data.get("context_class_members") is None:
            data.pop("context_class_members", None)
        return data

    @model_validator(mode="after")
    def validate_pair(self) -> ContextAssociationPair:
        if self.set_ids[0] == self.set_ids[1]:
            raise ValueError("a context association pair needs two distinct sets")
        if any(support < 1 for support in self.supports):
            raise ValueError("context association supports must be positive")
        for count, support in zip(self.with_token, self.supports, strict=True):
            if count < 0 or count > support:
                raise ValueError(
                    "with_token counts must fall within [0, support] for each pattern"
                )
        if self.context_kind == "class":
            if not self.token.startswith("$") or len(self.token) < 2:
                raise ValueError(
                    "context_kind='class' requires token to start with '$' (e.g. '$STOP')"
                )
            if not self.context_class_members:
                raise ValueError(
                    "context_kind='class' requires non-empty context_class_members"
                )
        elif self.context_class_members is not None:
            raise ValueError(
                "context_class_members is only valid when context_kind == 'class'"
            )
        for item in self.top_neighbor_tuples:
            if item.set_id not in self.set_ids:
                raise ValueError(
                    f"top_neighbor_tuples set_id {item.set_id!r} must be one of {self.set_ids}"
                )
        return self


class CorrespondenceInventory(WorkbenchModel):
    """Every correspondence set over one evidence selection, by support.

    The complete deterministic aggregate, ordered by descending support. It is
    the whole inventory rather than a page: callers that answer a model bound
    their own output, and the counts here are what tell a reader that a page has
    a tail behind it.
    """

    node_ids: tuple[NonEmptyStr, ...] = Field(min_length=2)
    alignment_count: int = Field(ge=0)
    sets: tuple[CorrespondenceSet, ...] = ()
    recurrence_patterns: tuple[CorrespondenceSet, ...] = ()

    @model_validator(mode="after")
    def validate_inventory(self) -> CorrespondenceInventory:
        if len(set(self.node_ids)) != len(self.node_ids):
            raise ValueError("inventory node IDs must be unique")
        width = len(self.node_ids)
        for item in self.sets:
            if len(item.segments) != width:
                raise ValueError(
                    "every correspondence set must have one segment per node"
                )
        for item in self.recurrence_patterns:
            if len(item.segments) != width:
                raise ValueError(
                    "every recurrence pattern must have one segment per node"
                )
        return self
