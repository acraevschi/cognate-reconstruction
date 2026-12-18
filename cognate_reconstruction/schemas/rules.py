"""Sound-law AST, application diff, and anomaly schemas."""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from typing import Any, Literal

from pydantic import (
    Field,
    SerializationInfo,
    ValidationInfo,
    computed_field,
    field_serializer,
    field_validator,
    model_serializer,
    model_validator,
)

from cognate_reconstruction.schemas.common import (
    MORPHOLOGICAL_BOUNDARY_TOKENS,
    NonEmptyStr,
    WorkbenchModel,
    sorted_token_set,
)


_FORBIDDEN_SEGMENT_DSL_CHARS: frozenset[str] = frozenset("#_>/{},!$")
_FORBIDDEN_CONTEXT_DSL_CHARS: frozenset[str] = frozenset(">{},!$")
_GAP_SEGMENT_TOKENS: frozenset[str] = frozenset({"Ø", "∅"})


def _slots_agree(from_tokens: object, from_slots: object) -> bool:
    if not isinstance(from_tokens, tuple) or not isinstance(from_slots, tuple):
        return False
    if len(from_tokens) != len(from_slots):
        return False
    for tok_slot, raw_slot in zip(from_tokens, from_slots, strict=True):
        if not isinstance(tok_slot, tuple) or not isinstance(raw_slot, tuple):
            return False
        if not all(isinstance(t, str) for t in tok_slot) or not all(
            isinstance(t, str) for t in raw_slot
        ):
            return False
        canon_tok = tuple(sorted(dict.fromkeys(t.strip() for t in tok_slot)))
        canon_slot = tuple(sorted(dict.fromkeys(t.strip() for t in raw_slot)))
        if canon_tok != canon_slot:
            return False
    return True


def _format_context_slots(expr: ContextExpression | None) -> str:
    if expr is None:
        return ""
    return " ".join(
        slot[0] if len(slot) == 1 else "{" + ", ".join(slot) + "}"
        for slot in expr.slots
    )


class SegmentExpression(WorkbenchModel):
    """Literal token expression with explicit structural-boundary vocabulary."""

    tokens: tuple[NonEmptyStr, ...] = Field(
        description=(
            "Ordered literal segment tokens (non-empty in RuleEnvironment and rule "
            "targets, without '#'; empty only for Ø rule replacements). Represent "
            "word edges via RuleEnvironment.word_initial/word_final, never '#'."
        ),
    )
    morphological_boundary_tokens: frozenset[str] = Field(
        default=MORPHOLOGICAL_BOUNDARY_TOKENS,
        description="Allowed morphological boundary symbols in this expression; only '+' and '-' are supported.",
    )

    @field_serializer("morphological_boundary_tokens", when_used="json")
    def serialize_boundary_tokens(self, value: frozenset[str]) -> list[str]:
        return sorted_token_set(value)

    @field_validator("tokens", mode="after")
    @classmethod
    def _validate_literal_tokens(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        for token in value:
            if any(ch.isspace() for ch in token):
                raise ValueError(
                    f"whitespace is not allowed inside segment expression token {token!r}"
                )
            if token in _GAP_SEGMENT_TOKENS:
                raise ValueError(
                    f"gap marker {token!r} is not allowed in SegmentExpression.tokens; "
                    "use empty tokens=() for deletion replacements"
                )
            bad = sorted({ch for ch in token if ch in _FORBIDDEN_SEGMENT_DSL_CHARS})
            if bad:
                raise ValueError(
                    f"segment expression token {token!r} contains reserved DSL "
                    f"character(s) {bad}"
                )
        return value

    @model_validator(mode="after")
    def validate_boundary_vocabulary(self) -> SegmentExpression:
        if self.morphological_boundary_tokens - MORPHOLOGICAL_BOUNDARY_TOKENS:
            raise ValueError("only '+' and '-' are supported as morphological boundaries")
        return self


class ContextExpression(WorkbenchModel):
    """Canonical slot-based context expression for conditioning environments.

    Each position in ``slots`` is a non-empty, deterministically sorted,
    deduplicated disjunction of literal segment tokens (e.g. ``(("e", "i"),)``
    for ``{e, i}`` or ``(("i",),)`` for ``i``). Singleton sequences remain
    wire-compatible with the legacy ``{"tokens": [...]}`` representation.
    """

    slots: tuple[tuple[NonEmptyStr, ...], ...] = Field(
        min_length=1,
        description=(
            "Ordered context positions; each slot is a non-empty, sorted, "
            "deduplicated disjunction of literal segment tokens (without '#' or '_')."
        ),
    )
    morphological_boundary_tokens: frozenset[str] = Field(
        default=MORPHOLOGICAL_BOUNDARY_TOKENS,
        description="Allowed morphological boundary symbols in this expression; only '+' and '-' are supported.",
    )

    @property
    def tokens(self) -> tuple[NonEmptyStr, ...]:
        """Flat token projection when every slot is a singleton."""
        if all(len(slot) == 1 for slot in self.slots):
            return tuple(slot[0] for slot in self.slots)
        raise ValueError(
            "cannot project multi-token disjunction slot to flat .tokens; use .slots"
        )

    @model_validator(mode="before")
    @classmethod
    def _normalize_input(cls, value: object, info: ValidationInfo) -> object:
        if isinstance(value, ContextExpression):
            return value
        if isinstance(value, SegmentExpression):
            return {
                "slots": tuple((token,) for token in value.tokens),
                "morphological_boundary_tokens": value.morphological_boundary_tokens,
            }
        if not isinstance(value, Mapping):
            return value

        data = dict(value)
        is_json = info.mode == "json"

        if is_json and "morphological_boundary_tokens" in data:
            raw_mbt = data["morphological_boundary_tokens"]
            if isinstance(raw_mbt, list):
                try:
                    data["morphological_boundary_tokens"] = frozenset(raw_mbt)
                except TypeError:
                    pass

        has_tokens = "tokens" in data
        has_slots = "slots" in data

        if has_slots:
            raw_slots = data["slots"]
            if is_json and isinstance(raw_slots, list):
                data["slots"] = tuple(
                    tuple(slot) if isinstance(slot, list) else slot
                    for slot in raw_slots
                )

        if has_tokens:
            raw_tokens = data.pop("tokens")
            if is_json:
                converted_from_tokens: object = (
                    tuple((token,) for token in raw_tokens)
                    if isinstance(raw_tokens, list)
                    else raw_tokens
                )
            else:
                converted_from_tokens = (
                    tuple((token,) for token in raw_tokens)
                    if isinstance(raw_tokens, tuple)
                    else raw_tokens
                )

            if has_slots:
                if not _slots_agree(converted_from_tokens, data["slots"]):
                    raise ValueError(
                        "ContextExpression cannot specify both 'tokens' and 'slots' with disagreeing values"
                    )
            else:
                data["slots"] = converted_from_tokens

        return data

    @field_validator("slots", mode="after")
    @classmethod
    def _canonicalize_slots(
        cls, value: tuple[tuple[str, ...], ...]
    ) -> tuple[tuple[str, ...], ...]:
        canonical: list[tuple[str, ...]] = []
        for slot in value:
            if not slot:
                raise ValueError("context slot must not be empty")
            for token in slot:
                if any(ch.isspace() for ch in token):
                    raise ValueError(
                        f"whitespace is not allowed inside context slot token {token!r}"
                    )
                if token in _GAP_SEGMENT_TOKENS:
                    raise ValueError(
                        f"gap marker {token!r} is not allowed in context slot tokens"
                    )
                if "#" in token or "_" in token:
                    raise ValueError(
                        "word boundary '#' and focus '_' are not allowed in context slot tokens"
                    )
                bad = sorted({ch for ch in token if ch in _FORBIDDEN_CONTEXT_DSL_CHARS})
                if bad:
                    raise ValueError(
                        f"context slot token {token!r} contains reserved DSL "
                        f"character(s) {bad}"
                    )
            canonical.append(tuple(sorted(dict.fromkeys(slot))))
        return tuple(canonical)

    @model_validator(mode="after")
    def validate_boundary_vocabulary(self) -> ContextExpression:
        if self.morphological_boundary_tokens - MORPHOLOGICAL_BOUNDARY_TOKENS:
            raise ValueError("only '+' and '-' are supported as morphological boundaries")
        return self

    @model_serializer(mode="plain")
    def _serialize_context(self, info: SerializationInfo) -> dict[str, object]:
        all_singletons = all(len(slot) == 1 for slot in self.slots)
        if info.mode == "json":
            boundaries: object = sorted_token_set(self.morphological_boundary_tokens)
            if all_singletons:
                return {
                    "tokens": [slot[0] for slot in self.slots],
                    "morphological_boundary_tokens": boundaries,
                }
            return {
                "slots": [list(slot) for slot in self.slots],
                "morphological_boundary_tokens": boundaries,
            }
        if all_singletons:
            return {
                "tokens": tuple(slot[0] for slot in self.slots),
                "morphological_boundary_tokens": self.morphological_boundary_tokens,
            }
        return {
            "slots": self.slots,
            "morphological_boundary_tokens": self.morphological_boundary_tokens,
        }


class RuleEnvironment(WorkbenchModel):
    """Conditioning environment evaluated on reconstructed proto-neighbours (skipping null/dropped columns)."""

    left: ContextExpression | None = Field(
        default=None,
        description=(
            "Reconstructed proto-segment context slots immediately preceding the focus "
            "(skipping null/dropped columns); omit or null if unconstrained. Must "
            "be null when word_initial=True (word_initial anchors the focus itself at '#_')."
        ),
    )
    right: ContextExpression | None = Field(
        default=None,
        description=(
            "Reconstructed proto-segment context slots immediately following the focus "
            "(skipping null/dropped columns); omit or null if unconstrained. Must "
            "be null when word_final=True (word_final anchors the focus itself at '_#')."
        ),
    )
    word_initial: bool = Field(
        default=False,
        description=(
            "True to require the focus itself to stand at the start of the "
            "reconstructed proto-form ('#_'); leave left=null, because combining "
            "word_initial=True with non-empty left cannot match."
        ),
    )
    word_final: bool = Field(
        default=False,
        description=(
            "True to require the focus itself to stand at the end of the "
            "reconstructed proto-form ('_#'); leave right=null, because combining "
            "word_final=True with non-empty right cannot match."
        ),
    )

    def to_dsl(self) -> str:
        """Render this environment in canonical compact conditioning DSL."""
        left_slots = _format_context_slots(self.left)
        right_slots = _format_context_slots(self.right)
        left_part = f"# {left_slots}".strip() if self.word_initial else left_slots
        right_part = f"{right_slots} #".strip() if self.word_final else right_slots
        if not left_part and not right_part:
            return "_"
        if left_part and right_part:
            return f"{left_part} _ {right_part}"
        if left_part:
            return f"{left_part} _"
        return f"_ {right_part}"


class ParsedSoundRule(WorkbenchModel):
    rule_id: NonEmptyStr
    source: NonEmptyStr
    target: SegmentExpression
    replacement: SegmentExpression
    environment: RuleEnvironment

    @model_validator(mode="after")
    def validate_target(self) -> ParsedSoundRule:
        if not self.target.tokens:
            raise ValueError("sound-rule target must not be empty")
        target_boundaries = MORPHOLOGICAL_BOUNDARY_TOKENS | self.target.morphological_boundary_tokens
        if any(t in target_boundaries for t in self.target.tokens):
            raise ValueError("morphological boundaries may constrain context but not be targets")
        replacement_boundaries = (
            MORPHOLOGICAL_BOUNDARY_TOKENS | self.replacement.morphological_boundary_tokens
        )
        if any(t in replacement_boundaries for t in self.replacement.tokens):
            raise ValueError("rules may not insert morphological boundaries")
        return self


class ReconstructionRule(WorkbenchModel):
    """A confidence-weighted rule scoped to one or more active children."""

    rule: ParsedSoundRule
    source_child_ids: tuple[NonEmptyStr, ...] = Field(min_length=1)
    confidence: float = Field(gt=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_child_scope(self) -> ReconstructionRule:
        if len(set(self.source_child_ids)) != len(self.source_child_ids):
            raise ValueError("source_child_ids must be unique")
        return self


class AnchorPolicy(StrEnum):
    """How optional ancestor anchors influence reconstruction."""

    IGNORE = "ignore"
    ADVISORY = "advisory"
    SCORED = "scored"


class ApplicationStatus(StrEnum):
    APPLIED = "applied"
    TARGET_ABSENT = "target_absent"
    CONTEXT_MISMATCH = "context_mismatch"
    ANCHOR_MISMATCH = "anchor_mismatch"
    WOULD_EMPTY_FORM = "would_empty_form"
    """The rule matched, and applying it would leave the form with no segments.

    Refused rather than applied, because an empty form is not a form: every
    other layer already says so -- `LexicalForm.segments` requires at least one
    token and `normalize_and_prune` drops an empty candidate -- and until this
    existed `RuleEngine.apply_rules` discovered it by handing pydantic an empty
    tuple, raising a `ValidationError` from inside the reconstructor with no
    rule, form, or node named. Reachable from both commit shapes: a cascade of
    deletions under `rules`, and under `inventory` any derived view where enough
    sets reconstruct nothing, which is how it was found.

    Counted as *applicable and not applied*, so `rule_coverage` sees a rule that
    could have fired and did not. Nothing gates on it.
    """


class MatchLocation(WorkbenchModel):
    start_token: int = Field(ge=0)
    end_token: int = Field(ge=0)
    replacement_length: int | None = Field(default=None, ge=0)
    insertion_anchor: Literal["left_piece", "right_piece", "boundary_piece"] = "left_piece"

    @model_validator(mode="after")
    def validate_span(self) -> MatchLocation:
        if self.end_token < self.start_token:
            raise ValueError("match location must satisfy end_token >= start_token")
        return self

    @model_serializer(mode="wrap")
    def _serialize_match_location(self, handler: Any) -> dict[str, Any]:
        data: dict[str, Any] = handler(self)
        if self.replacement_length is None:
            data.pop("replacement_length", None)
        if self.insertion_anchor == "left_piece" and self.replacement_length is None:
            data.pop("insertion_anchor", None)
        return data


class FormRuleResult(WorkbenchModel):
    form_id: NonEmptyStr
    source_candidate_id: NonEmptyStr | None = None
    input_segments: tuple[str, ...]
    output_segments: tuple[str, ...]
    status: ApplicationStatus
    locations: tuple[MatchLocation, ...] = ()
    target_occurrences: int = Field(default=0, ge=0)
    anchor_ids: tuple[NonEmptyStr, ...] = ()
    matched_anchor_ids: tuple[NonEmptyStr, ...] = ()
    explanation: NonEmptyStr


class RuleApplicationReport(WorkbenchModel):
    rule: ParsedSoundRule
    results: tuple[FormRuleResult, ...]

    @computed_field
    @property
    def words_applied(self) -> int:
        return sum(bool(result.locations) for result in self.results)

    @computed_field
    @property
    def anchors_matched(self) -> int:
        return sum(len(result.matched_anchor_ids) for result in self.results)

    @computed_field
    @property
    def exceptions(self) -> tuple[FormRuleResult, ...]:
        # Forms the target occurs in and the rule did not apply cleanly to. A
        # form without the target is not an exception to the rule, and the
        # reconstructor already counts it as not applicable. Those forms were
        # 92–99% of this list in recorded cascade previews, each a full record
        # the model never cited; they stay in `results`. (A comment, not a
        # docstring: pydantic would publish a docstring as a schema description.)
        return tuple(
            result
            for result in self.results
            if result.status
            not in (ApplicationStatus.APPLIED, ApplicationStatus.TARGET_ABSENT)
        )


class AnomalyType(StrEnum):
    """Why a form resists the regular correspondences, in four kinds."""

    LOANWORD = "loanword"
    """Borrowed, so it never underwent the changes the cognates did.

    Needs positive evidence — a donor, or a shape belonging to another
    stratum. "Irregular, therefore borrowed" is the claim this label is most
    often used to hide, and `system_prompt.md` forbids it.
    """

    MORPHOLOGICAL_LEVELING = "morphological_leveling"
    """Regular sound change ran and was undone by analogy with a paradigm."""

    TABOO_DEFORMATION = "taboo_deformation"
    """Deliberately altered to avoid a proscribed form."""

    UNKNOWN_IRREGULARITY = "unknown_irregularity"
    """The cause is unresolved, and saying so is the honest report.

    The correct label whenever the other three would be a guess. Say in
    `explanation` what you tested and what it ruled out; an unexplained
    correspondence recorded as unexplained costs nothing, and one filed as a
    loanword without a donor is a fabricated fact in the audit record.
    """


class AnomalyReport(WorkbenchModel):
    """One irregularity a session could not resolve; must specify at least one of form_id or concept_id."""

    form_id: NonEmptyStr | None = Field(
        default=None,
        description=(
            'Give form_id or concept_id (or both) from this node; naming neither is refused.'
        ),
    )
    concept_id: NonEmptyStr | None = Field(
        default=None,
        description=(
            'Give concept_id or form_id (or both) from this node; naming neither is refused.'
        ),
    )
    explanation: NonEmptyStr = Field(
        description=(
            'Required field explanation, not \'issue\': what is irregular and what you inspected. This records reasoning, not a historical grade.'
        ),
    )
    anomaly_type: AnomalyType = Field(
        description=(
            'Required field anomaly_type, not \'type\': loanword, morphological_leveling, taboo_deformation or unknown_irregularity. Use unknown_irregularity when cause is unresolved.'
        ),
    )

    @model_validator(mode="after")
    def require_subject(self) -> AnomalyReport:
        if self.form_id is None and self.concept_id is None:
            raise ValueError("an anomaly must identify a form_id or concept_id")
        return self

    @property
    def exclude_from_sound_law_fit(self) -> bool:
        """Executable semantics: ``MORPHOLOGICAL_LEVELING`` masks the form from sound-law fit."""
        return self.anomaly_type == AnomalyType.MORPHOLOGICAL_LEVELING
