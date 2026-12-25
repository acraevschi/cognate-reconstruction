"""The proto-inventory commit: correspondence sets and their proto-phonemes.

The object a node commits under the per-set protocol. Instead of an ordered,
branch-scoped rewrite cascade, a session commits a mapping from correspondence
sets to proto-phonemes; deterministic code assembles each parent form column by
column out of them and *derives* the per-branch rules as a view.

Two properties of that object decide most of what is here.

- **A set carries exactly one value.** Two rules at one node claiming `f > p`
  for one child and `p > f` for another are two claims about one
  correspondence, and a correspondence has one proto-phoneme. The contradiction
  becomes unrepresentable rather than detected.
- **Sets are independent.** `commitments` is a tuple for serialization
  determinism and nothing reads the sequence. There is no rule order, so the
  ordering trap that made a Hawaiian cascade mean two different things
  depending on which rule ran first cannot arise.

See `docs/proto_inventory_design.md` §4 for the specification and §4.4 for the
assembly algorithm these models are the input to.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from enum import StrEnum
from typing import Any, Literal

from pydantic import (
    ConfigDict,
    Field,
    PrivateAttr,
    SerializationInfo,
    ValidationInfo,
    field_validator,
    model_serializer,
    model_validator,
)

from cognate_reconstruction.schemas.alignment import GAP_SEGMENT_TOKENS
from cognate_reconstruction.schemas.common import (
    MORPHOLOGICAL_BOUNDARY_TOKENS,
    NonEmptyStr,
    WorkbenchModel,
    order_json_schema_properties,
)
from cognate_reconstruction.schemas.evidence import ColumnBinding, UnitOrderClaim, PieceSource
from cognate_reconstruction.schemas.phoneme_classes import PhonemeClassDefinition
from cognate_reconstruction.schemas.rules import (
    AnomalyReport,
    ReconstructionRule,
    RuleEnvironment,
)

WRITTEN_GAP_SPELLINGS: frozenset[str] = GAP_SEGMENT_TOKENS | frozenset(
    {"", "null", "None"}
)
"""Every spelling of "there is nothing here" accepted inside `reflexes`.

Wider than `GAP_SEGMENT_TOKENS`, which is the *filter* vocabulary a caller uses
to ask `summarize_correspondences` for the gap. This is the *writing*
vocabulary, and a model writing a JSON array of segments reaches for more than
two things: `Ø` and `∅` because it knows the DSL, and `""` or `"null"` because
it is writing JSON and the field beside it is a string. Measured on the
Polynesian sweep of 2026-08-24, where `['+', '']` and `['+', 'null']` against
the set `['+', None]` were the single largest rejection class and stalled ten
nodes.

**Not case-folded, deliberately.** `ø` U+00F8 is the close-mid front rounded
vowel and a perfectly good segment; only `Ø` U+00D8 means the gap. Folding case
here would silently delete a real reflex, which is a worse failure than the one
this fixes.

`""` cannot collide with a segment either: `NonEmptyStr` refuses it everywhere a
segment is accepted, so it has no other meaning to take away.
"""


def normalize_written_gaps(row: object) -> object:
    """Accept the DSL's gap spellings where the model has to write a gap.

    An alignment gap is `None` in these models, and `null` is what a JSON tool
    argument has to carry. But a model that knows the sound-law DSL knows `Ø`
    and `∅` as the way to say "nothing", and `summarize_correspondences` already
    accepts either in its `segment` filter for exactly this reason — the
    convention is `GAP_SEGMENT_TOKENS` and it predates this protocol.

    Measured rather than guessed: on a live node the model wrote
    `"reflexes": ["∅", "ʔ"]` for the `⟨Ø : ʔ⟩` set, was refused for a support
    mismatch it had not made, and spent two more turns discovering that `null`
    was meant. Normalizing here removes a rejection class without loosening a
    check — the reflex tuple is still compared against the harness's own.

    The accepted spellings live in `WRITTEN_GAP_SPELLINGS`, which is wider
    than the two the first version took: the same failure recurred on the
    Polynesian sweep of 2026-08-24 with `""` and `"null"`, which is what a
    model writing JSON reaches for rather than what a model that knows the
    DSL reaches for.

    The list-to-tuple conversion is not incidental. A `mode="before"` validator
    takes the raw input, so the fields it hands on are validated strictly rather
    than in the JSON mode the tool boundary parses in, where a list is a legal
    tuple. `CommittedSoundRule.supply_rule_id` converts its own list fields for
    exactly this reason and this follows it.

    **Public, and shared with `PolarizeArgs.correspondence`**, which takes the
    same object: the workflow hands the model one row of
    `summarize_correspondences` and asks it to paste that row into `polarize`
    and then into a commitment. Two vocabularies for one row is how the
    interface came to teach that a gap is `null` in one field and refuse it in
    the next.
    """
    if not isinstance(row, (list, tuple)):
        return row
    return tuple(
        None if isinstance(item, str) and item in WRITTEN_GAP_SPELLINGS else item
        for item in row
    )


_LEGACY_TOLERANT_DESERIALIZATION: ContextVar[bool] = ContextVar(
    "_LEGACY_TOLERANT_DESERIALIZATION",
    default=False,
)
_PROTO_SEGMENT_GAP_SPELLINGS: frozenset[str] = GAP_SEGMENT_TOKENS | frozenset(
    {"null", "None"}
)


@contextmanager
def tolerant_legacy_deserialization() -> Iterator[None]:
    """Preserve historical proto_segment strings (e.g. legacy 'null' or '+') during replay/load."""
    token = _LEGACY_TOLERANT_DESERIALIZATION.set(True)
    try:
        yield
    finally:
        _LEGACY_TOLERANT_DESERIALIZATION.reset(token)


def _is_legacy_tolerant(info: ValidationInfo | None = None) -> bool:
    if _LEGACY_TOLERANT_DESERIALIZATION.get():
        return True
    ctx = info.context if info is not None else None
    return isinstance(ctx, Mapping) and bool(ctx.get("legacy_tolerant"))


def validate_live_proto_segment(
    value: object,
    info: ValidationInfo | None = None,
) -> object:
    """Normalize live proto_segment gap spellings and reject blank or boundary tokens.

    Bypassed when ``legacy_tolerant`` is active via ``info.context`` or
    ``tolerant_legacy_deserialization()`` so banked historical checkpoints and
    trajectories remain losslessly readable and replayable.
    """
    if value is None or not isinstance(value, str):
        return value
    if _is_legacy_tolerant(info):
        return value
    stripped = value.strip()
    if not stripped:
        raise ValueError("proto_segment cannot be empty; use null for deletion")
    if stripped in _PROTO_SEGMENT_GAP_SPELLINGS:
        return None
    if stripped in MORPHOLOGICAL_BOUNDARY_TOKENS:
        raise ValueError(
            "morpheme boundary tokens '+' and '-' are structural separators, "
            "not proto-phonemes; do not commit them as proto_segment"
        )
    from cognate_reconstruction.phonology.features import (
        STRESS_MARKS,
        reattach_standalone_stress_tokens,
    )

    stripped = reattach_standalone_stress_tokens((stripped,))[0]
    if all(ch in STRESS_MARKS for ch in stripped):
        raise ValueError(
            f"bare stress mark {stripped!r} is not a standalone proto_segment; "
            "attach it to its vowel/segment (e.g. 'ˈu' or 'ˌa')"
        )
    return stripped


def conditioning_to_env(
    conditioning: RuleEnvironment | str | None,
    *,
    phoneme_classes: Mapping[str, Sequence[str]] | None = None,
    phoneme_class_mode: str = "off",
) -> RuleEnvironment | None:
    """Convert a compact DSL conditioning string or RuleEnvironment to canonical RuleEnvironment | None."""
    if conditioning is None:
        return None
    if isinstance(conditioning, RuleEnvironment):
        return None if conditioning == RuleEnvironment() else conditioning
    if isinstance(conditioning, str):
        from cognate_reconstruction.rules.parser import parse_environment

        env = parse_environment(
            conditioning,
            phoneme_classes=phoneme_classes,
            phoneme_class_mode=phoneme_class_mode,
        )
        return None if env == RuleEnvironment() else env
    raise TypeError(f"unsupported conditioning value: {type(conditioning).__name__}")


def normalize_conditioning_string(
    value: object,
    info: ValidationInfo | None = None,
) -> object:
    """Validate and canonicalize compact string conditioning (with legacy RuleEnvironment/dict shim).

    Accepts ``None``, a ``RuleEnvironment`` instance, a legacy JSON/Python
    mapping matching ``RuleEnvironment``, or a compact DSL conditioning string
    (e.g. ``'ʔ _'``, ``'_ {i, e}'``, ``'{p, t, k, ʔ} _'``, ``'# _'``, ``'_ #'``,
    or ``'$CLASS_ID _'``). Empty/unconstrained environments canonicalize to
    ``None``; non-class strings canonicalize via ``parse_environment(...).to_dsl()``.
    """
    if value is None:
        return None
    if isinstance(value, RuleEnvironment):
        return None if value == RuleEnvironment() else value.to_dsl()
    if isinstance(value, Mapping):
        env = (
            RuleEnvironment.model_validate_json(json.dumps(value))
            if info is not None and info.mode == "json"
            else RuleEnvironment.model_validate(value)
        )
        return None if env == RuleEnvironment() else env.to_dsl()
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return stripped
        if "$" not in stripped:
            from cognate_reconstruction.rules.parser import parse_environment

            env = parse_environment(stripped)
            return None if env == RuleEnvironment() else env.to_dsl()
        if "!" in stripped:
            raise ValueError(
                "negation ('!') is not supported in conditioning environments; "
                "express the elsewhere branch with conditioning=None or rule ordering"
            )
        if ">" in stripped or "/" in stripped:
            raise ValueError(
                "conditioning environment must not contain '>' or '/'"
            )
        from cognate_reconstruction.rules.parser import (
            _find_focus_positions,
            _is_class_alnum,
        )

        # Count standalone '_' markers outside '$CLASS_ID' runs: more than one
        # standalone '_' is unambiguously invalid, whereas unspaced forms like
        # '$STOP_CODA_i' have 0 standalone '_' and >=1 internal underscores
        # that PhonemeClassRegistry disambiguates during desugaring.
        standalone_focus = 0
        i = 0
        n = len(stripped)
        while i < n:
            ch = stripped[i]
            if ch == "$":
                j = i + 1
                while j < n:
                    nxt = stripped[j]
                    if _is_class_alnum(nxt):
                        j += 1
                    elif nxt == "_" and j + 1 < n and _is_class_alnum(stripped[j + 1]):
                        j += 1
                    else:
                        break
                i = j
                continue
            if ch == "_":
                standalone_focus += 1
            i += 1
        if standalone_focus > 1 or not _find_focus_positions(stripped):
            raise ValueError(
                "conditioning environment must contain exactly one '_'"
            )
        return stripped
    return value


SET_ID_GAP = "\x1e"
"""Stands in for an alignment gap inside a set-ID digest.

A control character, so it can never collide with a segment and `None` can
never hash the same as a node that literally shows `Ø`.
"""

SET_ID_SEPARATOR = "\x1d"
"""Separates the digest's sections, for the same reason."""


def derive_set_id(
    reflexes: Sequence[str | None],
    child_node_ids: Sequence[str],
    *,
    segmentation_overlay_id: str | None,
    alignment_overlay_id: str | None,
) -> str:
    """Name one correspondence set by its content alone.

    Stable within a session and reproducible outside one, so a model can cite a
    set the harness produced and the harness can re-derive it from the node's
    own forms rather than trusting the citation.

    **Both overlays are in the digest.** A segmentation overlay changes what a
    segment is and an alignment overlay changes which columns exist, so either
    changes what a *set* is. The consequence a model has to know is that a
    `realign` call invalidates every set ID derived under the previous overlay;
    `RealignResult.invalidated_set_ids` returns them by name so this is cheaper
    to learn than through a rejection at commit time.
    """
    material = "\0".join(
        [
            *(SET_ID_GAP if item is None else item for item in reflexes),
            SET_ID_SEPARATOR,
            *child_node_ids,
            SET_ID_SEPARATOR,
            segmentation_overlay_id or "",
            alignment_overlay_id or "",
        ]
    )
    return "cs-" + hashlib.sha256(material.encode()).hexdigest()[:12]


class CorrespondenceCommitment(WorkbenchModel):
    """One correspondence set, and the proto-phoneme reconstructed from it."""

    set_id: NonEmptyStr = Field(
        description=(
            'Exact local U* ID under this evidence/orders/overlays. Re-derived; stale or pattern IDs cannot authorize a local commitment.'
        ),
    )
    reflexes: tuple[str | None, ...] = Field(
        min_length=2,
        description=(
            'Required: exactly one entry per active child in child_node_ids order, including null gaps. Ø/∅ normalize to null. Full payloads must match the surveyed tuple.'
        ),
    )
    support: int = Field(
        ge=1,
        description=(
            'Exact harness local count: supplied etyma plus unresolved concept/unit opportunities, under independent-etyma-v1. Refused on mismatch; not a model estimate.'
        ),
    )
    rationale: NonEmptyStr | None = Field(
        default=None,
        description=(
            'Required for every expanded local commitment when there is more than one. A single-set full inventory may use the final summary.'
        ),
    )
    directionality_rationale: NonEmptyStr | None = Field(
        default=None,
        description=(
            'Required for null against non-null material or distinct reflex tuples sharing a value without complementary conditioning. State proposed history, evidence and uncertainty; repeated identical retention is not a merger. Presence is checked, historical truth is not.'
        ),
    )
    proto_segment: NonEmptyStr | None = Field(
        description=(
            'Required proto value or explicit null for no parent material; omission is refused. New output symbols are allowed; expressibility does not establish historical truth.'
        ),
    )
    confidence: float = Field(
        gt=0.0,
        le=1.0,
        description=(
            'Required explicit confidence in (0,1], with no default; used as a score weight and never inferred.'
        ),
    )
    conditioning: RuleEnvironment | None = Field(
        default=None,
        description=(
            'Optional environment evaluated on reconstructed neighbours, using literal left/right/word-edge DSL vocabulary.'
        ),
    )
    _deferred_conditioning: str | None = PrivateAttr(default=None)
    merges_with_set_id: NonEmptyStr | None = Field(
        default=None,
        description=(
            'Explicit complementary split claim. Both commitments need equal proto values and conditioning; overlapping environments are refused.'
        ),
    )

    @field_validator("reflexes", mode="before")
    @classmethod
    def accept_gap_spellings(cls, value):
        """Normalize gap spellings in `reflexes` only.

        A field validator, not a model-level one: a `mode="before"` model
        validator hands every other field on in strict python mode, so a JSON
        `conditioning.right.tokens` array reached `SegmentExpression` as a list
        and was refused as a tuple. That rejected the full-payload preview of a
        token-conditioned claim and failed the stored-handle commit when its
        JSON snapshot was read back (R01 finding 1).
        """
        return normalize_written_gaps(value)

    @field_validator("proto_segment", mode="before")
    @classmethod
    def _validate_proto_segment(cls, value: object, info: ValidationInfo) -> object:
        return validate_live_proto_segment(value, info)

    @model_validator(mode="wrap")
    @classmethod
    def _capture_deferred_class_conditioning(cls, data, handler):
        deferred: str | None = None
        if isinstance(data, CorrespondenceCommitment):
            deferred = data._deferred_conditioning
        elif isinstance(data, Mapping):
            raw_cond = data.get("conditioning")
            if isinstance(raw_cond, str) and "$" in raw_cond:
                normalized = normalize_conditioning_string(raw_cond)
                if isinstance(normalized, str):
                    deferred = normalized
                cleaned = dict(data)
                cleaned["conditioning"] = None
                data = cleaned
        obj = handler(data)
        if deferred is not None:
            object.__setattr__(obj, "_deferred_conditioning", deferred)
        if obj.merges_with_set_id is not None:
            if obj.merges_with_set_id == obj.set_id:
                raise ValueError("a correspondence set cannot merge with itself")
            if obj.conditioning is None and obj._deferred_conditioning is None:
                raise ValueError(
                    "a commitment claiming a conditioned split must carry a "
                    "'conditioning'"
                )
        return obj

    @model_serializer(mode="wrap")
    def _serialize_with_deferred_conditioning(
        self,
        handler: Any,
        info: SerializationInfo,
    ) -> Any:
        data = handler(self)
        if (
            isinstance(data, dict)
            and self._deferred_conditioning is not None
            and self.conditioning is None
        ):
            excluded = info.exclude
            is_excluded = (
                isinstance(excluded, (set, frozenset, Mapping))
                and "conditioning" in excluded
            )
            included = info.include
            is_included = included is None or (
                isinstance(included, (set, frozenset, Mapping))
                and "conditioning" in included
            )
            if is_included and not is_excluded:
                data["conditioning"] = self._deferred_conditioning
        return data

    @field_validator("conditioning", mode="before")
    @classmethod
    def accept_conditioning_string(cls, value):
        """Accept compact DSL strings on CorrespondenceCommitment alongside RuleEnvironment."""
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                raise ValueError("conditioning string must not be empty")
            return conditioning_to_env(stripped)
        return value

    @model_validator(mode="after")
    def validate_merger_claim(self) -> CorrespondenceCommitment:
        if self.merges_with_set_id is None:
            return self
        if self.merges_with_set_id == self.set_id:
            raise ValueError("a correspondence set cannot merge with itself")
        return self


def claim_key(item: CorrespondenceCommitment) -> tuple[str, str | None]:
    """A set under one conditioning environment: what a spec commits once.

    Adding the proto segment gives a choice identity, which is what makes two
    applicable claims on one column competitors (see `CompetingChoice`).
    """
    deferred = getattr(item, "_deferred_conditioning", None)
    if deferred is not None:
        return (item.set_id, deferred)
    return (
        item.set_id,
        item.conditioning.model_dump_json() if item.conditioning is not None else None,
    )


class ResiduePolicy(StrEnum):
    """What happens to an alignment column no committed set explains."""

    RETAIN_FROM_WITNESS = "retain_from_witness"
    """Use the named child on unexplained columns; its gaps emit nothing.

    This records a qualified witness choice, not proof of conservatism.
    """

    DROP = "drop"
    """Contribute nothing on unexplained columns; record this omission claim."""


class ResidueDisposition(WorkbenchModel):
    """One named exception to the residue policy, for a column looked at."""

    concept_id: NonEmptyStr = Field(
        description="Concept ID containing the residue column to resolve or override.",
    )
    column_index: int = Field(
        ge=0,
        description="0-based column index in the alignment under the active overlays and unit_orders.",
    )
    evidence_column_id: NonEmptyStr | None = Field(
        default=None,
        description=(
            "Optional exact evidence_column_id; required to disambiguate when "
            "multiple candidate analyses share column_index."
        ),
    )
    explanation: NonEmptyStr = Field(
        description="Required rationale explaining why this column overrides the node's residue_policy.",
    )
    proto_segment: NonEmptyStr | None = Field(
        description=(
            "Explicit proto-segment for this column, or null to drop the column "
            "instead of applying residue_policy."
        ),
    )

    @field_validator("proto_segment", mode="before")
    @classmethod
    def _validate_proto_segment(cls, value: object, info: ValidationInfo) -> object:
        return validate_live_proto_segment(value, info)


class SpanDisposition(WorkbenchModel):
    """One explicit atomic retain/drop claim for a peripheral single-witness span."""

    concept_id: NonEmptyStr = Field(
        description="Concept ID containing the peripheral single-witness span.",
    )
    peripheral_span_id: NonEmptyStr = Field(
        description="Stable pspan-* identifier surfaced in assembly_provenance.peripheral_single_witness.",
    )
    rationale: NonEmptyStr = Field(
        description="Historical/comparative rationale (e.g. outgroup attestation or clade-local innovation).",
    )
    action: Literal["retain", "drop"] = Field(
        description="Whether to retain or drop the entire peripheral single-witness span (including any enclosing '+'/'-' boundary) atomically.",
    )


class SegmentRestoration(WorkbenchModel):
    """A segment every active child lost, restored on cited out-group evidence."""

    concept_id: NonEmptyStr = Field(
        description="Concept ID into whose assembled proto-form this lost segment is restored.",
    )
    unit_id: NonEmptyStr | None = Field(
        default=None,
        description=(
            "Unit ID scoping the restoration; required on multi-unit or "
            "partial-evidence concepts (optional only on single-unit whole-form concepts)."
        ),
    )
    before_column_index: int = Field(
        ge=0,
        description=(
            "Insert before this column of the alignment under the committed "
            "overlays (use before_column_index == len(columns) to append at word end). "
            "Indices are into that alignment and are unaffected by other restorations, "
            "so they stay stable however many are committed. At most one restoration "
            "per (concept_id, before_column_index)."
        ),
    )
    before_evidence_column_id: NonEmptyStr | None = Field(
        default=None,
        description=(
            "Optional exact evidence_column_id before which to insert; required "
            "when before_column_index is ambiguous across candidate analyses."
        ),
    )
    directionality_rationale: NonEmptyStr = Field(
        description=(
            "Required, never optional here: restoring a segment *is* the claim "
            "that every active branch lost it."
        ),
    )
    proto_segment: NonEmptyStr = Field(
        description=(
            "Non-null proto-segment to restore; must be attested in the form/unit "
            "of at least one non-descendant node cited in restored_from_node_ids."
        ),
    )
    restored_from_node_ids: tuple[NonEmptyStr, ...] = Field(
        min_length=1,
        description=(
            "Non-descendant out-group nodes whose evidence licenses this. Verified: "
            "none may be a descendant or unknown node, and at least one cited node "
            "must attest proto_segment in this concept's form/unit. The root has no "
            "out-group, so nothing licenses a restoration there."
        ),
    )


class SharedCorrespondenceClaim(WorkbenchModel):
    """One model-approved value over a recurrence pattern's local sets.

    A descriptive pattern is a retrieval handle, never automatic equivalence.
    Omit member_set_ids to apply to all current local U* members of
    pattern_id (optionally carving exceptions via exclude_set_ids or separate
    local choices), or supply an explicit member_set_ids subset. Counts and
    reflexes are re-derived for each member, rather than retranscribed.
    """
    pattern_id: NonEmptyStr = Field(
        description=(
            "Active recurrence pattern ID (P*) from summarize_correspondences(reading='recurrence') "
            "under current overlays."
        ),
    )
    member_set_ids: tuple[NonEmptyStr, ...] | None = Field(
        default=None,
        min_length=1,
        description=(
            "Optional explicit non-empty sequence of unique local U* IDs belonging to pattern_id. "
            "Omit (or set null) to auto-expand to all current local U* members of pattern_id "
            "(minus exclude_set_ids). Cannot be combined with non-empty exclude_set_ids, and expanded "
            "members must not overlap choices or commitments under the same conditioning."
        ),
    )
    exclude_set_ids: tuple[NonEmptyStr, ...] = Field(
        default=(),
        description=(
            "Optional unique local U* IDs belonging to pattern_id to exclude when member_set_ids "
            "is omitted or null (for local exceptions). Cannot be combined with explicit member_set_ids, "
            "and must leave at least one member set."
        ),
    )
    rationale: NonEmptyStr = Field(
        description="Required explanation of why these member sets reconstruct to proto_segment.",
    )
    directionality_rationale: NonEmptyStr | None = Field(
        default=None,
        description=(
            "Required when proto_segment is null or when distinct reflex tuples "
            "merge to the same proto_segment without complementary conditioning "
            "across claims; explain proposed innovation and cite outgroup evidence "
            "when external outgroups exist at non-root nodes."
        ),
    )
    proto_segment: NonEmptyStr | None = Field(
        description="Required proto value for every named member set, or explicit null to delete them.",
    )
    confidence: float = Field(
        gt=0.0,
        le=1.0,
        description="Required explicit confidence in (0, 1] applied to every expanded member commitment.",
    )
    conditioning: NonEmptyStr | None = Field(
        default=None,
        description=(
            "Compact conditioning environment in reconstructed proto-space "
            "(e.g. 'ʔ _', '_ {i, e}', '{p, t, k, ʔ} _', '# _', '_ #', or '$CLASS_ID _'); "
            "null/omit for unconditioned elsewhere branch."
        ),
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
    ) -> SharedCorrespondenceClaim:
        if update is not None and "conditioning" in update:
            update = {
                **update,
                "conditioning": normalize_conditioning_string(update["conditioning"]),
            }
        return super().model_copy(update=update, deep=deep)

    @model_validator(mode="after")
    def unique_members(self, info: ValidationInfo):
        allow_materialized = bool(
            isinstance(info.context, dict)
            and info.context.get("allow_materialized_shared_claim")
        )
        if self.member_set_ids is not None:
            if self.exclude_set_ids and not allow_materialized:
                raise ValueError(
                    "specify either member_set_ids or exclude_set_ids, not both"
                )
            if len(set(self.member_set_ids)) != len(self.member_set_ids):
                raise ValueError("shared claim must name each local set once")
        if len(set(self.exclude_set_ids)) != len(self.exclude_set_ids):
            raise ValueError("shared claim must name each excluded local set once")
        if self.member_set_ids is not None and self.exclude_set_ids:
            if not set(self.member_set_ids).isdisjoint(self.exclude_set_ids):
                raise ValueError(
                    "shared claim member_set_ids and exclude_set_ids must be disjoint"
                )
        return self


class ProtoInventorySpec(WorkbenchModel):
    """The inventory a `commit_reconstruction` call carries, as the model sends it."""

    child_node_ids: tuple[NonEmptyStr, ...] = Field(
        min_length=2,
        description=(
            "Column order for every commitment's 'reflexes'. Must be exactly "
            "this node's active children."
        ),
    )
    alignment_overlay_id: NonEmptyStr | None = Field(
        default=None,
        description=(
            "The alignment_overlay_id returned by realign, when the committed "
            "sets were derived under one. Omit it when no realignment was made."
        ),
    )
    assembly_validation_call_id: NonEmptyStr | None = Field(
        default=None,
        description=(
            'Optional exact same-session preview ID; omitted IDs resolve from previews of identical hypotheses/evidence. Nonempty/structural claims require validation.'
        ),
    )
    unit_orders: tuple[UnitOrderClaim, ...] = Field(
        default=(),
        description=(
            "Optional explicit left-to-right morpheme unit orderings for multi-unit "
            "concepts; changing unit_orders changes evidence_revision."
        ),
    )
    phoneme_classes: tuple[PhonemeClassDefinition, ...] = Field(
        default=(),
        description=(
            "Optional named phoneme/grapheme class definitions referenced as $CLASS_ID "
            "in conditioning and sound rules (unique by class_id)."
        ),
    )
    shared_claims: tuple[SharedCorrespondenceClaim, ...] = Field(
        default=(),
        description=(
            "Optional shared correspondence claims over active P* patterns and "
            "their member U* sets."
        ),
    )
    commitments: tuple[CorrespondenceCommitment, ...] = Field(
        description=(
            'Local commitments; order has no meaning. Shared claims, structural decisions and residue policy also form part of the exact hypothesis.'
        ),
    )
    restorations: tuple[SegmentRestoration, ...] = Field(
        default=(),
        description=(
            "Optional segment restorations where every active child lost a segment "
            "attested by out-groups (at most one per concept position)."
        ),
    )
    residue_policy: ResiduePolicy = Field(
        description=(
            'Required: retain_from_witness uses the named child on unexplained columns (a witness gap emits nothing); drop contributes nothing. Unaccounted columns remain reported.'
        ),
    )
    residue_witness_child_id: NonEmptyStr | None = Field(
        default=None,
        description=(
            "Required by 'retain_from_witness', refused otherwise: the child "
            "whose material is carried through where nothing explains it."
        ),
    )
    residue_dispositions: tuple[ResidueDisposition, ...] = Field(
        default=(),
        description=(
            "Optional per-column exceptions overriding residue_policy (at most one "
            "per concept column)."
        ),
    )
    span_dispositions: tuple[SpanDisposition, ...] = Field(
        default=(),
        description=(
            "Optional atomic retain/drop dispositions for peripheral single-witness "
            "spans identified by peripheral_span_id (at most one per concept_id "
            "and peripheral_span_id)."
        ),
    )

    @model_validator(mode="after")
    def validate_inventory(self) -> ProtoInventorySpec:
        if len(set(self.child_node_ids)) != len(self.child_node_ids):
            raise ValueError("child_node_ids must be unique")
        # A (set, conditioning) pair carries exactly one value, and that pair is
        # the unit of uniqueness — not the set alone.
        #
        # An earlier draft of the design rejected duplicate `set_id`s outright
        # (§4.1) while §4.4 resolved columns that "more than one commitment
        # matches". Those cannot both hold: `set_id` is a pure function of the
        # reflex tuple, the child order and the overlays, so identical reflexes
        # always give identical IDs and a per-set uniqueness rule makes the
        # multi-match branch unreachable. It also forbids a real analysis —
        # ⟨A t : B s⟩ reconstructing *t generally and *ts before *i is one
        # correspondence with a conditioned split, and there is no second reflex
        # tuple to hang the second value on. Uniqueness over the pair keeps what
        # the rule was for (the same claim cannot be committed twice) and makes
        # the elsewhere-condition expressible.
        claims = [claim_key(item) for item in self.commitments]
        if len(claims) != len(set(claims)):
            raise ValueError(
                "a correspondence set may be committed once per conditioning "
                "environment; two commitments name the same set with the same "
                "conditioning"
            )
        width = len(self.child_node_ids)
        for item in self.commitments:
            if len(item.reflexes) != width:
                raise ValueError(
                    "every commitment needs one reflex per child node "
                    f"({width}); {item.set_id!r} carries {len(item.reflexes)}"
                )
        if self.residue_policy is ResiduePolicy.RETAIN_FROM_WITNESS:
            if self.residue_witness_child_id is None:
                raise ValueError(
                    "residue_policy 'retain_from_witness' requires "
                    "residue_witness_child_id"
                )
            if self.residue_witness_child_id not in self.child_node_ids:
                raise ValueError(
                    "residue_witness_child_id must be one of child_node_ids"
                )
        elif self.residue_witness_child_id is not None:
            raise ValueError(
                "residue_witness_child_id is only meaningful with "
                "residue_policy 'retain_from_witness'"
            )
        positions = [
            (item.concept_id, item.evidence_column_id or item.column_index)
            for item in self.residue_dispositions
        ]
        if len(positions) != len(set(positions)):
            raise ValueError(
                "a residue disposition may name each concept column only once"
            )
        span_keys = [
            (item.concept_id, item.peripheral_span_id)
            for item in self.span_dispositions
        ]
        if len(span_keys) != len(set(span_keys)):
            raise ValueError(
                "duplicate span disposition for concept_id and peripheral_span_id"
            )
        restored = [
            (item.concept_id, item.before_evidence_column_id or item.before_column_index)
            for item in self.restorations
        ]
        if len(restored) != len(set(restored)):
            raise ValueError(
                "a restoration may name each concept position only once"
            )
        class_ids = [item.class_id for item in self.phoneme_classes]
        if len(class_ids) != len(set(class_ids)):
            raise ValueError(
                "phoneme_classes must define each class_id at most once"
            )
        return self


class CommitProtoInventoryArgs(ProtoInventorySpec):
    """The whole inventory commit as it is persisted.

    The spec the model sent, plus the fields `commit_reconstruction` takes for
    either commit shape. This is what `CommittedProtoInventory.request` holds,
    so a trajectory records one self-contained object rather than a fragment
    that only makes sense beside the tool call it came from."""

    model_config = ConfigDict(
        json_schema_extra=order_json_schema_properties(
            (
                "node_id",
                "summary",
                "segmentation_overlay_id",
                "child_node_ids",
                "alignment_overlay_id",
                "assembly_validation_call_id",
                "unit_orders",
                "phoneme_classes",
                "shared_claims",
                "commitments",
                "restorations",
                "residue_policy",
                "residue_witness_child_id",
                "residue_dispositions",
                "span_dispositions",
                "anomalies",
            )
        )
    )

    node_id: NonEmptyStr
    summary: NonEmptyStr
    segmentation_overlay_id: NonEmptyStr | None = None
    anomalies: tuple[AnomalyReport, ...] = ()


class CommittedProtoInventory(WorkbenchModel):
    """One node's committed inventory, with everything derived from it.

    Mirrors `CommittedReconstruction`, and carries `commit_shape` so a reader
    of a mixed archive can branch without probing which request shape is
    present.
    """

    evidence_contract_version: Literal["legacy", "units-v1", "units-v2"] = "legacy"
    derived_rules_scope: Literal["global", "unscoped_view"] = "global"
    evidence_revision: NonEmptyStr | None = None
    column_bindings: tuple[ColumnBinding, ...] = ()
    approved_shared_claims: tuple[SharedCorrespondenceClaim, ...] = ()

    commit_shape: Literal["inventory"] = "inventory"
    request: CommitProtoInventoryArgs
    proto_phonemes: tuple[NonEmptyStr, ...] = ()
    """The node's inventory: sorted distinct non-null proto_segments.

    The first-class object this whole change exists to produce, and what
    `inspect-run` prints. Derived, never supplied.
    """
    derived_rules: tuple[ReconstructionRule, ...] = ()
    """The per-branch reflex cascade, derived and verified. A view, never a
    mechanism — which is why insertion never needs to exist."""
    non_invertible_child_ids: tuple[NonEmptyStr, ...] = ()
    """Children whose derived cascade cannot be written at all.

    Some committed set assigns them a gap against a non-null `proto_segment`,
    which is the insertion the DSL cannot express. It is now a recorded fact
    rather than a rejected call. The name follows the `invertible: false`
    convention `schemas/synthetic.py` already uses, so `score-synthetic`
    compares like with like across the migration.
    """
    phoneme_classes: tuple[PhonemeClassDefinition, ...] = Field(
        default=(),
        description=(
            "Phoneme/grapheme natural-class definitions persisted alongside this "
            "committed inventory (populated from spec.phoneme_classes at commit)."
        ),
    )

    @field_validator("approved_shared_claims", mode="wrap")
    @classmethod
    def _validate_approved_shared_claims(cls, value, handler, info: ValidationInfo):
        if not isinstance(value, (list, tuple)):
            return handler(value)
        base_ctx = dict(info.context) if isinstance(info.context, Mapping) else {}
        ctx = {**base_ctx, "allow_materialized_shared_claim": True}
        validated = []
        for item in value:
            if isinstance(item, SharedCorrespondenceClaim):
                validated.append(
                    SharedCorrespondenceClaim.model_validate(
                        {
                            name: getattr(item, name)
                            for name in SharedCorrespondenceClaim.model_fields
                        },
                        context=ctx,
                    )
                )
            elif info.mode == "json":
                validated.append(
                    SharedCorrespondenceClaim.model_validate_json(
                        json.dumps(item), context=ctx
                    )
                )
            else:
                validated.append(
                    SharedCorrespondenceClaim.model_validate(item, context=ctx)
                )
        return tuple(validated)

    @model_validator(mode="after")
    def validate_evidence_contract(self):
        if self.evidence_contract_version != "legacy" and self.evidence_revision is None:
            raise ValueError("unit inventory requires its evidence revision")
        if self.evidence_contract_version == "units-v2" and self.request.shared_claims:
            raise ValueError("persisted units-v2 request must contain expanded local commitments")
        for item in self.request.commitments:
            deferred = getattr(item, "_deferred_conditioning", None)
            if deferred is not None:
                raise ValueError(
                    f"persisted commitment {item.set_id!r} contains undesugared conditioning {deferred!r}"
                )
        for claim in self.approved_shared_claims:
            if claim.member_set_ids is None:
                raise ValueError("approved shared claim must carry resolved member_set_ids")
            claim_env = conditioning_to_env(claim.conditioning)
            for set_id in claim.member_set_ids:
                if not any(c.set_id == set_id and c.proto_segment == claim.proto_segment
                           and c.confidence == claim.confidence and c.conditioning == claim_env
                           and c.rationale == claim.rationale and c.directionality_rationale == claim.directionality_rationale
                           for c in self.request.commitments):
                    raise ValueError("approved shared claim must match its expanded local commitments")
        ids = [binding.column_id for binding in self.column_bindings]
        if len(set(ids)) != len(ids):
            raise ValueError("column bindings must name each evidence column once")
        return self

    @property
    def anomalies(self) -> tuple[AnomalyReport, ...]:
        """Anomalies the commit carried, under the rule shape's own name."""
        return self.request.anomalies

    @property
    def identity_reconstruction(self) -> bool:
        """Did this inventory assert anything at all?

        True exactly when the assembler is short-circuited: no commitment, no
        residue disposition, and no restoration. Asserting nothing is a
        categorically different act from asserting something.
        """
        return not (
            self.request.commitments
            or self.request.residue_dispositions
            or self.request.span_dispositions
            or self.request.restorations
            or self.request.unit_orders
        )


class AssemblyDetail(StrEnum):
    """How much of an assembly preview's working trace comes back."""

    SUMMARY = "summary"
    DELTA_AND_RESIDUALS = "delta_and_residuals"
    FULL = "full"


class CompetingChoice(WorkbenchModel):
    """Another applicable claim on a column that the resolution did not emit.

    Identified by choice identity — `(set_id, conditioning, proto_segment)` —
    not by `set_id` alone: under units-v2 two conditioned claims on one local
    set can both hold in a column (`#_` and `_#` on a one-token word), and an
    identity by set would make that competition invisible.
    """

    set_id: NonEmptyStr
    proto_segment: NonEmptyStr | None
    confidence: float = Field(gt=0.0, le=1.0)
    conditioning: RuleEnvironment | None = None


class ColumnResolution(WorkbenchModel):
    """How one alignment column got its proto value, or failed to."""

    source_positions: tuple[PieceSource, ...] = ()
    evidence_column_id: NonEmptyStr | None = None
    unit_id: NonEmptyStr | None = None
    unmatched_reason: NonEmptyStr | None = None

    column_index: int = Field(ge=0)
    reflexes: tuple[str | None, ...]
    set_id: NonEmptyStr | None = None
    proto_segment: NonEmptyStr | None = None
    resolved_by: Literal[
        "set",
        "conditioned_set",
        "residue_policy",
        "residue_disposition",
        "restoration",
    ]
    competing_set_ids: tuple[NonEmptyStr, ...] = ()
    """Other committed sets that also matched this column.

    Populated only where more than one set matched, which is the ambiguity
    `test_proto_assembly` surfaces so the session can disambiguate it before
    committing. Resolving it silently by segment order would be the harness
    making a call the model is better placed to make.

    Kept as the distinct *other* set IDs; a competitor on the winner's own set
    is reported in `competing_choices` only.
    """
    competing_choices: tuple[CompetingChoice, ...] = ()
    """Every other distinct applicable choice, including ones on the same set.

    Empty on reports written before the field existed. Identical duplicate
    claims of the winner are not competitors and are not listed.
    """
    decided_by_equal_confidence: bool = False
    """A competing choice had the winner's confidence and another value.

    The documented order (ascending proto segment, then set ID) picked the
    value, which is an arbitrary choice. A rival with the same value is still
    listed in `competing_choices` but does not set this: it would have emitted
    the same segment. Not to be confused with the beam-level
    `traversal.beam.decided_by_tie_break`.
    """


class ConceptAssemblyReport(WorkbenchModel):
    """What the assembler did to one concept.

    The compact rendering only — set IDs, never the alignment rows. The
    `correspondence_maps` measurement is the precedent and the warning: 448 KB
    of a 10,017 KB result for something no reader had asked for.
    """

    unit_ids: tuple[NonEmptyStr, ...] = ()
    unmatched_columns: tuple[ColumnResolution, ...] = ()

    concept_id: NonEmptyStr
    alignment_id: NonEmptyStr
    assembled_segments: tuple[str, ...] = ()
    columns: tuple[ColumnResolution, ...] = ()
    """Per-column resolutions; populated for `detail="full"` only."""
    unaccounted_column_count: int = Field(default=0, ge=0)
    column_count: int = Field(default=0, ge=0)
    matched_anchor_ids: tuple[NonEmptyStr, ...] = ()
    cross_branch_assembled: bool = False
    """No single child's derived cascade reproduces this assembled form.

    Decidable in one pass over the children with no prior knowledge of which
    concepts mixed, and its converse doubles as the verification of the derived
    rules: where some child *does* reproduce the form, that child's rules are
    confirmed against the assembler rather than assumed to agree with it.
    """


class AlignmentOverride(WorkbenchModel):
    """One concept's alignment, re-laid by the model."""

    concept_id: NonEmptyStr = Field(
        description="Concept ID whose alignment is being overridden.",
    )
    unit_id: NonEmptyStr | None = Field(default=None, description="Exact evidence unit to realign; required for partial evidence. Whole-form legacy edits omit this.")
    analysis_ids: tuple[str | None, ...] = Field(
        default=(),
        description=(
            "Optional form analysis IDs, one per child row in child_node_ids order "
            "(or empty); must have len(analysis_ids) == len(rows) when provided."
        ),
    )
    rationale: NonEmptyStr = Field(
        description="Required linguistic rationale explaining why this realignment is proposed.",
    )
    rows: tuple[tuple[str | None, ...], ...] = Field(
        min_length=2,
        description=(
            "The re-laid alignment, one row per child, positional against "
            "child_node_ids, with null for a gap; all rows must have equal width. "
            "Dropping the nulls from each row must reproduce that unit's token slice "
            "when unit_id is set (or the child's whole form when unit_id is null), "
            "with an all-null row for any unattested child."
        ),
    )
    joins_set_id: NonEmptyStr | None = Field(
        default=None,
        description=(
            "The correspondence set this realignment claims the moved column "
            "joins. Naming one turns an edit into a claim the harness verifies: "
            "under units-v2 the named set must gain >= 1 aligned source column "
            "(source_gained > 0). Null selects new_set mode, which is legal, "
            "is counted separately, and bypasses that check."
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def accept_gap_spellings(cls, value):
        if not isinstance(value, dict):
            return value
        rows = value.get("rows")
        if not isinstance(rows, (list, tuple)):
            return value
        return {**value, "rows": tuple(normalize_written_gaps(row) for row in rows),
                "analysis_ids": tuple(value.get("analysis_ids", ())) }

    @model_validator(mode="after")
    def validate_width(self) -> AlignmentOverride:
        widths = {len(row) for row in self.rows}
        if len(widths) != 1:
            raise ValueError("every override row must have the same width")
        if self.analysis_ids and len(self.analysis_ids) != len(self.rows):
            raise ValueError("analysis_ids must contain one entry per child row")
        return self


__all__ = [
    "SET_ID_GAP",
    "SET_ID_SEPARATOR",
    "AlignmentOverride",
    "AssemblyDetail",
    "ColumnResolution",
    "CommitProtoInventoryArgs",
    "CommittedProtoInventory",
    "CompetingChoice",
    "ConceptAssemblyReport",
    "CorrespondenceCommitment",
    "ProtoInventorySpec",
    "ResidueDisposition",
    "ResiduePolicy",
    "SegmentRestoration",
    "SharedCorrespondenceClaim",
    "SpanDisposition",
    "WRITTEN_GAP_SPELLINGS",
    "claim_key",
    "conditioning_to_env",
    "derive_set_id",
    "normalize_conditioning_string",
    "normalize_written_gaps",
    "tolerant_legacy_deserialization",
    "validate_live_proto_segment",
]
