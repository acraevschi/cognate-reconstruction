"""Phoneme/grapheme natural-class definitions, registry, file I/O, and review hook seam."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Sequence
from enum import StrEnum
from pathlib import Path
from typing import Literal, Protocol, runtime_checkable

from pydantic import Field, field_validator, model_validator

from cognate_reconstruction.schemas.common import NonEmptyStr, WorkbenchModel

PHONEME_CLASS_MODES: tuple[str, ...] = ("off", "model", "file")
"""Supported CLI and runtime modes for `$CLASS_ID` natural-class conditioning."""

_CLASS_ID_RE = re.compile(r"^(?:[A-Za-z]|_[A-Za-z0-9])[A-Za-z0-9]*(?:_[A-Za-z0-9]+)*$")
_FORBIDDEN_MEMBER_CHARS: frozenset[str] = frozenset(">/_#{},$!")
_GAP_MEMBER_TOKENS: frozenset[str] = frozenset({"Ø", "∅"})


class PhonemeClassMode(StrEnum):
    """Runtime mode governing `$CLASS_ID` references in conditioning and rules."""

    OFF = "off"
    MODEL = "model"
    FILE = "file"


def _validate_class_id(raw: str) -> str:
    if raw.startswith("$"):
        stripped = raw.lstrip("$")
        suggestion = stripped or "CLASS_ID"
        raise ValueError(
            f"class_id {raw!r} must not include a leading '$'; define class_id "
            f"as {suggestion!r} and reference it as '${suggestion}' in "
            "conditioning or rules"
        )
    if not _CLASS_ID_RE.match(raw):
        raise ValueError(
            f"invalid class_id {raw!r}: must start with an ASCII letter or '_<alnum>' "
            "and use only single internal underscores between alphanumeric characters"
        )
    return raw


def _validate_member_token(raw: str) -> str:
    if any(ch.isspace() for ch in raw):
        raise ValueError(
            f"phoneme class member token {raw!r} must not contain whitespace"
        )
    if raw in _GAP_MEMBER_TOKENS:
        raise ValueError(
            f"phoneme class member token {raw!r} is a gap marker and cannot "
            "belong to a phoneme class"
        )
    bad = sorted({ch for ch in raw if ch in _FORBIDDEN_MEMBER_CHARS})
    if bad:
        raise ValueError(
            f"phoneme class member token {raw!r} contains DSL reserved "
            f"character(s) {bad}"
        )
    return raw


class PhonemeClassDefinition(WorkbenchModel):
    """One named phonological/graphemic class expanded deterministically for `$CLASS_ID`."""

    class_id: NonEmptyStr = Field(
        description=(
            "Identifier referenced as $CLASS_ID in conditioning and rules "
            "(e.g. 'STOP_CODA', 'FRONT_V'; ASCII letters, digits, underscores, "
            "starting with letter/underscore, without leading '$')."
        ),
    )
    scope_node_ids: tuple[NonEmptyStr, ...] = Field(
        default=(),
        description=(
            "Optional node/language IDs scoping this class; empty applies "
            "across all nodes in the family."
        ),
    )
    description: NonEmptyStr | None = Field(
        default=None,
        description="Optional human-readable phonological note.",
    )
    features: tuple[NonEmptyStr, ...] = Field(
        default=(),
        description=(
            "Explicit phonological feature descriptors of the class "
            "(e.g. ('consonantal', 'stop', 'coda') or ('+syllabic', '+front'))."
        ),
    )
    members: tuple[NonEmptyStr, ...] = Field(
        min_length=1,
        description=(
            "Sorted distinct exact phoneme/grapheme tokens belonging to this class."
        ),
    )

    @field_validator("class_id", mode="after")
    @classmethod
    def _check_class_id(cls, value: str) -> str:
        return _validate_class_id(value)

    @field_validator("members", mode="after")
    @classmethod
    def _canonicalize_members(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        validated = [_validate_member_token(token) for token in value]
        return tuple(sorted(dict.fromkeys(validated)))

    @field_validator("features", mode="after")
    @classmethod
    def _deduplicate_features(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(dict.fromkeys(value))

    @field_validator("scope_node_ids", mode="after")
    @classmethod
    def _canonicalize_scope_node_ids(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(sorted(dict.fromkeys(value)))


class PhonemeEntrySpec(WorkbenchModel):
    """Optional phoneme-first entry mapping one token to one or more class IDs."""

    token: NonEmptyStr = Field(
        description="Exact phoneme/grapheme token (without whitespace or DSL reserved characters).",
    )
    classes: tuple[NonEmptyStr, ...] = Field(
        default=(),
        description="Class IDs (without leading '$') to which this token belongs.",
    )
    features: tuple[NonEmptyStr, ...] = Field(
        default=(),
        description="Optional phonological feature descriptors associated with this token.",
    )
    scope_node_ids: tuple[NonEmptyStr, ...] = Field(
        default=(),
        description=(
            "Optional node/language IDs scoping this phoneme entry; empty "
            "applies across all nodes in the family."
        ),
    )

    @field_validator("token", mode="after")
    @classmethod
    def _check_token(cls, value: str) -> str:
        return _validate_member_token(value)

    @field_validator("classes", mode="after")
    @classmethod
    def _check_classes(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        validated = [_validate_class_id(cid) for cid in value]
        return tuple(dict.fromkeys(validated))

    @field_validator("features", mode="after")
    @classmethod
    def _deduplicate_features(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(dict.fromkeys(value))

    @field_validator("scope_node_ids", mode="after")
    @classmethod
    def _canonicalize_scope_node_ids(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(sorted(dict.fromkeys(value)))


class PhonemeClassFileSpec(WorkbenchModel):
    """Serialized phoneme/grapheme class file specification (JSON or YAML)."""

    schema_version: Literal["phoneme-classes-v1"] = Field(
        default="phoneme-classes-v1",
        description="Schema version for phoneme-class specification files.",
    )
    family_id: NonEmptyStr | None = Field(
        default=None,
        description="Optional family identifier for provenance.",
    )
    classes: tuple[PhonemeClassDefinition, ...] = Field(
        default=(),
        description="Explicit class-first phoneme/grapheme class definitions.",
    )
    phonemes: tuple[PhonemeEntrySpec, ...] = Field(
        default=(),
        description="Optional phoneme-first entries assigning tokens into named classes.",
    )

    @model_validator(mode="after")
    def _check_unique_class_scopes(self) -> PhonemeClassFileSpec:
        seen: set[tuple[str, tuple[str, ...]]] = set()
        for defn in self.classes:
            key = (defn.class_id, defn.scope_node_ids)
            if key in seen:
                raise ValueError(
                    f"duplicate phoneme class definition for class_id={defn.class_id!r} "
                    f"with scope_node_ids={list(defn.scope_node_ids)}"
                )
            seen.add(key)
        return self

    def resolved_classes(self) -> tuple[PhonemeClassDefinition, ...]:
        """Merge explicit `classes` with any `phonemes` entries deterministically."""
        grouped_members: dict[tuple[str, tuple[str, ...]], list[str]] = {}
        grouped_features: dict[tuple[str, tuple[str, ...]], list[str]] = {}
        grouped_descriptions: dict[tuple[str, tuple[str, ...]], str | None] = {}

        for defn in self.classes:
            key = (defn.class_id, defn.scope_node_ids)
            if key in grouped_members:
                raise ValueError(
                    f"duplicate phoneme class definition for class_id={defn.class_id!r} "
                    f"with scope_node_ids={list(defn.scope_node_ids)}"
                )
            grouped_members[key] = list(defn.members)
            grouped_features[key] = list(defn.features)
            grouped_descriptions[key] = defn.description

        for entry in self.phonemes:
            for class_id in entry.classes:
                key = (class_id, entry.scope_node_ids)
                grouped_members.setdefault(key, []).append(entry.token)
                grouped_features.setdefault(key, []).extend(entry.features)
                grouped_descriptions.setdefault(key, None)

        resolved: list[PhonemeClassDefinition] = []
        for class_id, scope_node_ids in sorted(grouped_members):
            resolved.append(
                PhonemeClassDefinition(
                    class_id=class_id,
                    features=tuple(dict.fromkeys(grouped_features[(class_id, scope_node_ids)])),
                    members=tuple(sorted(dict.fromkeys(grouped_members[(class_id, scope_node_ids)]))),
                    scope_node_ids=scope_node_ids,
                    description=grouped_descriptions[(class_id, scope_node_ids)],
                )
            )
        return tuple(resolved)


class PhonemeClassRegistry:
    """Active node-scoped registry mapping `class_id` to canonical sorted members."""

    def __init__(
        self,
        classes: Sequence[PhonemeClassDefinition] = (),
        *,
        node_id: str | None = None,
        child_ids: Sequence[str] = (),
    ) -> None:
        active_scope: set[str] = set(child_ids)
        if node_id is not None:
            active_scope.add(node_id)

        by_id: dict[str, list[PhonemeClassDefinition]] = {}
        for defn in classes:
            if not defn.scope_node_ids or bool(set(defn.scope_node_ids) & active_scope):
                by_id.setdefault(defn.class_id, []).append(defn)

        merged: list[PhonemeClassDefinition] = []
        for class_id in sorted(by_id):
            group = by_id[class_id]
            distinct_members = {item.members for item in group}
            if len(distinct_members) > 1:
                conflict_details = "; ".join(
                    f"scope={list(item.scope_node_ids) or ['*']} members={list(item.members)}"
                    for item in group
                )
                raise ValueError(
                    f"conflicting phoneme class definitions for class_id={class_id!r} "
                    f"within overlapping scope: {conflict_details}"
                )
            members = group[0].members
            features = tuple(dict.fromkeys(f for item in group for f in item.features))
            scope_node_ids = (
                ()
                if any(not item.scope_node_ids for item in group)
                else tuple(sorted({s for item in group for s in item.scope_node_ids}))
            )
            descriptions = tuple(
                dict.fromkeys(
                    item.description for item in group if item.description is not None
                )
            )
            description = "; ".join(descriptions) if descriptions else None
            merged.append(
                PhonemeClassDefinition(
                    class_id=class_id,
                    features=features,
                    members=members,
                    scope_node_ids=scope_node_ids,
                    description=description,
                )
            )

        self._definitions: tuple[PhonemeClassDefinition, ...] = tuple(merged)
        self._by_id: dict[str, PhonemeClassDefinition] = {
            item.class_id: item for item in self._definitions
        }

    @property
    def definitions(self) -> tuple[PhonemeClassDefinition, ...]:
        return self._definitions

    def __len__(self) -> int:
        return len(self._definitions)

    def __bool__(self) -> bool:
        return bool(self._definitions)

    def __contains__(self, class_id: object) -> bool:
        return isinstance(class_id, str) and class_id in self._by_id

    def get(self, class_id: str) -> PhonemeClassDefinition | None:
        return self._by_id.get(class_id)

    def as_parser_map(self) -> dict[str, tuple[str, ...]]:
        """Return `{class_id: members}` suitable for `parse_environment` and `parse_rule`."""
        return {defn.class_id: defn.members for defn in self._definitions}

    def validate_against_glyphs(self, attested_glyphs: Iterable[str]) -> None:
        """Reject any `$CLASS_ID` that collides with a literal attested glyph."""
        glyph_set = set(attested_glyphs)
        collisions = [
            f"${defn.class_id}"
            for defn in self._definitions
            if f"${defn.class_id}" in glyph_set
        ]
        if collisions:
            raise ValueError(
                f"phoneme class reference(s) {collisions} collide with literal "
                "attested glyph(s) in the active lexicons; choose non-colliding "
                "class_id names"
            )

    def unattested_member_warnings(
        self,
        attested_glyphs: Iterable[str],
        proto_glyphs: Iterable[str] = (),
    ) -> tuple[str, ...]:
        """Return deterministic warnings for class members absent from attested & proto glyphs."""
        known = set(attested_glyphs) | set(proto_glyphs)
        warnings: list[str] = []
        for defn in self._definitions:
            missing = [member for member in defn.members if member not in known]
            if missing:
                warnings.append(
                    f"phoneme class '${defn.class_id}' lists member(s) {missing} "
                    "not attested in active child lexicons or committed proto-segments"
                )
        return tuple(warnings)

    @classmethod
    def resolve_from_features(
        cls,
        features: Sequence[str],
        input_visible_segments: Iterable[str],
    ) -> tuple[str, ...]:
        """Resolve ``PhonemeClassDefinition.features`` strictly over ``input_visible_segments``.

        Zero-leakage invariant: returned members are ALWAYS a sorted subset of
        ``input_visible_segments`` evaluated by the 28-feature BIPA parser,
        never introducing unattested proto-phonemes.
        """
        from cognate_reconstruction.phonology.features import resolve_segments_from_features

        return resolve_segments_from_features(features, input_visible_segments)

    @classmethod
    def build_definition_from_features(
        cls,
        *,
        class_id: str,
        features: Sequence[str],
        input_visible_segments: Iterable[str],
        scope_node_ids: Sequence[str] = (),
        description: str | None = None,
    ) -> PhonemeClassDefinition:
        """Build a zero-leakage ``PhonemeClassDefinition`` from feature predicates."""
        members = cls.resolve_from_features(features, input_visible_segments)
        if not members:
            raise ValueError(
                f"Feature predicates {list(features)} matched no segments in input_visible_segments"
            )
        return PhonemeClassDefinition(
            class_id=class_id,
            features=tuple(features),
            members=members,
            scope_node_ids=tuple(scope_node_ids),
            description=description,
        )


def load_phoneme_classes_file(path: Path | str) -> PhonemeClassFileSpec:
    """Load and validate a JSON or YAML `PhonemeClassFileSpec` from disk."""
    file_path = Path(path)
    if not file_path.exists():
        raise ValueError(f"phoneme classes file does not exist: {file_path}")
    raw_text = file_path.read_text(encoding="utf-8")
    suffix = file_path.suffix.lower()
    if suffix == ".json":
        try:
            spec = PhonemeClassFileSpec.model_validate_json(raw_text)
        except Exception as error:
            raise ValueError(
                f"invalid phoneme classes JSON file {file_path}: {error}"
            ) from error
    elif suffix in {".yaml", ".yml"}:
        try:
            import yaml
        except ImportError as error:
            raise ValueError(
                "PyYAML is required to load YAML phoneme-class files; "
                "install pyyaml or provide a .json file"
            ) from error
        try:
            class _PhonemeClassYamlLoader(yaml.SafeLoader):
                pass

            _stripped_yaml_tags = frozenset(
                {
                    "tag:yaml.org,2002:bool",
                    "tag:yaml.org,2002:timestamp",
                    "tag:yaml.org,2002:int",
                    "tag:yaml.org,2002:float",
                }
            )
            _PhonemeClassYamlLoader.yaml_implicit_resolvers = {
                key: [
                    (tag, regexp)
                    for tag, regexp in resolvers
                    if tag not in _stripped_yaml_tags
                ]
                for key, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
            }
            raw = yaml.load(raw_text, Loader=_PhonemeClassYamlLoader)
        except Exception as error:
            raise ValueError(
                f"malformed YAML in phoneme classes file {file_path}: {error}"
            ) from error
        if not isinstance(raw, dict):
            raise ValueError(
                f"phoneme classes YAML file {file_path} must contain a top-level mapping/object"
            )
        try:
            spec = PhonemeClassFileSpec.model_validate_json(json.dumps(raw))
        except Exception as error:
            raise ValueError(
                f"invalid phoneme classes YAML file {file_path}: {error}"
            ) from error
    else:
        raise ValueError(
            f"unsupported phoneme classes file format {suffix!r} for {file_path}; "
            "expected .json, .yaml, or .yml"
        )
    # Trigger resolution check so duplicate/conflicting definitions fail fast at startup.
    spec.resolved_classes()
    return spec


def serialize_proposed_phoneme_classes(
    spec: PhonemeClassFileSpec,
    path: Path | str,
) -> Path:
    """Write a deterministic indented JSON artifact for proposed phoneme classes."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(spec.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return out_path


@runtime_checkable
class PhonemeClassReviewHook(Protocol):
    """Seam allowing human/external review of model-proposed phoneme classes."""

    def review_proposed_classes(
        self,
        *,
        node_id: str,
        proposed: PhonemeClassFileSpec,
        artifact_path: Path | None = None,
    ) -> PhonemeClassFileSpec:
        """Inspect, optionally edit, and return the approved phoneme-class spec."""
        ...


__all__ = [
    "PHONEME_CLASS_MODES",
    "PhonemeClassDefinition",
    "PhonemeClassFileSpec",
    "PhonemeClassMode",
    "PhonemeClassRegistry",
    "PhonemeClassReviewHook",
    "PhonemeEntrySpec",
    "load_phoneme_classes_file",
    "serialize_proposed_phoneme_classes",
]
