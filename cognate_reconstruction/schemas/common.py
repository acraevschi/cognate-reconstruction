"""Shared strict-model configuration and token conventions."""

from __future__ import annotations

from collections.abc import Callable
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, StringConstraints

NonEmptyStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


def min_length_str(min_length: int) -> Any:
    """Build a Pydantic v2 ``Annotated[str, StringConstraints(...)]`` enforcing ``min_length`` after stripping.

    Unlike ``NonEmptyStr = Field(min_length=N)`` (where the outer ``Field`` metadata does
    not override ``NonEmptyStr``'s inner ``StringConstraints(min_length=1)`` in Pydantic v2),
    this helper guarantees both runtime validation and ``model_json_schema()['minLength'] == N``.
    """
    if isinstance(min_length, bool) or not isinstance(min_length, int) or min_length < 1:
        raise ValueError(f"min_length must be a positive integer, got {min_length!r}")
    return Annotated[str, StringConstraints(strip_whitespace=True, min_length=min_length)]


MinLen8Str = min_length_str(8)
MinLen10Str = min_length_str(10)
MinLen12Str = min_length_str(12)
MinLen16Str = min_length_str(16)
MinLen20Str = min_length_str(20)
MinLen24Str = min_length_str(24)
MORPHOLOGICAL_BOUNDARY_TOKENS: frozenset[str] = frozenset({"+", "-"})


def order_json_schema_properties(
    field_order: tuple[str, ...],
) -> Callable[[dict[str, Any]], None]:
    """Return a Pydantic v2 ``json_schema_extra`` hook ordering properties cleanly.

    Useful on Pydantic subclasses where inherited base-class fields would
    otherwise precede subclass-declared anchor or rationale fields (e.g.
    ``base_hypothesis_id``, ``hypothesis_id``, or ``summary``).
    """

    def _reorder(schema: dict[str, Any]) -> None:
        props = schema.get("properties")
        if isinstance(props, dict):
            ordered: dict[str, Any] = {}
            for key in field_order:
                if key in props:
                    ordered[key] = props[key]
            for key, value in props.items():
                if key not in ordered:
                    ordered[key] = value
            schema["properties"] = ordered
        required = schema.get("required")
        if isinstance(required, list):
            rank = {key: idx for idx, key in enumerate(field_order)}
            fallback = len(field_order)
            schema["required"] = sorted(
                required, key=lambda key: (rank.get(key, fallback), required.index(key))
            )

    return _reorder


def sorted_token_set(value: frozenset[str]) -> list[str]:
    """Serialize a token set in one canonical order.

    A `frozenset` dumps in hash-table order, which depends on the process's
    string-hash seed and on insertion order. Digests are taken over these
    dumps (a stored hypothesis is re-digested from its JSON snapshot at
    commit), so an unsorted dump can differ from its own readback.
    """
    return sorted(value)


class WorkbenchModel(BaseModel):
    """Immutable, strict, and closed base class for serialized workbench data."""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        frozen=True,
        validate_default=True,
    )
