"""Shared strict-model configuration and token conventions."""

from __future__ import annotations

from collections.abc import Callable
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, StringConstraints

NonEmptyStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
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
