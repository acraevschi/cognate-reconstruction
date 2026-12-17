"""Compact, deterministic, collision-safe identifiers for LLM-facing tool outputs.

Replaces verbose SHA-256 hex suffixes (`csp-<24hex>`, `csu-<24hex>`,
`aln-<12hex>`, `seg-<12hex>`, `hyp-<24hex>`, `col-<24hex>`, `unit-<24hex>`,
and bare 24-hex `analysis_id`s) with short, unambiguous, typed IDs:

- Recurrence patterns: ``P1``, ``P2``, ... (or ``P1-<tag>`` under overlays /
  non-base revisions / subset scopes).
- Local correspondence sets: ``U1``, ``U2``, ... (or ``U1-<tag>`` under overlays /
  non-base revisions / subset scopes).
- Morpheme segmentation overlays: ``m1``, ``m2``, ...
- Alignment overlays: ``a1``, ``a2``, ...
- Stored hypotheses: ``h1``, ``h2``, ...
- Tuple-local alignments: ``g<6base36>``
- Tuple-local evidence columns: ``c<6base36>.<col_index>``
- Form analyses: ``n<6base36>``

All IDs are strictly disjoint in prefix space, never contain ``:`` (reserved
for ``<concept_id>:<id>`` composite keys), and preserve full revision
invalidation safety across overlays, ``unit_orders``, and subset queries.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from cognate_reconstruction.schemas.evidence import digest

_BASE36_ALPHABET = "0123456789abcdefghijklmnopqrstuvwxyz"

_SEG_OVERLAY_RE = re.compile(r"^m[1-9]\d*$")
_ALN_OVERLAY_RE = re.compile(r"^a[1-9]\d*$")
_HYPOTHESIS_RE = re.compile(r"^h[1-9]\d*$")
_PATTERN_ID_RE = re.compile(r"^P[1-9]\d*(?:-[0-9a-z]+)?$")
_LOCAL_SET_ID_RE = re.compile(r"^U[1-9]\d*(?:-[0-9a-z]+)?$")


def short_base36(hex_digest: str, length: int = 6) -> str:
    """Deterministically encode leading bits of a hex digest as fixed-width base36."""
    if length < 1:
        raise ValueError("length must be positive")
    modulus = 36**length
    # Use up to 16 hex chars (64 bits), which covers up to length=12 (36**12 < 2**64).
    raw = hex_digest[:16] if len(hex_digest) >= 16 else hex_digest.ljust(16, "0")
    value = int(raw, 16) % modulus
    chars: list[str] = []
    for _ in range(length):
        value, rem = divmod(value, 36)
        chars.append(_BASE36_ALPHABET[rem])
    return "".join(reversed(chars))


def format_pattern_id(index: int, tag: str = "") -> str:
    """Format a 1-based recurrence pattern ID (e.g. ``P1`` or ``P1-a1``)."""
    return f"P{index}-{tag}" if tag else f"P{index}"


def format_local_set_id(index: int, tag: str = "") -> str:
    """Format a 1-based local correspondence set ID (e.g. ``U1`` or ``U1-a1``)."""
    return f"U{index}-{tag}" if tag else f"U{index}"


def format_seg_overlay_id(index: int) -> str:
    """Format a 1-based morpheme segmentation overlay ID (e.g. ``m1``)."""
    return f"m{index}"


def format_aln_overlay_id(index: int) -> str:
    """Format a 1-based alignment overlay ID (e.g. ``a1``)."""
    return f"a{index}"


def format_hypothesis_id(index: int) -> str:
    """Format a 1-based stored hypothesis handle (e.g. ``h1``)."""
    return f"h{index}"


def format_alignment_id(tuple_key: str) -> str:
    """Format a compact tuple-local alignment ID (``g<6base36>``)."""
    return f"g{short_base36(tuple_key, 6)}"


def format_column_id(tuple_key: str, column_index: int) -> str:
    """Format a compact tuple-local evidence column ID (``c<6base36>.<idx>``)."""
    return f"c{short_base36(tuple_key, 6)}.{column_index}"


def format_analysis_id(analysis_digest: str) -> str:
    """Format a compact form analysis ID (``n<6base36>``)."""
    return f"n{short_base36(analysis_digest, 6)}"


def format_revision_tag(
    *,
    segmentation_overlay_id: str | None = None,
    alignment_overlay_id: str | None = None,
    unit_orders: Sequence[Any] = (),
    has_raw_overrides: bool = False,
    evidence_revision: str | None = None,
    scope_columns: Sequence[str] | None = None,
    canonical_columns: Sequence[str] | None = None,
) -> str:
    """Build a compact deterministic revision/scope suffix for ``P*``/``U*`` IDs.

    Returns ``""`` for base full-node evidence (no overlays, no ``unit_orders``,
    no unlabelled raw overrides, and canonical active child order), yielding
    bare ``P1``, ``P2``, ``U1``, ``U2`` IDs on the 95%+ common path. Any change
    in overlays, ``unit_orders``, raw overrides, or column subset/order produces
    a non-empty deterministic tag so earlier IDs are strictly invalidated.
    """
    parts: list[str] = []
    if segmentation_overlay_id:
        if _SEG_OVERLAY_RE.match(segmentation_overlay_id):
            parts.append(segmentation_overlay_id)
        else:
            parts.append(f"m{short_base36(digest(segmentation_overlay_id), 3)}")
    if alignment_overlay_id:
        if _ALN_OVERLAY_RE.match(alignment_overlay_id):
            parts.append(alignment_overlay_id)
        else:
            parts.append(f"a{short_base36(digest(alignment_overlay_id), 3)}")
    if unit_orders or (has_raw_overrides and not alignment_overlay_id):
        rev_hex = evidence_revision or digest(
            [
                [
                    c.model_dump(mode="json") if hasattr(c, "model_dump") else c
                    for c in unit_orders
                ],
                has_raw_overrides,
            ]
        )
        parts.append(f"r{short_base36(rev_hex, 4)}")
    if (
        scope_columns is not None
        and canonical_columns is not None
        and tuple(scope_columns) != tuple(canonical_columns)
    ):
        parts.append(
            f"s{short_base36(digest([tuple(scope_columns), evidence_revision]), 3)}"
        )
    return "".join(parts)


def is_pattern_id(value: str | None) -> bool:
    """Return True if ``value`` is a compact ``P*`` or legacy ``csp-*`` pattern ID."""
    if not isinstance(value, str) or not value:
        return False
    return bool(_PATTERN_ID_RE.match(value)) or value.startswith("csp-")


def is_local_set_id(value: str | None) -> bool:
    """Return True if ``value`` is a compact ``U*`` or legacy ``csu-*``/``cs-*`` set ID."""
    if not isinstance(value, str) or not value:
        return False
    return bool(_LOCAL_SET_ID_RE.match(value)) or value.startswith(("csu-", "cs-"))


def is_legacy_pattern_id(value: str | None) -> bool:
    """Return True if ``value`` uses the legacy ``csp-*`` prefix."""
    return isinstance(value, str) and value.startswith("csp-")


def is_legacy_local_set_id(value: str | None) -> bool:
    """Return True if ``value`` uses the legacy ``csu-*`` or ``cs-*`` prefix."""
    return isinstance(value, str) and value.startswith(("csu-", "cs-"))


__all__ = [
    "format_alignment_id",
    "format_aln_overlay_id",
    "format_analysis_id",
    "format_column_id",
    "format_hypothesis_id",
    "format_local_set_id",
    "format_pattern_id",
    "format_revision_tag",
    "format_seg_overlay_id",
    "is_legacy_local_set_id",
    "is_legacy_pattern_id",
    "is_local_set_id",
    "is_pattern_id",
    "short_base36",
]
