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
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import Field

from cognate_reconstruction.schemas.common import WorkbenchModel
from cognate_reconstruction.schemas.evidence import digest

_BASE36_ALPHABET = "0123456789abcdefghijklmnopqrstuvwxyz"

_SEG_OVERLAY_RE = re.compile(r"^m[1-9]\d*$")
_ALN_OVERLAY_RE = re.compile(r"^a[1-9]\d*$")
_HYPOTHESIS_RE = re.compile(r"^h[1-9]\d*$")
_PATTERN_ID_RE = re.compile(r"^P[1-9]\d*(?:-[0-9a-z]+)?$")
_LOCAL_SET_ID_RE = re.compile(r"^U[1-9]\d*(?:-[0-9a-z]+)?$")

# Compact workspace-level entity IDs (§3.4):
_AUTO_BRANCH_RULE_ID_RE = re.compile(r"^r([1-9]\d*)$")
CUSTOM_BRANCH_RULE_ID_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,11}$")
_BORROWING_ID_RE = re.compile(r"^b([1-9]\d*)$")
_SEMANTIC_SHIFT_ID_RE = re.compile(r"^s([1-9]\d*)$")
_MORPHEME_PATTERN_ID_RE = re.compile(r"^mp([1-9]\d*)$")
_ORTHOGRAPHY_EMENDATION_ID_RE = re.compile(r"^e([1-9]\d*)$")
_PROMOTED_REVISION_ID_RE = re.compile(r"^pr([1-9]\d*)$")
_ARCHIVED_CLADE_ID_RE = re.compile(r"^arch([1-9]\d*)$")
_COGNATE_CLUSTER_ID_RE = re.compile(r"^cg([1-9]\d*)$")
_INTERVENTION_ID_RE = re.compile(r"^hitl([1-9]\d*)$")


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


def _require_positive_index(index: int, kind: str) -> int:
    if isinstance(index, bool) or not isinstance(index, int) or index < 1:
        raise ValueError(f"{kind} ID index must be a positive integer, got {index!r}")
    return index


def format_branch_rule_id(index: int) -> str:
    """Format a 1-based auto-minted ordered branch rule ID (e.g. ``r1``)."""
    return f"r{_require_positive_index(index, 'branch_rule')}"


def format_borrowing_id(index: int) -> str:
    """Format a 1-based borrowing annotation ID (e.g. ``b1``)."""
    return f"b{_require_positive_index(index, 'borrowing')}"


def format_semantic_shift_id(index: int) -> str:
    """Format a 1-based semantic shift link ID (e.g. ``s1``)."""
    return f"s{_require_positive_index(index, 'semantic_shift')}"


def format_morpheme_pattern_id(index: int) -> str:
    """Format a 1-based lexicon-wide morpheme pattern ID (e.g. ``mp1``)."""
    return f"mp{_require_positive_index(index, 'morpheme_pattern')}"


def format_orthography_emendation_id(index: int) -> str:
    """Format a 1-based orthography emendation overlay ID (e.g. ``e1``)."""
    return f"e{_require_positive_index(index, 'orthography_emendation')}"


def format_promoted_revision_id(index: int) -> str:
    """Format a 1-based promoted proto revision ID (e.g. ``pr1``)."""
    return f"pr{_require_positive_index(index, 'promoted_revision')}"


def format_archived_clade_id(index: int) -> str:
    """Format a 1-based archived clade record ID (e.g. ``arch1``)."""
    return f"arch{_require_positive_index(index, 'archived_clade')}"


def format_cognate_cluster_id(index: int) -> str:
    """Format a 1-based cognate cluster ID (e.g. ``cg1``)."""
    return f"cg{_require_positive_index(index, 'cognate_cluster')}"


def format_intervention_id(index: int) -> str:
    """Format a 1-based human intervention ID (e.g. ``hitl1``)."""
    return f"hitl{_require_positive_index(index, 'intervention')}"


def is_seg_overlay_id(value: str | None) -> bool:
    """Return True if ``value`` is a compact ``m*`` morpheme segmentation overlay ID."""
    return isinstance(value, str) and bool(_SEG_OVERLAY_RE.match(value))


def is_aln_overlay_id(value: str | None) -> bool:
    """Return True if ``value`` is a compact ``a*`` alignment overlay ID."""
    return isinstance(value, str) and bool(_ALN_OVERLAY_RE.match(value))


def is_hypothesis_id(value: str | None) -> bool:
    """Return True if ``value`` is a compact ``h*`` stored hypothesis ID."""
    return isinstance(value, str) and bool(_HYPOTHESIS_RE.match(value))


def is_auto_branch_rule_id(value: str | None) -> bool:
    """Return True if ``value`` is an auto-minted ``r1, r2, ...`` branch rule ID."""
    return isinstance(value, str) and bool(_AUTO_BRANCH_RULE_ID_RE.match(value))


def is_branch_rule_id(value: str | None) -> bool:
    """Return True if ``value`` is a valid ``r*`` or custom branch-prefixed rule ID (e.g. ``W1``, ``E1``, ``A1``)."""
    return isinstance(value, str) and bool(CUSTOM_BRANCH_RULE_ID_RE.match(value))


def validate_branch_rule_id(value: str) -> str:
    """Validate and return a compact/custom branch rule ID against ``^[A-Za-z][A-Za-z0-9_]{0,11}$``."""
    if not is_branch_rule_id(value):
        raise ValueError(
            f"Invalid branch rule ID {value!r}; expected match for "
            f"{CUSTOM_BRANCH_RULE_ID_RE.pattern} (e.g. 'r1', 'W1', 'E1', 'A1')"
        )
    return value


def is_borrowing_id(value: str | None) -> bool:
    """Return True if ``value`` is a compact ``b*`` borrowing ID."""
    return isinstance(value, str) and bool(_BORROWING_ID_RE.match(value))


def is_semantic_shift_id(value: str | None) -> bool:
    """Return True if ``value`` is a compact ``s*`` semantic shift ID."""
    return isinstance(value, str) and bool(_SEMANTIC_SHIFT_ID_RE.match(value))


def is_morpheme_pattern_id(value: str | None) -> bool:
    """Return True if ``value`` is a compact ``mp*`` morpheme pattern ID."""
    return isinstance(value, str) and bool(_MORPHEME_PATTERN_ID_RE.match(value))


def is_orthography_emendation_id(value: str | None) -> bool:
    """Return True if ``value`` is a compact ``e*`` orthography emendation ID."""
    return isinstance(value, str) and bool(_ORTHOGRAPHY_EMENDATION_ID_RE.match(value))


def is_promoted_revision_id(value: str | None) -> bool:
    """Return True if ``value`` is a compact ``pr*`` promoted proto revision ID."""
    return isinstance(value, str) and bool(_PROMOTED_REVISION_ID_RE.match(value))


def is_archived_clade_id(value: str | None) -> bool:
    """Return True if ``value`` is a compact ``arch*`` archived clade ID."""
    return isinstance(value, str) and bool(_ARCHIVED_CLADE_ID_RE.match(value))


def is_cognate_cluster_id(value: str | None) -> bool:
    """Return True if ``value`` is a compact ``cg*`` cognate cluster ID."""
    return isinstance(value, str) and bool(_COGNATE_CLUSTER_ID_RE.match(value))


def is_intervention_id(value: str | None) -> bool:
    """Return True if ``value`` is a compact ``hitl*`` human intervention ID."""
    return isinstance(value, str) and bool(_INTERVENTION_ID_RE.match(value))


class WorkspaceIdCounters(WorkbenchModel):
    """Immutable, checkpoint-serializable monotonic counters for all compact workspace IDs."""

    seg_overlay: int = Field(default=0, ge=0)
    aln_overlay: int = Field(default=0, ge=0)
    hypothesis: int = Field(default=0, ge=0)
    branch_rule: int = Field(default=0, ge=0)
    borrowing: int = Field(default=0, ge=0)
    semantic_shift: int = Field(default=0, ge=0)
    morpheme_pattern: int = Field(default=0, ge=0)
    orthography_emendation: int = Field(default=0, ge=0)
    promoted_revision: int = Field(default=0, ge=0)
    archived_clade: int = Field(default=0, ge=0)
    cognate_cluster: int = Field(default=0, ge=0)
    intervention: int = Field(default=0, ge=0)


_COUNTER_PATTERNS: dict[str, re.Pattern[str]] = {
    "seg_overlay": re.compile(r"^m([1-9]\d*)$"),
    "aln_overlay": re.compile(r"^a([1-9]\d*)$"),
    "hypothesis": re.compile(r"^h([1-9]\d*)$"),
    "branch_rule": _AUTO_BRANCH_RULE_ID_RE,
    "borrowing": _BORROWING_ID_RE,
    "semantic_shift": _SEMANTIC_SHIFT_ID_RE,
    "morpheme_pattern": _MORPHEME_PATTERN_ID_RE,
    "orthography_emendation": _ORTHOGRAPHY_EMENDATION_ID_RE,
    "promoted_revision": _PROMOTED_REVISION_ID_RE,
    "archived_clade": _ARCHIVED_CLADE_ID_RE,
    "cognate_cluster": _COGNATE_CLUSTER_ID_RE,
    "intervention": _INTERVENTION_ID_RE,
}

_COUNTER_FORMATTERS = {
    "seg_overlay": format_seg_overlay_id,
    "aln_overlay": format_aln_overlay_id,
    "hypothesis": format_hypothesis_id,
    "branch_rule": format_branch_rule_id,
    "borrowing": format_borrowing_id,
    "semantic_shift": format_semantic_shift_id,
    "morpheme_pattern": format_morpheme_pattern_id,
    "orthography_emendation": format_orthography_emendation_id,
    "promoted_revision": format_promoted_revision_id,
    "archived_clade": format_archived_clade_id,
    "cognate_cluster": format_cognate_cluster_id,
    "intervention": format_intervention_id,
}


class WorkspaceIdAllocator:
    """Deterministic, monotonic workspace compact ID allocator with atomic copy/restore."""

    def __init__(self, counters: WorkspaceIdCounters | Mapping[str, int] | None = None) -> None:
        if counters is None:
            initial = WorkspaceIdCounters()
        elif isinstance(counters, WorkspaceIdCounters):
            initial = counters
        else:
            initial = WorkspaceIdCounters.model_validate(dict(counters))
        self._counts: dict[str, int] = initial.model_dump()

    def copy(self) -> WorkspaceIdAllocator:
        """Return an independent copy for staging atomic workspace mutations."""
        return WorkspaceIdAllocator(self.snapshot())

    def snapshot(self) -> WorkspaceIdCounters:
        """Export an immutable, JSON-serializable counter snapshot."""
        return WorkspaceIdCounters(**self._counts)

    def restore(self, counters: WorkspaceIdCounters | Mapping[str, int]) -> None:
        """Replace counter state from a snapshot or dict (e.g. on commit or resume)."""
        validated = (
            counters
            if isinstance(counters, WorkspaceIdCounters)
            else WorkspaceIdCounters.model_validate(dict(counters))
        )
        self._counts = validated.model_dump()

    def observe(self, kind: str, existing_id: str) -> None:
        """Advance ``kind`` monotonically if ``existing_id`` matches its auto-counter prefix."""
        pattern = _COUNTER_PATTERNS.get(kind)
        if pattern is None:
            raise ValueError(f"Unknown compact ID counter kind: {kind!r}")
        match = pattern.match(existing_id)
        if match is not None:
            idx = int(match.group(1))
            if idx > self._counts[kind]:
                self._counts[kind] = idx

    def next_id(self, kind: str) -> str:
        """Increment ``kind`` and return its formatted compact ID."""
        formatter = _COUNTER_FORMATTERS.get(kind)
        if formatter is None:
            raise ValueError(f"Unknown compact ID counter kind: {kind!r}")
        self._counts[kind] += 1
        return formatter(self._counts[kind])

    def next_seg_overlay_id(self) -> str:
        return self.next_id("seg_overlay")

    def next_aln_overlay_id(self) -> str:
        return self.next_id("aln_overlay")

    def next_hypothesis_id(self) -> str:
        return self.next_id("hypothesis")

    def next_branch_rule_id(self) -> str:
        return self.next_id("branch_rule")

    def next_borrowing_id(self) -> str:
        return self.next_id("borrowing")

    def next_semantic_shift_id(self) -> str:
        return self.next_id("semantic_shift")

    def next_morpheme_pattern_id(self) -> str:
        return self.next_id("morpheme_pattern")

    def next_orthography_emendation_id(self) -> str:
        return self.next_id("orthography_emendation")

    def next_promoted_revision_id(self) -> str:
        return self.next_id("promoted_revision")

    def next_archived_clade_id(self) -> str:
        return self.next_id("archived_clade")

    def next_cognate_cluster_id(self) -> str:
        return self.next_id("cognate_cluster")

    def next_intervention_id(self) -> str:
        return self.next_id("intervention")


__all__ = [
    "CUSTOM_BRANCH_RULE_ID_RE",
    "WorkspaceIdAllocator",
    "WorkspaceIdCounters",
    "format_alignment_id",
    "format_aln_overlay_id",
    "format_analysis_id",
    "format_archived_clade_id",
    "format_borrowing_id",
    "format_branch_rule_id",
    "format_cognate_cluster_id",
    "format_column_id",
    "format_hypothesis_id",
    "format_intervention_id",
    "format_local_set_id",
    "format_morpheme_pattern_id",
    "format_orthography_emendation_id",
    "format_pattern_id",
    "format_promoted_revision_id",
    "format_revision_tag",
    "format_seg_overlay_id",
    "format_semantic_shift_id",
    "is_aln_overlay_id",
    "is_archived_clade_id",
    "is_auto_branch_rule_id",
    "is_borrowing_id",
    "is_branch_rule_id",
    "is_cognate_cluster_id",
    "is_hypothesis_id",
    "is_intervention_id",
    "is_legacy_local_set_id",
    "is_legacy_pattern_id",
    "is_local_set_id",
    "is_morpheme_pattern_id",
    "is_orthography_emendation_id",
    "is_pattern_id",
    "is_promoted_revision_id",
    "is_seg_overlay_id",
    "is_semantic_shift_id",
    "short_base36",
    "validate_branch_rule_id",
]
