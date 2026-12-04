"""One definition of "the environment of an aligned column", used everywhere.

Three separate mechanisms in this repository ask what lies beside a
correspondence: the `complementary_candidates` report that hands a model the
tokens distinguishing two sets, the `non-complementary-split` rejection that
checks a claimed conditioned split against the data, and the assembler's
two-pass resolution of a conditioned column. If they disagreed about what
"adjacent" means, a model would be handed tokens and then refused for using
them, with no way to see why. So the definition lives here once.

**Adjacency.** The columns of one alignment, in order, skipping every column
that contributes no segment. A column contributes nothing when no node shows a
segment in it (an all-gap column, which `build_correspondence_sets` also skips)
or, once an inventory exists, when the committed set covering it reconstructs
nothing. A column that puts no segment in the proto-form is not part of the
proto-environment.

**What a column reads as.** One rule: *a column reads as what it contributes to
the proto-form, and as what the nodes show where nothing has decided that yet.*

- before any inventory exists — which is the state `summarize_correspondences`
  reports from — nothing has decided anything, so every column reads as the
  distinct non-gap segments its nodes show;
- once an inventory exists, a column a committed set covers reads as that set's
  single `proto_segment`, a column the residue policy carries through reads as
  the witness's segment, and a column that contributes nothing — a dropped
  residue, or a set that reconstructs nothing — reads as the empty set and is
  skipped when walking.

The complementarity check and the assembler therefore resolve the columns the
same way, through the same code, before either looks at an environment.

The consequence worth stating, because it is the one asymmetry left: a token a
model was handed by the report is always accepted where it was observed, unless
the model's *own* inventory reconstructs that column as something else. The
goalposts can only be moved by the commit being checked, which is legible in
the commit.

**Satisfaction is membership, not agreement.** `left = ("e",)` is satisfied
when `e` is among the tokens the preceding column reads as — not when every
node shows `e` there. The report unions across nodes, so the check has to
accept the union it reported.

**A word edge is `#`.** It cannot collide with a segment because
`rules/parser.py::_tokens` refuses `#` inside a segment expression.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from cognate_reconstruction.schemas.common import MORPHOLOGICAL_BOUNDARY_TOKENS
from cognate_reconstruction.schemas.rules import RuleEnvironment

WORD_EDGE_TOKEN = "#"
"""How a word edge is reported among context tokens.

`rules/parser.py::_tokens` refuses `#` inside a segment expression, so this can
never be confused with a segment a node actually shows.
"""

ColumnReading = frozenset[str] | None
"""What one column reads as: its tokens, or `None` for "not yet decided".

An empty frozenset means the column contributes nothing and is skipped when
walking. `None` means a caller could not decide the column yet — the assembler's
pass-2 case — and any environment whose evaluation reaches it is undecidable
rather than false.
"""

UNDECIDED = "undecided"
"""Sentinel returned by `environment_matches` when a reading was `None`."""


def observed_column_tokens(
    rows: Sequence[Sequence[str | None]],
    column_index: int,
) -> frozenset[str]:
    """The distinct non-gap segments the nodes show in one aligned column."""
    return frozenset(
        row[column_index]
        for row in rows
        if column_index < len(row) and row[column_index] is not None
    )


def observed_readings(
    rows: Sequence[Sequence[str | None]],
) -> tuple[frozenset[str], ...]:
    """Read every column of an alignment as the segments its nodes show."""
    width = max((len(row) for row in rows), default=0)
    return tuple(observed_column_tokens(rows, index) for index in range(width))


def _slot_mentions_boundary(slot: Sequence[str]) -> bool:
    """Return True when an environment slot explicitly names a boundary token."""
    return any(token in MORPHOLOGICAL_BOUNDARY_TOKENS for token in slot)


def _is_boundary_only_reading(reading: frozenset[str]) -> bool:
    """Return True when a non-empty column reading consists solely of boundaries."""
    return bool(reading) and reading <= MORPHOLOGICAL_BOUNDARY_TOKENS


def _neighbours(
    readings: Sequence[ColumnReading],
    index: int,
    *,
    forward: bool,
    skip_boundaries: bool = True,
) -> tuple[list[frozenset[str]], bool]:
    """Walk away from `index`, skipping empty (and optionally boundary-only) columns, until a `None` is hit.

    Returns the readings passed, nearest first, and whether the walk ran to the
    edge of the alignment without meeting an undecided column. A `False` second
    element means "there may be more material out there that nobody has decided
    yet", which is what makes a word-edge test undecidable.
    """
    positions = (
        range(index + 1, len(readings)) if forward else range(index - 1, -1, -1)
    )
    passed: list[frozenset[str]] = []
    for position in positions:
        reading = readings[position]
        if reading is None:
            return passed, False
        if not reading:
            continue
        if skip_boundaries and _is_boundary_only_reading(reading):
            continue
        passed.append(reading)
    return passed, True


def _match_side(
    readings: Sequence[ColumnReading],
    index: int,
    slots: Sequence[tuple[str, ...]],
    *,
    word_edge: bool,
    forward: bool,
) -> bool | str:
    """Match one side of a `RuleEnvironment` away from `index`.

    Skips empty columns always, and skips boundary-only columns (`+`/`-`) by
    default unless the current environment slot explicitly names a boundary
    token. Word-edge anchoring (`#`) skips remaining empty and boundary-only
    columns so `# a _` anchors cleanly at the first non-boundary segment.
    """
    step = 1 if forward else -1
    limit = len(readings) if forward else -1
    cursor = index + step

    ordered_slots = slots if forward else tuple(reversed(slots))
    for slot in ordered_slots:
        skip_boundaries = not _slot_mentions_boundary(slot)
        while cursor != limit:
            reading = readings[cursor]
            if reading is None:
                return UNDECIDED
            if not reading or (skip_boundaries and _is_boundary_only_reading(reading)):
                cursor += step
                continue
            break
        if cursor == limit:
            return False
        reading = readings[cursor]
        assert reading is not None
        if not any(token in reading for token in slot):
            return False
        cursor += step

    if word_edge:
        while cursor != limit:
            reading = readings[cursor]
            if reading is None:
                return UNDECIDED
            if not reading or _is_boundary_only_reading(reading):
                cursor += step
                continue
            return False
    return True


def environment_matches(
    environment: RuleEnvironment,
    readings: Sequence[ColumnReading],
    index: int,
) -> bool | str:
    """Does the column at `index` sit in `environment`?

    Returns `True`, `False`, or :data:`UNDECIDED` when the answer depends on a
    column whose reading is `None`. Callers that have decided every column — the
    report and the complementarity check — never see the third value; the
    assembler's pass 2 does, and that is exactly the "deciding neighbour is
    itself still ambiguous" case §4.4 of `docs/proto_inventory_design.md`
    requires to fall to residue.

    Morphological boundary-only columns (`+`, `-`) are transparent by default
    unless the matching slot explicitly names a boundary token.
    """
    left_slots = (
        environment.left.slots if environment.left is not None else ()
    )
    right_slots = (
        environment.right.slots if environment.right is not None else ()
    )

    left_res = _match_side(
        readings,
        index,
        left_slots,
        word_edge=environment.word_initial,
        forward=False,
    )
    if left_res is False:
        return False
    right_res = _match_side(
        readings,
        index,
        right_slots,
        word_edge=environment.word_final,
        forward=True,
    )
    if right_res is False:
        return False
    if left_res == UNDECIDED or right_res == UNDECIDED:
        return UNDECIDED
    return True


def context_tokens(
    readings: Sequence[ColumnReading],
    index: int,
) -> tuple[frozenset[str], frozenset[str]]:
    """The phonetic tokens immediately left and right of one column, edges included.

    Skips empty columns and boundary-only (`+`, `-`) columns so statistical
    conditioning surveys see phonetic neighbors across morphological seams.
    A word edge contributes :data:`WORD_EDGE_TOKEN` rather than nothing, so a
    set occurring only word-initially reports `{"#"}` on the left rather than an
    empty set that would read as "no information".
    """
    before, before_complete = _neighbours(
        readings, index, forward=False, skip_boundaries=True
    )
    after, after_complete = _neighbours(
        readings, index, forward=True, skip_boundaries=True
    )
    left = (
        before[0]
        if before
        else (frozenset({WORD_EDGE_TOKEN}) if before_complete else frozenset())
    )
    right = (
        after[0]
        if after
        else (frozenset({WORD_EDGE_TOKEN}) if after_complete else frozenset())
    )
    return left, right


def readings_from(
    rows: Sequence[Sequence[str | None]],
    decided: Mapping[int, ColumnReading],
) -> tuple[ColumnReading, ...]:
    """Read every column as what it contributes to the proto-form.

    `decided[index]` is what an inventory resolved the column to: a one-token
    set, the empty set for a column that contributes nothing, or `None` for a
    column nobody has decided yet. A column absent from `decided` falls back to
    the segments the nodes show, which is exactly what the pre-inventory report
    hands a model — so the degenerate case, an empty `decided`, is the report's
    own reading and the two can never drift apart.
    """
    width = max((len(row) for row in rows), default=0)
    return tuple(
        decided[index] if index in decided else observed_column_tokens(rows, index)
        for index in range(width)
    )


__all__ = [
    "UNDECIDED",
    "WORD_EDGE_TOKEN",
    "ColumnReading",
    "context_tokens",
    "environment_matches",
    "readings_from",
    "observed_column_tokens",
    "observed_readings",
]
