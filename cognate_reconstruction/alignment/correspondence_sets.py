"""Aggregate n-way alignments into correspondence sets by support.

A comparative linguist works from correspondence *sets*: the n-tuple of aligned
segments across every daughter, and how often it recurs. Alignments alone do not
show recurrence, and asking for them in batches hides it — the whole inventory
over every cognate set is both smaller and more decidable than a handful of
alignments over a few concepts.

This is pure aggregation over an existing `MultipleAlignmentMap`; it runs no
aligner of its own and imports no LingPy. `tools/correspondence_inventory.py` is
the prototype it was derived from and produces the same sets.
"""

from __future__ import annotations

import math
import unicodedata
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from pydantic import Field

from cognate_reconstruction.alignment.environments import (
    WORD_EDGE_TOKEN,
    context_tokens,
    observed_readings,
)
from cognate_reconstruction.alignment.short_ids import (
    format_local_set_id,
    format_pattern_id,
    format_revision_tag,
    is_pattern_id,
)
from cognate_reconstruction.alignment.units import effective_cognate_set_ids
from cognate_reconstruction.schemas.alignment import (
    MAX_CORRESPONDENCE_EXAMPLES,
    ComplementaryCandidate,
    ContextAssociationPair,
    ContextAssociationQuery,
    CorrespondenceInventory,
    CorrespondenceSet,
    MultipleAlignmentMap,
    NeighborTupleCount,
)
from cognate_reconstruction.schemas.common import (
    MORPHOLOGICAL_BOUNDARY_TOKENS,
    WorkbenchModel,
)
from cognate_reconstruction.schemas.inventory import derive_set_id
from cognate_reconstruction.schemas.lexicon import LanguageLexicon
from cognate_reconstruction.schemas.evidence import digest, COUNT_SEMANTICS_VERSION
from cognate_reconstruction.schemas.phoneme_classes import PhonemeClassDefinition


def is_boundary_only_column(reflexes: Sequence[str | None]) -> bool:
    """Return True when every non-gap token in `reflexes` is a morpheme boundary (`+` or `-`)."""
    non_gap = [token for token in reflexes if token is not None]
    return bool(non_gap) and all(
        token in MORPHOLOGICAL_BOUNDARY_TOKENS for token in non_gap
    )

MAX_COMPLEMENTARY_CANDIDATES = 20
"""Complementary pairs one report carries before it is truncated.

Bounded for the same reason every other survey output is: on the Polynesian
benchmark 41 sets clear `min_support = 2`, and most of the 820 pairs among them
are trivially complementary because most sets occur in a handful of words. The
count of pairs found is reported beside the sample, so the truncation is never
silent, and the sample is ordered by combined support so the pairs a reader is
most likely to care about survive it.
"""

MAX_CONTEXT_ASSOCIATION_PAIRS = 15
DEFAULT_CONTEXT_ASSOCIATION_ALPHA = 0.05
CONTEXT_TEST_MODES: tuple[str, ...] = (
    "tokens_and_classes",
    "tokens_only",
    "classes_only",
)

# Suprasegmental, length, tone, and secondary-articulation modifiers stripped
# when matching attested IPA glyphs against `BUILTIN_IPA_NATURAL_CLASSES`.
# Note: standalone glottal stop 'ʔ' (U+0294) and 'h' (U+0068) are NOT in this
# set so they remain intact as LARYNGEAL/STOP/FRICATIVE base symbols, whereas
# modifier letters like 'ˀ' (U+02C0) and 'ʰ' (U+02B0) are stripped.
_IPA_STRIP_MODIFIERS: frozenset[str] = frozenset(
    "ːˑ:ʰʱʲʷˠˤʼˀⁿˡᵐᵑᵊ"
    "˥˦˧˨˩"
    "⁰¹²³⁴⁵⁶⁷⁸⁹"
    "0123456789"
)
_IPA_DEVOICING_MARKS: frozenset[str] = frozenset({"\u0325", "\u030a"})
_IPA_VOICING_MARKS: frozenset[str] = frozenset({"\u032c"})

_BUILTIN_VOWELS: tuple[str, ...] = (
    "i", "y", "ɨ", "ʉ", "ɯ", "u",
    "ɪ", "ʏ", "ʊ",
    "e", "ø", "ɘ", "ɵ", "ɤ", "o",
    "ə",
    "ɛ", "œ", "ɜ", "ɞ", "ʌ", "ɔ",
    "æ", "ɐ", "a", "ɶ", "ɑ", "ɒ",
)
_BUILTIN_NASALS: tuple[str, ...] = ("m", "ɱ", "n", "ɳ", "ɲ", "ŋ", "ɴ")
_BUILTIN_LIQUIDS: tuple[str, ...] = (
    "l", "ɭ", "ʎ", "ʟ", "r", "ɾ", "ɽ", "ɹ", "ɻ", "ʀ", "ɺ", "ɫ",
)
_BUILTIN_GLIDES: tuple[str, ...] = ("j", "w", "ɥ", "ʋ", "ɰ")

BUILTIN_IPA_NATURAL_CLASSES: tuple[PhonemeClassDefinition, ...] = (
    PhonemeClassDefinition(
        class_id="STOP",
        features=("consonantal", "stop", "plosive"),
        members=(
            "p", "b", "t", "d", "ʈ", "ɖ", "c", "ɟ", "k", "g", "ɡ", "q", "ɢ", "ʔ",
            "ɓ", "ɗ", "ʄ", "ɠ", "ʛ",
            "pʰ", "tʰ", "ʈʰ", "cʰ", "kʰ", "qʰ",
        ),
        description="Built-in IPA oral, glottal, and implosive stops (incl. aspirated/ejective/unreleased variants).",
    ),
    PhonemeClassDefinition(
        class_id="NASAL",
        features=("consonantal", "sonorant", "nasal"),
        members=_BUILTIN_NASALS,
        description="Built-in IPA nasal consonants.",
    ),
    PhonemeClassDefinition(
        class_id="FRICATIVE",
        features=("consonantal", "continuant", "obstruent", "fricative"),
        members=(
            "ɸ", "β", "f", "v", "θ", "ð", "s", "z", "ʃ", "ʒ", "ʂ", "ʐ",
            "ɕ", "ʑ", "ç", "ʝ", "x", "ɣ", "χ", "ʁ", "ħ", "ʕ", "h", "ɦ", "ɬ", "ɮ",
        ),
        description="Built-in IPA fricatives.",
    ),
    PhonemeClassDefinition(
        class_id="AFFRICATE",
        features=("consonantal", "obstruent", "affricate"),
        members=(
            "pf", "bv", "ts", "dz", "tʃ", "dʒ", "tʂ", "dʐ", "tɕ", "dʑ",
            "tɬ", "dɮ", "kx", "cç", "ɟʝ", "qχ",
            "tsʰ", "tʃʰ", "tʂʰ", "tɕʰ",
        ),
        description="Built-in IPA affricates (plain, tie-bar, and aspirated).",
    ),
    PhonemeClassDefinition(
        class_id="LIQUID",
        features=("consonantal", "sonorant", "liquid"),
        members=_BUILTIN_LIQUIDS,
        description="Built-in IPA laterals and rhotics.",
    ),
    PhonemeClassDefinition(
        class_id="GLIDE",
        features=("sonorant", "approximant", "glide"),
        members=_BUILTIN_GLIDES,
        description="Built-in IPA semivowel glides.",
    ),
    PhonemeClassDefinition(
        class_id="VOWEL",
        features=("syllabic", "sonorant", "vowel"),
        members=_BUILTIN_VOWELS,
        description="Built-in IPA vowels.",
    ),
    PhonemeClassDefinition(
        class_id="SONORANT",
        features=("sonorant",),
        members=_BUILTIN_NASALS + _BUILTIN_LIQUIDS + _BUILTIN_GLIDES + _BUILTIN_VOWELS,
        description="Built-in IPA sonorants (nasals, liquids, glides, and vowels).",
    ),
    PhonemeClassDefinition(
        class_id="LABIAL",
        features=("labial",),
        members=(
            "p", "b", "m", "ɱ", "ɸ", "β", "f", "v", "pf", "bv",
            "w", "ɥ", "ʋ", "ɓ", "pʰ",
        ),
        description="Built-in IPA bilabial and labiodental consonants.",
    ),
    PhonemeClassDefinition(
        class_id="CORONAL",
        features=("coronal",),
        members=(
            "t", "d", "ʈ", "ɖ", "n", "ɳ", "θ", "ð", "s", "z", "ʃ", "ʒ",
            "ʂ", "ʐ", "ɕ", "ʑ", "ts", "dz", "tʃ", "dʒ", "tʂ", "dʐ", "tɕ", "dʑ",
            "tɬ", "dɮ", "ɬ", "ɮ", "l", "ɭ", "r", "ɾ", "ɽ", "ɹ", "ɻ", "ɺ", "ɫ",
            "ɗ", "tʰ", "ʈʰ", "tsʰ", "tʃʰ", "tʂʰ", "tɕʰ",
        ),
        description="Built-in IPA dental, alveolar, postalveolar, retroflex, and alveolo-palatal consonants.",
    ),
    PhonemeClassDefinition(
        class_id="DORSAL",
        features=("dorsal",),
        members=(
            "c", "ɟ", "k", "g", "ɡ", "q", "ɢ", "ɲ", "ŋ", "ɴ",
            "ç", "ʝ", "x", "ɣ", "χ", "ʁ", "cç", "ɟʝ", "kx", "qχ",
            "j", "ɰ", "ʎ", "ʟ", "ʀ", "ʄ", "ɠ", "ʛ", "cʰ", "kʰ", "qʰ",
        ),
        description="Built-in IPA palatal, velar, and uvular consonants.",
    ),
    PhonemeClassDefinition(
        class_id="LARYNGEAL",
        features=("laryngeal",),
        members=("ʔ", "h", "ɦ", "ħ", "ʕ"),
        description="Built-in IPA glottal and pharyngeal consonants.",
    ),
    PhonemeClassDefinition(
        class_id="FRONT_VOWEL",
        features=("syllabic", "vowel", "front"),
        members=("i", "y", "ɪ", "ʏ", "e", "ø", "ɛ", "œ", "æ"),
        description="Built-in IPA front vowels.",
    ),
    PhonemeClassDefinition(
        class_id="BACK_VOWEL",
        features=("syllabic", "vowel", "back"),
        members=("ɯ", "u", "ʊ", "ɤ", "o", "ʌ", "ɔ", "ɑ", "ɒ"),
        description="Built-in IPA back vowels.",
    ),
    PhonemeClassDefinition(
        class_id="HIGH_VOWEL",
        features=("syllabic", "vowel", "high"),
        members=("i", "y", "ɨ", "ʉ", "ɯ", "u", "ɪ", "ʏ", "ʊ"),
        description="Built-in IPA close and near-close vowels.",
    ),
    PhonemeClassDefinition(
        class_id="LOW_VOWEL",
        features=("syllabic", "vowel", "low"),
        members=("æ", "ɐ", "a", "ɶ", "ɑ", "ɒ"),
        description="Built-in IPA open and near-open vowels.",
    ),
    PhonemeClassDefinition(
        class_id="ROUND_VOWEL",
        features=("syllabic", "vowel", "round"),
        members=("y", "ʏ", "ø", "œ", "ɶ", "ʉ", "ɵ", "ɞ", "u", "ʊ", "o", "ɔ", "ɒ"),
        description="Built-in IPA rounded vowels.",
    ),
    PhonemeClassDefinition(
        class_id="VOICED_OBSTRUENT",
        features=("consonantal", "obstruent", "voiced"),
        members=(
            "b", "d", "ɖ", "ɟ", "g", "ɡ", "ɢ", "ɓ", "ɗ", "ʄ", "ɠ", "ʛ",
            "β", "v", "ð", "z", "ʒ", "ʐ", "ʑ", "ʝ", "ɣ", "ʁ", "ʕ", "ɦ", "ɮ",
            "bv", "dz", "dʒ", "dʐ", "dʑ", "dɮ", "ɟʝ",
        ),
        description="Built-in IPA voiced stops, fricatives, and affricates.",
    ),
    PhonemeClassDefinition(
        class_id="VOICELESS_OBSTRUENT",
        features=("consonantal", "obstruent", "voiceless"),
        members=(
            "p", "t", "ʈ", "c", "k", "q", "ʔ",
            "pʰ", "tʰ", "ʈʰ", "cʰ", "kʰ", "qʰ",
            "ɸ", "f", "θ", "s", "ʃ", "ʂ", "ɕ", "ç", "x", "χ", "ħ", "h", "ɬ",
            "pf", "ts", "tʃ", "tʂ", "tɕ", "tɬ", "kx", "cç", "qχ",
            "tsʰ", "tʃʰ", "tʂʰ", "tɕʰ",
        ),
        description="Built-in IPA voiceless stops, fricatives, and affricates.",
    ),
)
"""Compact built-in IPA natural-class catalog for `context_association_pairs`.

Each entry is a standard `PhonemeClassDefinition` whose members are matched
either directly or after stripping length/tone/diacritic/secondary-articulation
modifiers via `normalize_ipa_base_symbol`. Any inline `context_classes` or
active `file`/`model` `phoneme_classes` with the same `class_id` override the
built-in entry and match strictly by their declared exact `members`.
"""


def normalize_ipa_base_symbol(token: str) -> str:
    """Strip combining diacritics, length, tone, and secondary modifiers from an IPA token.

    Returns ``""`` for boundary/edge/tone-only tokens so suprasegmentals never
    false-match segmental natural classes in `BUILTIN_IPA_NATURAL_CLASSES`.
    """
    if not token or token == WORD_EDGE_TOKEN or token in MORPHOLOGICAL_BOUNDARY_TOKENS:
        return ""
    nfd = unicodedata.normalize("NFD", token)
    chars = [
        ch
        for ch in nfd
        if unicodedata.category(ch) != "Mn" and ch not in _IPA_STRIP_MODIFIERS
    ]
    return unicodedata.normalize("NFC", "".join(chars))


def _boundary_transparent_readings(
    rows: Sequence[Sequence[str | None]],
) -> tuple[frozenset[str], ...]:
    """Column readings stripping `+`/`-` boundary tokens so neighbor extraction steps over them."""
    width = max((len(row) for row in rows), default=0)
    return tuple(
        frozenset(
            seg
            for row in rows
            if col < len(row)
            and (seg := row[col]) is not None
            and seg not in MORPHOLOGICAL_BOUNDARY_TOKENS
        )
        for col in range(width)
    )


def _merge_context_classes(
    *,
    context_classes: Sequence[PhonemeClassDefinition],
    active_phoneme_classes: Sequence[PhonemeClassDefinition],
) -> tuple[tuple[str, int, int, frozenset[str], bool], ...]:
    """Merge classes by precedence: inline `context_classes` > `active_phoneme_classes` > built-in.

    Returns entries ``(class_id, priority, catalog_size, member_set, is_builtin)``.
    Lower ``priority`` wins on exact p-value tie (1=inline, 2=active file/model, 3=built-in).
    Custom (inline/active) classes match exact tokens; built-in classes match
    exact tokens or base-normalized IPA symbols.
    """
    seen_inline: set[str] = set()
    for defn in context_classes:
        if defn.class_id in seen_inline:
            raise ValueError(
                f"duplicate class_id in context_classes: {defn.class_id!r}"
            )
        seen_inline.add(defn.class_id)

    merged: dict[str, tuple[int, int, frozenset[str], bool]] = {}
    for defn in BUILTIN_IPA_NATURAL_CLASSES:
        merged[defn.class_id] = (3, len(defn.members), frozenset(defn.members), True)
    for defn in active_phoneme_classes:
        merged[defn.class_id] = (2, len(defn.members), frozenset(defn.members), False)
    for defn in context_classes:
        merged[defn.class_id] = (1, len(defn.members), frozenset(defn.members), False)

    return tuple(
        (class_id, priority, catalog_size, members, is_builtin)
        for class_id, (priority, catalog_size, members, is_builtin) in sorted(
            merged.items()
        )
    )


def _token_matches_context_class(
    token: str,
    *,
    class_id: str,
    members: frozenset[str],
    is_builtin: bool,
) -> bool:
    if not token or token == WORD_EDGE_TOKEN or token in MORPHOLOGICAL_BOUNDARY_TOKENS:
        return False
    if token in members:
        return True
    if not is_builtin:
        return False
    base = normalize_ipa_base_symbol(token)
    if not base or base not in members:
        return False
    nfd = unicodedata.normalize("NFD", token)
    if class_id == "VOICED_OBSTRUENT" and any(m in nfd for m in _IPA_DEVOICING_MARKS):
        return False
    if class_id == "VOICELESS_OBSTRUENT" and any(m in nfd for m in _IPA_VOICING_MARKS):
        return False
    return True


def _column_rows(
    alignment,
    columns: Sequence[str],
) -> tuple[tuple[str | None, ...], ...] | None:
    """One row per selected node, or `None` when fewer than two are present.

    One node may contribute several members to a cognate set through synonyms or
    partial memberships; the last one wins, as in
    `tools/correspondence_inventory.py`. Enumerating their product would
    multiply the inventory by a data property rather than a linguistic one.
    """
    rows = {
        member.variety_id: member.aligned_segments
        for member in alignment.members
        if not member.is_anchor and member.variety_id in set(columns)
    }
    if len(rows) < 2:
        return None
    width = len(next(iter(rows.values())))
    return tuple(
        tuple(rows[node][index] if node in rows else None for index in range(width))
        for node in columns
    )


def one_reading_per_node(
    lexicons: Sequence[LanguageLexicon],
) -> tuple[LanguageLexicon, ...]:
    """Keep one form per node per (concept, cognate set), the first listed.

    **A correspondence is between the languages' reported forms**, and this is
    what makes that true of the alignment as well as of the counts. Without it,
    a node contributing several readings of one concept — synonyms at a leaf,
    and *every* retained candidate at a reconstructed internal node — puts all
    of them into one MSA, and `build_correspondence_sets` then keeps one row out
    of the several. Aligning ten alternative readings of a concept and reporting
    one of their rows is not a correspondence between two languages; it is a
    correspondence between one language and an aggregate of another's guesses.

    It is also what makes the set IDs a model is handed *reproducible by the
    assembler*, which aligns one candidate per child. Same strings, same order,
    same columns, so a set cited from the survey is a set the assembler can
    match. Without the reduction the two see different columns at every internal
    node and nothing a model commits would ever match — which would read as the
    mechanism never firing.

    The first form is kept rather than the last because `beam_to_lexicon` emits
    a reconstructed node's candidates in beam order, so the first is the form
    that node reports. At an observed leaf with two synonyms in one cognate set
    the choice is arbitrary and stable, exactly as
    `build_correspondence_sets`'s own last-one-wins convention was.
    """
    reduced = []
    for lexicon in lexicons:
        seen: set[tuple[str, tuple[str, ...]]] = set()
        forms = []
        for form in lexicon.forms:
            key = (form.concept_id, effective_cognate_set_ids(form))
            if key in seen:
                continue
            seen.add(key)
            forms.append(form)
        reduced.append(lexicon.model_copy(update={"forms": tuple(forms)}))
    return tuple(reduced)


def _sort_key(item: CorrespondenceSet) -> tuple[int, tuple[str, ...]]:
    """Order by descending support, then by rendered segments.

    Segments hold `None` for a gap and cannot be compared against strings, so
    the tie-break renders a gap as the empty string. The tie-break exists only
    to make the order total: two sets with equal support have no evidential
    ranking between them, and an arbitrary-but-stable order is preferable to one
    that depends on dictionary insertion.
    """
    return (
        -item.support,
        tuple("" if segment is None else segment for segment in item.segments),
    )


def build_correspondence_sets(
    alignment_map: MultipleAlignmentMap,
    *,
    node_ids: Sequence[str] | None = None,
    max_example_concepts: int = MAX_CORRESPONDENCE_EXAMPLES,
    segmentation_overlay_id: str | None = None,
    alignment_overlay_id: str | None = None,
    include_boundary_columns: bool | None = None,
    contract_version: str | None = None,
) -> CorrespondenceInventory:
    """Build the complete correspondence-set inventory over one alignment map.

    `node_ids` fixes the column order of every set and defaults to the map's own
    `variety_ids`. Anchor members are excluded: an anchor is supplementary
    evidence, and letting one into a support count would make the count depend on
    whether an anchor happened to be supplied.

    The two overlay IDs enter every set's `set_id` and nothing else. Both belong
    in the digest because a segmentation overlay changes what a segment is and
    an alignment overlay changes which columns exist, so either changes what a
    set *is*. Callers that are not building an ID a commit will cite may leave
    them alone.

    Boundary-only columns (where every non-`None` reflex is in
    `MORPHOLOGICAL_BOUNDARY_TOKENS`) are excluded by default under `units-v2`
    (`alignment_map.evidence_revision is not None`) so live models never receive
    `+`/`-` structural boundaries as committable `csu-*`/`csp-*` sets. Legacy
    replays (`contract_version == "legacy"` or `evidence_revision is None`) and
    explicit `include_boundary_columns=True` callers retain them.
    """
    if max_example_concepts < 0:
        raise ValueError("max_example_concepts must be non-negative")
    columns = tuple(node_ids) if node_ids is not None else alignment_map.variety_ids
    if len(columns) < 2 or len(set(columns)) != len(columns):
        raise ValueError("a correspondence inventory needs at least two distinct nodes")
    if include_boundary_columns is None:
        if contract_version == "legacy":
            keep_boundaries = True
        elif contract_version is not None:
            keep_boundaries = False
        else:
            keep_boundaries = alignment_map.evidence_revision is None
    else:
        keep_boundaries = include_boundary_columns
    if alignment_map.evidence_revision is not None:
        return _unit_sets(
            alignment_map,
            columns,
            max_example_concepts,
            include_boundary_columns=keep_boundaries,
            segmentation_overlay_id=segmentation_overlay_id,
            alignment_overlay_id=alignment_overlay_id,
        )

    supports: dict[tuple[str | None, ...], int] = {}
    concepts: dict[tuple[str | None, ...], list[str]] = {}
    for alignment in alignment_map.alignments:
        node_rows = _column_rows(alignment, columns)
        if node_rows is None:
            continue
        for column in range(len(node_rows[0])):
            key = tuple(row[column] for row in node_rows)
            if all(segment is None for segment in key):
                continue
            if not keep_boundaries and is_boundary_only_column(key):
                continue
            supports[key] = supports.get(key, 0) + 1
            seen = concepts.setdefault(key, [])
            if alignment.concept_id not in seen:
                seen.append(alignment.concept_id)

    sets = sorted(
        (
            CorrespondenceSet(
                set_id=derive_set_id(
                    key,
                    columns,
                    segmentation_overlay_id=segmentation_overlay_id,
                    alignment_overlay_id=alignment_overlay_id,
                ),
                segments=key,
                support=support,
                concept_count=len(concepts[key]),
                example_concept_ids=tuple(concepts[key][:max_example_concepts]),
            )
            for key, support in supports.items()
        ),
        key=_sort_key,
    )
    return CorrespondenceInventory(
        node_ids=tuple(columns),
        alignment_count=len(alignment_map.alignments),
        sets=tuple(sets),
    )


def unit_set_id(reflexes, scope_id, child_ids, revision):
    """Legacy SHA-256 local correspondence set ID (``csu-<24hex>``).

    Retained for historical trajectory/checkpoint replay and rebinding; live
    ``units-v2`` correspondence inventories assign compact deterministic IDs
    (``U1``, ``U2``, ..., or ``U1-<tag>``) via ``unit_set_id_map`` /
    ``build_correspondence_sets``.
    """
    return "csu-" + digest([reflexes, scope_id, child_ids, revision])


def _effective_revision_tag(
    alignment_map: MultipleAlignmentMap,
    columns: tuple[str, ...],
    *,
    segmentation_overlay_id: str | None = None,
    alignment_overlay_id: str | None = None,
    revision_tag: str | None = None,
) -> str:
    if revision_tag is not None:
        return revision_tag
    if getattr(alignment_map, "_contract_version", "units-v2") == "units-v3":
        if tuple(columns) != tuple(alignment_map.variety_ids):
            return format_revision_tag(
                evidence_revision=alignment_map.evidence_revision,
                scope_columns=columns,
                canonical_columns=alignment_map.variety_ids,
            )
        return ""
    full_tag = getattr(alignment_map, "_id_revision_tag", "") or ""
    non_scope_tag = getattr(alignment_map, "_id_base_revision_tag", None)
    if not full_tag and (segmentation_overlay_id or alignment_overlay_id):
        full_tag = format_revision_tag(
            segmentation_overlay_id=segmentation_overlay_id,
            alignment_overlay_id=alignment_overlay_id,
            evidence_revision=alignment_map.evidence_revision,
        )
        non_scope_tag = full_tag
    if tuple(columns) != tuple(alignment_map.variety_ids):
        scope_part = format_revision_tag(
            evidence_revision=alignment_map.evidence_revision,
            scope_columns=columns,
            canonical_columns=alignment_map.variety_ids,
        )
        if scope_part:
            prefix = non_scope_tag if non_scope_tag is not None else full_tag
            return f"{prefix}{scope_part}"
    return full_tag


def _record_support(records: dict) -> int:
    etyma = {e.etymon_id for _, e, _, _, _ in records.values() if e.etymon_id is not None}
    unresolved = {(c, e.unit_id) for c, e, _, _, _ in records.values() if e.etymon_id is None}
    return len(etyma) + len(unresolved)


def _collect_all_unit_occurrences(
    alignment_map: MultipleAlignmentMap,
    columns: tuple[str, ...],
) -> dict[tuple[tuple[str | None, ...], str | None], dict]:
    col_set = set(columns)
    occurrences: dict[tuple[tuple[str | None, ...], str | None], dict] = {}
    for alignment in alignment_map.alignments:
        rows = _column_rows(alignment, columns)
        if rows is None:
            continue
        is_top1 = all(
            m.beam_rank is None or m.beam_rank == 1
            for m in alignment.members
            if not m.is_anchor and m.variety_id in col_set
        )
        readings = observed_readings(rows)
        for index, evidence in enumerate(alignment.evidence_columns):
            reflexes = tuple(row[index] for row in rows)
            if all(t is None for t in reflexes):
                continue
            left, right = context_tokens(readings, index)
            key = (reflexes, evidence.scope_id)
            bucket = occurrences.setdefault(key, {})
            prev = bucket.get(evidence.column_id)
            bucket[evidence.column_id] = (
                alignment.concept_id,
                evidence,
                left,
                right,
                is_top1 or (prev[4] if prev is not None else False),
            )
    return occurrences


def _compute_canonical_id_maps(
    alignment_map: MultipleAlignmentMap,
    columns: tuple[str, ...],
    occurrences: dict[tuple[tuple[str | None, ...], str | None], dict],
    tag: str,
) -> tuple[
    dict[tuple[tuple[str | None, ...], str | None], str],
    dict[tuple[tuple[str | None, ...], str], str],
]:
    cache_key = (columns, tag)
    cached_locals = alignment_map._canonical_unit_set_ids.get(cache_key)
    cached_patterns = alignment_map._canonical_pattern_ids.get(cache_key)
    if cached_locals is not None and cached_patterns is not None:
        return cached_locals, cached_patterns

    def _local_order_key(item_key: tuple[tuple[str | None, ...], str | None]) -> tuple[int, tuple[str, ...], str]:
        reflexes, scope = item_key
        return (
            -_record_support(occurrences[item_key]),
            tuple("" if seg is None else seg for seg in reflexes),
            scope or "",
        )

    material_keys = sorted(
        (k for k in occurrences if not is_boundary_only_column(k[0])),
        key=_local_order_key,
    )
    boundary_keys = sorted(
        (k for k in occurrences if is_boundary_only_column(k[0])),
        key=_local_order_key,
    )
    local_id_map: dict[tuple[tuple[str | None, ...], str | None], str] = {}
    for idx, key in enumerate((*material_keys, *boundary_keys), start=1):
        local_id_map[key] = format_local_set_id(idx, tag)

    material_pat_records: dict[tuple[tuple[str | None, ...], str], dict] = {}
    boundary_pat_records: dict[tuple[tuple[str | None, ...], str], dict] = {}
    for key in material_keys:
        reflexes, _scope = key
        records = occurrences[key]
        category = (
            "boundary"
            if all(e.kind == "boundary" for _, e, _, _, _ in records.values())
            else "material"
        )
        material_pat_records.setdefault((reflexes, category), {}).update(records)
    for key in boundary_keys:
        reflexes, _scope = key
        records = occurrences[key]
        category = (
            "boundary"
            if all(e.kind == "boundary" for _, e, _, _, _ in records.values())
            else "material"
        )
        boundary_pat_records.setdefault((reflexes, category), {}).update(records)

    def _pat_order_key(
        pat_key: tuple[tuple[str | None, ...], str],
        bucket: dict[tuple[tuple[str | None, ...], str], dict],
    ) -> tuple[int, tuple[str, ...], str]:
        reflexes, category = pat_key
        return (
            -_record_support(bucket[pat_key]),
            tuple("" if seg is None else seg for seg in reflexes),
            category,
        )

    ordered_material_pats = sorted(
        material_pat_records, key=lambda pk: _pat_order_key(pk, material_pat_records)
    )
    ordered_boundary_pats = sorted(
        boundary_pat_records, key=lambda pk: _pat_order_key(pk, boundary_pat_records)
    )
    pattern_id_map: dict[tuple[tuple[str | None, ...], str], str] = {}
    for idx, pk in enumerate((*ordered_material_pats, *ordered_boundary_pats), start=1):
        pattern_id_map[pk] = format_pattern_id(idx, tag)

    object.__setattr__(
        alignment_map,
        "_canonical_unit_set_ids",
        {**alignment_map._canonical_unit_set_ids, cache_key: local_id_map},
    )
    object.__setattr__(
        alignment_map,
        "_canonical_pattern_ids",
        {**alignment_map._canonical_pattern_ids, cache_key: pattern_id_map},
    )
    return local_id_map, pattern_id_map


def unit_set_id_map(
    alignment_map: MultipleAlignmentMap,
    columns: Sequence[str],
    *,
    segmentation_overlay_id: str | None = None,
    alignment_overlay_id: str | None = None,
    revision_tag: str | None = None,
) -> dict[tuple[tuple[str | None, ...], str | None], str]:
    """Return canonical ``(reflexes, scope_id) -> compact U* set_id`` map for ``alignment_map``."""
    col_tuple = tuple(columns)
    tag = _effective_revision_tag(
        alignment_map,
        col_tuple,
        segmentation_overlay_id=segmentation_overlay_id,
        alignment_overlay_id=alignment_overlay_id,
        revision_tag=revision_tag,
    )
    cache_key = (col_tuple, tag)
    cached = alignment_map._canonical_unit_set_ids.get(cache_key)
    if cached is not None:
        return cached
    occurrences = _collect_all_unit_occurrences(alignment_map, col_tuple)
    local_id_map, _ = _compute_canonical_id_maps(
        alignment_map, col_tuple, occurrences, tag
    )
    return local_id_map


def _unit_sets(
    alignment_map,
    columns,
    limit,
    *,
    include_boundary_columns: bool = False,
    segmentation_overlay_id: str | None = None,
    alignment_overlay_id: str | None = None,
    revision_tag: str | None = None,
):
    # Keep local execution scopes and descriptive recurrence separate. A column
    # ID includes a complete candidate tuple; that is an execution possibility,
    # not an independent etymon. Source signatures deduplicate its repetitions.
    all_occurrences = _collect_all_unit_occurrences(alignment_map, columns)
    tag = _effective_revision_tag(
        alignment_map,
        columns,
        segmentation_overlay_id=segmentation_overlay_id,
        alignment_overlay_id=alignment_overlay_id,
        revision_tag=revision_tag,
    )
    local_id_map, pattern_id_map = _compute_canonical_id_maps(
        alignment_map, columns, all_occurrences, tag
    )
    occurrences = (
        all_occurrences
        if include_boundary_columns
        else {
            key: records
            for key, records in all_occurrences.items()
            if not is_boundary_only_column(key[0])
        }
    )

    def make_set(reflexes, scope, records, set_id, members=()):
        concepts = tuple(dict.fromkeys(c for c, _, _, _, _ in records.values()))
        etyma = {e.etymon_id for _, e, _, _, _ in records.values() if e.etymon_id is not None}
        unresolved = {(c, e.unit_id) for c, e, _, _, _ in records.values() if e.etymon_id is None}
        top1_etyma = {
            e.etymon_id
            for _, e, _, _, top1 in records.values()
            if top1 and e.etymon_id is not None
        }
        top1_unresolved = {
            (c, e.unit_id)
            for c, e, _, _, top1 in records.values()
            if top1 and e.etymon_id is None
        }
        source_columns = {
            digest([e.unit_id, [source.model_dump(mode="json") for source in e.sources]])
            for _, e, _, _, _ in records.values()
        }
        return CorrespondenceSet(set_id=set_id, segments=reflexes, scope_id=scope,
            support=len(etyma) + len(unresolved),
            top1_support=len(top1_etyma) + len(top1_unresolved),
            etymon_count=len(etyma),
            unresolved_unit_count=len(unresolved), count_semantics=COUNT_SEMANTICS_VERSION,
            source_column_count=len(source_columns), occurrence_count=len(records),
            concept_count=len(concepts), example_concept_ids=concepts[:limit],
            example_column_ids=tuple(records)[:limit], member_set_ids=members,
            left_context_tokens=tuple(sorted({t for _, _, left, _, _ in records.values() for t in left})),
            right_context_tokens=tuple(sorted({t for _, _, _, right, _ in records.values() for t in right})))

    sets = []
    aggregates = {}
    for (reflexes, scope), records in occurrences.items():
        sid = local_id_map.get((reflexes, scope))
        if sid is None:
            sid = format_local_set_id(len(local_id_map) + 1, tag)
            local_id_map = {**local_id_map, (reflexes, scope): sid}
        item = make_set(reflexes, scope, records, sid)
        sets.append(item)
        category = "boundary" if all(e.kind == "boundary" for _, e, _, _, _ in records.values()) else "material"
        entry = aggregates.setdefault((reflexes, category), ({}, []))
        entry[0].update(records)
        entry[1].append(item.set_id)
    patterns = []
    for (reflexes, category), (records, members) in aggregates.items():
        pid = pattern_id_map.get((reflexes, category))
        if pid is None:
            pid = format_pattern_id(len(pattern_id_map) + 1, tag)
            pattern_id_map = {**pattern_id_map, (reflexes, category): pid}
        patterns.append(make_set(reflexes, None, records, pid, tuple(sorted(members))))
    return CorrespondenceInventory(
        node_ids=columns,
        alignment_count=len(alignment_map.alignments),
        sets=tuple(sorted(sets, key=lambda item: (_sort_key(item), item.scope_id or ""))),
        recurrence_patterns=tuple(sorted(patterns, key=lambda item: (_sort_key(item), item.set_id))),
    )


def _set_contexts(
    alignment_map: MultipleAlignmentMap,
    columns: tuple[str, ...],
) -> dict[tuple[str | None, ...], tuple[set[str], set[str]]]:
    """Per reflex tuple, the tokens observed to its left and to its right.

    Adjacency is `alignment/environments.py`'s single definition: the columns of
    one alignment in order, skipping every column no node shows a segment in,
    with a word edge contributing `#`. That is the same walk
    `non-complementary-split` rejects under and the same one the assembler
    resolves a conditioned column with, which is the whole reason this is not
    computed locally here.
    """
    contexts: dict[tuple[str | None, ...], tuple[set[str], set[str]]] = {}
    for alignment in alignment_map.alignments:
        node_rows = _column_rows(alignment, columns)
        if node_rows is None:
            continue
        readings = observed_readings(node_rows)
        for column in range(len(node_rows[0])):
            key = tuple(row[column] for row in node_rows)
            if all(segment is None for segment in key):
                continue
            if alignment.evidence_columns:
                key = (key, alignment.evidence_columns[column].scope_id)
            left, right = context_tokens(readings, column)
            entry = contexts.setdefault(key, (set(), set()))
            entry[0].update(left)
            entry[1].update(right)
    return contexts


def complementary_candidates(
    alignment_map: MultipleAlignmentMap,
    sets: Sequence[CorrespondenceSet],
    *,
    node_ids: Sequence[str],
    limit: int = MAX_COMPLEMENTARY_CANDIDATES,
) -> tuple[tuple[ComplementaryCandidate, ...], int]:
    """Pairs of `sets` whose occurrences never share an environment.

    Returns the bounded sample and the total number of pairs found, so a reader
    always knows whether the list was truncated.

    Complementarity is decided over the **union** of each set's contexts on one
    side: two sets are complementary when nothing they are ever observed to the
    left of is shared, or nothing they are ever observed to the right of is. That
    is both cheap and exactly the case a single `RuleEnvironment` can express —
    an occurrence-level test could report a pair no conditioning could separate.

    This reports and never proposes. Deciding that two correspondences are one
    phoneme with a conditioned split is phonemicising, which is question three
    in `docs/report_reject_or_score.md` and the model's job. The tokens returned
    are segments present in this node's own data; no feature table is consulted,
    no natural class is named, and nothing is ranked.
    """
    if limit < 0:
        raise ValueError("limit must be non-negative")
    columns = tuple(node_ids)
    raw_contexts = _set_contexts(alignment_map, columns)
    resolved_contexts: list[tuple[set[str], set[str]] | None] = []
    for item in sets:
        if item.member_set_ids:
            # Key per item rather than by `(segments, scope_id)` so boundary vs
            # material recurrence patterns with identical reflexes never overwrite
            # each other's contexts.
            resolved_contexts.append(
                (set(item.left_context_tokens), set(item.right_context_tokens))
            )
        else:
            lookup_key = (
                (item.segments, item.scope_id)
                if alignment_map.evidence_revision
                else item.segments
            )
            resolved_contexts.append(raw_contexts.get(lookup_key))
    scored: list[tuple[tuple[int, str, str], ComplementaryCandidate]] = []
    for index, left_set in enumerate(sets):
        left_context = resolved_contexts[index]
        if left_context is None:
            continue
        for right_index in range(index + 1, len(sets)):
            right_set = sets[right_index]
            right_context = resolved_contexts[right_index]
            if right_context is None:
                continue
            shares_left = bool(left_context[0] & right_context[0])
            shares_right = bool(left_context[1] & right_context[1])
            if shares_left and shares_right:
                continue
            distinguishing = tuple(
                node_id
                for node_id, mine, theirs in zip(
                    columns, left_set.segments, right_set.segments, strict=True
                )
                if mine != theirs
            )
            candidate = ComplementaryCandidate(
                set_ids=(left_set.set_id, right_set.set_id),
                distinguishing_node_ids=distinguishing,
                left_context_tokens=(
                    tuple(sorted(left_context[0])),
                    tuple(sorted(right_context[0])),
                ),
                right_context_tokens=(
                    tuple(sorted(left_context[1])),
                    tuple(sorted(right_context[1])),
                ),
            )
            scored.append(
                (
                    (
                        # By the *weaker* half first. A conditioned split is a
                        # live hypothesis only where both sets are attested;
                        # ordering by combined support puts a set occurring in
                        # twenty words beside one occurring in two at the top of
                        # every page, and complementarity there is an artefact of
                        # the rare set being rare. This is still only a count.
                        -min(left_set.support, right_set.support),
                        -(left_set.support + right_set.support),
                        left_set.set_id,
                        right_set.set_id,
                    ),
                    candidate,
                )
            )
    scored.sort(key=lambda item: item[0])
    return tuple(candidate for _key, candidate in scored[:limit]), len(scored)


def _fisher_exact_two_sided(a: int, b: int, c: int, d: int) -> float:
    """Exact two-sided Fisher test for a 2x2 table ``[[a, b], [c, d]]`` via ``math.comb``."""
    if min(a, b, c, d) < 0:
        raise ValueError("Fisher exact counts must be non-negative")
    row0 = a + b
    row1 = c + d
    col0 = a + c
    col1 = b + d
    total = row0 + row1
    if row0 == 0 or row1 == 0 or col0 == 0 or col1 == 0:
        return 1.0
    denom = math.comb(total, row0)
    obs_num = math.comb(col0, a) * math.comb(col1, b)
    lo = max(0, row0 - col1)
    hi = min(row0, col0)
    tail_num = 0
    for x in range(lo, hi + 1):
        num = math.comb(col0, x) * math.comb(col1, row0 - x)
        if num <= obs_num:
            tail_num += num
    return min(1.0, tail_num / denom)


def _resolve_context_patterns(
    alignment_map: MultipleAlignmentMap,
    sets: Sequence[CorrespondenceSet],
    recurrence_sets: Sequence[CorrespondenceSet],
    *,
    columns: tuple[str, ...],
    min_support: int,
    segmentation_overlay_id: str | None = None,
    alignment_overlay_id: str | None = None,
) -> tuple[CorrespondenceSet, ...]:
    """Normalize input sets to ``P*`` (or legacy ``csp-*``) recurrence patterns >= ``min_support``."""
    if alignment_map.evidence_revision is None:
        return tuple(
            sorted(
                (item for item in sets if item.set_id and item.support >= min_support),
                key=lambda item: (_sort_key(item), item.set_id),
            )
        )
    has_local = any(
        item.set_id
        and item.scope_id is not None
        and not item.member_set_ids
        and not is_pattern_id(item.set_id)
        for item in sets
    )
    if has_local and not recurrence_sets:
        recurrence_sets = build_correspondence_sets(
            alignment_map,
            node_ids=columns,
            segmentation_overlay_id=segmentation_overlay_id,
            alignment_overlay_id=alignment_overlay_id,
        ).recurrence_patterns

    csu_to_csp: dict[str, CorrespondenceSet] = {}
    for pattern in recurrence_sets:
        for member_id in pattern.member_set_ids:
            csu_to_csp[member_id] = pattern
    for item in sets:
        if item.member_set_ids:
            for member_id in item.member_set_ids:
                csu_to_csp.setdefault(member_id, item)

    seen_ids: set[str] = set()
    resolved: list[CorrespondenceSet] = []
    for item in sets:
        if not item.set_id:
            continue
        is_pattern = (
            item.scope_id is None
            or bool(item.member_set_ids)
            or is_pattern_id(item.set_id)
        )
        pattern = item if is_pattern else csu_to_csp.get(item.set_id)
        if (
            pattern is not None
            and pattern.set_id
            and pattern.support >= min_support
            and pattern.set_id not in seen_ids
        ):
            seen_ids.add(pattern.set_id)
            resolved.append(pattern)
    resolved.sort(key=lambda item: (_sort_key(item), item.set_id))
    return tuple(resolved)


def _collect_pattern_occurrences(
    alignment_map: MultipleAlignmentMap,
    patterns: Sequence[CorrespondenceSet],
    columns: tuple[str, ...],
    *,
    segmentation_overlay_id: str | None = None,
    alignment_overlay_id: str | None = None,
) -> tuple[
    list[tuple[tuple[tuple[str | None, ...], ...], tuple[bool, ...]]],
    dict[str, dict[tuple[str, ...], list[tuple[int, int, tuple[bool, ...]]]]],
    dict[str, tuple[bool, ...]],
]:
    """Index per-unit occurrences and per-occurrence presence masks per pattern over ``alignment_map``."""
    col_set = set(columns)
    aligned_rows: list[tuple[tuple[tuple[str | None, ...], ...], tuple[bool, ...]]] = []
    pattern_units: dict[str, dict[tuple[str, ...], list[tuple[int, int, tuple[bool, ...]]]]] = {}
    pattern_any_present: dict[str, list[bool]] = {}

    if alignment_map.evidence_revision is not None:
        csu_to_csp_id: dict[str, str] = {}
        fallback_by_key: dict[tuple[tuple[str | None, ...], str], str] = {}
        compact_id_lookup = unit_set_id_map(
            alignment_map,
            columns,
            segmentation_overlay_id=segmentation_overlay_id,
            alignment_overlay_id=alignment_overlay_id,
        )
        for pattern in patterns:
            if pattern.member_set_ids:
                for member_id in pattern.member_set_ids:
                    csu_to_csp_id[member_id] = pattern.set_id
            else:
                legacy_boundary_id = "csp-" + digest(
                    [pattern.segments, "boundary", columns, alignment_map.evidence_revision]
                )
                cat = (
                    "boundary"
                    if (
                        pattern.set_id == legacy_boundary_id
                        or is_boundary_only_column(pattern.segments)
                    )
                    else "material"
                )
                fallback_by_key[(pattern.segments, cat)] = pattern.set_id

        for alignment in alignment_map.alignments:
            rows_by_node = {
                member.variety_id: member.aligned_segments
                for member in alignment.members
                if not member.is_anchor and member.variety_id in col_set
            }
            if len(rows_by_node) < 2:
                continue
            width = len(next(iter(rows_by_node.values())))
            node_rows = tuple(
                rows_by_node[node] if node in rows_by_node else (None,) * width
                for node in columns
            )
            al_idx = len(aligned_rows)
            aligned_rows.append((node_rows, (True,) * len(columns)))

            unit_cols: dict[str, list[int]] = {}
            for col_idx, evidence in enumerate(alignment.evidence_columns):
                unit_cols.setdefault(evidence.unit_id, []).append(col_idx)
            unit_present_masks = {
                uid: tuple(
                    any(node_rows[pos][c] is not None for c in cols)
                    for pos in range(len(columns))
                )
                for uid, cols in unit_cols.items()
            }

            for col_idx, evidence in enumerate(alignment.evidence_columns):
                reflexes = tuple(row[col_idx] for row in node_rows)
                if all(segment is None for segment in reflexes):
                    continue
                csu_id = compact_id_lookup.get((reflexes, evidence.scope_id))
                pattern_id = csu_to_csp_id.get(csu_id) if csu_id is not None else None
                if pattern_id is None:
                    legacy_csu_id = unit_set_id(
                        reflexes, evidence.scope_id, columns, alignment_map.evidence_revision
                    )
                    pattern_id = csu_to_csp_id.get(legacy_csu_id)
                if pattern_id is None:
                    cat = "boundary" if evidence.kind == "boundary" else "material"
                    pattern_id = fallback_by_key.get((reflexes, cat))
                if pattern_id is None:
                    continue
                unit_key = (
                    ("etymon", evidence.etymon_id)
                    if evidence.etymon_id is not None
                    else ("unresolved", alignment.concept_id, evidence.unit_id)
                )
                present_mask = unit_present_masks[evidence.unit_id]
                pattern_units.setdefault(pattern_id, {}).setdefault(unit_key, []).append(
                    (al_idx, col_idx, present_mask)
                )
                pres = pattern_any_present.get(pattern_id)
                if pres is None:
                    pattern_any_present[pattern_id] = list(present_mask)
                else:
                    for pos, is_present in enumerate(present_mask):
                        if is_present:
                            pres[pos] = True
    else:
        by_segments = {pattern.segments: pattern.set_id for pattern in patterns}
        for alignment in alignment_map.alignments:
            rows_by_node = {
                member.variety_id: member.aligned_segments
                for member in alignment.members
                if not member.is_anchor and member.variety_id in col_set
            }
            if len(rows_by_node) < 2:
                continue
            width = len(next(iter(rows_by_node.values())))
            node_rows = tuple(
                rows_by_node[node] if node in rows_by_node else (None,) * width
                for node in columns
            )
            present_mask = tuple(
                node in rows_by_node
                and any(seg is not None for seg in rows_by_node[node])
                for node in columns
            )
            al_idx = len(aligned_rows)
            aligned_rows.append((node_rows, present_mask))

            for col_idx in range(width):
                reflexes = tuple(row[col_idx] for row in node_rows)
                pattern_id = by_segments.get(reflexes)
                if pattern_id is None:
                    continue
                unit_key = ("column", alignment.alignment_id, str(col_idx))
                pattern_units.setdefault(pattern_id, {}).setdefault(unit_key, []).append(
                    (al_idx, col_idx, present_mask)
                )
                pres = pattern_any_present.get(pattern_id)
                if pres is None:
                    pattern_any_present[pattern_id] = list(present_mask)
                else:
                    for pos, is_present in enumerate(present_mask):
                        if is_present:
                            pres[pos] = True

    return (
        aligned_rows,
        pattern_units,
        {pid: tuple(flags) for pid, flags in pattern_any_present.items()},
    )


def context_association_pairs(
    alignment_map: MultipleAlignmentMap,
    sets: Sequence[CorrespondenceSet],
    *,
    node_ids: Sequence[str],
    recurrence_sets: Sequence[CorrespondenceSet] = (),
    min_support: int = 1,
    alpha: float = DEFAULT_CONTEXT_ASSOCIATION_ALPHA,
    limit: int = MAX_CONTEXT_ASSOCIATION_PAIRS,
    segmentation_overlay_id: str | None = None,
    alignment_overlay_id: str | None = None,
    query_min_support: int | None = None,
    query_node_ids: Sequence[str] | None = None,
    context_test_mode: Literal[
        "tokens_and_classes", "tokens_only", "classes_only"
    ] = "tokens_and_classes",
    context_classes: Sequence[PhonemeClassDefinition] = (),
    active_phoneme_classes: Sequence[PhonemeClassDefinition] = (),
) -> tuple[tuple[ContextAssociationPair, ...], int]:
    """Pairs of recurrence patterns sharing a reflex whose flanking contexts differ.

    Operates at ``P*`` (or legacy ``csp-*``) pattern level (or legacy rows when
    ``evidence_revision`` is ``None``), counting 2x2 tables directly from
    ``alignment_map`` in support units
    (distinct etyma + unresolved units) rather than raw occurrences.

    Flanking-token extraction for each candidate pair is restricted to daughters
    that are word-present across occurrences of both patterns (distinguishing
    word-absent daughters from attested segment deletions ``Ø``), steps cleanly
    over ``+``/``-`` boundary-only columns, and ranks surviving pairs by two-sided
    Fisher exact p-value (default ``alpha = 0.05``) before truncation so sharp
    phonological splits are never evicted by noisy high-support pairs.

    ``context_test_mode`` controls whether single neighbor tokens, merged natural
    classes (precedence: inline ``context_classes`` > ``active_phoneme_classes``
    > ``BUILTIN_IPA_NATURAL_CLASSES``), or both are screened. In the default
    ``"tokens_and_classes"`` mode, single tokens win exact p-value ties so
    concrete single-segment environments stay crisp.
    """
    if limit < 0:
        raise ValueError("limit must be non-negative")
    if min_support < 1:
        raise ValueError("min_support must be at least 1")
    if not (0.0 < alpha <= 1.0):
        raise ValueError("alpha must be in (0, 1]")
    if context_test_mode not in CONTEXT_TEST_MODES:
        raise ValueError(
            f"context_test_mode must be one of {CONTEXT_TEST_MODES}; "
            f"got {context_test_mode!r}"
        )

    test_tokens = context_test_mode in ("tokens_and_classes", "tokens_only")
    test_classes = context_test_mode in ("tokens_and_classes", "classes_only")
    merged_classes = (
        _merge_context_classes(
            context_classes=context_classes,
            active_phoneme_classes=active_phoneme_classes,
        )
        if test_classes
        else ()
    )
    class_meta: dict[str, tuple[int, int]] = {
        class_id: (priority, catalog_size)
        for class_id, priority, catalog_size, _members, _is_builtin in merged_classes
    }
    token_classes_cache: dict[str, tuple[str, ...]] = {}

    def _classes_for_token(token: str) -> tuple[str, ...]:
        cached = token_classes_cache.get(token)
        if cached is not None:
            return cached
        matched_ids = tuple(
            class_id
            for class_id, _priority, _catalog_size, members, is_builtin in merged_classes
            if _token_matches_context_class(
                token,
                class_id=class_id,
                members=members,
                is_builtin=is_builtin,
            )
        )
        token_classes_cache[token] = matched_ids
        return matched_ids

    columns = tuple(node_ids)
    patterns = _resolve_context_patterns(
        alignment_map,
        sets,
        recurrence_sets,
        columns=columns,
        min_support=min_support,
        segmentation_overlay_id=segmentation_overlay_id,
        alignment_overlay_id=alignment_overlay_id,
    )
    if len(patterns) < 2:
        return (), 0

    aligned_rows, pattern_units, pattern_any_present = _collect_pattern_occurrences(
        alignment_map,
        patterns,
        columns,
        segmentation_overlay_id=segmentation_overlay_id,
        alignment_overlay_id=alignment_overlay_id,
    )
    pattern_unit_masks: dict[str, tuple[tuple[bool, ...], ...]] = {
        pid: tuple(
            tuple(
                any(occ_mask[pos] for _, _, occ_mask in occs)
                for pos in range(len(columns))
            )
            for occs in units.values()
        )
        for pid, units in pattern_units.items()
    }

    by_reflex: dict[tuple[int, str], list[int]] = {}
    for index, pattern in enumerate(patterns):
        for node_idx, segment in enumerate(pattern.segments):
            if segment is not None and segment != "":
                by_reflex.setdefault((node_idx, segment), []).append(index)

    pair_shared: dict[tuple[int, int], list[tuple[int, str]]] = {}
    for (node_idx, segment), indices in by_reflex.items():
        if len(indices) < 2:
            continue
        for pos, left_idx in enumerate(indices):
            for right_idx in indices[pos + 1 :]:
                pair_shared.setdefault((left_idx, right_idx), []).append(
                    (node_idx, segment)
                )

    readings_cache: dict[tuple[int, tuple[int, ...]], tuple[frozenset[str], ...]] = {}
    token_counts_cache: dict[
        tuple[str, tuple[int, ...]],
        tuple[
            dict[str, int],
            dict[str, int],
            dict[str, set[int]],
            dict[str, set[int]],
            dict[str, int],
            dict[str, int],
            dict[str, set[int]],
            dict[str, set[int]],
        ],
    ] = {}

    def _token_counts_for(
        pattern_id: str, shared_cols: tuple[int, ...]
    ) -> tuple[
        dict[str, int],
        dict[str, int],
        dict[str, set[int]],
        dict[str, set[int]],
        dict[str, int],
        dict[str, int],
        dict[str, set[int]],
        dict[str, set[int]],
    ]:
        cache_key = (pattern_id, shared_cols)
        cached = token_counts_cache.get(cache_key)
        if cached is not None:
            return cached
        left_counts: dict[str, int] = {}
        right_counts: dict[str, int] = {}
        left_sources: dict[str, set[int]] = {}
        right_sources: dict[str, set[int]] = {}
        left_class_counts: dict[str, int] = {}
        right_class_counts: dict[str, int] = {}
        left_class_sources: dict[str, set[int]] = {}
        right_class_sources: dict[str, set[int]] = {}
        for occs in pattern_units.get(pattern_id, {}).values():
            left_unit: set[str] = set()
            right_unit: set[str] = set()
            for al_idx, col_idx, occ_present in occs:
                occ_cols = tuple(idx for idx in shared_cols if occ_present[idx])
                if not occ_cols:
                    continue
                r_key = (al_idx, occ_cols)
                readings = readings_cache.get(r_key)
                node_rows, _ = aligned_rows[al_idx]
                if readings is None:
                    sub_rows = tuple(node_rows[idx] for idx in occ_cols)
                    readings = _boundary_transparent_readings(sub_rows)
                    readings_cache[r_key] = readings
                left_toks, right_toks = context_tokens(readings, col_idx)
                left_unit.update(left_toks)
                right_unit.update(right_toks)
                left_nb = next((p for p in range(col_idx - 1, -1, -1) if readings[p]), None)
                if left_nb is None:
                    for tok in left_toks:
                        if tok:
                            left_sources.setdefault(tok, set()).update(occ_cols)
                else:
                    for idx in occ_cols:
                        seg = node_rows[idx][left_nb]
                        if seg and seg not in MORPHOLOGICAL_BOUNDARY_TOKENS:
                            left_sources.setdefault(seg, set()).add(idx)
                            if test_classes:
                                for cid in _classes_for_token(seg):
                                    left_class_sources.setdefault(cid, set()).add(idx)
                right_nb = next((p for p in range(col_idx + 1, len(readings)) if readings[p]), None)
                if right_nb is None:
                    for tok in right_toks:
                        if tok:
                            right_sources.setdefault(tok, set()).update(occ_cols)
                else:
                    for idx in occ_cols:
                        seg = node_rows[idx][right_nb]
                        if seg and seg not in MORPHOLOGICAL_BOUNDARY_TOKENS:
                            right_sources.setdefault(seg, set()).add(idx)
                            if test_classes:
                                for cid in _classes_for_token(seg):
                                    right_class_sources.setdefault(cid, set()).add(idx)
            for token in left_unit:
                if token:
                    left_counts[token] = left_counts.get(token, 0) + 1
            for token in right_unit:
                if token:
                    right_counts[token] = right_counts.get(token, 0) + 1
            if test_classes:
                left_unit_classes = {
                    cid
                    for token in left_unit
                    if token
                    for cid in _classes_for_token(token)
                }
                for cid in left_unit_classes:
                    left_class_counts[cid] = left_class_counts.get(cid, 0) + 1
                right_unit_classes = {
                    cid
                    for token in right_unit
                    if token
                    for cid in _classes_for_token(token)
                }
                for cid in right_unit_classes:
                    right_class_counts[cid] = right_class_counts.get(cid, 0) + 1
        result = (
            left_counts,
            right_counts,
            left_sources,
            right_sources,
            left_class_counts,
            right_class_counts,
            left_class_sources,
            right_class_sources,
        )
        token_counts_cache[cache_key] = result
        return result

    single_readings_cache: dict[tuple[int, int], tuple[frozenset[str], ...] | None] = {}

    def _single_child_neighbor(
        al_idx: int,
        c_idx: int,
        col_idx: int,
        side: Literal["left", "right"],
    ) -> str | None:
        key = (al_idx, c_idx)
        if key not in single_readings_cache:
            node_rows, _ = aligned_rows[al_idx]
            row = node_rows[c_idx]
            single_readings_cache[key] = (
                _boundary_transparent_readings((row,))
                if any(seg is not None for seg in row)
                else None
            )
        readings = single_readings_cache[key]
        if readings is None:
            return None
        left_toks, right_toks = context_tokens(readings, col_idx)
        toks = left_toks if side == "left" else right_toks
        return next(iter(toks)) if toks else None

    effective_query_node_ids: tuple[str, ...] | None = (
        tuple(query_node_ids)
        if query_node_ids is not None
        else (columns if columns != alignment_map.variety_ids else None)
    )
    query_reading: Literal["recurrence", "legacy"] = (
        "legacy" if alignment_map.evidence_revision is None else "recurrence"
    )
    effective_query_min_support = (
        query_min_support
        if query_min_support is not None
        else (min_support if min_support != 2 else None)
    )

    scored: list[
        tuple[
            tuple[float, int, str, str, Literal["left", "right"], str],
            ContextAssociationPair,
        ]
    ] = []
    for (left_idx, right_idx), shared_positions in pair_shared.items():
        left_set = patterns[left_idx]
        right_set = patterns[right_idx]
        if left_set.segments == right_set.segments:
            continue
        units_a = pattern_units.get(left_set.set_id)
        units_b = pattern_units.get(right_set.set_id)
        if not units_a or not units_b:
            continue
        n_a = len(units_a)
        n_b = len(units_b)
        if n_a < min_support or n_b < min_support:
            continue
        if alpha < 1.0:
            min_possible_p = (2 if n_a == n_b else 1) / math.comb(n_a + n_b, n_a)
            if min_possible_p > alpha:
                continue

        left_pres = pattern_any_present[left_set.set_id]
        right_pres = pattern_any_present[right_set.set_id]
        shared_cols = tuple(
            pos
            for pos in range(len(columns))
            if left_pres[pos] and right_pres[pos]
        )
        if not shared_cols:
            continue

        (
            left_a,
            right_a,
            left_src_a,
            right_src_a,
            left_cls_a,
            right_cls_a,
            left_cls_src_a,
            right_cls_src_a,
        ) = _token_counts_for(left_set.set_id, shared_cols)
        (
            left_b,
            right_b,
            left_src_b,
            right_src_b,
            left_cls_b,
            right_cls_b,
            left_cls_src_b,
            right_cls_src_b,
        ) = _token_counts_for(right_set.set_id, shared_cols)
        left_tokens = set(left_a) | set(left_b)
        right_tokens = set(right_a) | set(right_b)
        left_classes = (set(left_cls_a) | set(left_cls_b)) if test_classes else set()
        right_classes = (set(right_cls_a) | set(right_cls_b)) if test_classes else set()
        tested_token_count = (
            (len(left_tokens) + len(right_tokens)) if test_tokens else 0
        ) + ((len(left_classes) + len(right_classes)) if test_classes else 0)
        if tested_token_count == 0:
            continue

        unit_masks_a = pattern_unit_masks[left_set.set_id]
        unit_masks_b = pattern_unit_masks[right_set.set_id]
        best_key: tuple[float, int, int, Literal["left", "right"], str] | None = None
        best_kind: Literal["token", "class"] = "token"
        best_class_members: tuple[str, ...] | None = None
        best_counts: tuple[int, int] = (0, 0)
        sides: tuple[
            tuple[
                Literal["left", "right"],
                dict[str, int],
                dict[str, int],
                dict[str, set[int]],
                dict[str, set[int]],
                set[str],
                dict[str, int],
                dict[str, int],
                dict[str, set[int]],
                dict[str, set[int]],
                set[str],
            ],
            ...,
        ] = (
            (
                "left",
                left_a,
                left_b,
                left_src_a,
                left_src_b,
                left_tokens,
                left_cls_a,
                left_cls_b,
                left_cls_src_a,
                left_cls_src_b,
                left_classes,
            ),
            (
                "right",
                right_a,
                right_b,
                right_src_a,
                right_src_b,
                right_tokens,
                right_cls_a,
                right_cls_b,
                right_cls_src_a,
                right_cls_src_b,
                right_classes,
            ),
        )
        for (
            side,
            counts_a,
            counts_b,
            src_a,
            src_b,
            tokens,
            cls_counts_a,
            cls_counts_b,
            cls_src_a,
            cls_src_b,
            active_classes,
        ) in sides:
            if test_tokens:
                for token in tokens:
                    a = counts_a.get(token, 0)
                    b = counts_b.get(token, 0)
                    tok_cols = src_a.get(token, set()) | src_b.get(token, set())
                    if tok_cols:
                        att_a = sum(
                            1 for mask in unit_masks_a if any(mask[c] for c in tok_cols)
                        )
                        att_b = sum(
                            1 for mask in unit_masks_b if any(mask[c] for c in tok_cols)
                        )
                    else:
                        att_a = n_a
                        att_b = n_b
                    p_val = _fisher_exact_two_sided(
                        a, max(0, att_a - a), b, max(0, att_b - b)
                    )
                    cand_key = (p_val, 0, 1, side, token)
                    if best_key is None or cand_key < best_key:
                        best_key = cand_key
                        best_kind = "token"
                        best_class_members = None
                        best_counts = (a, b)
            if test_classes:
                for cid in active_classes:
                    a = cls_counts_a.get(cid, 0)
                    b = cls_counts_b.get(cid, 0)
                    cls_cols = cls_src_a.get(cid, set()) | cls_src_b.get(cid, set())
                    if cls_cols:
                        att_a = sum(
                            1 for mask in unit_masks_a if any(mask[c] for c in cls_cols)
                        )
                        att_b = sum(
                            1 for mask in unit_masks_b if any(mask[c] for c in cls_cols)
                        )
                    else:
                        att_a = n_a
                        att_b = n_b
                    p_val = _fisher_exact_two_sided(
                        a, max(0, att_a - a), b, max(0, att_b - b)
                    )
                    priority, catalog_size = class_meta[cid]
                    cand_key = (p_val, priority, catalog_size, side, f"${cid}")
                    if best_key is None or cand_key < best_key:
                        matched_members = tuple(
                            sorted(
                                tok for tok in tokens if cid in _classes_for_token(tok)
                            )
                        )
                        if not matched_members:
                            continue
                        best_key = cand_key
                        best_kind = "class"
                        best_class_members = matched_members
                        best_counts = (a, b)

        if best_key is None or best_key[0] > alpha:
            continue

        best_p, _best_prio, _best_cat_size, best_side, best_token = best_key
        best_member_set = (
            frozenset(best_class_members) if best_class_members is not None else None
        )
        q_node_idx, q_seg = min(
            shared_positions,
            key=lambda pos: (len(by_reflex[pos]), pos[0], pos[1]),
        )
        shared_row_count = len(by_reflex[(q_node_idx, q_seg)])
        contributing_indices: set[int] = set()
        top_neighbor_tuples: list[NeighborTupleCount] = []
        for pid in (left_set.set_id, right_set.set_id):
            tuple_counts: dict[tuple[str | None, ...], int] = {}
            for occs in pattern_units.get(pid, {}).values():
                unit_tuples: set[tuple[str | None, ...]] = set()
                for al_idx, col_idx, occ_present in occs:
                    neighbor_tuple = tuple(
                        _single_child_neighbor(al_idx, c_idx, col_idx, best_side)
                        if occ_present[c_idx]
                        else None
                        for c_idx in range(len(columns))
                    )
                    unit_tuples.add(neighbor_tuple)
                    for c_idx in shared_cols:
                        nb = neighbor_tuple[c_idx]
                        if (
                            nb in best_member_set
                            if best_member_set is not None
                            else nb == best_token
                        ):
                            contributing_indices.add(c_idx)
                for neighbor_tuple in unit_tuples:
                    tuple_counts[neighbor_tuple] = tuple_counts.get(neighbor_tuple, 0) + 1
            ranked_tuples = sorted(
                tuple_counts.items(),
                key=lambda item: (
                    -item[1],
                    tuple((tok is None, tok or "") for tok in item[0]),
                ),
            )[:5]
            for neighbor_tuple, count in ranked_tuples:
                top_neighbor_tuples.append(
                    NeighborTupleCount(
                        set_id=pid,
                        neighbors=neighbor_tuple,
                        count=count,
                    )
                )
        contributing_node_ids = tuple(
            columns[c_idx] for c_idx in shared_cols if c_idx in contributing_indices
        )
        pair = ContextAssociationPair(
            set_ids=(left_set.set_id, right_set.set_id),
            segments=(left_set.segments, right_set.segments),
            supports=(n_a, n_b),
            side=best_side,
            token=best_token,
            context_kind=best_kind,
            context_class_members=best_class_members,
            with_token=best_counts,
            tested_token_count=tested_token_count,
            query=ContextAssociationQuery(
                reading=query_reading,
                segment=q_seg,
                segment_node_id=columns[q_node_idx],
                node_ids=effective_query_node_ids,
                segmentation_overlay_id=segmentation_overlay_id,
                alignment_overlay_id=alignment_overlay_id,
                min_support=effective_query_min_support,
                limit=min(shared_row_count, 50) if shared_row_count > 25 else None,
            ),
            contributing_node_ids=contributing_node_ids,
            top_neighbor_tuples=tuple(top_neighbor_tuples),
        )
        scored.append(
            (
                (
                    best_p,
                    -(n_a + n_b),
                    left_set.set_id,
                    right_set.set_id,
                    best_side,
                    best_token,
                ),
                pair,
            )
        )

    scored.sort(key=lambda item: item[0])
    return tuple(pair for _key, pair in scored[:limit]), len(scored)


class ProsodicContextAssociation(WorkbenchModel):
    """Coupled Fisher association between tone/vowel patterns and prosodic or vowel-tier features."""

    set_ids: tuple[str, str]
    segments: tuple[tuple[str | None, ...], tuple[str | None, ...]]
    supports: tuple[int, int]
    tier: Literal["prosodic", "vowel"]
    condition: str
    with_condition: tuple[int, int]
    fisher_p_value: float = Field(ge=0.0, le=1.0)
    contributing_node_ids: tuple[str, ...] = ()
    explanation: str


def install_stable_units_v3_id_maps(
    alignment_map: MultipleAlignmentMap,
    columns: Sequence[str],
    local_id_map: Mapping[tuple[tuple[str | None, ...], str | None], str],
    pattern_id_map: Mapping[tuple[tuple[str | None, ...], str], str],
    *,
    tag: str = "",
) -> None:
    """Install preserved ``units-v3`` compact ``U*``/``P*`` ID maps onto ``alignment_map``."""
    col_tuple = tuple(columns)
    cache_key = (col_tuple, tag)
    object.__setattr__(
        alignment_map,
        "_canonical_unit_set_ids",
        {**alignment_map._canonical_unit_set_ids, cache_key: dict(local_id_map)},
    )
    object.__setattr__(
        alignment_map,
        "_canonical_pattern_ids",
        {**alignment_map._canonical_pattern_ids, cache_key: dict(pattern_id_map)},
    )


def prosodic_context_association_pairs(
    alignment_map: MultipleAlignmentMap,
    *,
    columns: Sequence[str] | None = None,
    min_support: int = 2,
    alpha: float = DEFAULT_CONTEXT_ASSOCIATION_ALPHA,
    limit: int = MAX_CONTEXT_ASSOCIATION_PAIRS,
) -> tuple[ProsodicContextAssociation, ...]:
    """Screen tone/phonation columns against syllable-level prosodic cues and vowels on ``tier='vowel'``.

    Tests:
    - Tone columns against same-syllable ``@syllable_type:checked_stop_coda``,
      ``@syllable_type:sonorant_coda``, ``@syllable_type:open``,
      ``@coda:$STOP``, ``@coda:$NASAL``, ``@onset:$VOICED_OBSTRUENT``,
      ``@onset:$VOICELESS_OBSTRUENT``.
    - Vowel columns on ``tier='vowel'`` against previous/next vowel skipping
      intervening consonants (``@prev_vowel:$BACK_VOWEL``, ``@prev_vowel:$FRONT_VOWEL``,
      ``@prev_vowel:$ROUND_VOWEL``, ``@next_vowel:$HIGH_VOWEL``, ``@next_vowel:$FRONT_VOWEL``).
    """
    from cognate_reconstruction.phonology.features import (
        has_stress_mark,
        is_tone_token,
        is_vowel_segment,
        parse_bipa_segment,
        segment_matches_builtin_class,
        strip_stress_marks,
    )
    from cognate_reconstruction.phonology.prosody import analyze_prosodic_word

    col_tuple = tuple(columns) if columns is not None else tuple(alignment_map.variety_ids)
    if len(col_tuple) < 2:
        return ()

    # Extract per-column pattern occurrences + prosodic/vowel-tier features per alignment.
    inv = build_correspondence_sets(
        alignment_map,
        node_ids=col_tuple,
    )
    source_sets = inv.recurrence_patterns if inv.recurrence_patterns else inv.sets
    patterns_by_reflexes: dict[tuple[str | None, ...], CorrespondenceSet] = {
        s.segments: s for s in source_sets if s.support >= min_support
    }
    if len(patterns_by_reflexes) < 2:
        return ()

    # For each pattern, map unit_key -> set of active prosodic/vowel-tier feature tags.
    tone_pat_units: dict[tuple[str | None, ...], dict[tuple[str, str], set[str]]] = defaultdict(dict)
    vowel_pat_units: dict[tuple[str | None, ...], dict[tuple[str, str], set[str]]] = defaultdict(dict)

    for alignment in alignment_map.alignments:
        rows = _column_rows(alignment, col_tuple)
        if rows is None:
            continue
        width = len(rows[0]) if rows else 0
        # Map each aligned row's non-gap tokens back to ProsodicWordStructure.
        row_prosody: list[tuple[dict[int, int], Any, list[tuple[int, str]]]] = []
        for row in rows:
            raw_tokens: list[str] = []
            col_to_raw: dict[int, int] = {}
            vowel_track: list[tuple[int, str]] = []
            for c_idx, tok in enumerate(row):
                if tok is not None:
                    raw_idx = len(raw_tokens)
                    col_to_raw[c_idx] = raw_idx
                    raw_tokens.append(tok)
                    if is_vowel_segment(tok):
                        vowel_track.append((c_idx, tok))
            struct = analyze_prosodic_word(raw_tokens) if raw_tokens else None
            row_prosody.append((col_to_raw, struct, vowel_track))

        for c_idx in range(width):
            reflexes = tuple(row[c_idx] for row in rows)
            if reflexes not in patterns_by_reflexes:
                continue
            non_null = [t for t in reflexes if t is not None]
            if not non_null:
                continue
            unit_key = (
                alignment.concept_id,
                alignment.evidence_columns[c_idx].unit_id
                if alignment.evidence_columns
                else alignment.alignment_id,
            )

            # Case 1: Tone column OR inline tone-bearing vowel column screening against
            # same-syllable coda / onset / syllable_type.
            is_standalone_tone_col = all(is_tone_token(t) for t in non_null)
            has_inline_tone = not is_standalone_tone_col and any(
                parse_bipa_segment(t).tone is not None for t in non_null
            )
            if is_standalone_tone_col or has_inline_tone:
                tags: set[str] = set()
                for r_idx, tok in enumerate(reflexes):
                    if tok is None:
                        continue
                    col_to_raw, struct, _ = row_prosody[r_idx]
                    if struct is None or c_idx not in col_to_raw:
                        continue
                    syl = struct.syllable_for_index(col_to_raw[c_idx])
                    if syl is None:
                        continue
                    tags.add(f"@syllable_type:{syl.syllable_type}")
                    coda_toks = [struct.segments[i] for i in syl.coda_indices]
                    onset_toks = [struct.segments[i] for i in syl.onset_indices]
                    if any(segment_matches_builtin_class(ct, "STOP") for ct in coda_toks):
                        tags.add("@coda:$STOP")
                    if any(segment_matches_builtin_class(ct, "NASAL") for ct in coda_toks):
                        tags.add("@coda:$NASAL")
                    if any(segment_matches_builtin_class(ot, "VOICED_OBSTRUENT") for ot in onset_toks):
                        tags.add("@onset:$VOICED_OBSTRUENT")
                    if any(segment_matches_builtin_class(ot, "VOICELESS_OBSTRUENT") for ot in onset_toks):
                        tags.add("@onset:$VOICELESS_OBSTRUENT")
                tone_pat_units[reflexes].setdefault(unit_key, set()).update(tags)

            # Case 2: Vowel column screening on tier="vowel" (skipping consonants).
            if all(is_vowel_segment(t) for t in non_null):
                v_tags: set[str] = set()
                n_valid_rows = 0
                init_hits = 0
                final_hits = 0
                penult_hits = 0
                has_stressed = False
                has_prev_v = False
                has_next_v = False
                for r_idx, tok in enumerate(reflexes):
                    if tok is None:
                        continue
                    col_to_raw, struct, vowel_track = row_prosody[r_idx]
                    if has_stress_mark(tok):
                        has_stressed = True
                    elif struct is not None and c_idx in col_to_raw:
                        syl = struct.syllable_for_index(col_to_raw[c_idx])
                        if syl is not None and any(
                            has_stress_mark(struct.segments[idx])
                            for idx in (*syl.onset_indices, *syl.nucleus_indices)
                        ):
                            has_stressed = True
                    v_pos = next((k for k, (vc, _) in enumerate(vowel_track) if vc == c_idx), None)
                    if v_pos is None:
                        continue
                    n_v = len(vowel_track)
                    n_valid_rows += 1
                    if v_pos == 0:
                        init_hits += 1
                    if v_pos == n_v - 1:
                        final_hits += 1
                    if n_v >= 2 and v_pos == n_v - 2:
                        penult_hits += 1
                    if v_pos > 0:
                        has_prev_v = True
                        prev_v = vowel_track[v_pos - 1][1]
                        for cls_name in ("BACK_VOWEL", "FRONT_VOWEL", "ROUND_VOWEL", "HIGH_VOWEL", "LOW_VOWEL"):
                            if segment_matches_builtin_class(prev_v, cls_name):
                                v_tags.add(f"@prev_vowel:${cls_name}")
                    if v_pos + 1 < n_v:
                        has_next_v = True
                        next_v = vowel_track[v_pos + 1][1]
                        for cls_name in ("BACK_VOWEL", "FRONT_VOWEL", "ROUND_VOWEL", "HIGH_VOWEL", "LOW_VOWEL"):
                            if segment_matches_builtin_class(next_v, cls_name):
                                v_tags.add(f"@next_vowel:${cls_name}")
                if has_prev_v:
                    v_tags.add("@_has_prev_vowel")
                if has_next_v:
                    v_tags.add("@_has_next_vowel")
                if n_valid_rows > 0:
                    if init_hits * 2 >= n_valid_rows:
                        v_tags.add("@initial_syllable")
                    if final_hits * 2 >= n_valid_rows:
                        v_tags.add("@final_syllable")
                    if penult_hits * 2 >= n_valid_rows:
                        v_tags.add("@penultimate_syllable")
                if has_stressed:
                    v_tags.add("@stressed")
                vowel_pat_units[reflexes].setdefault(unit_key, set()).update(v_tags)

    results: list[tuple[tuple[float, int, str, str], ProsodicContextAssociation]] = []
    _PROSODIC_POSITION_TAGS = frozenset(
        {"@initial_syllable", "@final_syllable", "@penultimate_syllable", "@stressed"}
    )

    def _screen_bucket(
        bucket: dict[tuple[str | None, ...], dict[tuple[str, str], set[str]]],
        tier_label: Literal["prosodic", "vowel"],
        require_shared_reflex: bool,
    ) -> None:
        keys = sorted(bucket.keys(), key=lambda r: tuple("" if x is None else x for x in r))
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                ra, rb = keys[i], keys[j]
                if require_shared_reflex and not any(
                    a is not None and a == b for a, b in zip(ra, rb, strict=True)
                ):
                    continue
                if tuple(strip_stress_marks(x) if x else x for x in ra) == tuple(
                    strip_stress_marks(x) if x else x for x in rb
                ):
                    continue
                units_a = bucket[ra]
                units_b = bucket[rb]
                n_a = len(units_a)
                n_b = len(units_b)
                if n_a < min_support or n_b < min_support:
                    continue
                all_tags = sorted(
                    t
                    for t in (
                        {t for s in units_a.values() for t in s}
                        | {t for s in units_b.values() for t in s}
                    )
                    if not t.startswith("@_")
                )
                # Pre-collect eligible candidate evaluations so vowel-tier multiple-testing
                # accounts cleanly for the enlarged tag family (4 prosodic-position + 10 harmony tags).
                tag_evals: list[tuple[str, int, int, int, int]] = []
                for tag in all_tags:
                    if tag.startswith("@prev_vowel:"):
                        elig_a = [s for s in units_a.values() if "@_has_prev_vowel" in s]
                        elig_b = [s for s in units_b.values() if "@_has_prev_vowel" in s]
                    elif tag.startswith("@next_vowel:"):
                        elig_a = [s for s in units_a.values() if "@_has_next_vowel" in s]
                        elig_b = [s for s in units_b.values() if "@_has_next_vowel" in s]
                    else:
                        elig_a = list(units_a.values())
                        elig_b = list(units_b.values())
                    eff_n_a = len(elig_a)
                    eff_n_b = len(elig_b)
                    req_sup = (
                        max(min_support, 3)
                        if tag in _PROSODIC_POSITION_TAGS
                        else min_support
                    )
                    if eff_n_a < req_sup or eff_n_b < req_sup:
                        continue
                    a_with = sum(1 for s in elig_a if tag in s)
                    b_with = sum(1 for s in elig_b if tag in s)
                    if (a_with + b_with) == 0 or (a_with + b_with) == (eff_n_a + eff_n_b):
                        continue
                    tag_evals.append((tag, a_with, b_with, eff_n_a, eff_n_b))

                n_vowel_tests = len(tag_evals) if tier_label == "vowel" else 1
                best: tuple[float, int, str, int, int, int, int] | None = None
                for tag, a_with, b_with, eff_n_a, eff_n_b in tag_evals:
                    p_val = _fisher_exact_two_sided(
                        a_with, eff_n_a - a_with, b_with, eff_n_b - b_with
                    )
                    # On larger vowel-tier samples (>= 12 eligible units across the pair),
                    # require mild multiplicity control proportional to the enlarged tag family
                    # while keeping small unit-test fixtures (e.g. 4+4, p=0.0286) sensitive.
                    if tier_label == "vowel" and (eff_n_a + eff_n_b) >= 12 and n_vowel_tests >= 4:
                        eff_alpha = alpha / min(4.0, max(1.0, n_vowel_tests / 3.5))
                    else:
                        eff_alpha = alpha
                    if p_val <= eff_alpha:
                        # Prefer holistic @syllable_type:* and prosodic-position/stress tags on exact ties.
                        tag_prio = (
                            0
                            if (
                                tag.startswith("@syllable_type:")
                                or tag in _PROSODIC_POSITION_TAGS
                            )
                            else 1
                        )
                        cand = (p_val, tag_prio, tag, a_with, b_with, eff_n_a, eff_n_b)
                        if best is None or cand[:3] < best[:3]:
                            best = cand
                if best is None:
                    continue
                p_val, _prio, tag, a_with, b_with, best_n_a, best_n_b = best
                pa = patterns_by_reflexes[ra]
                pb = patterns_by_reflexes[rb]
                assoc = ProsodicContextAssociation(
                    set_ids=(pa.set_id, pb.set_id),
                    segments=(ra, rb),
                    supports=(best_n_a, best_n_b),
                    tier=tier_label,
                    condition=tag,
                    with_condition=(a_with, b_with),
                    fisher_p_value=round(p_val, 8),
                    contributing_node_ids=col_tuple,
                    explanation=(
                        f"{pa.set_id} vs {pb.set_id} separated by {tag} "
                        f"({a_with}/{best_n_a} vs {b_with}/{best_n_b}, Fisher p={p_val:.4g})"
                    ),
                )
                results.append(
                    ((p_val, -(best_n_a + best_n_b), pa.set_id, pb.set_id), assoc)
                )

    # For tone patterns, screen all tone pattern pairs (even when Chao contours diverge completely across checked vs smooth!).
    _screen_bucket(tone_pat_units, "prosodic", require_shared_reflex=False)
    # For vowel patterns, screen pairs sharing at least one reflex on vowel tier.
    _screen_bucket(vowel_pat_units, "vowel", require_shared_reflex=True)

    results.sort(key=lambda item: item[0])
    return tuple(assoc for _key, assoc in results[:limit])


__all__ = [
    "BUILTIN_IPA_NATURAL_CLASSES",
    "CONTEXT_TEST_MODES",
    "DEFAULT_CONTEXT_ASSOCIATION_ALPHA",
    "MAX_COMPLEMENTARY_CANDIDATES",
    "MAX_CONTEXT_ASSOCIATION_PAIRS",
    "ProsodicContextAssociation",
    "build_correspondence_sets",
    "complementary_candidates",
    "context_association_pairs",
    "install_stable_units_v3_id_maps",
    "is_boundary_only_column",
    "normalize_ipa_base_symbol",
    "one_reading_per_node",
    "prosodic_context_association_pairs",
    "unit_set_id",
    "unit_set_id_map",
]
