"""Deterministic polytomy topology, clade-consistency, merger-asymmetry rooting & revert engine.

Operates atomically on ``FamilyWorkspace`` with ZERO numeric branch lengths:
- ``propose_clade``: groups 2..k-1 direct children with 0-token Python duplicate guard
  over 100% of ``archived_clades`` (preserving polytomies on remaining siblings).
- ``test_clade_consistency``: read-only projection of overlay-applied non-borrowed
  correspondence patterns onto the topology (synapomorphies, 4-gamete conflicts,
  relative-chronology prefix violations, alternative bipartitions).
- ``dissolve_clade``: surgical undo archiving full rejection rationale while strictly
  preserving borrowings, semantic shifts, morpheme patterns, emendations, promoted
  revisions, and cognate clusters.
- ``move_subclade``: acyclic reparenting with optional unary old-parent collapse.
- ``diagnose_root_asymmetries``: pure comparative rooting diagnostics (irreversible
  2-to-1 mergers, lost-trigger/counterbleeding asymmetry, directional phonetic
  naturalness, optional paradigm IR — ZERO branch-length heuristics).
- ``reroot_tree``: ``split_edge`` or ``promote_node_to_root`` with reversed-edge
  ``needs_reorientation`` diagnostics and ``root_ambiguity_declared`` persistence.
- ``revert_workspace``: monotonic snapshot rollback preserving ``archived_clades``,
  optional lexical annotations, and ``reverted_history_notes`` breadcrumbs.
"""

from __future__ import annotations

import dataclasses
import functools
import math
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from cognate_reconstruction.agent.error_codes import ToolInputError
from cognate_reconstruction.alignment.lingpy_adapter import LingPyAligner
from cognate_reconstruction.alignment.protocol import AlignmentFailure
from cognate_reconstruction.alignment.short_ids import (
    WorkspaceIdAllocator,
    format_pattern_id,
    validate_branch_rule_id,
)
from cognate_reconstruction.phonology.features import (
    BUILTIN_BIPA_NATURAL_CLASSES,
    STRESS_MARKS,
    apply_feature_delta,
    has_stress_mark,
    is_tone_token,
    is_vowel_segment,
    parse_feature_spec,
    reattach_standalone_stress_tokens,
    segment_matches_builtin_class,
    segment_matches_features,
    strip_stress_marks,
)
from cognate_reconstruction.rules.forward_engine import (
    is_stress_shift_dsl,
    is_syllable_grammar_dsl,
    parse_forward_rule,
)
from cognate_reconstruction.schemas.common import MORPHOLOGICAL_BOUNDARY_TOKENS
from cognate_reconstruction.schemas.forward import (
    ForwardRuleOperation,
    ForwardTokenMatcher,
    ProsodicTier,
)
from cognate_reconstruction.schemas.lexicon import LanguageLexicon, LexicalForm
from cognate_reconstruction.schemas.wordlist_input import InputForm
from cognate_reconstruction.schemas.workspace import (
    ArchivedCladeRecord,
    MutationCommitResult,
    OrderedSoundRule,
    TreeNodeState,
    WorkspaceSnapshot,
)
from cognate_reconstruction.workspace.board import render_topology_ascii
from cognate_reconstruction.workspace.state import FamilyWorkspace

# =============================================================================
# Phonological Classes & Directional Naturalness Tables (Zero Branch Lengths)
# =============================================================================

_VOWELS: frozenset[str] = frozenset(
    {
        "a", "e", "i", "o", "u", "y", "ə", "ɛ", "ɔ", "ɪ", "ʊ", "æ", "ø", "œ",
        "ɨ", "ʉ", "ɯ", "ɤ", "ʌ", "ɑ", "ɒ", "ɐ", "ɶ",
        "aː", "eː", "iː", "oː", "uː", "yː", "ɛː", "ɔː", "əː", "ɑː",
    }
)
_FRONT_VOWELS: frozenset[str] = frozenset(
    {"i", "e", "y", "ɪ", "ɛ", "æ", "ø", "œ", "iː", "eː", "yː", "ɛː", "j"}
)
_VOICELESS_STOPS: frozenset[str] = frozenset({"p", "t", "ʈ", "c", "k", "q", "ʔ"})
_VOICED_STOPS: frozenset[str] = frozenset({"b", "d", "ɖ", "ɟ", "g", "ɡ", "ɢ"})
_STOPS: frozenset[str] = _VOICELESS_STOPS | _VOICED_STOPS
_FRICATIVES: frozenset[str] = frozenset(
    {"ɸ", "β", "f", "v", "θ", "ð", "s", "z", "ʃ", "ʒ", "ʂ", "ʐ", "ɕ", "ʑ", "ç", "ʝ", "x", "ɣ", "χ", "ʁ", "ħ", "ʕ", "h", "ɦ"}
)
_AFFRICATES: frozenset[str] = frozenset({"pf", "ts", "dz", "tʃ", "dʒ", "tɕ", "dʑ", "tʂ", "dʐ"})
_PALATALS: frozenset[str] = frozenset({"ʃ", "ʒ", "tʃ", "dʒ", "ɕ", "ʑ", "tɕ", "dʑ", "c", "ɟ", "ç", "ʝ", "ɲ", "ʎ"})
_VELARS_UVULARS: frozenset[str] = frozenset({"k", "g", "ɡ", "x", "ɣ", "q", "ɢ", "χ", "ʁ"})
_VOICELESS_OBSTRUENTS: frozenset[str] = frozenset(
    {"p", "t", "ʈ", "c", "k", "q", "f", "ɸ", "θ", "s", "ʃ", "ɕ", "ç", "x", "χ", "ts", "tʃ", "tɕ"}
)
_VOICED_OBSTRUENTS: frozenset[str] = frozenset(
    {"b", "d", "ɖ", "ɟ", "g", "ɡ", "ɢ", "v", "β", "ð", "z", "ʒ", "ʑ", "ʝ", "ɣ", "ʁ", "dz", "dʒ", "dʑ"}
)

# Directional naturalness pairs: (src, dst) -> (cost, label).
# Lower cost = diachronically natural downward change; reverse is penalized as fortition/backing.
_NATURAL_DIRECTED_CHANGES: dict[tuple[str, str], tuple[float, str]] = {
    # Spirantization / lenition
    ("p", "f"): (1.0, "lenition_spirantization"),
    ("p", "ɸ"): (1.0, "lenition_spirantization"),
    ("p", "v"): (1.2, "lenition_spirantization"),
    ("p", "β"): (1.2, "lenition_spirantization"),
    ("b", "β"): (1.0, "lenition_spirantization"),
    ("b", "v"): (1.0, "lenition_spirantization"),
    ("b", "w"): (1.2, "lenition_gliding"),
    ("t", "θ"): (1.0, "lenition_spirantization"),
    ("t", "s"): (1.0, "lenition_assibilation"),
    ("t", "ð"): (1.2, "lenition_spirantization"),
    ("t", "ts"): (1.1, "affrication"),
    ("d", "ð"): (1.0, "lenition_spirantization"),
    ("d", "z"): (1.1, "lenition_assibilation"),
    ("k", "x"): (1.0, "lenition_spirantization"),
    ("k", "χ"): (1.1, "lenition_spirantization"),
    ("g", "ɣ"): (1.0, "lenition_spirantization"),
    ("ɡ", "ɣ"): (1.0, "lenition_spirantization"),
    ("q", "χ"): (1.0, "lenition_spirantization"),
    ("q", "x"): (1.1, "lenition_spirantization"),
    ("q", "ʁ"): (1.2, "lenition_spirantization"),
    ("q", "k"): (1.1, "uvular_fronting_merger"),
    ("ɢ", "ʁ"): (1.0, "lenition_spirantization"),
    ("ɢ", "g"): (1.1, "uvular_fronting_merger"),
    # Debuccalization
    ("s", "h"): (1.1, "debuccalization"),
    ("f", "h"): (1.1, "debuccalization"),
    ("ɸ", "h"): (1.1, "debuccalization"),
    ("x", "h"): (1.0, "debuccalization"),
    ("χ", "h"): (1.0, "debuccalization"),
    ("θ", "h"): (1.2, "debuccalization"),
    ("p", "h"): (1.2, "debuccalization"),
    ("t", "ʔ"): (1.1, "debuccalization"),
    ("k", "ʔ"): (1.1, "debuccalization"),
    ("q", "ʔ"): (1.0, "debuccalization"),
    ("p", "ʔ"): (1.2, "debuccalization"),
    # Palatalization
    ("k", "ʃ"): (1.1, "palatalization"),
    ("k", "tʃ"): (1.0, "palatalization"),
    ("k", "tɕ"): (1.0, "palatalization"),
    ("k", "c"): (1.0, "palatalization"),
    ("k", "ɕ"): (1.1, "palatalization"),
    ("g", "ʒ"): (1.1, "palatalization"),
    ("g", "dʒ"): (1.0, "palatalization"),
    ("ɡ", "dʒ"): (1.0, "palatalization"),
    ("t", "tʃ"): (1.0, "palatalization"),
    ("t", "ʃ"): (1.1, "palatalization"),
    ("d", "dʒ"): (1.0, "palatalization"),
    ("s", "ʃ"): (1.0, "palatalization"),
    ("s", "ɕ"): (1.0, "palatalization"),
    ("z", "ʒ"): (1.0, "palatalization"),
    # Voicing lenition
    ("p", "b"): (1.2, "voicing"),
    ("t", "d"): (1.2, "voicing"),
    ("k", "g"): (1.2, "voicing"),
    ("k", "ɡ"): (1.2, "voicing"),
    ("f", "v"): (1.2, "voicing"),
    ("θ", "ð"): (1.1, "voicing"),
    ("s", "z"): (1.2, "voicing"),
    ("ʃ", "ʒ"): (1.2, "voicing"),
    ("x", "ɣ"): (1.2, "voicing"),
    ("χ", "ʁ"): (1.2, "voicing"),
    # Rhotacism
    ("z", "r"): (1.2, "rhotacism"),
    ("s", "r"): (1.4, "rhotacism"),
}

_UNNATURAL_REVERSE_CHANGES: dict[tuple[str, str], tuple[float, str]] = {
    ("f", "p"): (3.8, "unnatural_fortition"),
    ("ɸ", "p"): (3.8, "unnatural_fortition"),
    ("v", "p"): (4.0, "unnatural_fortition"),
    ("β", "p"): (4.0, "unnatural_fortition"),
    ("θ", "t"): (3.6, "unnatural_fortition"),
    ("s", "t"): (3.8, "unnatural_fortition"),
    ("ð", "t"): (3.8, "unnatural_fortition"),
    ("x", "k"): (3.8, "unnatural_fortition"),
    ("χ", "k"): (3.8, "unnatural_fortition"),
    ("χ", "q"): (3.8, "unnatural_fortition"),
    ("x", "q"): (3.8, "unnatural_fortition"),
    ("ʁ", "q"): (3.8, "unnatural_fortition"),
    ("k", "q"): (3.5, "unnatural_uvular_backing"),
    ("g", "ɢ"): (3.5, "unnatural_uvular_backing"),
    ("h", "s"): (4.0, "unnatural_buccalization"),
    ("h", "f"): (4.0, "unnatural_buccalization"),
    ("h", "x"): (3.8, "unnatural_buccalization"),
    ("h", "χ"): (4.0, "unnatural_buccalization"),
    ("h", "p"): (4.2, "unnatural_buccalization"),
    ("h", "t"): (4.2, "unnatural_buccalization"),
    ("h", "k"): (4.2, "unnatural_buccalization"),
    ("ʔ", "p"): (4.0, "unnatural_buccalization"),
    ("ʔ", "t"): (4.0, "unnatural_buccalization"),
    ("ʔ", "k"): (4.0, "unnatural_buccalization"),
    ("ʔ", "q"): (4.0, "unnatural_buccalization"),
    ("ʃ", "k"): (3.8, "unnatural_depalatalization"),
    ("tʃ", "k"): (3.8, "unnatural_depalatalization"),
    ("ɕ", "k"): (3.8, "unnatural_depalatalization"),
    ("tɕ", "k"): (3.8, "unnatural_depalatalization"),
    ("ʒ", "g"): (3.8, "unnatural_depalatalization"),
    ("dʒ", "g"): (3.8, "unnatural_depalatalization"),
}

# Pairs of closely related allophones/reflexes that can co-occur inside one clade
# (e.g. daughter-private voicing θ > ð, lenition d > ð / g > ɣ, palatalization tʃ > ʃ,
# or vowel length V / Vː) while remaining disjoint from outgroup reflexes.
_CLOSE_ALLOPHONE_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"θ", "ð", "d"}),
    frozenset({"f", "v", "ɸ", "β", "pʲ", "bʲ"}),
    frozenset({"p", "b", "pʰ", "pf", "pfʰ"}),
    frozenset({"t", "d", "tʰ", "ts", "tsʰ", "dz"}),
    frozenset({"k", "g", "ɡ", "kʰ", "kʲ", "gʲ", "ɡʲ"}),
    frozenset({"s", "z", "ɕ", "ʑ"}),
    frozenset({"ʃ", "ʒ", "tʃ", "dʒ", "tʃʰ", "tɕ", "dʑ", "tɕʰ"}),
    frozenset({"x", "ɣ", "χ", "ʁ", "g", "ɡ"}),
    frozenset({"u", "o", "ʊ", "ɔ"}),
    frozenset({"i", "e", "ɪ", "ɛ"}),
    frozenset({"a", "æ", "ɑ", "ɒ", "ə"}),
)

_CHAO_SUPERSCRIPT_TO_LEVEL: Mapping[str, int] = {
    "¹": 1,
    "²": 2,
    "³": 3,
    "⁴": 4,
    "⁵": 5,
}

# Common plausible stop ancestor hints for pairs of derived fricatives/dorsals
_COMMON_ANCESTOR_HINTS: tuple[tuple[frozenset[str], str], ...] = (
    (frozenset({"θ", "s"}), "t"),
    (frozenset({"ð", "s"}), "t"),
    (frozenset({"θ", "z"}), "t"),
    (frozenset({"f", "h"}), "p"),
    (frozenset({"ɸ", "h"}), "p"),
    (frozenset({"k", "χ"}), "q"),
    (frozenset({"k", "x"}), "q"),
    (frozenset({"χ", "h"}), "q"),
    (frozenset({"s", "h"}), "s"),
)

_VOICED_TO_VOICELESS: dict[str, str] = {
    "b": "p", "d": "t", "g": "k", "ɡ": "k", "v": "f", "ð": "θ", "z": "s", "ʒ": "ʃ", "ɣ": "x", "ʁ": "χ",
}


def _norm_tok(token: str) -> str:
    return unicodedata.normalize("NFC", token.strip())


def _is_vowel(token: str | None) -> bool:
    if not token:
        return False
    base = strip_stress_marks(_norm_tok(token))
    if not base:
        return False
    if base in _VOWELS:
        return True
    if base[0] in _VOWELS:
        return True
    return is_vowel_segment(base)


def _is_nasal_consonant(token: str | None) -> bool:
    """Return True iff ``token`` is a nasal consonant (``$NASAL``), matching ``conservatism.py``."""
    if not token or token == "#":
        return False
    base = strip_stress_marks(_norm_tok(token))
    if not base or base == "#":
        return False
    return segment_matches_builtin_class(base, "NASAL")


def _is_front_vowel(token: str | None) -> bool:
    if not token:
        return False
    base = strip_stress_marks(_norm_tok(token))
    if not base:
        return False
    return base in _FRONT_VOWELS or base[0] in {"i", "e", "y", "ɪ", "ɛ", "æ"}


def _is_low_vowel(token: str | None) -> bool:
    if not token or token == "#":
        return False
    base = strip_stress_marks(_norm_tok(token))
    if not base or base == "#":
        return False
    return segment_matches_builtin_class(base, "LOW_VOWEL")


def _strip_length_mark(token: str) -> str:
    stripped = token.replace("ː", "").replace("ˑ", "")
    return stripped if stripped else token


def _chao_tone_contour(token: str) -> str | None:
    levels = [_CHAO_SUPERSCRIPT_TO_LEVEL[ch] for ch in token if ch in _CHAO_SUPERSCRIPT_TO_LEVEL]
    if len(levels) < 2:
        return None
    if levels[0] > levels[-1]:
        return "falling"
    if levels[0] < levels[-1]:
        return "rising"
    return "level"


def _are_close_allophones(reflexes: set[str]) -> bool:
    if len(reflexes) <= 1:
        return True
    norm_refs = {_strip_length_mark(r) for r in reflexes}
    if len(norm_refs) <= 1:
        return True
    if any(norm_refs <= grp for grp in _CLOSE_ALLOPHONE_GROUPS):
        return True
    if all(is_tone_token(r) for r in reflexes):
        contours = {_chao_tone_contour(r) for r in reflexes}
        if None not in contours and len(contours) == 1:
            return True
    return False


def _directional_change_cost(
    src: str | None,
    dst: str | None,
    *,
    right_front_ratio: float = 0.0,
    word_final_ratio: float = 0.0,
    intervocalic_ratio: float = 0.0,
    paragoge_symmetric: bool = False,
) -> tuple[float, str]:
    """Return ``(cost, mechanism_label)`` for diachronic change ``src -> dst`` (no branch lengths)."""
    if src == dst:
        return (0.0, "retention")
    if src is None:
        if paragoge_symmetric and _is_vowel(dst):
            return (1.1, "word_edge_paragoge")
        return (4.5, "unnatural_epenthesis")
    if dst is None:
        if word_final_ratio >= 0.55 and _is_vowel(src):
            return (1.1, "final_apocope")
        if word_final_ratio >= 0.55:
            return (1.4, "final_loss")
        return (1.8, "segment_loss")

    s = strip_stress_marks(_norm_tok(src))
    d = strip_stress_marks(_norm_tok(dst))
    if s == d:
        return (0.0, "retention")

    # Context-conditioned asymmetries
    if right_front_ratio >= 0.60:
        if s in {"k", "g", "ɡ", "t", "d", "s", "z"} and d in _PALATALS:
            return (0.95, "conditioned_palatalization")
        if s in _PALATALS and d in {"k", "g", "ɡ"}:
            return (3.9, "unnatural_depalatalization_before_front")

    if intervocalic_ratio >= 0.55:
        if s in _VOICELESS_OBSTRUENTS and _VOICED_TO_VOICELESS.get(d) == s:
            return (0.95, "intervocalic_voicing")
        if d in _VOICELESS_OBSTRUENTS and _VOICED_TO_VOICELESS.get(s) == d:
            return (3.2, "unnatural_intervocalic_devoicing")

    if word_final_ratio >= 0.55:
        if s in _VOICED_OBSTRUENTS and _VOICED_TO_VOICELESS.get(s) == d:
            return (1.0, "final_devoicing")
        if d in _VOICED_OBSTRUENTS and _VOICED_TO_VOICELESS.get(d) == s:
            return (3.4, "unnatural_final_voicing")

    if (s, d) in _NATURAL_DIRECTED_CHANGES:
        return _NATURAL_DIRECTED_CHANGES[(s, d)]
    if (s, d) in _UNNATURAL_REVERSE_CHANGES:
        return _UNNATURAL_REVERSE_CHANGES[(s, d)]

    # Fall back to 28-feature BIPA directional naturalness prior.
    from cognate_reconstruction.phonology.naturalness import directional_change_cost

    feat_cost = directional_change_cost(
        s,
        d,
        left=("a" if intervocalic_ratio >= 0.55 else None),
        right=("i" if right_front_ratio >= 0.60 else ("a" if intervocalic_ratio >= 0.55 else None)),
        word_final=(word_final_ratio >= 0.55),
    )
    return (round(min(4.2, max(0.9, feat_cost)), 3), "feature_naturalness")


def _candidate_ancestral_states(observed: set[str | None]) -> list[str | None]:
    states: list[str | None] = sorted(
        (s for s in observed if s is not None),
        key=lambda x: x,
    )
    non_null = {s for s in observed if s is not None}
    for pair, ancestor in _COMMON_ANCESTOR_HINTS:
        if pair <= non_null and ancestor not in non_null:
            states.append(ancestor)
            non_null.add(ancestor)
    if None in observed:
        states.append(None)
    return states


# =============================================================================
# Overlay-Applied Workspace Correspondence Extraction
# =============================================================================

@dataclass(frozen=True)
class _ActiveForm:
    form_id: str
    taxon_id: str
    concept_id: str
    segments: tuple[str, ...]
    candidate_rank: int | None
    witness_role: str | None
    ambiguous_slots: Mapping[int, tuple[str, ...]] = field(default_factory=dict)
    stressed_indices: frozenset[int] = field(default_factory=frozenset)


@dataclass(frozen=True)
class _ColumnWitness:
    group_id: str
    concept_id: str
    column_index: int
    reflexes: dict[str, str | None]
    left_context: dict[str, str]
    right_context: dict[str, str]
    prev_vowel: dict[str, str | None] = field(default_factory=dict)
    is_stressed: dict[str, bool] = field(default_factory=dict)
    vowel_pos: dict[str, tuple[int, int]] = field(default_factory=dict)
    onset_voicing: dict[str, str] = field(default_factory=dict)


@dataclass
class _CorrespondencePattern:
    pattern_id: str
    reflexes: dict[str, str | None]
    support: int
    example_concepts: tuple[str, ...]
    witnesses: tuple[_ColumnWitness, ...]
    right_front_ratio: float
    word_final_ratio: float
    intervocalic_ratio: float
    dominant_context: str
    is_conditioned_homoplasy_prone: bool
    homoplasy_reason: str | None
    specificity_bits: float
    base_specificity_bits: float = 0.0
    is_merger_participant: bool = False
    unconditioned_merger_polarities: tuple[
        tuple[str, frozenset[str], frozenset[str]], ...
    ] = ()

    def __post_init__(self) -> None:
        if self.base_specificity_bits <= 0.0 and self.specificity_bits > 0.0:
            self.base_specificity_bits = self.specificity_bits


_SYMPLESIOMORPHY_RETENTION_DISCOUNT: float = 0.40


@dataclass(frozen=True)
class _MergerPair:
    pattern_a_id: str
    pattern_b_id: str
    merged_taxa: frozenset[str]
    distinguishing_taxa: frozenset[str]
    merged_reflex: str
    distinguished_reflexes: tuple[str, str]
    support_a: int
    support_b: int
    shared_contexts: tuple[str, ...]
    conditioning_separation: float = 0.0
    conditioning_view: str | None = None
    conditioning_p_value: float = 1.0
    is_conditioned_split: bool = False


def _apply_morpheme_patterns(
    form: InputForm,
    segments: tuple[str, ...],
    snapshot: WorkspaceSnapshot,
) -> tuple[str, ...]:
    """Strip recurring affixes/reduplicants registered in active MorphemePatternRules (all 5 kinds)."""
    if not snapshot.morpheme_patterns:
        return segments
    from cognate_reconstruction.workspace.lexical_repairs import (
        apply_morpheme_patterns_to_segments,
    )

    return apply_morpheme_patterns_to_segments(
        form.form_id,
        form.taxon_id,
        segments,
        snapshot.morpheme_patterns,
        pos=form.pos,
    )


def _resolve_active_forms(workspace: FamilyWorkspace) -> list[_ActiveForm]:
    """Resolve non-borrowed, overlay-applied active forms from FamilyWorkspace."""
    snap = workspace.current_snapshot
    active: list[_ActiveForm] = []
    for form in workspace.wordlist_input.forms:
        if form.witness_role == "relic_archaism":
            continue
        borrowing = snap.borrowings.get(form.form_id)
        if borrowing is not None and borrowing.status == "borrowed":
            continue

        segs = form.segments
        amb_slots: dict[int, tuple[str, ...]] = dict(form.ambiguous_slots)
        rev_key = f"{form.taxon_id}:{form.concept_id}"
        if (
            form.origin == "llm_reconstructed"
            and rev_key in snap.promoted_proto_revisions
        ):
            segs = snap.promoted_proto_revisions[rev_key].revised_segments
            amb_slots = {}
        if form.origin == "attested" and form.form_id in snap.orthography_emendations:
            segs = snap.orthography_emendations[form.form_id].emended_segments

        # Strip boundary tokens, reattach/propagate stress marks onto stressed_indices
        # while keeping phonetic segments stress-stripped, and rebuild ambiguous_slots cleanly.
        # Run standalone-stress reattachment when no raw ambiguous_slots index remapping needs
        # original token offsets, otherwise track pending stress inline to keep raw_idx exact.
        reattached = reattach_standalone_stress_tokens(segs) if not amb_slots else segs
        phonetic_pairs: list[tuple[int, str, bool]] = []
        pending_stress = False
        pending_onset_stress = False
        for idx, s in enumerate(reattached):
            if s in form.morphological_boundary_tokens:
                if s == "+":
                    pending_stress = False
                    pending_onset_stress = False
                continue
            norm_s = _norm_tok(s)
            if not norm_s:
                continue
            if norm_s in STRESS_MARKS or all(ch in STRESS_MARKS for ch in norm_s):
                pending_stress = True
                continue
            tok_has_stress = pending_stress or has_stress_mark(norm_s)
            pending_stress = False
            cleaned = strip_stress_marks(norm_s).strip()
            if not cleaned:
                continue
            if _is_vowel(cleaned):
                is_str = tok_has_stress or pending_onset_stress
                pending_onset_stress = False
                phonetic_pairs.append((idx, cleaned, is_str))
            else:
                if tok_has_stress and not is_tone_token(cleaned):
                    pending_onset_stress = True
                phonetic_pairs.append((idx, cleaned, False))
        phonetic = tuple(tok for _idx, tok, _str in phonetic_pairs)
        stressed_idx_set: frozenset[int] = frozenset(
            p_idx for p_idx, (_raw_idx, _tok, is_str) in enumerate(phonetic_pairs) if is_str
        )
        mapped_amb: dict[int, tuple[str, ...]] = {}
        if amb_slots:
            for p_idx, (raw_idx, _tok, _str) in enumerate(phonetic_pairs):
                if raw_idx in amb_slots:
                    cleaned_opts = tuple(
                        dict.fromkeys(
                            opt
                            for o in amb_slots[raw_idx]
                            if (opt := strip_stress_marks(_norm_tok(o)).strip())
                        )
                    )
                    if cleaned_opts:
                        mapped_amb[p_idx] = cleaned_opts
        stripped = _apply_morpheme_patterns(form, phonetic, snap)
        if stripped and stripped != phonetic:
            # Remap stressed_indices if stripped is a contiguous subslice of phonetic.
            remapped_stress: set[int] = set()
            n_st = len(stripped)
            for start_off in range(0, max(0, len(phonetic) - n_st) + 1):
                if phonetic[start_off : start_off + n_st] == stripped:
                    remapped_stress = {
                        si - start_off
                        for si in stressed_idx_set
                        if start_off <= si < start_off + n_st
                    }
                    break
            stressed_idx_set = frozenset(remapped_stress)
            phonetic = stripped
            mapped_amb = {}
        if not phonetic:
            continue

        active.append(
            _ActiveForm(
                form_id=form.form_id,
                taxon_id=form.taxon_id,
                concept_id=form.concept_id,
                segments=phonetic,
                candidate_rank=form.candidate_rank,
                witness_role=form.witness_role,
                ambiguous_slots=mapped_amb,
                stressed_indices=stressed_idx_set,
            )
        )
    return active


def _pick_representative_form(
    candidates: Sequence[_ActiveForm],
    other_forms: Sequence[_ActiveForm],
) -> _ActiveForm:
    if len(candidates) == 1:
        return candidates[0]
    other_tokens = [set(f.segments) for f in other_forms]

    def _score(cand: _ActiveForm) -> tuple[int, float, str]:
        rank_bonus = 1 if cand.candidate_rank == 1 else 0
        cand_set = set(cand.segments)
        overlap = (
            sum(len(cand_set & ot) / max(1, len(cand_set | ot)) for ot in other_tokens)
            / max(1, len(other_tokens))
            if other_tokens
            else 0.0
        )
        return (rank_bonus, overlap, cand.form_id)

    return max(candidates, key=_score)


def _align_group_rows(
    group_forms: Sequence[_ActiveForm],
    aligner: LingPyAligner,
) -> dict[str, tuple[str | None, ...]]:
    """Align a homologous set of one-per-taxon active forms deterministically."""
    if len(group_forms) < 2:
        return {}
    lexicons = [
        LanguageLexicon(
            variety_id=f.taxon_id,
            name=f.taxon_id,
            forms=(
                LexicalForm(
                    form_id=f.form_id,
                    variety_id=f.taxon_id,
                    concept_id="__grp__",
                    segments=f.segments,
                ),
            ),
        )
        for f in sorted(group_forms, key=lambda x: x.taxon_id)
    ]
    try:
        amap = aligner.align_multiple(
            lexicons,
            respect_cognate_sets=False,
            include_boundaries=False,
        )
        if amap.alignments:
            return {
                member.variety_id: member.aligned_segments
                for member in amap.alignments[0].members
            }
    except (AlignmentFailure, RuntimeError, ValueError):
        pass

    # Deterministic fallback: left-pad/right-pad to max length
    max_len = max(len(f.segments) for f in group_forms)
    return {
        f.taxon_id: tuple(f.segments) + (None,) * (max_len - len(f.segments))
        for f in group_forms
    }


def _eligible_collapsed_subclades(
    snap: WorkspaceSnapshot,
    *,
    exclude_ancestors_of: str | None = None,
) -> tuple[str, ...]:
    """Return top-most committed subclades eligible for proto-lexicon collapsing.

    Any internal clade ``K != 'Root'`` that is neither ``exclude_ancestors_of`` nor an
    ancestor of ``exclude_ancestors_of`` is collapsed whenever ``K`` has a non-empty
    committed proto-lexicon whose ``status != 'needs_revision'``.
    """
    excluded: set[str] = {"Root"}
    if exclude_ancestors_of is not None:
        cur: str | None = exclude_ancestors_of
        seen: set[str] = set()
        while cur is not None and cur not in seen:
            seen.add(cur)
            excluded.add(cur)
            n_obj = snap.nodes.get(cur)
            cur = n_obj.parent_id if n_obj is not None else None

    collapsed: list[str] = []

    def _walk(nid: str) -> None:
        node = snap.nodes.get(nid)
        if node is None or node.is_leaf:
            return
        if nid not in excluded:
            proto_lex = snap.node_proto_lexicons.get(nid)
            if (
                proto_lex is not None
                and proto_lex.status != "needs_revision"
                and bool(proto_lex.proto_forms_by_concept)
            ):
                collapsed.append(nid)
                return
        for child_id in node.children:
            _walk(child_id)

    _walk("Root")
    return tuple(sorted(collapsed))


def _resolve_collapsed_active_forms(
    workspace: FamilyWorkspace,
    collapsed_subclades: Sequence[str],
) -> tuple[list[_ActiveForm], dict[str, str], dict[tuple[str, str], _ActiveForm]]:
    """Replace descendant leaves of each committed subclade with its committed proto-forms."""
    snap = workspace.current_snapshot
    leaf_to_collapsed: dict[str, str] = {}
    for sub_id in collapsed_subclades:
        for leaf in _descendant_leaves(snap.nodes, sub_id):
            leaf_to_collapsed[leaf] = sub_id

    base_forms = _resolve_active_forms(workspace)
    active: list[_ActiveForm] = [
        af for af in base_forms if af.taxon_id not in leaf_to_collapsed
    ]
    proto_forms_by_key: dict[tuple[str, str], _ActiveForm] = {}

    for sub_id in sorted(set(collapsed_subclades)):
        proto_lex = snap.node_proto_lexicons.get(sub_id)
        if proto_lex is None or not proto_lex.proto_forms_by_concept:
            continue
        for concept_id, raw_segs in sorted(proto_lex.proto_forms_by_concept.items()):
            reattached = reattach_standalone_stress_tokens(raw_segs)
            phonetic_pairs: list[tuple[str, bool]] = []
            pending_stress = False
            pending_onset_stress = False
            for seg in reattached:
                if seg in MORPHOLOGICAL_BOUNDARY_TOKENS:
                    if seg == "+":
                        pending_stress = False
                        pending_onset_stress = False
                    continue
                norm_s = _norm_tok(seg)
                if not norm_s:
                    continue
                if norm_s in STRESS_MARKS or all(ch in STRESS_MARKS for ch in norm_s):
                    pending_stress = True
                    continue
                tok_has_stress = pending_stress or has_stress_mark(norm_s)
                pending_stress = False
                cleaned = strip_stress_marks(norm_s).strip()
                if not cleaned:
                    continue
                if _is_vowel(cleaned):
                    is_str = tok_has_stress or pending_onset_stress
                    pending_onset_stress = False
                    phonetic_pairs.append((cleaned, is_str))
                else:
                    if tok_has_stress and not is_tone_token(cleaned):
                        pending_onset_stress = True
                    phonetic_pairs.append((cleaned, False))
            phonetic = tuple(tok for tok, _ in phonetic_pairs)
            if not phonetic:
                continue
            stressed_idx_set = frozenset(
                p_idx for p_idx, (_tok, is_str) in enumerate(phonetic_pairs) if is_str
            )
            proto_af = _ActiveForm(
                form_id=f"proto:{sub_id}:{concept_id}",
                taxon_id=sub_id,
                concept_id=concept_id,
                segments=phonetic,
                candidate_rank=1,
                witness_role=None,
                ambiguous_slots={},
                stressed_indices=stressed_idx_set,
            )
            active.append(proto_af)
            proto_forms_by_key[(sub_id, concept_id)] = proto_af

    return active, leaf_to_collapsed, proto_forms_by_key


def _extract_correspondence_patterns(
    workspace: FamilyWorkspace,
    *,
    collapsed_subclades: Sequence[str] = (),
) -> tuple[list[_CorrespondencePattern], list[_MergerPair]]:
    """Project active non-borrowed overlay-applied forms into P1..Pn patterns & 2-to-1 mergers."""
    snap = workspace.current_snapshot
    if collapsed_subclades:
        active_forms, leaf_to_collapsed, proto_forms_by_key = _resolve_collapsed_active_forms(
            workspace, collapsed_subclades
        )
        all_taxa = tuple(
            sorted(
                (set(workspace.taxa_by_id.keys()) - set(leaf_to_collapsed.keys()))
                | set(collapsed_subclades)
            )
        )
    else:
        active_forms = _resolve_active_forms(workspace)
        leaf_to_collapsed = {}
        proto_forms_by_key = {}
        all_taxa = tuple(sorted(workspace.taxa_by_id.keys()))
    forms_by_id = {f.form_id: f for f in active_forms}

    # Build comparison groups: explicit cognate_clusters first, then per-concept groups.
    # When collapsed subclades are active, assign each collapsed proto-form to AT MOST ONE
    # cognate cluster (the cluster containing the most non-borrowed leaves of that subclade,
    # breaking ties by segment overlap with the proto-form) so a split concept never
    # duplicates the same proto_af across two unrelated cognate clusters.
    best_cluster_for_proto: dict[str, str] = {}
    if leaf_to_collapsed and snap.cognate_clusters:
        proto_cluster_scores: dict[str, tuple[int, float, str]] = {}
        for cg_id, cluster in sorted(snap.cognate_clusters.items()):
            sub_leaf_counts: Counter[tuple[str, str]] = Counter()
            cluster_non_collapsed_segs: list[set[str]] = []
            for fid in cluster.form_ids:
                af = forms_by_id.get(fid)
                if af is not None:
                    cluster_non_collapsed_segs.append(set(af.segments))
                    continue
                raw_form = workspace.forms_by_id.get(fid)
                if raw_form is None:
                    continue
                borrowing = snap.borrowings.get(fid)
                if borrowing is not None and borrowing.status == "borrowed":
                    continue
                sub_id = leaf_to_collapsed.get(raw_form.taxon_id)
                if sub_id is None:
                    continue
                proto_af = proto_forms_by_key.get(
                    (sub_id, cluster.concept_id)
                ) or proto_forms_by_key.get((sub_id, raw_form.concept_id))
                if proto_af is not None:
                    sub_leaf_counts[(proto_af.form_id, sub_id)] += 1
            for (proto_fid, _sub_id), leaf_cnt in sub_leaf_counts.items():
                p_af = forms_by_id.get(proto_fid)
                p_set = set(p_af.segments) if p_af is not None else set()
                overlap = (
                    sum(
                        len(p_set & other) / max(1, len(p_set | other))
                        for other in cluster_non_collapsed_segs
                    )
                    / max(1, len(cluster_non_collapsed_segs))
                    if cluster_non_collapsed_segs and p_set
                    else 0.0
                )
                prev_best = proto_cluster_scores.get(proto_fid)
                if (
                    prev_best is None
                    or leaf_cnt > prev_best[0]
                    or (leaf_cnt == prev_best[0] and overlap > prev_best[1] + 1e-12)
                ):
                    proto_cluster_scores[proto_fid] = (leaf_cnt, overlap, cg_id)
        best_cluster_for_proto = {
            proto_fid: cg_id for proto_fid, (_cnt, _ov, cg_id) in proto_cluster_scores.items()
        }

    groups: list[tuple[str, str, list[_ActiveForm]]] = []
    assigned_form_ids: set[str] = set()

    for cg_id, cluster in sorted(snap.cognate_clusters.items()):
        by_taxon: dict[str, list[_ActiveForm]] = defaultdict(list)
        for fid in cluster.form_ids:
            af = forms_by_id.get(fid)
            if af is not None:
                by_taxon[af.taxon_id].append(af)
                assigned_form_ids.add(fid)
            elif leaf_to_collapsed:
                raw_form = workspace.forms_by_id.get(fid)
                if raw_form is None:
                    continue
                borrowing = snap.borrowings.get(fid)
                if borrowing is not None and borrowing.status == "borrowed":
                    continue
                sub_id = leaf_to_collapsed.get(raw_form.taxon_id)
                if sub_id is None or sub_id in by_taxon:
                    continue
                proto_af = proto_forms_by_key.get(
                    (sub_id, cluster.concept_id)
                ) or proto_forms_by_key.get((sub_id, raw_form.concept_id))
                if (
                    proto_af is not None
                    and proto_af.form_id not in assigned_form_ids
                    and best_cluster_for_proto.get(proto_af.form_id) == cg_id
                ):
                    by_taxon[sub_id].append(proto_af)
                    assigned_form_ids.add(proto_af.form_id)
        if len(by_taxon) < 2:
            continue
        all_group_candidates = [f for flist in by_taxon.values() for f in flist]
        picked = [
            _pick_representative_form(
                flist, [o for o in all_group_candidates if o.taxon_id != tid]
            )
            for tid, flist in sorted(by_taxon.items())
        ]
        groups.append((cg_id, cluster.concept_id, picked))

    remaining_by_concept: dict[str, dict[str, list[_ActiveForm]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for af in active_forms:
        if af.form_id in assigned_form_ids:
            continue
        remaining_by_concept[af.concept_id][af.taxon_id].append(af)

    for concept_id, by_taxon in sorted(remaining_by_concept.items()):
        if len(by_taxon) < 2:
            continue
        all_concept_candidates = [f for flist in by_taxon.values() for f in flist]
        picked = [
            _pick_representative_form(
                flist, [o for o in all_concept_candidates if o.taxon_id != tid]
            )
            for tid, flist in sorted(by_taxon.items())
        ]
        groups.append((f"concept:{concept_id}", concept_id, picked))

    assert "#" not in MORPHOLOGICAL_BOUNDARY_TOKENS
    aligner = LingPyAligner()
    columns_by_key: dict[tuple[tuple[str, str | None], ...], list[_ColumnWitness]] = defaultdict(list)

    def _syllable_onset_voicing(row: Sequence[str | None], col_idx: int) -> str:
        """Classify syllable onset obstruent voicing for the syllable anchored at ``col_idx``."""
        tok = row[col_idx]
        if tok is None:
            return "other"
        nuc_c: int | None = None
        if _is_vowel(tok):
            nuc_c = col_idx
        else:
            for j in range(col_idx - 1, -1, -1):
                cand = row[j]
                if cand is None or cand in MORPHOLOGICAL_BOUNDARY_TOKENS:
                    continue
                if is_tone_token(cand):
                    # Hit previous syllable's tone before finding a vowel -> no nucleus
                    break
                if _is_vowel(cand):
                    nuc_c = j
                    break
        if nuc_c is None:
            return "other"
        # Walk leftward from nucleus across optional medial glides/liquids to the onset obstruent.
        for j in range(nuc_c - 1, -1, -1):
            cand = row[j]
            if cand is None or cand in MORPHOLOGICAL_BOUNDARY_TOKENS:
                continue
            if _is_vowel(cand) or is_tone_token(cand):
                break
            if segment_matches_builtin_class(cand, "VOICED_OBSTRUENT"):
                return "vd_obs"
            if segment_matches_builtin_class(cand, "VOICELESS_OBSTRUENT"):
                return "vl_obs"
            # Continue past medial glides/liquids (e.g. b w o ²¹ -> b); stop at other consonants
            if not (
                segment_matches_builtin_class(cand, "GLIDE")
                or segment_matches_builtin_class(cand, "LIQUID")
            ):
                break
        return "other"

    for group_id, concept_id, group_forms in groups:
        aligned = _align_group_rows(group_forms, aligner)
        if len(aligned) < 2:
            continue
        forms_by_tid = {f.taxon_id: f for f in group_forms}
        # Map aligned column index -> original phonetic segment index and vowel syllable position
        col_to_seg_idx: dict[str, list[int | None]] = {}
        col_to_vpos: dict[str, dict[int, tuple[int, int]]] = {}
        for tid, row in aligned.items():
            seg_cursor = 0
            mapping: list[int | None] = []
            vowel_cols: list[int] = []
            for c_i, cell in enumerate(row):
                if cell is None:
                    mapping.append(None)
                else:
                    mapping.append(seg_cursor)
                    seg_cursor += 1
                    if _is_vowel(cell):
                        vowel_cols.append(c_i)
            col_to_seg_idx[tid] = mapping
            n_v = len(vowel_cols)
            col_to_vpos[tid] = {c_i: (vp, n_v) for vp, c_i in enumerate(vowel_cols)}

        width = len(next(iter(aligned.values())))
        for col_idx in range(width):
            reflexes: dict[str, str | None] = {}
            ambig_opts_by_tid: dict[str, tuple[str, ...]] = {}
            left_ctx: dict[str, str] = {}
            right_ctx: dict[str, str] = {}
            prev_v_ctx: dict[str, str | None] = {}
            stressed_ctx: dict[str, bool] = {}
            vpos_ctx: dict[str, tuple[int, int]] = {}
            onset_v_ctx: dict[str, str] = {}
            for tid in sorted(aligned.keys()):
                row = aligned[tid]
                tok = row[col_idx]
                reflexes[tid] = tok
                seg_pos = col_to_seg_idx[tid][col_idx]
                af = forms_by_tid.get(tid)
                if af is not None and seg_pos is not None and seg_pos in af.ambiguous_slots:
                    ambig_opts_by_tid[tid] = af.ambiguous_slots[seg_pos]
                stressed_ctx[tid] = bool(
                    af is not None and seg_pos is not None and seg_pos in af.stressed_indices
                )
                if col_idx in col_to_vpos[tid]:
                    vpos_ctx[tid] = col_to_vpos[tid][col_idx]
                if tok is not None and (is_tone_token(tok) or _is_vowel(tok)):
                    onset_v_ctx[tid] = _syllable_onset_voicing(row, col_idx)
                # Find nearest non-gap left and right neighbor and preceding stem vowel,
                # skipping standalone tone tokens and morphological boundaries (never '#').
                left_tok = "#"
                prev_v: str | None = None
                for j in range(col_idx - 1, -1, -1):
                    cand = row[j]
                    if (
                        cand is None
                        or is_tone_token(cand)
                        or cand in MORPHOLOGICAL_BOUNDARY_TOKENS
                    ):
                        continue
                    if left_tok == "#":
                        left_tok = cand
                    if prev_v is None and _is_vowel(cand):
                        prev_v = cand
                        break
                right_tok = "#"
                for j in range(col_idx + 1, width):
                    cand = row[j]
                    if (
                        cand is None
                        or is_tone_token(cand)
                        or cand in MORPHOLOGICAL_BOUNDARY_TOKENS
                    ):
                        continue
                    right_tok = cand
                    break
                left_ctx[tid] = left_tok
                right_ctx[tid] = right_tok
                prev_v_ctx[tid] = prev_v
            # Skip all-gap columns
            if all(v is None for v in reflexes.values()):
                continue
            # Treat ambiguous_slots on llm_reconstructed forms as compatible with any
            # unambiguous sister segment listed in its merger options (prevents false
            # 4-gamete conflicts before sister-clade disambiguation!).
            if ambig_opts_by_tid:
                unambig_sister_vals = {
                    tok
                    for tid, tok in reflexes.items()
                    if tok is not None and tid not in ambig_opts_by_tid
                }
                if len(unambig_sister_vals) == 1:
                    sister_tok = next(iter(unambig_sister_vals))
                    for tid, opts in ambig_opts_by_tid.items():
                        if sister_tok in opts:
                            reflexes[tid] = sister_tok
            key = tuple((tid, reflexes.get(tid)) for tid in all_taxa if tid in reflexes)
            columns_by_key[key].append(
                _ColumnWitness(
                    group_id=group_id,
                    concept_id=concept_id,
                    column_index=col_idx,
                    reflexes=reflexes,
                    left_context=left_ctx,
                    right_context=right_ctx,
                    prev_vowel=prev_v_ctx,
                    is_stressed=stressed_ctx,
                    vowel_pos=vpos_ctx,
                    onset_voicing=onset_v_ctx,
                )
            )

    # Sort deterministically by (-independent_etyma_support, key) and assign compact P1..Pn IDs
    raw_items: list[tuple[int, tuple[tuple[str, str | None], ...], list[_ColumnWitness]]] = []
    for key, witnesses in columns_by_key.items():
        support = len({w.group_id for w in witnesses})
        raw_items.append((support, key, witnesses))
    raw_items.sort(
        key=lambda item: (
            -item[0],
            tuple((tid, "" if tok is None else tok) for tid, tok in item[1]),
        )
    )

    patterns: list[_CorrespondencePattern] = []
    for idx, (support, key, witnesses) in enumerate(raw_items, start=1):
        reflexes = dict(key)
        n_w = max(1, len(witnesses))
        front_hits = 0
        final_hits = 0
        intervoc_hits = 0
        stressed_hits = 0
        right_counts: Counter[str] = Counter()
        left_counts: Counter[str] = Counter()
        for w in witnesses:
            # Evaluate context across attested taxa in this witness
            r_vals = [v for v in w.right_context.values() if v]
            l_vals = [v for v in w.left_context.values() if v]
            if r_vals and (sum(1 for v in r_vals if _is_front_vowel(v)) / len(r_vals)) >= 0.5:
                front_hits += 1
            if r_vals and (sum(1 for v in r_vals if v == "#") / len(r_vals)) >= 0.5:
                final_hits += 1
            if (
                r_vals
                and l_vals
                and (sum(1 for v in l_vals if _is_vowel(v)) / len(l_vals)) >= 0.5
                and (sum(1 for v in r_vals if _is_vowel(v)) / len(r_vals)) >= 0.5
            ):
                intervoc_hits += 1
            if any(w.is_stressed.values()):
                stressed_hits += 1
            for v in set(r_vals):
                right_counts[v] += 1
            for v in set(l_vals):
                left_counts[v] += 1

        right_front_ratio = front_hits / n_w
        word_final_ratio = final_hits / n_w
        intervocalic_ratio = intervoc_hits / n_w
        stressed_ratio = stressed_hits / n_w

        # Determine dominant environment label & homoplasy-prone specificity weight
        # driven by phonology.naturalness.rule_specificity_weight().
        from cognate_reconstruction.phonology.naturalness import rule_specificity_weight

        distinct_non_null = {v for v in reflexes.values() if v is not None}
        has_gap = any(v is None for v in reflexes.values())
        dominant_context = "unconditioned"
        is_homoplasy_prone = False
        homoplasy_reason: str | None = None
        specificity = 6.0

        is_pure_vowel_length_pair = (
            len(distinct_non_null) >= 2
            and all(_is_vowel(v) for v in distinct_non_null)
            and len({_strip_length_mark(v) for v in distinct_non_null}) == 1
            and any(("ː" in v or "ˑ" in v) for v in distinct_non_null)
            and any(("ː" not in v and "ˑ" not in v) for v in distinct_non_null)
        )

        if len(distinct_non_null) <= 1 and not has_gap:
            specificity = 0.0  # invariant retention
        elif right_front_ratio >= 0.70 and (distinct_non_null & _PALATALS) and (
            distinct_non_null & (_VELARS_UVULARS | {"t", "d", "s", "z"})
        ):
            dominant_context = "_ {i, e} (front vowel)"
            is_homoplasy_prone = True
            homoplasy_reason = "Common conditioned palatalization before front vowel (high parallel-drift risk)."
            specificity = rule_specificity_weight(conditioned_env="_ {i, e}")
        elif intervocalic_ratio >= 0.70 and (distinct_non_null & _VOICELESS_OBSTRUENTS) and (
            distinct_non_null & _VOICED_OBSTRUENTS
        ):
            dominant_context = "V _ V (intervocalic)"
            is_homoplasy_prone = True
            homoplasy_reason = "Common intervocalic voicing/lenition (moderate parallel-drift risk)."
            specificity = rule_specificity_weight(conditioned_env="V _ V")
        elif word_final_ratio >= 0.70 and has_gap and all(_is_vowel(v) for v in distinct_non_null):
            dominant_context = "_ # (word-final)"
            is_homoplasy_prone = True
            homoplasy_reason = "Common word-final vowel apocope (prone to independent drift)."
            specificity = rule_specificity_weight(
                operation="delete", conditioned_env="_ #"
            )
        elif word_final_ratio >= 0.70 and (distinct_non_null & _VOICELESS_OBSTRUENTS) and (
            distinct_non_null & _VOICED_OBSTRUENTS
        ):
            dominant_context = "_ # (word-final)"
            is_homoplasy_prone = True
            homoplasy_reason = "Common word-final obstruent devoicing (prone to independent drift)."
            specificity = rule_specificity_weight(conditioned_env="_ #")
        elif stressed_ratio >= 0.70 and is_pure_vowel_length_pair:
            dominant_context = "@stressed (stressed vowel)"
            is_homoplasy_prone = True
            homoplasy_reason = "Common stressed vowel lengthening (V / Vː; prone to independent drift)."
            specificity = 2.6
        else:
            # Check context diversity: truly unconditioned shifts appear across multiple right/left tokens
            if len(right_counts) >= 2 or len(left_counts) >= 2:
                dominant_context = "unconditioned (multi-context)"
                specificity = rule_specificity_weight(multi_context=True)
            else:
                top_r = right_counts.most_common(1)[0][0] if right_counts else "_"
                dominant_context = f"_ {top_r}"
                specificity = 5.0

        example_concepts = tuple(dict.fromkeys(w.concept_id for w in witnesses))[:5]
        patterns.append(
            _CorrespondencePattern(
                pattern_id=format_pattern_id(idx),
                reflexes=reflexes,
                support=support,
                example_concepts=example_concepts,
                witnesses=tuple(witnesses),
                right_front_ratio=round(right_front_ratio, 3),
                word_final_ratio=round(word_final_ratio, 3),
                intervocalic_ratio=round(intervocalic_ratio, 3),
                dominant_context=dominant_context,
                is_conditioned_homoplasy_prone=is_homoplasy_prone,
                homoplasy_reason=homoplasy_reason,
                specificity_bits=specificity,
                base_specificity_bits=specificity,
            )
        )

    # Detect irreversible 2-to-1 merger pairs across non-complementary patterns.
    # Restrict the 8.2-bit merger boost strictly to multi-taxon mergers (>=2 merged AND >=2 distinguishing
    # with positive support >= 2 on both patterns), and store directional polarity metadata so
    # synapomorphy scoring awards 8.2 bits ONLY on the derived merged side while discounting the
    # contrast-retaining (symplesiomorphy) side to 0.40 * base_specificity_bits.
    mergers = _detect_merger_pairs(patterns)
    unconditioned_mergers = [
        m
        for m in mergers
        if not m.is_conditioned_split
        and len(m.merged_taxa) >= 2
        and len(m.distinguishing_taxa) >= 2
        and m.support_a >= 2
        and m.support_b >= 2
    ]
    mergers_by_pid: dict[str, list[_MergerPair]] = defaultdict(list)
    for m in unconditioned_mergers:
        mergers_by_pid[m.pattern_a_id].append(m)
        mergers_by_pid[m.pattern_b_id].append(m)
    from cognate_reconstruction.phonology.naturalness import rule_specificity_weight as _rsw

    merger_bits = _rsw(is_merger=True)
    for pat in patterns:
        pat_mergers = mergers_by_pid.get(pat.pattern_id)
        if (
            pat_mergers
            and not pat.is_conditioned_homoplasy_prone
            and len({v for v in pat.reflexes.values() if v is not None}) >= 2
        ):
            pat.is_merger_participant = True
            pat.specificity_bits = max(pat.base_specificity_bits, merger_bits)
            pat.unconditioned_merger_polarities = tuple(
                dict.fromkeys(
                    (m.merged_reflex, m.merged_taxa, m.distinguishing_taxa)
                    for m in pat_mergers
                )
            )

    return patterns, mergers


def _coarse_env_class(tok: str) -> str:
    if tok == "#":
        return "#"
    if _is_vowel(tok):
        return "V"
    return "C"


def _env_distribution_tvd(c1: Counter[str], c2: Counter[str]) -> tuple[float, float, int]:
    """Return ``(total_variation_distance, max_class_purity, total_n)`` between two env histograms."""
    n1 = sum(c1.values())
    n2 = sum(c2.values())
    if n1 < 2 or n2 < 2:
        return (0.0, 0.0, n1 + n2)
    keys = set(c1) | set(c2)
    tvd = 0.5 * sum(abs((c1[k] / float(n1)) - (c2[k] / float(n2))) for k in keys)
    max_purity = max(max(c1.values()) / float(n1), max(c2.values()) / float(n2))
    return (tvd, max_purity, n1 + n2)


def _log_comb(n: int, k: int) -> float:
    if k < 0 or k > n:
        return float("-inf")
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def _fisher_exact_2x2_two_sided(a: int, b: int, c: int, d: int) -> float:
    """Exact two-sided Fisher hypergeometric p-value for a 2x2 table ``[[a, b], [c, d]]``."""
    r1 = a + b
    r2 = c + d
    c1 = a + c
    n = r1 + r2
    if r1 <= 0 or r2 <= 0 or c1 <= 0 or (b + d) <= 0:
        return 1.0
    denom = _log_comb(n, c1)
    lo = max(0, c1 - r2)
    hi = min(r1, c1)
    log_p_obs = _log_comb(r1, a) + _log_comb(r2, c1 - a) - denom
    p_obs = math.exp(log_p_obs)
    tol = p_obs * (1.0 + 1e-12)
    p_total = 0.0
    for k in range(lo, hi + 1):
        pk = math.exp(_log_comb(r1, k) + _log_comb(r2, c1 - k) - denom)
        if pk <= tol:
            p_total += pk
    return min(1.0, p_total)


def _assess_merger_conditioning(
    pa: _CorrespondencePattern,
    pb: _CorrespondencePattern,
    *,
    merged_taxa: frozenset[str],
    distinguishing_taxa: frozenset[str],
    merged_reflex: str,
    all_patterns: Sequence[_CorrespondencePattern],
) -> tuple[float, str | None, float, bool]:
    """Test whether reflexes ``{ra, rb}`` in ``distinguishing_taxa`` are environmentally conditioned.

    Uses exact 2x2 Fisher tests across phonological views (coarse flanking class,
    front vowel adjacency, low vowel adjacency, intervocalic, nasal consonant adjacency
    ``$NASAL``, plus syllable/stress views for vowels and onset-voicing views for tones)
    with Bonferroni correction across all binary environment splits, requiring:
    1. Minimum per-reflex support ``n1 >= 3`` and ``n2 >= 3``;
    2. Bonferroni-corrected significance ``p_bonf < 0.02``;
    3. Merged-taxa environment check: ``merged_reflex`` in ``merged_taxa`` must
       occur both inside and outside the conditioning environment explaining the
       split in ``distinguishing_taxa``.

    Returns ``(best_tvd, best_view, best_p_bonf, is_conditioned_split)``.
    """
    pair_by_taxon: dict[str, tuple[str, str]] = {}
    for tid in distinguishing_taxa:
        ra_t = pa.reflexes.get(tid)
        rb_t = pb.reflexes.get(tid)
        if ra_t is not None and rb_t is not None and ra_t != rb_t:
            pair_by_taxon[tid] = (ra_t, rb_t)
    if not pair_by_taxon:
        return (0.0, None, 1.0, False)

    is_vowel_pair = _is_vowel(merged_reflex) or any(
        _is_vowel(r) for pair in pair_by_taxon.values() for r in pair
    )
    is_tone_pair = is_tone_token(merged_reflex) or any(
        is_tone_token(r) for pair in pair_by_taxon.values() for r in pair
    )

    view_splits_list: list[tuple[str, tuple[str, ...]]] = [
        ("right_coarse", ("C", "V", "#")),
        ("left_coarse", ("C", "V", "#")),
        ("right_front", ("V_front",)),
        ("left_front", ("V_front",)),
        ("right_low", ("V_low",)),
        ("left_low", ("V_low",)),
        ("intervocalic", ("V_V",)),
        ("left_nasal", ("N",)),
        ("right_nasal", ("N",)),
    ]
    if is_vowel_pair:
        view_splits_list.extend(
            (
                ("initial_syllable", ("init",)),
                ("final_syllable", ("final",)),
                ("penultimate_syllable", ("penult",)),
                ("stressed_vowel", ("stressed",)),
            )
        )
    if is_tone_pair:
        # Test both taxon-local and cross-taxon column onset voicing so post-registrogenesis
        # stop devoicing in the splitting clade does not mask ancestral voicing retained in sisters;
        # both views are counted in Bonferroni M (doubling the onset_voicing hypothesis budget).
        view_splits_list.extend(
            (
                ("onset_voicing", ("vl_obs", "vd_obs")),
                ("onset_voicing_column", ("vl_obs", "vd_obs")),
            )
        )
    view_splits = tuple(view_splits_list)
    view_names = tuple(v for v, _ in view_splits)
    num_bonferroni_tests = sum(len(cats) for _, cats in view_splits)

    views_a: dict[str, Counter[str]] = {v: Counter() for v in view_names}
    views_b: dict[str, Counter[str]] = {v: Counter() for v in view_names}
    views_merged: dict[str, Counter[str]] = {v: Counter() for v in view_names}
    # Witness-level outgroup (merged_taxa) environment counters for P1 vs P2,
    # guarding against secondary splits whose conditioning trigger was later lost in C
    # but preserved in outgroup O (deduplicated per (group_id, column_index) to prevent
    # pseudo-replication across multiple outgroup taxa).
    views_out_a: dict[str, Counter[str]] = {v: Counter() for v in view_names}
    views_out_b: dict[str, Counter[str]] = {v: Counter() for v in view_names}
    seen_dist_occ: set[tuple[str, int, str]] = set()
    seen_merged_occ: set[tuple[str, int, str]] = set()
    seen_out_witness_a: set[tuple[str, int]] = set()
    seen_out_witness_b: set[tuple[str, int]] = set()

    def _column_onset_voicing(w: _ColumnWitness) -> str:
        vals = set(w.onset_voicing.values())
        if "vd_obs" in vals:
            return "vd_obs"
        if "vl_obs" in vals:
            return "vl_obs"
        return "other"

    def _extract_env_labels(w: _ColumnWitness, tid: str) -> dict[str, str]:
        ltok = w.left_context.get(tid, "#")
        rtok = w.right_context.get(tid, "#")
        labels: dict[str, str] = {
            "right_coarse": _coarse_env_class(rtok),
            "left_coarse": _coarse_env_class(ltok),
            "right_front": "V_front" if _is_front_vowel(rtok) else "other",
            "left_front": "V_front" if _is_front_vowel(ltok) else "other",
            "right_low": "V_low" if _is_low_vowel(rtok) else "other",
            "left_low": "V_low" if _is_low_vowel(ltok) else "other",
            "intervocalic": "V_V" if (_is_vowel(ltok) and _is_vowel(rtok)) else "other",
            "left_nasal": "N" if _is_nasal_consonant(ltok) else "other",
            "right_nasal": "N" if _is_nasal_consonant(rtok) else "other",
        }
        if is_vowel_pair:
            vpos_info = w.vowel_pos.get(tid)
            if vpos_info is not None:
                vp, nv = vpos_info
                labels["initial_syllable"] = "init" if vp == 0 else "other"
                labels["final_syllable"] = "final" if vp == nv - 1 else "other"
                labels["penultimate_syllable"] = (
                    "penult" if (nv >= 2 and vp == nv - 2) else "other"
                )
            else:
                labels["initial_syllable"] = "other"
                labels["final_syllable"] = "other"
                labels["penultimate_syllable"] = "other"
            labels["stressed_vowel"] = (
                "stressed" if w.is_stressed.get(tid, False) else "unstressed"
            )
        if is_tone_pair:
            labels["onset_voicing"] = w.onset_voicing.get(tid, "other")
            labels["onset_voicing_column"] = _column_onset_voicing(w)
        return labels

    def _record_env(dst: dict[str, Counter[str]], w: _ColumnWitness, tid: str) -> None:
        for vname, lbl in _extract_env_labels(w, tid).items():
            dst[vname][lbl] += 1

    def _record_env_witness_majority(
        dst: dict[str, Counter[str]],
        w: _ColumnWitness,
        tids: Sequence[str],
    ) -> None:
        per_view: dict[str, Counter[str]] = {v: Counter() for v in view_names}
        for tid in tids:
            for vname, lbl in _extract_env_labels(w, tid).items():
                per_view[vname][lbl] += 1
        for vname, cnts in per_view.items():
            if cnts:
                top_lbl = max(cnts.items(), key=lambda kv: (kv[1], kv[0]))[0]
                dst[vname][top_lbl] += 1

    for pat in all_patterns:
        # Pool all compatible witnesses where merged_taxa attest merged_reflex without
        # contradiction, OR (for partial-coverage sets where none of merged_taxa are
        # attested) at least one non-distinguishing taxon attests merged_reflex without
        # conflict. This preserves full lexical support across partial cognate coverage
        # without being blocked by an uninvolved extra taxon's private shift.
        other_taxa = set(pat.reflexes.keys()) - distinguishing_taxa
        if not other_taxa:
            continue
        merged_present = [t for t in merged_taxa if pat.reflexes.get(t) is not None]
        if merged_present:
            if not all(pat.reflexes.get(t) == merged_reflex for t in merged_present):
                continue
        else:
            if not (
                any(pat.reflexes.get(t) == merged_reflex for t in other_taxa)
                and all(pat.reflexes.get(t) in {merged_reflex, None} for t in other_taxa)
            ):
                continue
        for w in pat.witnesses:
            has_dist_pair = False
            witness_has_a = False
            witness_has_b = False
            for tid, (ra_t, rb_t) in pair_by_taxon.items():
                val = w.reflexes.get(tid)
                if val not in {ra_t, rb_t}:
                    continue
                has_dist_pair = True
                if val == ra_t:
                    witness_has_a = True
                else:
                    witness_has_b = True
                occ = (w.group_id, w.column_index, tid)
                if occ in seen_dist_occ:
                    continue
                seen_dist_occ.add(occ)
                _record_env(views_a if val == ra_t else views_b, w, tid)
            if has_dist_pair:
                present_mts: list[str] = []
                for mt in sorted(merged_taxa):
                    if w.reflexes.get(mt) != merged_reflex:
                        continue
                    present_mts.append(mt)
                    m_occ = (w.group_id, w.column_index, mt)
                    if m_occ in seen_merged_occ:
                        continue
                    seen_merged_occ.add(m_occ)
                    _record_env(views_merged, w, mt)
                if present_mts and (witness_has_a ^ witness_has_b):
                    wkey = (w.group_id, w.column_index)
                    if witness_has_a and wkey not in seen_out_witness_a:
                        seen_out_witness_a.add(wkey)
                        _record_env_witness_majority(views_out_a, w, present_mts)
                    elif witness_has_b and wkey not in seen_out_witness_b:
                        seen_out_witness_b.add(wkey)
                        _record_env_witness_majority(views_out_b, w, present_mts)

    # Require minimum per-reflex support n1 >= 3 and n2 >= 3 so tiny samples (2+2, 5+1) never fire.
    n1 = sum(views_a["right_coarse"].values())
    n2 = sum(views_b["right_coarse"].values())
    if n1 < 3 or n2 < 3:
        return (0.0, None, 1.0, False)

    best_p_bonf = 1.0
    best_tvd = 0.0
    best_view: str | None = None
    best_verified_in_merged = False

    # Also track raw maximum TVD across views for diagnostic reporting even when non-significant.
    raw_max_tvd = 0.0
    raw_max_view: str | None = None

    for vname, cats in view_splits:
        ca = views_a[vname]
        cb = views_b[vname]
        cm = views_merged[vname]
        m_total = sum(cm.values())
        for cat in cats:
            a_in = ca.get(cat, 0)
            a_out = n1 - a_in
            b_in = cb.get(cat, 0)
            b_out = n2 - b_in
            tvd = abs((a_in / float(n1)) - (b_in / float(n2)))
            if tvd > raw_max_tvd:
                raw_max_tvd = tvd
                raw_max_view = vname
            # Merged-taxa environment check: merged_reflex in merged_taxa must occur both
            # inside and outside the conditioning environment `cat`!
            # Exception for stressed_vowel when merged_taxa carry zero stress marks (untranscribed
            # stress in merged sisters): allow distinguishing-taxon stress conditioning directly.
            m_in = cm.get(cat, 0)
            m_out = m_total - m_in
            if m_total > 0:
                if vname == "stressed_vowel" and cm.get("stressed", 0) == 0:
                    pass
                elif m_in < 1 or m_out < 1:
                    continue
            p_raw = _fisher_exact_2x2_two_sided(a_in, a_out, b_in, b_out)
            p_bonf = min(1.0, p_raw * float(num_bonferroni_tests))
            if (p_bonf < best_p_bonf) or (
                abs(p_bonf - best_p_bonf) <= 1e-12 and tvd > best_tvd
            ):
                best_p_bonf = p_bonf
                best_tvd = tvd
                best_view = vname
                best_verified_in_merged = m_total > 0

    is_conditioned = best_verified_in_merged and best_p_bonf < 0.02 and best_tvd >= 0.65
    if not is_conditioned:
        # Secondary-split safeguard: check whether outgroup (merged_taxa) witness-level
        # environments significantly separate P1 vs P2 (e.g. umlaut or palatalization whose
        # conditioning trigger was later lost in distinguishing_taxa but preserved in O).
        # Uses Bonferroni alpha=0.05 at the deduplicated cognate-set witness level (requiring
        # tvd >= 0.75 and e.g. >= 6 vs 6 clean witnesses with 0 pseudo-replication across taxa).
        n1_out = sum(views_out_a["right_coarse"].values())
        n2_out = sum(views_out_b["right_coarse"].values())
        if n1_out >= 3 and n2_out >= 3:
            out_best_p = 1.0
            out_best_tvd = 0.0
            out_best_view: str | None = None
            for vname, cats in view_splits:
                ca_o = views_out_a[vname]
                cb_o = views_out_b[vname]
                for cat in cats:
                    a_in = ca_o.get(cat, 0)
                    a_out = n1_out - a_in
                    b_in = cb_o.get(cat, 0)
                    b_out = n2_out - b_in
                    if (a_in + b_in) < 1 or (a_out + b_out) < 1:
                        continue
                    tvd_o = abs((a_in / float(n1_out)) - (b_in / float(n2_out)))
                    p_raw_o = _fisher_exact_2x2_two_sided(a_in, a_out, b_in, b_out)
                    p_bonf_o = min(1.0, p_raw_o * float(num_bonferroni_tests))
                    if (p_bonf_o < out_best_p) or (
                        abs(p_bonf_o - out_best_p) <= 1e-12 and tvd_o > out_best_tvd
                    ):
                        out_best_p = p_bonf_o
                        out_best_tvd = tvd_o
                        out_best_view = vname
            if out_best_p < 0.05 and out_best_tvd >= 0.75:
                return (
                    round(out_best_tvd, 4),
                    f"outgroup:{out_best_view}",
                    round(out_best_p, 6),
                    True,
                )

    if not best_verified_in_merged:
        return (round(raw_max_tvd, 4), raw_max_view, 1.0, False)

    report_tvd = best_tvd if best_p_bonf < 0.02 else raw_max_tvd
    report_view = best_view if best_p_bonf < 0.02 else raw_max_view
    return (round(report_tvd, 4), report_view, round(best_p_bonf, 6), is_conditioned)


def _pattern_context_signature(pat: _CorrespondencePattern) -> set[tuple[str, str]]:
    """Coarse phonological environment signature (left_class, right_class) for non-complementarity checks."""
    sig: set[tuple[str, str]] = set()
    for w in pat.witnesses:
        for tid, rtok in w.right_context.items():
            if w.reflexes.get(tid) is None:
                continue
            ltok = w.left_context.get(tid, "#")
            l_cls = "#" if ltok == "#" else ("V" if _is_vowel(ltok) else "C")
            r_cls = "#" if rtok == "#" else ("V_front" if _is_front_vowel(rtok) else ("V_other" if _is_vowel(rtok) else "C"))
            sig.add((l_cls, r_cls))
    return sig


def _detect_merger_pairs(patterns: Sequence[_CorrespondencePattern]) -> list[_MergerPair]:
    """Identify non-complementary 2-to-1 merger pairs (merged on M, distinct on D)."""
    mergers: list[_MergerPair] = []
    seen_keys: set[tuple[frozenset[str], frozenset[str], str, frozenset[str]]] = set()

    eligible = [
        p
        for p in patterns
        if p.support >= 2
        and (
            not p.is_conditioned_homoplasy_prone
            or p.dominant_context == "@stressed (stressed vowel)"
        )
        and sum(1 for v in p.reflexes.values() if v is not None) >= 2
    ]
    ctx_sigs = {p.pattern_id: _pattern_context_signature(p) for p in eligible}
    has_gap_by_pid = {
        p.pattern_id: any(v is None for v in p.reflexes.values()) for p in eligible
    }

    for i, pa in enumerate(eligible):
        for pb in eligible[i + 1 :]:
            common_taxa = {
                tid
                for tid in (set(pa.reflexes.keys()) & set(pb.reflexes.keys()))
                if pa.reflexes[tid] is not None and pb.reflexes[tid] is not None
            }
            min_common = (
                3 if (has_gap_by_pid[pa.pattern_id] or has_gap_by_pid[pb.pattern_id]) else 2
            )
            if len(common_taxa) < min_common:
                continue
            # Non-complementarity check: environments must overlap (not conditioned allophones!)
            shared_ctx = ctx_sigs[pa.pattern_id] & ctx_sigs[pb.pattern_id]
            if not shared_ctx:
                continue

            # Partition common_taxa into taxa where pa == pb (merged) vs pa != pb (distinguished)
            merged_by_val: dict[str, set[str]] = defaultdict(set)
            raw_distinguished: dict[str, tuple[str, str]] = {}
            distinguished_pairs: Counter[tuple[str, str]] = Counter()
            for tid in sorted(common_taxa):
                ra = pa.reflexes[tid]
                rb = pb.reflexes[tid]
                if ra is None or rb is None:
                    continue
                if ra == rb:
                    merged_by_val[ra].add(tid)
                else:
                    raw_distinguished[tid] = (ra, rb)
                    distinguished_pairs[(ra, rb)] += 1

            if not merged_by_val or not raw_distinguished:
                continue

            # Pick dominant merged reflex value
            merged_reflex, merged_taxa = max(
                merged_by_val.items(), key=lambda kv: (len(kv[1]), kv[0])
            )
            if not merged_taxa:
                continue

            # Pick dominant contrast (d_ra, d_rb) deterministically. When a single
            # asymmetric reflex pair (d_ra, d_rb) is genuinely shared by >= 2 taxa and
            # its polarity strictly outnumbers the swapped polarity, exclude ONLY the
            # minority swapped-polarity taxa (e.g. a single taxon with ('t', 'r') inside
            # a 3-taxon ('tɬ', 't') -> 't' contrast), while preserving (False, False)
            # shifted-reflex outgroups that keep the contrast and leaving 1-each
            # scattered pairs untouched.
            (d_ra, d_rb), dom_pair_count = min(
                distinguished_pairs.items(), key=lambda kv: (-kv[1], kv[0])
            )
            polarity_counts: Counter[tuple[bool, bool]] = Counter(
                (ra == merged_reflex, rb == merged_reflex)
                for ra, rb in raw_distinguished.values()
            )
            dom_polarity = (d_ra == merged_reflex, d_rb == merged_reflex)
            swapped_polarity = (not dom_polarity[0], not dom_polarity[1])
            if (
                dom_pair_count >= 2
                and dom_polarity[0] != dom_polarity[1]
                and polarity_counts[dom_polarity] > polarity_counts.get(swapped_polarity, 0)
                and polarity_counts.get(swapped_polarity, 0) > 0
            ):
                distinguished_taxa = {
                    tid
                    for tid, (ra, rb) in raw_distinguished.items()
                    if (ra == merged_reflex, rb == merged_reflex) != swapped_polarity
                }
            else:
                distinguished_taxa = set(raw_distinguished.keys())
            if not distinguished_taxa:
                continue
            # Confirm it is a true 2-to-1 merger (at least one of d_ra, d_rb or both map onto merged_reflex)
            dedup_key = (
                frozenset(merged_taxa),
                frozenset(distinguished_taxa),
                merged_reflex,
                frozenset({d_ra, d_rb}),
            )
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)
            cond_tvd, cond_view, cond_p, is_cond_split = _assess_merger_conditioning(
                pa,
                pb,
                merged_taxa=frozenset(merged_taxa),
                distinguishing_taxa=frozenset(distinguished_taxa),
                merged_reflex=merged_reflex,
                all_patterns=patterns,
            )
            mergers.append(
                _MergerPair(
                    pattern_a_id=pa.pattern_id,
                    pattern_b_id=pb.pattern_id,
                    merged_taxa=frozenset(merged_taxa),
                    distinguishing_taxa=frozenset(distinguished_taxa),
                    merged_reflex=merged_reflex,
                    distinguished_reflexes=(d_ra, d_rb),
                    support_a=pa.support,
                    support_b=pb.support,
                    shared_contexts=tuple(sorted(f"{l}_{r}" for l, r in shared_ctx))[:4],
                    conditioning_separation=cond_tvd,
                    conditioning_view=cond_view,
                    conditioning_p_value=cond_p,
                    is_conditioned_split=is_cond_split,
                )
            )

    # Fold subsumed partial-coverage merger fragments sharing (merged_reflex, distinguished_reflexes)
    # whose merged_taxa and distinguishing_taxa are subsets of a fuller-coverage observation
    # (prevents missing-coverage lexical-replacement fragments from hiding distinguishing clades).
    folded: list[_MergerPair] = []
    for m in mergers:
        m_dist_set = frozenset(m.distinguished_reflexes)
        m_cov = len(m.merged_taxa) + len(m.distinguishing_taxa)
        subsumed = any(
            k is not m
            and k.merged_reflex == m.merged_reflex
            and frozenset(k.distinguished_reflexes) == m_dist_set
            and m.merged_taxa <= k.merged_taxa
            and m.distinguishing_taxa <= k.distinguishing_taxa
            and (len(k.merged_taxa) + len(k.distinguishing_taxa)) > m_cov
            for k in mergers
        )
        if not subsumed:
            folded.append(m)

    folded.sort(
        key=lambda m: (-(m.support_a + m.support_b), sorted(m.merged_taxa), m.merged_reflex)
    )
    return folded


# =============================================================================
# Simple Forward Rule DSL Analyzer for Relative-Chronology Prefix Checks
# =============================================================================

_DEFAULT_FALLBACK_INVENTORY: tuple[str, ...] = tuple(
    sorted(
        _VOWELS
        | _STOPS
        | _FRICATIVES
        | _AFFRICATES
        | {"m", "n", "ŋ", "ɲ", "l", "r", "w", "j"}
    )
)

_FALLBACK_OP_PREFIX_RE = re.compile(
    r"^\s*(SUBSTITUTE|DELETE|EPENTHESIS|COALESCE|SPLIT|METATHESIS|"
    r"COMPENSATORY_LENGTHENING|VOWEL_HARMONY|TONOGENESIS_CODA|REGISTROGENESIS_ONSET)\s*:\s*(.+)$",
    re.IGNORECASE,
)
_FALLBACK_TIER_META_RE = re.compile(
    r"\[\s*tier\s*=\s*([^\]]*)\]",
    re.IGNORECASE,
)
_FALLBACK_AFFIX_TONE_META_RE = re.compile(
    r"\[\s*affix_tone\s*=\s*[^\]]*\]",
    re.IGNORECASE,
)
_FALLBACK_ENV_MASK_RE = re.compile(
    r"\$[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)*|"
    r"@[A-Za-z][A-Za-z0-9:]*(?:_[A-Za-z0-9:]+)*|"
    r"\[[^\]]*\]"
)
_FALLBACK_CLASS_ALIASES: Mapping[str, str] = {
    "V": "VOWEL",
    "$V": "VOWEL",
    "$VOWEL": "VOWEL",
    "$VOWELS": "VOWEL",
    "C": "CONSONANT",
    "$C": "CONSONANT",
    "$CONSONANT": "CONSONANT",
    "$CONSONANTS": "CONSONANT",
    "$STOP": "STOP",
    "$STOPS": "STOP",
    "$FRONT_VOWEL": "FRONT_VOWEL",
    "$FRONT": "FRONT_VOWEL",
}


@dataclass(frozen=True)
class _ParsedSimpleRule:
    rule_id: str
    dsl: str
    target_tokens: frozenset[str]
    replacement_tokens: frozenset[str]  # empty set means deletion
    is_deletion: bool
    left_tokens: frozenset[str]
    right_tokens: frozenset[str]
    is_unconditional: bool
    requires_word_final: bool
    requires_word_initial: bool = False
    has_extra_condition: bool = False
    mapping_pairs: tuple[tuple[str, str], ...] = ()
    left_seq: tuple[frozenset[str], ...] = ()
    right_seq: tuple[frozenset[str], ...] = ()


def _clean_inventory_token(token: str) -> str:
    tok = _norm_tok(token)
    if not tok or tok == "#" or tok in MORPHOLOGICAL_BOUNDARY_TOKENS:
        return ""
    if tok in STRESS_MARKS or all(ch in STRESS_MARKS for ch in tok):
        return ""
    cleaned = strip_stress_marks(tok).strip()
    if not cleaned or cleaned == "#" or cleaned in MORPHOLOGICAL_BOUNDARY_TOKENS:
        return ""
    if is_tone_token(cleaned):
        return ""
    return cleaned


def _normalize_candidate_inventory(
    candidate_inventory: Sequence[str] | None,
) -> tuple[str, ...]:
    if candidate_inventory is None:
        return _DEFAULT_FALLBACK_INVENTORY
    cleaned = {
        tok
        for raw in candidate_inventory
        if (tok := _clean_inventory_token(raw))
    }
    return tuple(sorted(cleaned)) if cleaned else _DEFAULT_FALLBACK_INVENTORY


def _collect_workspace_candidate_inventory(
    workspace: FamilyWorkspace,
) -> tuple[str, ...]:
    """Collect observed stress-stripped segments from leaf forms and committed proto-lexicons."""
    snap = workspace.current_snapshot
    inv: set[str] = set()

    for form in workspace.wordlist_input.forms:
        bnd = form.morphological_boundary_tokens
        segs = form.segments
        rev_key = f"{form.taxon_id}:{form.concept_id}"
        if (
            form.origin == "llm_reconstructed"
            and rev_key in snap.promoted_proto_revisions
        ):
            segs = snap.promoted_proto_revisions[rev_key].revised_segments
        if form.origin == "attested" and form.form_id in snap.orthography_emendations:
            segs = snap.orthography_emendations[form.form_id].emended_segments
        for seg in reattach_standalone_stress_tokens(segs):
            if seg in bnd:
                continue
            tok = _clean_inventory_token(seg)
            if tok:
                inv.add(tok)

    for proto_lex in snap.node_proto_lexicons.values():
        for p_segs in proto_lex.proto_forms_by_concept.values():
            for seg in reattach_standalone_stress_tokens(p_segs):
                tok = _clean_inventory_token(seg)
                if tok:
                    inv.add(tok)

    return tuple(sorted(inv)) if inv else _DEFAULT_FALLBACK_INVENTORY


def _expand_forward_matcher(
    matcher: ForwardTokenMatcher,
    inventory: tuple[str, ...],
) -> frozenset[str]:
    if matcher.kind == "zero":
        return frozenset()
    if matcher.kind in {"literal", "disjunction"}:
        lits = {
            cleaned
            for lit in matcher.literals
            if (cleaned := strip_stress_marks(_norm_tok(lit)).strip())
        }
        if matcher.feature_predicates:
            lits = {t for t in lits if segment_matches_features(t, matcher.feature_predicates)}
        return frozenset(lits)
    if matcher.kind == "any_vowel":
        return frozenset(
            t
            for t in inventory
            if is_vowel_segment(t)
            and (
                not matcher.feature_predicates
                or segment_matches_features(t, matcher.feature_predicates)
            )
        )
    if matcher.kind == "any_consonant":
        return frozenset(
            t
            for t in inventory
            if not is_vowel_segment(t)
            and not is_tone_token(t)
            and t not in MORPHOLOGICAL_BOUNDARY_TOKENS
            and (
                not matcher.feature_predicates
                or segment_matches_features(t, matcher.feature_predicates)
            )
        )
    if matcher.kind == "class":
        if not matcher.class_id or matcher.class_id == "TONE":
            return frozenset()
        return frozenset(
            t
            for t in inventory
            if segment_matches_builtin_class(t, matcher.class_id)
            and (
                not matcher.feature_predicates
                or segment_matches_features(t, matcher.feature_predicates)
            )
        )
    if matcher.kind == "feature_predicate":
        if not matcher.feature_predicates:
            return frozenset()
        return frozenset(
            t for t in inventory if segment_matches_features(t, matcher.feature_predicates)
        )
    return frozenset()


def _tokenize_fallback_clause(text: str) -> list[str]:
    """Tokenize a DSL clause keeping ``{...}`` and ``[...]`` groups intact even with spaces."""
    tokens: list[str] = []
    buf: list[str] = []
    brace_depth = 0
    bracket_depth = 0
    for ch in text.strip():
        if ch == "{":
            brace_depth += 1
            buf.append(ch)
        elif ch == "}":
            brace_depth = max(0, brace_depth - 1)
            buf.append(ch)
        elif ch == "[":
            bracket_depth += 1
            buf.append(ch)
        elif ch == "]":
            bracket_depth = max(0, bracket_depth - 1)
            buf.append(ch)
        elif ch.isspace() and brace_depth == 0 and bracket_depth == 0:
            if buf:
                tokens.append("".join(buf))
                buf.clear()
        else:
            buf.append(ch)
    if buf:
        tokens.append("".join(buf))
    return tokens


def _parse_fallback_feature_preds(raw: str) -> tuple[str, ...] | None:
    parts = [p for p in re.split(r"[\s,]+", raw.strip()) if p]
    if not parts:
        return None
    preds: list[str] = []
    for part in parts:
        if part.startswith("@"):
            continue
        try:
            fname, fval = parse_feature_spec(part)
        except ValueError:
            return None
        preds.append(f"{fval}{fname}")
    return tuple(preds)


def _expand_rule_class(
    token: str,
    inventory: tuple[str, ...] = _DEFAULT_FALLBACK_INVENTORY,
) -> set[str]:
    t = _norm_tok(token)
    if not t:
        return set()
    # Strip optional leading prosodic anchor prefix `@onset:...`
    if t.startswith("@") and ":" in t:
        t = t.split(":", 1)[1].strip()
    if not t or t.startswith("@"):
        return set()

    # Optional trailing feature predicate `[+feat, ...]` on a class/symbol or standalone `[+feat]`
    feat_preds: tuple[str, ...] = ()
    if t.endswith("]") and "[" in t:
        lb = t.index("[")
        stem = t[:lb].strip()
        inner = t[lb + 1 : -1]
        parsed_preds = _parse_fallback_feature_preds(inner)
        if parsed_preds is None:
            return set()
        feat_preds = parsed_preds
        if not stem:
            if not feat_preds:
                return set()
            return {seg for seg in inventory if segment_matches_features(seg, feat_preds)}
        t = stem

    base_set: set[str]
    if t in _FALLBACK_CLASS_ALIASES:
        cid = _FALLBACK_CLASS_ALIASES[t]
        base_set = {seg for seg in inventory if segment_matches_builtin_class(seg, cid)}
    elif t.startswith("$") and t[1:] in BUILTIN_BIPA_NATURAL_CLASSES:
        cid = t[1:]
        base_set = {seg for seg in inventory if segment_matches_builtin_class(seg, cid)}
    elif t.startswith("{") and t.endswith("}"):
        base_set = {
            cleaned
            for item in t[1:-1].split(",")
            if (cleaned := strip_stress_marks(_norm_tok(item)).strip())
        }
    else:
        cleaned = strip_stress_marks(t).strip()
        base_set = {cleaned} if cleaned else set()

    if feat_preds:
        base_set = {seg for seg in base_set if segment_matches_features(seg, feat_preds)}
    return base_set


def _split_fallback_env_on_focus(env_clean: str) -> tuple[str, str] | None:
    """Split ``env_clean`` on focus ``_`` while masking ``$CLASS_NAME``, ``@anchor``, and ``[...]``."""
    masked_chars = list(env_clean)
    for m in _FALLBACK_ENV_MASK_RE.finditer(env_clean):
        for i in range(m.start(), m.end()):
            masked_chars[i] = "X"
    masked = "".join(masked_chars)
    pos = masked.find("_")
    if pos == -1:
        return None
    return env_clean[:pos], env_clean[pos + 1 :]


@functools.lru_cache(maxsize=2048)
def _parse_simple_dsl_cached(
    dsl: str,
    operation: str,
    tier: str,
    inventory: tuple[str, ...],
) -> _ParsedSimpleRule | None:
    raw = dsl.strip()
    if not raw or ">" not in raw:
        return None
    if is_stress_shift_dsl(raw) or is_syllable_grammar_dsl(raw):
        return None

    # 1. Primary path: delegate to ForwardRuleEngine's canonical parser.
    try:
        parsed = parse_forward_rule(
            raw,
            operation=operation,
            rule_id="r1",
            tier=tier,
        )
    except ValueError:
        parsed = None

    if parsed is not None:
        is_deletion = (
            parsed.operation == ForwardRuleOperation.DELETE
            or not any(atom.kind != "zero" for atom in parsed.replacements)
        )
        all_matchers = (*parsed.targets, *parsed.left_context, *parsed.right_context)
        has_extra_condition = (
            parsed.operation
            not in {ForwardRuleOperation.SUBSTITUTE, ForwardRuleOperation.DELETE}
            or len(parsed.targets) != 1
            or parsed.environment_prosodic_anchor != "any"
            or parsed.tier not in {ProsodicTier.SEGMENTAL, ProsodicTier.CONSONANT}
            or parsed.coupled_tone_value is not None
            or parsed.coupled_register_value is not None
            or bool(parsed.tone_split_high or parsed.tone_split_low)
            or any(m.prosodic_slot != "any" for m in all_matchers)
            or any(has_stress_mark(lit) for m in all_matchers for lit in m.literals)
            or any(
                m.class_id == "TONE"
                or any(
                    "high_tone" in fp or "hitone" in fp for fp in m.feature_predicates
                )
                for m in all_matchers
            )
        )

        target_set: set[str] = set()
        rep_set: set[str] = set()
        mapping_pairs: list[tuple[str, str]] = []

        if len(parsed.targets) == 1:
            t_set = set(_expand_forward_matcher(parsed.targets[0], inventory))
            target_set.update(t_set)
            if not is_deletion and len(parsed.replacements) == 1:
                atom = parsed.replacements[0]
                if atom.kind == "set_map":
                    for raw_s, raw_d in atom.set_map:
                        s_tok = strip_stress_marks(_norm_tok(raw_s)).strip()
                        d_tok = strip_stress_marks(_norm_tok(raw_d)).strip()
                        if s_tok and d_tok:
                            mapping_pairs.append((s_tok, d_tok))
                            target_set.add(s_tok)
                            rep_set.add(d_tok)
                elif atom.kind == "literal" and atom.literal:
                    d_tok = strip_stress_marks(_norm_tok(atom.literal)).strip()
                    if d_tok:
                        rep_set.add(d_tok)
                        for s_tok in sorted(t_set):
                            mapping_pairs.append((s_tok, d_tok))
                elif atom.kind == "feature_delta":
                    for s_tok in sorted(t_set):
                        d_raw = apply_feature_delta(
                            s_tok,
                            atom.feature_deltas,
                            candidate_inventory=inventory,
                        )
                        d_tok = strip_stress_marks(_norm_tok(d_raw)).strip()
                        if d_tok:
                            mapping_pairs.append((s_tok, d_tok))
                            rep_set.add(d_tok)
            elif not is_deletion:
                for atom in parsed.replacements:
                    if atom.kind == "literal" and atom.literal:
                        d_tok = strip_stress_marks(_norm_tok(atom.literal)).strip()
                        if d_tok:
                            rep_set.add(d_tok)
        else:
            for m in parsed.targets:
                target_set.update(_expand_forward_matcher(m, inventory))
            if not is_deletion:
                for atom in parsed.replacements:
                    if atom.kind == "literal" and atom.literal:
                        d_tok = strip_stress_marks(_norm_tok(atom.literal)).strip()
                        if d_tok:
                            rep_set.add(d_tok)

        left_seq = tuple(_expand_forward_matcher(m, inventory) for m in parsed.left_context)
        right_seq = tuple(_expand_forward_matcher(m, inventory) for m in parsed.right_context)
        left_tokens = frozenset().union(*left_seq) if left_seq else frozenset()
        right_tokens = frozenset().union(*right_seq) if right_seq else frozenset()
        is_unconditional = (
            (not left_seq)
            and (not right_seq)
            and (not parsed.word_initial)
            and (not parsed.word_final)
            and (not has_extra_condition)
        )
        return _ParsedSimpleRule(
            rule_id="",
            dsl=dsl,
            target_tokens=frozenset(target_set),
            replacement_tokens=frozenset(rep_set),
            is_deletion=is_deletion,
            left_tokens=left_tokens,
            right_tokens=right_tokens,
            is_unconditional=is_unconditional,
            requires_word_initial=parsed.word_initial,
            requires_word_final=parsed.word_final,
            has_extra_condition=has_extra_condition,
            mapping_pairs=tuple(dict.fromkeys(mapping_pairs)),
            left_seq=left_seq,
            right_seq=right_seq,
        )

    # 2. Clean fallback parser for free-form / legacy M3 strings.
    has_extra_condition = operation.lower() not in {"substitute", "delete"}
    body = raw
    m_op = _FALLBACK_OP_PREFIX_RE.match(raw)
    if m_op:
        pref_op = m_op.group(1).strip().lower()
        if pref_op not in {"substitute", "delete"}:
            has_extra_condition = True
        body = m_op.group(2).strip()
    if ">" not in body:
        return None

    lhs_part, rest = body.split(">", 1)
    if "&" in rest:
        has_extra_condition = True
        rest = rest.split("&", 1)[0]

    for m_tier in _FALLBACK_TIER_META_RE.finditer(rest):
        if m_tier.group(1).strip().lower() not in {"segmental", "consonant"}:
            has_extra_condition = True
    if tier.lower() in {"tone", "syllable", "register"}:
        has_extra_condition = True

    rest_clean = _FALLBACK_TIER_META_RE.sub("", rest)
    rest_clean = _FALLBACK_AFFIX_TONE_META_RE.sub("", rest_clean).strip()

    if "/" in rest_clean:
        rhs_part, env_part = rest_clean.split("/", 1)
    else:
        rhs_part, env_part = rest_clean, ""

    lhs_toks = _tokenize_fallback_clause(lhs_part)
    rhs_toks = _tokenize_fallback_clause(rhs_part)
    if not lhs_toks:
        return None
    if len(lhs_toks) != 1:
        has_extra_condition = True
    if any("@" in t or has_stress_mark(t) for t in lhs_toks):
        has_extra_condition = True

    target_set_fb: set[str] = set()
    for tok in lhs_toks:
        target_set_fb.update(_expand_rule_class(tok, inventory))

    is_deletion_fb = (not rhs_toks) or rhs_toks == ["Ø"] or rhs_toks == ["∅"]
    rep_set_fb: set[str] = set()
    pairs_fb: list[tuple[str, str]] = []
    if not is_deletion_fb:
        if (
            len(lhs_toks) == 1
            and len(rhs_toks) == 1
            and lhs_toks[0].startswith("{")
            and lhs_toks[0].endswith("}")
            and rhs_toks[0].startswith("{")
            and rhs_toks[0].endswith("}")
        ):
            l_items = [
                strip_stress_marks(_norm_tok(x)).strip()
                for x in lhs_toks[0][1:-1].split(",")
                if x.strip()
            ]
            r_items = [
                strip_stress_marks(_norm_tok(x)).strip()
                for x in rhs_toks[0][1:-1].split(",")
                if x.strip()
            ]
            if len(l_items) == len(r_items) and l_items:
                for s_tok, d_tok in zip(l_items, r_items):
                    if s_tok and d_tok:
                        pairs_fb.append((s_tok, d_tok))
                        rep_set_fb.add(d_tok)
            else:
                for d_tok in r_items:
                    if d_tok:
                        rep_set_fb.add(d_tok)
        elif (
            len(lhs_toks) == 1
            and len(rhs_toks) == 1
            and rhs_toks[0].startswith("[")
            and rhs_toks[0].endswith("]")
        ):
            delta_preds = _parse_fallback_feature_preds(rhs_toks[0][1:-1])
            if delta_preds:
                for s_tok in sorted(target_set_fb):
                    d_raw = apply_feature_delta(
                        s_tok,
                        delta_preds,
                        candidate_inventory=inventory,
                    )
                    d_tok = strip_stress_marks(_norm_tok(d_raw)).strip()
                    if d_tok:
                        pairs_fb.append((s_tok, d_tok))
                        rep_set_fb.add(d_tok)
        else:
            for tok in rhs_toks:
                if tok not in {"Ø", "∅"} and not tok.startswith("\\"):
                    rep_set_fb.update(_expand_rule_class(tok, inventory))
            if len(lhs_toks) == 1 and len(rhs_toks) == 1 and len(rep_set_fb) == 1:
                only_dst = next(iter(rep_set_fb))
                for s_tok in sorted(target_set_fb):
                    pairs_fb.append((s_tok, only_dst))
            elif len(rhs_toks) > 1:
                has_extra_condition = True

    left_seq_fb: list[frozenset[str]] = []
    right_seq_fb: list[frozenset[str]] = []
    requires_word_initial_fb = False
    requires_word_final_fb = False
    env_clean = env_part.strip()
    if env_clean:
        split_env = _split_fallback_env_on_focus(env_clean)
        if split_env is None:
            has_extra_condition = True
        else:
            l_env, r_env = split_env
            for tok in _tokenize_fallback_clause(l_env):
                if tok == "#":
                    requires_word_initial_fb = True
                    continue
                if tok.startswith("#") and len(tok) > 1:
                    requires_word_initial_fb = True
                    tok = tok[1:]
                if tok.startswith("@") and ":" not in tok:
                    has_extra_condition = True
                elif tok:
                    if "@" in tok or has_stress_mark(tok):
                        has_extra_condition = True
                    left_seq_fb.append(frozenset(_expand_rule_class(tok, inventory)))
            for tok in _tokenize_fallback_clause(r_env):
                if tok == "#":
                    requires_word_final_fb = True
                    continue
                if tok.endswith("#") and len(tok) > 1:
                    requires_word_final_fb = True
                    tok = tok[:-1]
                if tok.startswith("@") and ":" not in tok:
                    has_extra_condition = True
                elif tok:
                    if "@" in tok or has_stress_mark(tok):
                        has_extra_condition = True
                    right_seq_fb.append(frozenset(_expand_rule_class(tok, inventory)))

    left_seq_t = tuple(left_seq_fb)
    right_seq_t = tuple(right_seq_fb)
    left_tokens_fb = frozenset().union(*left_seq_t) if left_seq_t else frozenset()
    right_tokens_fb = frozenset().union(*right_seq_t) if right_seq_t else frozenset()
    is_unconditional_fb = (
        (not left_seq_t)
        and (not right_seq_t)
        and (not requires_word_initial_fb)
        and (not requires_word_final_fb)
        and (not has_extra_condition)
    )
    return _ParsedSimpleRule(
        rule_id="",
        dsl=dsl,
        target_tokens=frozenset(target_set_fb),
        replacement_tokens=frozenset(rep_set_fb),
        is_deletion=is_deletion_fb,
        left_tokens=left_tokens_fb,
        right_tokens=right_tokens_fb,
        is_unconditional=is_unconditional_fb,
        requires_word_initial=requires_word_initial_fb,
        requires_word_final=requires_word_final_fb,
        has_extra_condition=has_extra_condition,
        mapping_pairs=tuple(dict.fromkeys(pairs_fb)),
        left_seq=left_seq_t,
        right_seq=right_seq_t,
    )


def _parse_simple_dsl(
    rule: OrderedSoundRule,
    *,
    candidate_inventory: Sequence[str] | None = None,
) -> _ParsedSimpleRule | None:
    """Deterministic sound-rule DSL analyzer backed by ``parse_forward_rule`` with M3 fallback."""
    inv_key = _normalize_candidate_inventory(candidate_inventory)
    cached = _parse_simple_dsl_cached(
        rule.dsl,
        rule.operation,
        rule.tier,
        inv_key,
    )
    if cached is None:
        return None
    return dataclasses.replace(cached, rule_id=rule.rule_id)


def _pq_bleeding_targets_for_env_set(
    pq: _ParsedSimpleRule,
    env_set: frozenset[str],
) -> frozenset[str]:
    if not env_set:
        return frozenset()
    if pq.is_deletion:
        return pq.target_tokens & env_set
    if pq.mapping_pairs:
        return frozenset(
            s for s, d in pq.mapping_pairs if s in env_set and d not in env_set
        )
    if not (pq.replacement_tokens <= env_set):
        return pq.target_tokens & env_set
    return frozenset()


def _pq_bleeds_env_set(
    pq: _ParsedSimpleRule,
    env_set: frozenset[str],
    *,
    side: Literal["left", "right"],
    focus_tokens: frozenset[str] = frozenset(),
) -> bool:
    if not env_set:
        return False
    # Static positional compatibility gate:
    # - When pq bleeds pr's LEFT conditioning slot, pq's focus immediately precedes pr's target,
    #   so pq cannot fire there if pq requires word-final with no right_seq (`_ #`) or if
    #   pq.right_seq[0] is disjoint from pr's target (`focus_tokens`).
    # - Mirror image on the RIGHT conditioning slot.
    if side == "left":
        if pq.requires_word_final and not pq.right_seq:
            return False
        if pq.right_seq and focus_tokens and not (pq.right_seq[0] & focus_tokens):
            return False
    elif side == "right":
        if pq.requires_word_initial and not pq.left_seq:
            return False
        if pq.left_seq and focus_tokens and not (pq.left_seq[-1] & focus_tokens):
            return False
    return bool(_pq_bleeding_targets_for_env_set(pq, env_set))


def _child_satisfies_pr_1hop_context(
    pr: _ParsedSimpleRule,
    w: _ColumnWitness,
    cl: str,
) -> bool:
    if len(pr.left_seq) == 1:
        if w.left_context.get(cl) not in pr.left_seq[-1]:
            return False
    elif len(pr.left_seq) == 0 and pr.requires_word_initial:
        if w.left_context.get(cl) != "#":
            return False
    elif len(pr.left_seq) > 1 and pr.left_seq[-1]:
        if w.left_context.get(cl) not in pr.left_seq[-1]:
            return False

    if len(pr.right_seq) == 1:
        if w.right_context.get(cl) not in pr.right_seq[0]:
            return False
    elif len(pr.right_seq) == 0 and pr.requires_word_final:
        if w.right_context.get(cl) != "#":
            return False
    elif len(pr.right_seq) > 1 and pr.right_seq[0]:
        if w.right_context.get(cl) not in pr.right_seq[0]:
            return False
    return True


def _detect_chronology_prefix_violations(
    workspace: FamilyWorkspace,
    node_id: str,
    patterns: Sequence[_CorrespondencePattern],
) -> list[dict[str, Any]]:
    """Detect clade rules on (parent -> node_id) causally bled or preceded by daughter rules."""
    snap = workspace.current_snapshot
    node = snap.nodes[node_id]
    if node.parent_id is None:
        return []

    clade_edge = f"{node.parent_id}->{node_id}"
    clade_rules = snap.branch_rules.get(clade_edge, ())
    if not clade_rules:
        return []

    candidate_inv = _collect_workspace_candidate_inventory(workspace)
    parsed_clade: list[_ParsedSimpleRule | None] = [
        _parse_simple_dsl(r, candidate_inventory=candidate_inv) for r in clade_rules
    ]

    violations: list[dict[str, Any]] = []
    clade_leaves = workspace.descendant_leaves(node_id)

    for clade_idx, pr in enumerate(parsed_clade):
        if pr is None:
            continue

        pr_pure_targets = pr.target_tokens - pr.replacement_tokens
        pr_pure_outputs = pr.replacement_tokens - pr.target_tokens
        pr_pair_set = frozenset(pr.mapping_pairs)

        for child_id in node.children:
            daughter_edge = f"{node_id}->{child_id}"
            daughter_rules = snap.branch_rules.get(daughter_edge, ())
            if not daughter_rules:
                continue
            parsed_daughter: list[_ParsedSimpleRule | None] = [
                _parse_simple_dsl(r, candidate_inventory=candidate_inv)
                for r in daughter_rules
            ]
            child_leaves = workspace.descendant_leaves(child_id)
            sister_leaves = clade_leaves - child_leaves

            for daughter_idx, pq in enumerate(parsed_daughter):
                if pq is None:
                    continue

                # Case 1: Unconditional OR identical-environment clade rule eliminates target that
                # daughter rule still targets, unless an intervening rule on clade_edge (after pr)
                # or daughter_edge (before pq) recreates an overlapping target (chain-shift guard).
                overlap = pr.target_tokens & pq.target_tokens
                same_env = (
                    (not pr.has_extra_condition)
                    and pr.left_seq == pq.left_seq
                    and pr.right_seq == pq.right_seq
                    and pr.requires_word_initial == pq.requires_word_initial
                    and pr.requires_word_final == pq.requires_word_final
                )
                if (pr.is_unconditional or same_env) and pr.target_tokens and overlap:
                    eliminated_overlap = frozenset(
                        t
                        for t in overlap
                        if t not in pr.replacement_tokens
                        and (t, t) not in pr_pair_set
                    )
                    if eliminated_overlap:
                        intervening = [
                            p for p in parsed_clade[clade_idx + 1 :] if p is not None
                        ] + [
                            p for p in parsed_daughter[:daughter_idx] if p is not None
                        ]
                        recreated = any(
                            bool(ir.replacement_tokens & eliminated_overlap)
                            for ir in intervening
                        )
                        if not recreated:
                            scope_label = (
                                "Unconditional clade rule"
                                if pr.is_unconditional
                                else "Identical-environment clade rule"
                            )
                            violations.append(
                                {
                                    "clade_edge": clade_edge,
                                    "clade_rule_id": pr.rule_id,
                                    "clade_rule_dsl": pr.dsl,
                                    "daughter_edge": daughter_edge,
                                    "daughter_rule_id": pq.rule_id,
                                    "daughter_rule_dsl": pq.dsl,
                                    "violation_kind": "daughter_target_bled_by_clade_rule",
                                    "witness_count": 0,
                                    "explanation": (
                                        f"{scope_label} {pr.rule_id} ({pr.dsl}) on {clade_edge} "
                                        f"eliminates target {sorted(eliminated_overlap)}, "
                                        f"making daughter rule {pq.rule_id} ({pq.dsl}) on {daughter_edge} "
                                        f"inapplicable unless {pq.rule_id} preceded {pr.rule_id}."
                                    ),
                                }
                            )
                            continue

                # Case 2: Daughter rule destroys clade rule's 1-hop conditioning environment,
                # and child retains unshifted clade target where sister satisfies clade's full
                # 1-hop context and shifted -> pq bled pr! Skip unverifiable >1-hop contexts.
                if (
                    len(pr.left_seq) <= 1
                    and len(pr.right_seq) <= 1
                    and pr_pure_targets
                    and pr_pure_outputs
                ):
                    has_left_1hop = len(pr.left_seq) == 1 and bool(pr.left_seq[-1])
                    has_right_1hop = len(pr.right_seq) == 1 and bool(pr.right_seq[0])
                    bleeds_left = has_left_1hop and _pq_bleeds_env_set(
                        pq,
                        pr.left_seq[-1],
                        side="left",
                        focus_tokens=pr.target_tokens,
                    )
                    bleeds_right = has_right_1hop and _pq_bleeds_env_set(
                        pq,
                        pr.right_seq[0],
                        side="right",
                        focus_tokens=pr.target_tokens,
                    )

                    if bleeds_left or bleeds_right:
                        adj_left = pr.left_seq[-1] if has_left_1hop else frozenset()
                        adj_right = pr.right_seq[0] if has_right_1hop else frozenset()
                        left_bleed_targets = (
                            _pq_bleeding_targets_for_env_set(pq, adj_left)
                            if bleeds_left
                            else frozenset()
                        )
                        right_bleed_targets = (
                            _pq_bleeding_targets_for_env_set(pq, adj_right)
                            if bleeds_right
                            else frozenset()
                        )
                        # Build pair-specific (target -> outputs) map for pr and collect any
                        # reversal pairs (output -> target) enacted by later clade rules or
                        # daughter rules (e.g. daughter `b > p` or `d > t / _ #` reversing
                        # clade `{p,t,k} > {b,d,g}` is NOT an unshifted retention bled by pq!).
                        pr_allowed_pairs: set[tuple[str, str]] = (
                            {
                                (s, d)
                                for s, d in pr.mapping_pairs
                                if s in pr_pure_targets and d in pr_pure_outputs
                            }
                            if pr.mapping_pairs
                            else {
                                (s, d)
                                for s in pr_pure_targets
                                for d in pr_pure_outputs
                            }
                        )
                        reversal_pairs: set[tuple[str, str]] = set()
                        for rev_rule in (
                            *[r_p for r_p in parsed_clade[clade_idx + 1 :] if r_p is not None],
                            *[r_p for r_p in parsed_daughter if r_p is not None],
                        ):
                            if rev_rule.is_deletion:
                                continue
                            if rev_rule.mapping_pairs:
                                reversal_pairs.update(rev_rule.mapping_pairs)
                            elif len(rev_rule.replacement_tokens) == 1:
                                only_rep = next(iter(rev_rule.replacement_tokens))
                                for src_t in rev_rule.target_tokens:
                                    reversal_pairs.add((src_t, only_rep))

                        bled_concepts: list[str] = []
                        for pat in patterns:
                            for w in pat.witnesses:
                                # Witness gate: sister never underwent pq, so on a bleeding side
                                # the sister's trigger slot must hold one of pq's bleeding targets.
                                sister_bleed_left_segs: set[str] = set()
                                sister_bleed_right_segs: set[str] = set()
                                for sl in sister_leaves:
                                    sl_seg = w.reflexes.get(sl)
                                    if sl_seg not in pr_pure_outputs:
                                        continue
                                    if has_left_1hop and w.left_context.get(sl) not in adj_left:
                                        continue
                                    if (
                                        not has_left_1hop
                                        and pr.requires_word_initial
                                        and w.left_context.get(sl) != "#"
                                    ):
                                        continue
                                    if has_right_1hop and w.right_context.get(sl) not in adj_right:
                                        continue
                                    if (
                                        not has_right_1hop
                                        and pr.requires_word_final
                                        and w.right_context.get(sl) != "#"
                                    ):
                                        continue
                                    if (
                                        bleeds_left
                                        and w.left_context.get(sl) in left_bleed_targets
                                    ):
                                        sister_bleed_left_segs.add(sl_seg)
                                    if (
                                        bleeds_right
                                        and w.right_context.get(sl) in right_bleed_targets
                                    ):
                                        sister_bleed_right_segs.add(sl_seg)
                                if not (sister_bleed_left_segs or sister_bleed_right_segs):
                                    continue

                                child_ok = False
                                for cl in child_leaves:
                                    cl_seg = w.reflexes.get(cl)
                                    if cl_seg not in pr_pure_targets:
                                        continue
                                    lost_left = bool(sister_bleed_left_segs) and (
                                        w.left_context.get(cl) not in adj_left
                                    )
                                    lost_right = bool(sister_bleed_right_segs) and (
                                        w.right_context.get(cl) not in adj_right
                                    )
                                    if not (lost_left or lost_right):
                                        continue
                                    matched_sister_segs: set[str] = set()
                                    if lost_left:
                                        matched_sister_segs.update(sister_bleed_left_segs)
                                    if lost_right:
                                        matched_sister_segs.update(sister_bleed_right_segs)
                                    if any(
                                        (cl_seg, sl_s) in pr_allowed_pairs
                                        and (sl_s, cl_seg) not in reversal_pairs
                                        for sl_s in matched_sister_segs
                                    ):
                                        child_ok = True
                                        break
                                if child_ok:
                                    bled_concepts.append(w.concept_id)

                        unique_bled = tuple(dict.fromkeys(bled_concepts))
                        # Empirical forward-cascade filter when committed proto-lexicons exist:
                        # (1) pq must actually apply to the concept's clade or parent proto-form;
                        # (2) if the actual clade_edge >> daughter_edge cascade derives child's
                        #     attested form segmentally, the chronological order empirically succeeds.
                        if unique_bled:
                            clade_lex = snap.node_proto_lexicons.get(node_id)
                            parent_lex = snap.node_proto_lexicons.get(node.parent_id)
                            if clade_lex is not None and clade_lex.proto_forms_by_concept:
                                from cognate_reconstruction.forward.synthesizer import (
                                    resolve_node_forms,
                                )
                                from cognate_reconstruction.rules.forward_engine import (
                                    ForwardRuleEngine,
                                )

                                emp_engine = ForwardRuleEngine()
                                raw_pq_rule = daughter_rules[daughter_idx]
                                try:
                                    compiled_pq = emp_engine.parse(
                                        raw_pq_rule.dsl,
                                        operation=raw_pq_rule.operation,
                                        rule_id=raw_pq_rule.rule_id,
                                        tier=raw_pq_rule.tier,
                                        notes=raw_pq_rule.notes,
                                    )
                                    compiled_clade_all = tuple(
                                        emp_engine.parse(
                                            r_c.dsl,
                                            operation=r_c.operation,
                                            rule_id=r_c.rule_id,
                                            tier=r_c.tier,
                                            notes=r_c.notes,
                                        )
                                        for r_c in clade_rules
                                    )
                                    compiled_daughter_all = tuple(
                                        emp_engine.parse(
                                            r_d.dsl,
                                            operation=r_d.operation,
                                            rule_id=r_d.rule_id,
                                            tier=r_d.tier,
                                            notes=r_d.notes,
                                        )
                                        for r_d in daughter_rules
                                    )
                                except ValueError:
                                    compiled_pq = None
                                    compiled_clade_all = ()
                                    compiled_daughter_all = ()

                                if compiled_pq is not None:
                                    child_forms_by_c, _ = resolve_node_forms(
                                        workspace,
                                        child_id,
                                        concept_ids=unique_bled,
                                        exclude_borrowed=True,
                                        apply_morpheme_patterns=True,
                                        apply_semantic_shifts=True,
                                        observer_node_id=node_id,
                                    )
                                    verified_bled: list[str] = []
                                    for cid in unique_bled:
                                        c_form = clade_lex.proto_forms_by_concept.get(cid)
                                        p_form = (
                                            parent_lex.proto_forms_by_concept.get(cid)
                                            if parent_lex is not None
                                            else None
                                        )
                                        # Filter (1): pq must actually fire on clade_form or parent_form.
                                        if c_form is not None:
                                            pq_fired = False
                                            d_tr = emp_engine.apply_cascade(
                                                compiled_daughter_all[: daughter_idx + 1],
                                                c_form,
                                                concept_id=cid,
                                            )
                                            if any(
                                                st.rule_id == raw_pq_rule.rule_id and st.applied
                                                for st in d_tr.steps
                                            ):
                                                pq_fired = True
                                            elif emp_engine.apply_rule(
                                                compiled_pq, c_form, form_id=f"{node_id}:{cid}"
                                            ).applied:
                                                pq_fired = True
                                            elif p_form is not None and emp_engine.apply_rule(
                                                compiled_pq, p_form, form_id=f"{node.parent_id}:{cid}"
                                            ).applied:
                                                pq_fired = True
                                            if not pq_fired:
                                                continue
                                        # Filter (2): if parent -> clade -> child cascade segmentally
                                        # matches an attested child form, no bleeding occurred.
                                        if p_form is not None:
                                            c_targets = child_forms_by_c.get(cid, ())
                                            if c_targets:
                                                clade_tr = emp_engine.apply_cascade(
                                                    compiled_clade_all, p_form, concept_id=cid
                                                )
                                                child_tr = emp_engine.apply_cascade(
                                                    compiled_daughter_all,
                                                    clade_tr.predicted_segments,
                                                    concept_id=cid,
                                                )
                                                pred_seg = tuple(
                                                    strip_stress_marks(t)
                                                    for t in child_tr.predicted_segments
                                                    if t not in MORPHOLOGICAL_BOUNDARY_TOKENS
                                                )
                                                if any(
                                                    pred_seg
                                                    == tuple(
                                                        strip_stress_marks(t)
                                                        for t in cf.phonetic_segments
                                                    )
                                                    for cf in c_targets
                                                ):
                                                    continue
                                        verified_bled.append(cid)
                                    unique_bled = tuple(verified_bled)

                        if unique_bled:
                            violations.append(
                                {
                                    "clade_edge": clade_edge,
                                    "clade_rule_id": pr.rule_id,
                                    "clade_rule_dsl": pr.dsl,
                                    "daughter_edge": daughter_edge,
                                    "daughter_rule_id": pq.rule_id,
                                    "daughter_rule_dsl": pq.dsl,
                                    "violation_kind": "daughter_bled_clade_rule",
                                    "witness_count": len(unique_bled),
                                    "example_concepts": list(unique_bled[:5]),
                                    "explanation": (
                                        f"Daughter rule {pq.rule_id} ({pq.dsl}) on {daughter_edge} "
                                        f"bled clade rule {pr.rule_id} ({pr.dsl}) on {len(unique_bled)} "
                                        f"concepts ({', '.join(unique_bled[:3])}): child retains unshifted "
                                        f"reflex after losing trigger, proving {pq.rule_id} preceded {pr.rule_id}."
                                    ),
                                }
                            )

                # Case 3: Daughter rule feeds clade rule (strict new-membership entry into pr's
                # target or 1-hop left/right trigger), with sister retention & exact slot alignment.
                if (not pq.is_deletion) and pq.mapping_pairs and pr_pure_targets and pr_pure_outputs:
                    target_feed_pairs = [
                        (s, d)
                        for s, d in pq.mapping_pairs
                        if s not in pr.target_tokens and d in pr.target_tokens
                    ]
                    left_feed_pairs = [
                        (s, d)
                        for s, d in pq.mapping_pairs
                        if len(pr.left_seq) == 1
                        and s not in pr.left_seq[-1]
                        and d in pr.left_seq[-1]
                    ]
                    right_feed_pairs = [
                        (s, d)
                        for s, d in pq.mapping_pairs
                        if len(pr.right_seq) == 1
                        and s not in pr.right_seq[0]
                        and d in pr.right_seq[0]
                    ]

                    if target_feed_pairs or left_feed_pairs or right_feed_pairs:
                        fed_concepts: list[str] = []
                        for pat in patterns:
                            for w in pat.witnesses:
                                # Sister must NOT have shifted to pr's pure output.
                                if any(
                                    w.reflexes.get(sl) in pr_pure_outputs
                                    for sl in sister_leaves
                                ):
                                    continue
                                shifted_children = [
                                    cl
                                    for cl in child_leaves
                                    if w.reflexes.get(cl) in pr_pure_outputs
                                    and _child_satisfies_pr_1hop_context(pr, w, cl)
                                ]
                                if not shifted_children:
                                    continue

                                matched_feed = False

                                # Mode A: Target feeding (sister retains s, child shifted s -> d -> pr_out)
                                if target_feed_pairs:
                                    for cl in shifted_children:
                                        if (
                                            pq.requires_word_initial
                                            and len(pq.left_seq) == 0
                                            and w.left_context.get(cl) != "#"
                                        ):
                                            continue
                                        if (
                                            pq.requires_word_final
                                            and len(pq.right_seq) == 0
                                            and w.right_context.get(cl) != "#"
                                        ):
                                            continue
                                        c_val = w.reflexes.get(cl)
                                        for sl in sister_leaves:
                                            if (
                                                pq.requires_word_initial
                                                and len(pq.left_seq) == 0
                                                and w.left_context.get(sl) != "#"
                                            ):
                                                continue
                                            if (
                                                pq.requires_word_final
                                                and len(pq.right_seq) == 0
                                                and w.right_context.get(sl) != "#"
                                            ):
                                                continue
                                            s_val = w.reflexes.get(sl)
                                            for src, dst in target_feed_pairs:
                                                if s_val != src:
                                                    continue
                                                if pr_pair_set and (dst, c_val) not in pr_pair_set:
                                                    continue
                                                matched_feed = True
                                                break
                                            if matched_feed:
                                                break
                                        if matched_feed:
                                            break

                                # Mode B: Left-env 1-hop feeding
                                if not matched_feed and left_feed_pairs:
                                    for cl in shifted_children:
                                        c_left = w.left_context.get(cl)
                                        for sl in sister_leaves:
                                            if w.reflexes.get(sl) not in pr_pure_targets:
                                                continue
                                            s_left = w.left_context.get(sl)
                                            if any(
                                                s_left == src and c_left == dst
                                                for src, dst in left_feed_pairs
                                            ):
                                                matched_feed = True
                                                break
                                        if matched_feed:
                                            break

                                # Mode C: Right-env 1-hop feeding
                                if not matched_feed and right_feed_pairs:
                                    for cl in shifted_children:
                                        c_right = w.right_context.get(cl)
                                        for sl in sister_leaves:
                                            if w.reflexes.get(sl) not in pr_pure_targets:
                                                continue
                                            s_right = w.right_context.get(sl)
                                            if any(
                                                s_right == src and c_right == dst
                                                for src, dst in right_feed_pairs
                                            ):
                                                matched_feed = True
                                                break
                                        if matched_feed:
                                            break

                                if matched_feed:
                                    fed_concepts.append(w.concept_id)

                        unique_fed = tuple(dict.fromkeys(fed_concepts))
                        if unique_fed:
                            violations.append(
                                {
                                    "clade_edge": clade_edge,
                                    "clade_rule_id": pr.rule_id,
                                    "clade_rule_dsl": pr.dsl,
                                    "daughter_edge": daughter_edge,
                                    "daughter_rule_id": pq.rule_id,
                                    "daughter_rule_dsl": pq.dsl,
                                    "violation_kind": "daughter_fed_clade_rule",
                                    "witness_count": len(unique_fed),
                                    "example_concepts": list(unique_fed[:5]),
                                    "explanation": (
                                        f"Daughter rule {pq.rule_id} ({pq.dsl}) on {daughter_edge} "
                                        f"fed clade rule {pr.rule_id} ({pr.dsl}) on {len(unique_fed)} "
                                        f"concepts ({', '.join(unique_fed[:3])}), proving {pq.rule_id} "
                                        f"applied before {pr.rule_id} (wave/drift rather than shared clade prefix)."
                                    ),
                                }
                            )

    return violations


# =============================================================================
# Helper Utilities for Tree Graph Operations
# =============================================================================

def _descendant_leaves(nodes: Mapping[str, TreeNodeState], node_id: str) -> frozenset[str]:
    leaves: set[str] = set()
    stack = [node_id]
    while stack:
        curr = stack.pop()
        node = nodes.get(curr)
        if node is None:
            continue
        if node.is_leaf:
            leaves.add(curr)
        else:
            stack.extend(node.children)
    return frozenset(leaves)


def _is_descendant(
    nodes: Mapping[str, TreeNodeState],
    ancestor_id: str,
    candidate_id: str,
) -> bool:
    if ancestor_id == candidate_id:
        return True
    stack = list(nodes[ancestor_id].children)
    while stack:
        curr = stack.pop()
        if curr == candidate_id:
            return True
        node = nodes.get(curr)
        if node is not None and not node.is_leaf:
            stack.extend(node.children)
    return False


def _merge_rule_tuples_dedup_ids(
    prefix_rules: tuple[OrderedSoundRule, ...],
    suffix_rules: tuple[OrderedSoundRule, ...],
    allocator: WorkspaceIdAllocator,
) -> tuple[OrderedSoundRule, ...]:
    """Concatenate ``prefix_rules + suffix_rules``, reminting any colliding rule_id cleanly."""
    seen: set[str] = set()
    merged: list[OrderedSoundRule] = []
    for rule in (*prefix_rules, *suffix_rules):
        if rule.rule_id in seen:
            new_id = allocator.next_branch_rule_id()
            merged.append(rule.model_copy(update={"rule_id": new_id}))
            seen.add(new_id)
        else:
            merged.append(rule)
            seen.add(rule.rule_id)
    return tuple(merged)


def _mint_unique_internal_id(existing_ids: set[str], base: str = "Former_Root") -> str:
    if base not in existing_ids:
        return base
    idx = 2
    while f"{base}_{idx}" in existing_ids:
        idx += 1
    return f"{base}_{idx}"


def _clean_focus_after_node_removal(
    current_focus: tuple[str, ...],
    removed_node_id: str,
    fallback_node_id: str,
    valid_nodes: Mapping[str, TreeNodeState],
) -> tuple[str, ...]:
    updated: list[str] = []
    for nid in current_focus:
        replacement = fallback_node_id if nid == removed_node_id else nid
        if replacement in valid_nodes and replacement not in updated:
            updated.append(replacement)
    if not updated:
        updated = [fallback_node_id if fallback_node_id in valid_nodes else "Root"]
    return tuple(updated[:4])


def _sync_units_v3_maps_after_topology_change(workspace: FamilyWorkspace) -> None:
    """Evict stale/removed node maps and rebind surviving ``units-v3`` caches after topology/revert edits."""
    snap = workspace.current_snapshot
    nodes = snap.nodes
    cached = getattr(workspace, "_node_alignment_maps", None)
    restored = getattr(workspace, "_restored_units_v3_id_maps", None)

    if isinstance(restored, dict):
        for ck in list(restored.keys()):
            nid, _sep, _ak = ck.rpartition(":")
            node = nodes.get(nid)
            entry = restored[ck]
            if (
                node is None
                or node.is_leaf
                or tuple(node.children) != tuple(entry.variety_ids)
            ):
                restored.pop(ck, None)

    if not isinstance(cached, dict) or not cached:
        return

    surviving_pre: dict[tuple[str, Literal["feature_msa", "syllable_tier"]], Any] = {}
    for ck in list(cached.keys()):
        nid, _sep, ak_raw = ck.rpartition(":")
        node = nodes.get(nid)
        old_map = cached[ck]
        if (
            node is None
            or node.is_leaf
            or tuple(node.children) != tuple(old_map.variety_ids)
        ):
            cached.pop(ck, None)
        else:
            ak: Literal["feature_msa", "syllable_tier"] = (
                "syllable_tier" if ak_raw == "syllable_tier" else "feature_msa"
            )
            surviving_pre[(nid, ak)] = old_map

    if surviving_pre:
        from cognate_reconstruction.agent.tools.node_assembly_tools import (
            rebind_affected_units_v3_maps,
        )

        rebind_affected_units_v3_maps(workspace, surviving_pre)


# =============================================================================
# 1. propose_clade
# =============================================================================

def propose_clade(
    workspace: FamilyWorkspace,
    *,
    rationale: str,
    parent_id: str,
    children: Sequence[str],
    proposed_node_id: str,
    defining_rules: Sequence[Mapping[str, Any] | Any] = (),
    supporting_pattern_ids: Sequence[str] = (),
    origin: Literal["agent_proposed", "human_steered"] = "agent_proposed",
    reopen_archived_id: str | None = None,
) -> dict[str, Any]:
    """Group 2..(len(parent.children)-1) sibling children under a new internal clade."""
    snap = workspace.current_snapshot
    nodes = snap.nodes

    if parent_id not in nodes:
        raise ToolInputError(
            f"Unknown parent_id {parent_id!r}. Valid internal nodes: "
            f"{sorted(nid for nid, n in nodes.items() if not n.is_leaf)}",
            code="unknown-node",
            remediation="Specify an existing internal node ID (e.g. 'Root') as parent_id.",
        )
    parent = nodes[parent_id]
    if parent.is_leaf:
        raise ToolInputError(
            f"parent_id {parent_id!r} is a leaf taxon and cannot have children.",
            code="invalid-topology-operation",
            remediation="Choose an internal node (such as 'Root' or an existing clade) as parent_id.",
        )

    clean_node_id = proposed_node_id.strip()
    if not clean_node_id or clean_node_id == "Root" or "->" in clean_node_id:
        raise ToolInputError(
            f"Invalid proposed_node_id {proposed_node_id!r} (must be non-empty, != 'Root', and contain no '->').",
            code="invalid-topology-operation",
            remediation="Choose a descriptive unused clade name such as 'Proto_West'.",
        )
    if clean_node_id in nodes:
        raise ToolInputError(
            f"Node ID {clean_node_id!r} already exists in the workspace.",
            code="node-already-exists",
            remediation="Choose an unused proposed_node_id.",
        )

    child_tuple = tuple(children)
    if len(set(child_tuple)) != len(child_tuple):
        raise ToolInputError(
            f"Duplicate entries in children: {child_tuple}",
            code="invalid-topology-operation",
            remediation="Pass each child node ID at most once.",
        )
    if len(child_tuple) < 2:
        raise ToolInputError(
            f"propose_clade requires at least 2 children, got {len(child_tuple)}.",
            code="invalid-topology-operation",
            remediation="Select at least 2 sibling children of parent_id.",
        )

    unknown_children = [c for c in child_tuple if c not in nodes]
    if unknown_children:
        raise ToolInputError(
            f"Unknown child node IDs: {unknown_children}.",
            code="unknown-node",
            remediation=f"Choose direct children of {parent_id!r}: {list(parent.children)}.",
        )
    non_direct = [c for c in child_tuple if c not in parent.children]
    if non_direct:
        raise ToolInputError(
            f"Nodes {non_direct} are not direct children of {parent_id!r} (direct children: {list(parent.children)}).",
            code="invalid-topology-operation",
            remediation="Use direct children of parent_id, or relocate via move_subclade first.",
        )
    if len(child_tuple) >= len(parent.children):
        raise ToolInputError(
            f"Cannot group all {len(parent.children)} children of {parent_id!r} into {clean_node_id!r}; "
            f"that would create a redundant unary wrapper under {parent_id!r}.",
            code="invalid-topology-operation",
            remediation=f"Select a proper subset of 2..{len(parent.children) - 1} direct children of {parent_id!r}.",
        )

    # Zero-token Python duplicate guard across 100% of archived_clades (even off-screen!)
    blocking = workspace.check_archived_clade_duplicate(
        child_tuple, reopen_archived_id=reopen_archived_id
    )
    if blocking is not None:
        raise ToolInputError(
            f"Blocked duplicate of previously dissolved clade {blocking.archive_id} "
            f"({blocking.dissolved_node_id} with children {list(blocking.member_children)}): "
            f"prior conflict = {blocking.conflict_evidence_summary!r}; "
            f"prior dissolution rationale = {blocking.dissolution_rationale!r}.",
            code="duplicate-archived-clade",
            remediation=(
                f"Propose a different clade grouping, OR explicitly re-invoke propose_clade "
                f"with reopen_archived_id={blocking.archive_id!r} and a rationale explaining "
                f"what new evidence overturned the prior conflict."
            ),
            subject=blocking.archive_id,
        )

    reopened_record: ArchivedCladeRecord | None = None
    if reopen_archived_id is not None:
        # Confirm reopen_archived_id actually matches an archived clade for these children
        unfiltered_match = workspace.check_archived_clade_duplicate(
            child_tuple, reopen_archived_id=None
        )
        if unfiltered_match is None or unfiltered_match.archive_id != reopen_archived_id:
            raise ToolInputError(
                f"reopen_archived_id={reopen_archived_id!r} does not match any archived clade for children {list(child_tuple)}.",
                code="invalid-topology-operation",
                remediation="Omit reopen_archived_id for novel clades, or pass the matching arch* ID.",
            )
        reopened_record = unfiltered_match

    # Validate defining_rules specifications before staging commit
    normalized_rule_specs: list[dict[str, Any]] = []
    seen_explicit_ids: set[str] = set()
    for spec in defining_rules:
        if hasattr(spec, "model_dump"):
            spec_dict = spec.model_dump()
        elif isinstance(spec, Mapping):
            spec_dict = dict(spec)
        else:
            raise ToolInputError(
                f"Invalid defining_rule entry: {spec!r}",
                code="invalid-topology-operation",
            )
        explicit_id = spec_dict.get("rule_id")
        if explicit_id is not None:
            try:
                explicit_id = validate_branch_rule_id(str(explicit_id).strip())
            except ValueError as err:
                raise ToolInputError(
                    str(err),
                    code="invalid-branch-rule-id",
                    remediation="Use an ID matching ^[A-Za-z][A-Za-z0-9_]{0,11}$ (e.g. 'W1', 'E1', 'r1') or omit rule_id to auto-mint.",
                ) from err
            if explicit_id in seen_explicit_ids:
                raise ToolInputError(
                    f"Duplicate rule_id {explicit_id!r} in defining_rules.",
                    code="invalid-branch-rule-id",
                    remediation="Assign distinct rule_ids within defining_rules.",
                )
            seen_explicit_ids.add(explicit_id)

        dsl_text = str(spec_dict.get("dsl", "")).strip()
        if ">" not in dsl_text:
            raise ToolInputError(
                f"Invalid rule DSL {dsl_text!r}; expected 'target > replacement [/ environment]'.",
                code="dsl-parse-error",
                remediation="Provide a valid sound-change rule containing '>' (e.g. 'p > f / _').",
            )
        resolved_tier = (
            "syllable"
            if (is_stress_shift_dsl(dsl_text) or is_syllable_grammar_dsl(dsl_text))
            else spec_dict.get("tier", "segmental")
        )
        normalized_rule_specs.append(
            {
                "rule_id": explicit_id,
                "operation": spec_dict.get("operation", "substitute"),
                "dsl": dsl_text,
                "tier": resolved_tier,
                "rationale": str(spec_dict.get("rationale", "")).strip(),
                "notes": str(spec_dict.get("notes", "")),
            }
        )

    seeded_rule_ids_holder: list[str] = []
    reopen_audit_note: str | None = None
    next_rev = snap.rev + 1
    if reopened_record is not None:
        reopen_audit_note = (
            f"Reopened archived clade {reopened_record.archive_id} "
            f"({reopened_record.dissolved_node_id}) as {clean_node_id} at rev={next_rev}: {rationale}"
        )

    def _apply(prev: WorkspaceSnapshot, alloc: WorkspaceIdAllocator) -> dict[str, Any]:
        new_nodes = dict(prev.nodes)
        new_branch_rules = dict(prev.branch_rules)

        # Preserve remaining siblings in parent's polytomy, inserting new clade at first grouped slot
        child_set = set(child_tuple)
        updated_parent_children: list[str] = []
        inserted = False
        for existing_child in prev.nodes[parent_id].children:
            if existing_child in child_set:
                if not inserted:
                    updated_parent_children.append(clean_node_id)
                    inserted = True
            else:
                updated_parent_children.append(existing_child)

        new_nodes[parent_id] = prev.nodes[parent_id].model_copy(
            update={"children": tuple(updated_parent_children)}
        )

        # Mint/validate defining rules for (parent_id -> proposed_node_id)
        # Pre-observe all explicit rule_ids in the batch before auto-minting None entries
        for spec in normalized_rule_specs:
            if spec["rule_id"] is not None:
                alloc.observe("branch_rule", spec["rule_id"])
        from cognate_reconstruction.rules.forward_engine import parse_forward_rule

        seeded_rules: list[OrderedSoundRule] = []
        seeded_ids: list[str] = []
        for spec in normalized_rule_specs:
            rid = spec["rule_id"]
            if rid is None:
                rid = alloc.next_branch_rule_id()
            seeded_ids.append(rid)
            resolved_op = spec["operation"]
            resolved_tier = spec["tier"]
            if resolved_op == "substitute":
                try:
                    parsed_rule = parse_forward_rule(
                        spec["dsl"],
                        operation=resolved_op,
                        rule_id=rid,
                        tier=resolved_tier,
                    )
                    resolved_op = parsed_rule.operation.value
                    resolved_tier = parsed_rule.tier.value
                except ValueError:
                    pass
            seeded_rules.append(
                OrderedSoundRule(
                    rule_id=rid,
                    operation=resolved_op,
                    dsl=spec["dsl"],
                    tier=resolved_tier,
                    rationale=spec["rationale"],
                    notes=spec["notes"],
                    status="active",
                    created_at_rev=prev.rev + 1,
                )
            )
        seeded_rule_ids_holder.clear()
        seeded_rule_ids_holder.extend(seeded_ids)

        node_rationale = (
            f"[reopened {reopened_record.archive_id}] {rationale}"
            if reopened_record is not None
            else rationale
        )
        new_nodes[clean_node_id] = TreeNodeState(
            node_id=clean_node_id,
            rationale=node_rationale,
            parent_id=parent_id,
            children=child_tuple,
            is_leaf=False,
            defining_rule_ids=tuple(seeded_ids),
            created_at_rev=prev.rev + 1,
            origin=origin,
        )

        new_branch_rules[f"{parent_id}->{clean_node_id}"] = tuple(seeded_rules)
        for c in child_tuple:
            new_nodes[c] = prev.nodes[c].model_copy(update={"parent_id": clean_node_id})
            old_edge = f"{parent_id}->{c}"
            carried_rules = new_branch_rules.pop(old_edge, ())
            new_branch_rules[f"{clean_node_id}->{c}"] = carried_rules

        updates: dict[str, Any] = {
            "nodes": new_nodes,
            "branch_rules": new_branch_rules,
        }
        if reopen_audit_note is not None:
            updates["open_diagnostics"] = (reopen_audit_note, *prev.open_diagnostics)
        return updates

    rule_summary_suffix = (
        f" with {len(normalized_rule_specs)} defining rule(s)"
        if normalized_rule_specs
        else ""
    )
    summary = (
        f"Proposed clade {clean_node_id}({', '.join(child_tuple)}) under {parent_id}"
        + (f" [reopened {reopened_record.archive_id}]" if reopened_record else "")
        + rule_summary_suffix
    )
    commit: MutationCommitResult = workspace.commit_mutation(
        "propose_clade",
        rationale,
        _apply,
        auto_focus_node_ids=(clean_node_id,),
        summary=summary,
        diagnostics=(reopen_audit_note,) if reopen_audit_note else (),
    )
    _sync_units_v3_maps_after_topology_change(workspace)

    # Compact read-only quick consistency preview for immediate feedback
    consistency = test_clade_consistency(
        workspace,
        node_id=clean_node_id,
        include_member_examples=False,
        max_conflicts=3,
    )
    top_alt = (
        consistency["alternative_clade_suggestions"][0]["summary"]
        if consistency["alternative_clade_suggestions"]
        else None
    )
    net_w = round(
        consistency["consistent_weighted_score"]
        - consistency["conflicting_weighted_score"],
        2,
    )
    if net_w > 0.0:
        consistency_verdict = "net_positive"
        consistency_advisory = (
            "Positive net synapomorphy support (net_weighted_score > 0). "
            "Verify with test_clade_consistency before committing its proto-lexicon."
        )
    else:
        consistency_verdict = "conflict_dominated"
        consistency_advisory = (
            "Cross-branch conflicts outweigh or equal consistent synapomorphies "
            "(net_weighted_score <= 0). Run test_clade_consistency to check whether "
            "unquarantined borrowings explain the conflicts; otherwise call "
            "dissolve_clade immediately and preserve an honest polytomy."
        )
    quick_preview = {
        "consistent_synapomorphy_count": len(consistency["consistent_synapomorphies"]),
        "consistent_witness_count": consistency["consistent_witness_total"],
        "consistent_weighted_score": consistency["consistent_weighted_score"],
        "cross_branch_conflict_count": consistency["total_cross_branch_conflict_patterns"],
        "conflicting_witness_count": consistency["conflicting_witness_total"],
        "conflicting_weighted_score": consistency["conflicting_weighted_score"],
        "net_weighted_score": net_w,
        "consistency_verdict": consistency_verdict,
        "consistency_advisory": consistency_advisory,
        "symplesiomorphy_retention_warning": consistency.get(
            "symplesiomorphy_retention_warning"
        ),
        "chronology_violation_count": len(consistency["chronology_prefix_violations"]),
        "top_suggested_partition": top_alt,
    }
    return {
        "rev": commit.rev,
        "status": commit.status,
        "summary": commit.summary,
        "topology_ascii": render_topology_ascii(
            workspace.current_snapshot.nodes, workspace.taxa_by_id
        ),
        "new_branch_id": f"{parent_id}->{clean_node_id}",
        "proposed_node_id": clean_node_id,
        "seeded_rule_ids": tuple(seeded_rule_ids_holder),
        "supporting_pattern_ids": tuple(supporting_pattern_ids),
        "reopen_audit_note": reopen_audit_note,
        "board_delta": commit.board_delta,
        "quick_consistency_preview": quick_preview,
    }


# =============================================================================
# 2. test_clade_consistency (Read-Only)
# =============================================================================

def _directional_pattern_specificity(
    pat: _CorrespondencePattern,
    in_att_nn: frozenset[str],
    out_att_nn: frozenset[str],
    in_non_null: set[str],
    out_non_null: set[str],
    *,
    is_unpolarized_single_outgroup: bool,
) -> tuple[float, bool, str | None]:
    """Compute directional specificity for a consistent clade synapomorphy.

    Preserves exact 1-for-1 score parity between ``_audit_single_clade`` and
    ``_score_candidate_clade_exact``:
    - Derived merged side of an unconditioned 2-to-1 merger: awards
      ``max(base_specificity_bits, specificity_bits)`` (8.2 bits).
    - Contrast-retaining (symplesiomorphy) distinguishing side: strips the 8.2-bit
      boost and applies ``0.40 * base_specificity_bits``.
    - Non-merger / mixed polarity pattern: uses ``base_specificity_bits``.
    """
    base_bits = (
        pat.base_specificity_bits
        if pat.base_specificity_bits > 0.0
        else pat.specificity_bits
    )
    spec = base_bits
    is_retention = False
    retention_merged_reflex: str | None = None

    if (
        pat.is_merger_participant
        and pat.unconditioned_merger_polarities
        and not pat.is_conditioned_homoplasy_prone
    ):
        is_merged_side = False
        for merged_reflex, merged_taxa, dist_taxa in pat.unconditioned_merger_polarities:
            if (
                in_non_null == {merged_reflex}
                and bool(in_att_nn & merged_taxa)
                and not (in_att_nn & dist_taxa)
                and bool(out_att_nn & dist_taxa)
            ):
                is_merged_side = True
                break
        if is_merged_side:
            spec = max(base_bits, pat.specificity_bits)
        else:
            for (
                merged_reflex,
                merged_taxa,
                dist_taxa,
            ) in pat.unconditioned_merger_polarities:
                if (
                    merged_reflex not in in_non_null
                    and merged_reflex in out_non_null
                    and bool(in_att_nn & dist_taxa)
                    and not (in_att_nn & merged_taxa)
                    and bool(out_att_nn & merged_taxa)
                ):
                    spec = base_bits * _SYMPLESIOMORPHY_RETENTION_DISCOUNT
                    is_retention = True
                    retention_merged_reflex = merged_reflex
                    break

    eff_spec = round(spec * (0.25 if is_unpolarized_single_outgroup else 1.0), 2)
    return eff_spec, is_retention, retention_merged_reflex


def _audit_single_clade(
    workspace: FamilyWorkspace,
    node_id: str,
    patterns: Sequence[_CorrespondencePattern],
    *,
    include_member_examples: bool,
    max_conflicts: int,
    chronology_patterns: Sequence[_CorrespondencePattern] | None = None,
    collapsed_subclades: Sequence[str] = (),
) -> dict[str, Any]:
    snap = workspace.current_snapshot
    all_leaves = frozenset(workspace.taxa_by_id.keys())
    ingroup_leaves = workspace.descendant_leaves(node_id)
    outgroup_leaves = all_leaves - ingroup_leaves

    collapsed_set = frozenset(collapsed_subclades)
    node_obj = snap.nodes[node_id]

    def _collect_tips_under(curr: str) -> set[str]:
        if curr in collapsed_set:
            return {curr}
        n = snap.nodes.get(curr)
        if n is None:
            return set()
        if n.is_leaf:
            return {curr}
        tips: set[str] = set()
        for ch in n.children:
            tips.update(_collect_tips_under(ch))
        return tips

    tip_to_direct_child: dict[str, str] = {}
    ingroup_tips_set: set[str] = set()
    for direct_child in node_obj.children:
        child_tips = _collect_tips_under(direct_child)
        for tip in child_tips:
            tip_to_direct_child[tip] = direct_child
            ingroup_tips_set.add(tip)
    ingroup_tips = frozenset(ingroup_tips_set)

    all_operational_tips: set[str] = set()
    for leaf in all_leaves:
        all_operational_tips.add(leaf)
    for sub_id in collapsed_set:
        all_operational_tips -= _descendant_leaves(snap.nodes, sub_id)
        all_operational_tips.add(sub_id)
    outgroup_tips = frozenset(all_operational_tips) - ingroup_tips

    consistent: list[dict[str, Any]] = []
    conflicts: list[dict[str, Any]] = []
    alt_partition_witnesses: dict[tuple[tuple[str, ...], tuple[str, ...]], dict[str, Any]] = {}
    non_tone_seg_witness_total = 0
    retention_seg_witness_total = 0
    retention_examples: list[str] = []

    for pat in patterns:
        in_att_nn = frozenset(
            t for t in ingroup_tips if pat.reflexes.get(t) is not None
        )
        out_att_nn = frozenset(
            t for t in outgroup_tips if pat.reflexes.get(t) is not None
        )
        if len(in_att_nn) < 2 or len(out_att_nn) < 1:
            continue

        in_non_null = {pat.reflexes[t] for t in in_att_nn if pat.reflexes[t] is not None}
        out_non_null = {pat.reflexes[t] for t in out_att_nn if pat.reflexes[t] is not None}

        # Ignore invariant retentions
        if len(in_non_null | out_non_null) <= 1:
            continue

        # Exact multistate Buneman/Fitch bipartition incompatibility:
        # Flag a cross-branch conflict iff len(in_non_null & out_non_null) >= 2
        # (excluding None completely from both sides; Fitch excess = len(shared) - 1 >= 1).
        shared_states = in_non_null & out_non_null
        if len(shared_states) >= 2:
            by_state: dict[str, set[str]] = defaultdict(set)
            for tid in (in_att_nn | out_att_nn):
                val = pat.reflexes[tid]
                if val is not None:
                    by_state[val].add(tid)

            sorted_shared = sorted(
                shared_states, key=lambda sv: (len(by_state[sv]), sv)
            )
            crossing_state = sorted_shared[0]
            crossing_taxa = frozenset(by_state[crossing_state])

            max_shared_cnt = max(len(by_state[sv]) for sv in shared_states)
            minority_shared = [
                sv for sv in sorted_shared if len(by_state[sv]) < max_shared_cnt
            ] or [sorted_shared[0]]

            for sv in minority_shared:
                sv_taxa = frozenset(by_state[sv])
                comp_taxa = frozenset((in_att_nn | out_att_nn) - sv_taxa)
                if len(sv_taxa) < 2 or len(comp_taxa) < 2:
                    continue
                side_a = tuple(sorted(sv_taxa))
                side_b = tuple(sorted(comp_taxa))
                canon_pair = (side_a, side_b) if side_a < side_b else (side_b, side_a)

                entry = alt_partition_witnesses.setdefault(
                    canon_pair,
                    {
                        "side_a": canon_pair[0],
                        "side_b": canon_pair[1],
                        "witness_count": 0,
                        "weighted_specificity": 0.0,
                        "pattern_ids": [],
                    },
                )
                if pat.pattern_id not in entry["pattern_ids"]:
                    entry["witness_count"] += pat.support
                    entry["weighted_specificity"] += pat.specificity_bits * pat.support
                    entry["pattern_ids"].append(pat.pattern_id)

            conflict_item: dict[str, Any] = {
                "pattern_id": pat.pattern_id,
                "support": pat.support,
                "reflexes": {t: pat.reflexes[t] for t in sorted(pat.reflexes)},
                "crossing_state": crossing_state,
                "crossing_taxa": list(sorted(crossing_taxa)),
                "shared_conflict_states": sorted(shared_states),
                "weighted_specificity": round(pat.specificity_bits, 2),
                "is_merger_participant": pat.is_merger_participant,
                "is_conditioned_homoplasy_prone": pat.is_conditioned_homoplasy_prone,
                "dominant_context": pat.dominant_context,
            }
            if include_member_examples:
                conflict_item["example_concepts"] = list(pat.example_concepts)
            conflicts.append(conflict_item)
            continue

        # Check consistent clade synapomorphy: strictly disjoint non-null states,
        # spanning >= 2 direct children of node_id, under the 3-regime Fitch admission rule.
        if not shared_states:
            in_direct_children = {tip_to_direct_child[t] for t in in_att_nn}
            if len(in_direct_children) < 2:
                continue

            c_in = Counter(pat.reflexes[t] for t in in_att_nn if pat.reflexes[t] is not None)
            c_out = Counter(pat.reflexes[t] for t in out_att_nn if pat.reflexes[t] is not None)
            max_i = max(c_in.values())
            max_o = max(c_out.values())
            # Exact Fitch step-savings on non-null counts:
            # max(0, max_I + max_O - 1 - max_s(c_I(s) + c_O(s))); for disjoint I, O this equals max(0, min(max_I, max_O) - 1).
            delta_fitch = max(0, max_i + max_o - 1 - max(max_i, max_o))

            mode_states = [s for s, cnt in c_in.items() if cnt == max_i]
            mode_spans_2_children = any(
                len({tip_to_direct_child[t] for t in in_att_nn if pat.reflexes[t] == ms}) >= 2
                for ms in mode_states
            )

            in_len_stripped = {_strip_length_mark(s) for s in in_non_null}
            out_len_stripped = {_strip_length_mark(s) for s in out_non_null}
            is_close_alloph = (
                len(in_non_null) >= 2
                and _are_close_allophones(in_non_null)
                and not (in_len_stripped & out_len_stripped)
            )
            eff_delta_fitch = (
                max(delta_fitch, max(0, min(len(in_att_nn), max_o) - 1))
                if is_close_alloph
                else delta_fitch
            )

            admitted = False
            is_unpolarized_single_outgroup = False
            # Regime (a): Positive Fitch step-savings >= 1 (including expanded/length-stripped close allophones)
            if (delta_fitch >= 1 and mode_spans_2_children) or (
                is_close_alloph and eff_delta_fitch >= 1
            ):
                admitted = True
                is_unpolarized_single_outgroup = False
            # Regime (b): 3-taxon basal split (len(outgroup) == 1 where max_O cannot exceed 1): full 1.0x weight
            elif len(outgroup_tips) == 1 and (len(in_non_null) == 1 or is_close_alloph):
                admitted = True
                is_unpolarized_single_outgroup = False
            # Regime (c): len(outgroup) >= 2 and only 1 outgroup tip attests non-null and unanimous ingroup: 0.25x weight
            elif (
                len(outgroup_tips) >= 2
                and len(out_att_nn) == 1
                and len(in_non_null) == 1
            ):
                admitted = True
                is_unpolarized_single_outgroup = True
            # Otherwise (e.g. len(outgroup) >= 2, len(out_att_nn) >= 2, max_O == 1 -> 0 Fitch savings): reject!

            if not admitted:
                continue

            eff_spec, is_retention, ret_merged_reflex = _directional_pattern_specificity(
                pat,
                in_att_nn,
                out_att_nn,
                in_non_null,
                out_non_null,
                is_unpolarized_single_outgroup=is_unpolarized_single_outgroup,
            )
            is_non_tone_seg = any(
                not is_tone_token(v) for v in (in_non_null | out_non_null)
            )
            if is_non_tone_seg:
                non_tone_seg_witness_total += pat.support
                if is_retention:
                    retention_seg_witness_total += pat.support
                    if len(retention_examples) < 3 and ret_merged_reflex is not None:
                        in_lbl = "/".join(sorted(in_non_null))
                        retention_examples.append(
                            f"{pat.pattern_id} ({in_lbl} vs merged {ret_merged_reflex})"
                        )
            syn_item: dict[str, Any] = {
                "pattern_id": pat.pattern_id,
                "support": pat.support,
                "reflexes": {t: pat.reflexes[t] for t in sorted(pat.reflexes)},
                "ingroup_reflexes": sorted(in_non_null),
                "outgroup_reflexes": sorted(out_non_null),
                "fitch_step_savings": eff_delta_fitch,
                "weighted_specificity": eff_spec,
                "is_merger_participant": pat.is_merger_participant,
                "is_conditioned_homoplasy_prone": pat.is_conditioned_homoplasy_prone,
                "dominant_context": pat.dominant_context,
            }
            if is_retention:
                syn_item["is_symplesiomorphy_retention"] = True
            if is_unpolarized_single_outgroup:
                syn_item["unpolarized_single_outgroup"] = True
            if pat.homoplasy_reason:
                syn_item["homoplasy_note"] = pat.homoplasy_reason
            if include_member_examples:
                syn_item["example_concepts"] = list(pat.example_concepts)
            consistent.append(syn_item)

    consistent.sort(
        key=lambda x: (-x["weighted_specificity"] * x["support"], -x["support"], x["pattern_id"])
    )
    conflicts.sort(
        key=lambda x: (-x["weighted_specificity"] * x["support"], -x["support"], x["pattern_id"])
    )

    chronology_violations = _detect_chronology_prefix_violations(
        workspace,
        node_id,
        chronology_patterns if chronology_patterns is not None else patterns,
    )

    alternatives: list[dict[str, Any]] = []
    for part in sorted(
        alt_partition_witnesses.values(),
        key=lambda x: (-x["weighted_specificity"], -x["witness_count"], x["side_a"]),
    )[:5]:
        sa = ", ".join(part["side_a"])
        sb = ", ".join(part["side_b"])
        pids = ", ".join(part["pattern_ids"][:6])
        alternatives.append(
            {
                "partition": [list(part["side_a"]), list(part["side_b"])],
                "resolves_conflicting_witnesses": part["witness_count"],
                "weighted_specificity_score": round(part["weighted_specificity"], 2),
                "supporting_pattern_ids": part["pattern_ids"],
                "summary": (
                    f"({sa}) vs. ({sb}) resolves {part['witness_count']} conflicting "
                    f"witnesses across {pids}."
                ),
            }
        )

    consistent_witness_total = sum(x["support"] for x in consistent)
    consistent_weighted_total = round(
        sum(x["weighted_specificity"] * x["support"] for x in consistent), 2
    )
    conflicting_witness_total = sum(x["support"] for x in conflicts)
    conflicting_weighted_total = round(
        sum(x["weighted_specificity"] * x["support"] for x in conflicts), 2
    )
    net_weighted_total = round(
        consistent_weighted_total - conflicting_weighted_total, 2
    )
    symplesiomorphy_retention_warning: str | None = None
    if (
        non_tone_seg_witness_total > 0
        and (retention_seg_witness_total / float(non_tone_seg_witness_total)) >= 0.50
    ):
        pct = round(
            100.0 * retention_seg_witness_total / float(non_tone_seg_witness_total)
        )
        ex_txt = "; ".join(retention_examples) if retention_examples else "contrast-retention"
        symplesiomorphy_retention_warning = (
            f"Symplesiomorphy retention warning: {retention_seg_witness_total}/"
            f"{non_tone_seg_witness_total} ({pct}%) of non-tone segmental supporting "
            f"witnesses for {node_id} come from discounted contrast-retention patterns "
            f"({ex_txt}), where {node_id} retains an unconditioned contrast x != y "
            f"merged to y in the outgroup; this may reflect archaic retention rather "
            f"than shared innovation."
        )

    return {
        "rev": snap.rev,
        "node_id": node_id,
        "member_leaves": sorted(ingroup_leaves),
        "outgroup_leaves": sorted(outgroup_leaves),
        "consistent_synapomorphies": consistent,
        "consistent_witness_total": consistent_witness_total,
        "consistent_weighted_score": consistent_weighted_total,
        "cross_branch_conflicts": conflicts[:max_conflicts],
        "total_cross_branch_conflict_patterns": len(conflicts),
        "conflicts_truncated": len(conflicts) > max_conflicts,
        "conflicting_witness_total": conflicting_witness_total,
        "conflicting_weighted_score": conflicting_weighted_total,
        "net_weighted_score": net_weighted_total,
        "symplesiomorphy_retention_warning": symplesiomorphy_retention_warning,
        "chronology_prefix_violations": chronology_violations,
        "alternative_clade_suggestions": alternatives,
    }


def _score_candidate_clade_exact(
    ingroup_tips: frozenset[str],
    outgroup_tips: frozenset[str],
    tip_to_direct_child: Mapping[str, str],
    patterns: Sequence[_CorrespondencePattern],
) -> dict[str, Any]:
    """Score a candidate clade with exact Buneman conflict and 3-regime Fitch synapomorphy logic.

    Matches ``_audit_single_clade`` 1-for-1 so candidate net scores at ``Root`` align exactly
    with the audit produced after ``propose_clade``.
    """
    n_total_tips = max(1, len(ingroup_tips) + len(outgroup_tips))
    consistent_witness_total = 0
    consistent_weighted_sum = 0.0
    conflicting_witness_total = 0
    conflicting_weighted_sum = 0.0
    fitch_savings_total = 0
    coverage_weighted_sum = 0.0
    supporting_patterns: list[tuple[float, int, str]] = []

    for pat in patterns:
        in_att_nn = frozenset(
            t for t in ingroup_tips if pat.reflexes.get(t) is not None
        )
        out_att_nn = frozenset(
            t for t in outgroup_tips if pat.reflexes.get(t) is not None
        )
        if len(in_att_nn) < 2 or len(out_att_nn) < 1:
            continue

        in_non_null = {pat.reflexes[t] for t in in_att_nn if pat.reflexes[t] is not None}
        out_non_null = {pat.reflexes[t] for t in out_att_nn if pat.reflexes[t] is not None}

        if len(in_non_null | out_non_null) <= 1:
            continue

        shared_states = in_non_null & out_non_null
        if len(shared_states) >= 2:
            conf_spec = round(pat.specificity_bits, 2)
            conflicting_witness_total += pat.support
            conflicting_weighted_sum += conf_spec * pat.support
            continue

        if not shared_states:
            in_direct_children = {tip_to_direct_child[t] for t in in_att_nn}
            if len(in_direct_children) < 2:
                continue

            c_in = Counter(
                pat.reflexes[t] for t in in_att_nn if pat.reflexes[t] is not None
            )
            c_out = Counter(
                pat.reflexes[t] for t in out_att_nn if pat.reflexes[t] is not None
            )
            max_i = max(c_in.values())
            max_o = max(c_out.values())
            delta_fitch = max(0, max_i + max_o - 1 - max(max_i, max_o))

            mode_states = [s for s, cnt in c_in.items() if cnt == max_i]
            mode_spans_2_children = any(
                len(
                    {
                        tip_to_direct_child[t]
                        for t in in_att_nn
                        if pat.reflexes[t] == ms
                    }
                )
                >= 2
                for ms in mode_states
            )

            in_len_stripped = {_strip_length_mark(s) for s in in_non_null}
            out_len_stripped = {_strip_length_mark(s) for s in out_non_null}
            is_close_alloph = (
                len(in_non_null) >= 2
                and _are_close_allophones(in_non_null)
                and not (in_len_stripped & out_len_stripped)
            )
            eff_delta_fitch = (
                max(delta_fitch, max(0, min(len(in_att_nn), max_o) - 1))
                if is_close_alloph
                else delta_fitch
            )

            admitted = False
            is_unpolarized_single_outgroup = False
            if (delta_fitch >= 1 and mode_spans_2_children) or (
                is_close_alloph and eff_delta_fitch >= 1
            ):
                admitted = True
                is_unpolarized_single_outgroup = False
            elif len(outgroup_tips) == 1 and (len(in_non_null) == 1 or is_close_alloph):
                admitted = True
                is_unpolarized_single_outgroup = False
            elif (
                len(outgroup_tips) >= 2
                and len(out_att_nn) == 1
                and len(in_non_null) == 1
            ):
                admitted = True
                is_unpolarized_single_outgroup = True

            if not admitted:
                continue

            eff_spec, _is_retention, _ret_merged = _directional_pattern_specificity(
                pat,
                in_att_nn,
                out_att_nn,
                in_non_null,
                out_non_null,
                is_unpolarized_single_outgroup=is_unpolarized_single_outgroup,
            )
            pat_weight = eff_spec * pat.support
            consistent_witness_total += pat.support
            consistent_weighted_sum += pat_weight
            fitch_savings_total += (
                eff_delta_fitch
                if is_unpolarized_single_outgroup
                else max(1, eff_delta_fitch)
            ) * pat.support
            coverage = (len(in_att_nn) + len(out_att_nn)) / float(n_total_tips)
            coverage_weighted_sum += coverage * pat.support
            supporting_patterns.append((pat_weight, pat.support, pat.pattern_id))

    cons_w = round(consistent_weighted_sum, 2)
    conf_w = round(conflicting_weighted_sum, 2)
    net_w = round(cons_w - conf_w, 2)
    mean_cov = round(coverage_weighted_sum / max(1, consistent_witness_total), 3)
    supporting_patterns.sort(key=lambda x: (-x[0], -x[1], x[2]))
    supporting_pids = [pid for _, _, pid in supporting_patterns]
    return {
        "consistent_weighted_score": cons_w,
        "conflicting_weighted_score": conf_w,
        "net_weighted_score": net_w,
        "consistent_witness_count": consistent_witness_total,
        "conflicting_witness_count": conflicting_witness_total,
        "fitch_savings_total": fitch_savings_total,
        "mean_coverage": mean_cov,
        "supporting_pattern_ids": supporting_pids,
    }


def _discover_root_candidate_clades(
    workspace: FamilyWorkspace,
    patterns: Sequence[_CorrespondencePattern],
    *,
    collapsed_subclades: Sequence[str] = (),
    only_direct_root_children: bool = False,
) -> list[dict[str, Any]]:
    """Rank ungrouped candidate clades at 'Root' by exact net-Fitch score.

    Harvests nontrivial bipartitions across ALL non-null states (including majority
    states and close-allophone complements), enforces ``2 <= |C| <= K - 2`` for
    ``K >= 4`` and ``|C| == 2`` for ``K == 3`` (never admitting trivial ``(K-1) | 1``
    pendant splits on ``K >= 4``), deduplicates canonical bipartitions, scores each
    candidate using exact Buneman conflict + 3-regime synapomorphy logic, filters
    strictly to ``net_weighted_score > 0.0``, and returns the top 5 candidates.
    """
    snap = workspace.current_snapshot
    root_children = snap.nodes["Root"].children
    if len(root_children) < 3:
        return []

    collapsed_set = frozenset(collapsed_subclades)
    tip_to_root_child: dict[str, str] = {}

    def _collect_root_tips(curr: str, root_child: str) -> None:
        if curr in collapsed_set:
            tip_to_root_child[curr] = root_child
            return
        n = snap.nodes.get(curr)
        if n is None:
            return
        if n.is_leaf:
            tip_to_root_child[curr] = root_child
            return
        for ch in n.children:
            _collect_root_tips(ch, root_child)

    for rc in root_children:
        _collect_root_tips(rc, rc)

    operational_tips = frozenset(tip_to_root_child.keys())
    root_children_set = frozenset(root_children)
    k_units = len(root_children_set) if only_direct_root_children else len(operational_tips)
    if k_units < 3:
        return []

    candidate_bipartitions: set[tuple[tuple[str, ...], tuple[str, ...]]] = set()

    def _record_raw_split(
        raw_group: frozenset[str],
        raw_comp: frozenset[str],
    ) -> None:
        if only_direct_root_children:
            cand_units = frozenset(tip_to_root_child[t] for t in raw_group)
            comp_att_units = frozenset(tip_to_root_child[t] for t in raw_comp)
            if cand_units & comp_att_units:
                return
            other_units = root_children_set - cand_units
        else:
            cand_units = raw_group
            other_units = operational_tips - cand_units

        if k_units == 3:
            if len(cand_units) == 2 and len(other_units) == 1:
                canon = (tuple(sorted(cand_units)), tuple(sorted(other_units)))
            elif len(cand_units) == 1 and len(other_units) == 2:
                canon = (tuple(sorted(other_units)), tuple(sorted(cand_units)))
            else:
                return
        else:
            if len(cand_units) < 2 or len(other_units) < 2:
                return
            sa = tuple(sorted(cand_units))
            sb = tuple(sorted(other_units))
            if len(sa) < len(sb):
                canon = (sa, sb)
            elif len(sb) < len(sa):
                canon = (sb, sa)
            else:
                canon = (sa, sb) if sa < sb else (sb, sa)
        candidate_bipartitions.add(canon)

    for pat in patterns:
        if pat.specificity_bits <= 0.0:
            continue
        by_state: dict[str, set[str]] = defaultdict(set)
        att_nn: set[str] = set()
        for tid, val in pat.reflexes.items():
            if val is not None and tid in operational_tips:
                by_state[val].add(tid)
                att_nn.add(tid)
        if len(by_state) < 2 or len(att_nn) < 3:
            continue

        for sv in sorted(by_state.keys()):
            ts = by_state[sv]
            cand_taxa = frozenset(ts)
            comp_taxa = frozenset(att_nn - cand_taxa)
            if not comp_taxa:
                continue

            max_i = len(cand_taxa)
            max_o = max((len(by_state[s]) for s in by_state if s != sv), default=0)
            delta_fitch = max(0, min(max_i, max_o) - 1)

            comp_states = {s for s in by_state if s != sv}
            comp_is_close_alloph = (
                len(comp_taxa) >= 2
                and len(comp_states) >= 2
                and _are_close_allophones(comp_states)
                and not (
                    {_strip_length_mark(sv)}
                    & {_strip_length_mark(s) for s in comp_states}
                )
            )
            comp_eff_delta_fitch = (
                max(0, min(len(comp_taxa), max_i) - 1)
                if comp_is_close_alloph
                else 0
            )

            if len(cand_taxa) >= 2 and (
                delta_fitch >= 1
                or k_units == 3
                or (comp_is_close_alloph and comp_eff_delta_fitch >= 1)
            ):
                _record_raw_split(cand_taxa, comp_taxa)

            if comp_is_close_alloph and (
                comp_eff_delta_fitch >= 1 or k_units == 3
            ):
                _record_raw_split(comp_taxa, cand_taxa)

    tip_to_direct_child_for_scoring = (
        tip_to_root_child
        if only_direct_root_children
        else {t: t for t in operational_tips}
    )

    def _side_tips(side: tuple[str, ...]) -> frozenset[str]:
        if only_direct_root_children:
            side_set = frozenset(side)
            return frozenset(
                t for t in operational_tips if tip_to_root_child[t] in side_set
            )
        return frozenset(side)

    scored_candidates: list[dict[str, Any]] = []
    for side_a, side_b in sorted(candidate_bipartitions):
        in_a = _side_tips(side_a)
        out_a = operational_tips - in_a
        score_a = _score_candidate_clade_exact(
            in_a, out_a, tip_to_direct_child_for_scoring, patterns
        )
        chosen_clade = side_a
        chosen_outgroup = side_b
        chosen_score = score_a

        if k_units >= 4 and len(side_a) == len(side_b):
            in_b = _side_tips(side_b)
            out_b = operational_tips - in_b
            score_b = _score_candidate_clade_exact(
                in_b, out_b, tip_to_direct_child_for_scoring, patterns
            )
            if (
                score_b["net_weighted_score"],
                score_b["consistent_weighted_score"],
            ) > (
                score_a["net_weighted_score"],
                score_a["consistent_weighted_score"],
            ):
                chosen_clade = side_b
                chosen_outgroup = side_a
                chosen_score = score_b

        if chosen_score["net_weighted_score"] <= 0.0:
            continue

        scored_candidates.append(
            {
                "chosen_clade": chosen_clade,
                "chosen_outgroup": chosen_outgroup,
                **chosen_score,
            }
        )

    scored_candidates.sort(
        key=lambda x: (
            -x["net_weighted_score"],
            -x["consistent_weighted_score"],
            -x["fitch_savings_total"],
            len(x["chosen_clade"]),
            x["chosen_clade"],
        )
    )

    suggestions: list[dict[str, Any]] = []
    for part in scored_candidates[:5]:
        chosen_clade = part["chosen_clade"]
        chosen_outgroup = part["chosen_outgroup"]
        sa = ", ".join(chosen_clade)
        sb = ", ".join(chosen_outgroup)
        pids = ", ".join(part["supporting_pattern_ids"][:6])
        cons_w = part["consistent_weighted_score"]
        conf_w = part["conflicting_weighted_score"]
        net_w = part["net_weighted_score"]
        cons_wit = part["consistent_witness_count"]
        conf_wit = part["conflicting_witness_count"]
        mean_cov = part["mean_coverage"]
        prefix = (
            "Candidate super-clade"
            if only_direct_root_children
            else "Ungrouped flat-polytomy split"
        )
        item: dict[str, Any] = {
            "partition": [list(chosen_clade), list(chosen_outgroup)],
            "candidate_clade": list(chosen_clade),
            "consistent_weighted_score": cons_w,
            "conflicting_weighted_score": conf_w,
            "net_weighted_score": net_w,
            "consistent_witness_count": cons_wit,
            "conflicting_witness_count": conf_wit,
            "fitch_savings_total": part["fitch_savings_total"],
            "mean_coverage": mean_cov,
            "supporting_pattern_ids": part["supporting_pattern_ids"],
            "weighted_specificity_score": net_w,
            "resolves_conflicting_witnesses": cons_wit,
            "summary": (
                f"{prefix} ({sa}) vs. ({sb}): net=+{net_w:.2f} "
                f"(syn={cons_w:.2f} [{cons_wit}w], conf={conf_w:.2f} [{conf_wit}w]; "
                f"{pids}; mean_cov={mean_cov:.2f})."
            ),
        }
        if only_direct_root_children:
            item["for_clade_id"] = "Root"
        suggestions.append(item)
    return suggestions


def test_clade_consistency(
    workspace: FamilyWorkspace,
    *,
    node_id: str,
    include_member_examples: bool = True,
    max_conflicts: int = 15,
) -> dict[str, Any]:
    """Read-only diagnostic projecting active correspondence patterns onto the current topology."""
    snap = workspace.current_snapshot
    if node_id not in snap.nodes:
        raise ToolInputError(
            f"Unknown node_id {node_id!r}. Valid internal nodes: "
            f"{sorted(nid for nid, n in snap.nodes.items() if not n.is_leaf)}",
            code="unknown-node",
            remediation="Pass 'Root' or an existing internal clade node_id.",
        )
    if snap.nodes[node_id].is_leaf:
        raise ToolInputError(
            f"test_clade_consistency requires an internal clade or 'Root', got leaf taxon {node_id!r}.",
            code="invalid-topology-operation",
            remediation="Pass an internal clade ID or 'Root' for a whole-tree audit.",
        )

    raw_patterns, _mergers = _extract_correspondence_patterns(workspace)
    collapsed_cache: dict[tuple[str, ...], list[_CorrespondencePattern]] = {(): raw_patterns}

    def _patterns_for_collapsed(collapsed: tuple[str, ...]) -> list[_CorrespondencePattern]:
        if collapsed not in collapsed_cache:
            pats, _ = _extract_correspondence_patterns(
                workspace, collapsed_subclades=collapsed
            )
            collapsed_cache[collapsed] = pats
        return collapsed_cache[collapsed]

    if node_id != "Root":
        collapsed = _eligible_collapsed_subclades(snap, exclude_ancestors_of=node_id)
        audit_patterns = _patterns_for_collapsed(collapsed)
        return _audit_single_clade(
            workspace,
            node_id,
            audit_patterns,
            include_member_examples=include_member_examples,
            max_conflicts=max_conflicts,
            chronology_patterns=raw_patterns,
            collapsed_subclades=collapsed,
        )

    # Whole-tree audit when node_id == "Root"
    internal_clades = sorted(
        nid for nid, n in snap.nodes.items() if not n.is_leaf and nid != "Root"
    )
    if internal_clades:
        per_clade: dict[str, dict[str, Any]] = {}
        for cid in internal_clades:
            collapsed = _eligible_collapsed_subclades(snap, exclude_ancestors_of=cid)
            per_clade[cid] = _audit_single_clade(
                workspace,
                cid,
                _patterns_for_collapsed(collapsed),
                include_member_examples=include_member_examples,
                max_conflicts=max_conflicts,
                chronology_patterns=raw_patterns,
                collapsed_subclades=collapsed,
            )
        all_syn: list[dict[str, Any]] = []
        all_conf: list[dict[str, Any]] = []
        all_chron: list[dict[str, Any]] = []
        all_alts: list[dict[str, Any]] = []
        for cid, report in per_clade.items():
            for item in report["consistent_synapomorphies"]:
                all_syn.append({"clade_id": cid, **item})
            for item in report["cross_branch_conflicts"]:
                all_conf.append({"clade_id": cid, **item})
            all_chron.extend(report["chronology_prefix_violations"])
            for alt in report["alternative_clade_suggestions"]:
                all_alts.append({"for_clade_id": cid, **alt})

        # Surface ungrouped candidate clades at Root over collapsed committed subclades + leaves
        if len(snap.nodes["Root"].children) >= 3:
            root_collapsed = _eligible_collapsed_subclades(snap, exclude_ancestors_of=None)
            root_cands = _discover_root_candidate_clades(
                workspace,
                _patterns_for_collapsed(root_collapsed),
                collapsed_subclades=root_collapsed,
                only_direct_root_children=True,
            )
            all_alts.extend(root_cands)

        all_syn.sort(
            key=lambda x: (
                -x["weighted_specificity"] * x["support"],
                -x["support"],
                x["pattern_id"],
                x["clade_id"],
            )
        )
        all_conf.sort(
            key=lambda x: (
                -x["weighted_specificity"] * x["support"],
                -x["support"],
                x["pattern_id"],
                x["clade_id"],
            )
        )
        all_alts.sort(
            key=lambda x: (
                -x.get("net_weighted_score", x["weighted_specificity_score"]),
                -x.get("consistent_witness_count", x["resolves_conflicting_witnesses"]),
                x.get("for_clade_id", ""),
                tuple(tuple(side) for side in x["partition"]),
            )
        )
        total_conflict_patterns = sum(
            r["total_cross_branch_conflict_patterns"] for r in per_clade.values()
        )
        returned_conf = all_conf[:max_conflicts]
        total_consistent_weighted = round(
            sum(r["consistent_weighted_score"] for r in per_clade.values()), 2
        )
        total_conflicting_weighted = round(
            sum(r["conflicting_weighted_score"] for r in per_clade.values()), 2
        )
        per_clade_ret_warnings = [
            w
            for r in per_clade.values()
            if (w := r.get("symplesiomorphy_retention_warning"))
        ]
        return {
            "rev": snap.rev,
            "node_id": "Root",
            "member_leaves": sorted(workspace.taxa_by_id.keys()),
            "outgroup_leaves": [],
            "audited_clade_ids": internal_clades,
            "consistent_synapomorphies": all_syn,
            "consistent_witness_total": sum(r["consistent_witness_total"] for r in per_clade.values()),
            "consistent_weighted_score": total_consistent_weighted,
            "cross_branch_conflicts": returned_conf,
            "total_cross_branch_conflict_patterns": total_conflict_patterns,
            "conflicts_truncated": total_conflict_patterns > len(returned_conf),
            "conflicting_witness_total": sum(r["conflicting_witness_total"] for r in per_clade.values()),
            "conflicting_weighted_score": total_conflicting_weighted,
            "net_weighted_score": round(
                total_consistent_weighted - total_conflicting_weighted, 2
            ),
            "symplesiomorphy_retention_warning": (
                " | ".join(per_clade_ret_warnings[:3]) if per_clade_ret_warnings else None
            ),
            "chronology_prefix_violations": all_chron,
            "alternative_clade_suggestions": all_alts[:5],
        }

    # Flat root polytomy (rev=0, no clades yet): rank nontrivial splits by exact net-Fitch score
    suggestions = _discover_root_candidate_clades(
        workspace,
        raw_patterns,
        collapsed_subclades=(),
        only_direct_root_children=False,
    )

    return {
        "rev": snap.rev,
        "node_id": "Root",
        "member_leaves": sorted(workspace.taxa_by_id.keys()),
        "outgroup_leaves": [],
        "audited_clade_ids": [],
        "consistent_synapomorphies": [],
        "consistent_witness_total": 0,
        "consistent_weighted_score": 0.0,
        "cross_branch_conflicts": [],
        "total_cross_branch_conflict_patterns": 0,
        "conflicts_truncated": False,
        "conflicting_witness_total": 0,
        "conflicting_weighted_score": 0.0,
        "net_weighted_score": 0.0,
        "symplesiomorphy_retention_warning": None,
        "chronology_prefix_violations": [],
        "alternative_clade_suggestions": suggestions,
    }


def _merge_rule_tuples_with_provenance(
    prefix_edge: str,
    prefix_rules: tuple[OrderedSoundRule, ...],
    suffix_edge: str,
    suffix_rules: tuple[OrderedSoundRule, ...],
    allocator: WorkspaceIdAllocator,
) -> tuple[tuple[OrderedSoundRule, ...], list[tuple[tuple[str, str], str]]]:
    """Concatenate ``prefix_rules + suffix_rules``, reminting collisions and tracking forward provenance.

    Each provenance entry is ``((old_edge, old_rule_id), new_rule_id)`` for rules that remain
    active forward rules (excluding ``status == 'needs_reorientation'``).
    """
    seen: set[str] = set()
    merged: list[OrderedSoundRule] = []
    provenance: list[tuple[tuple[str, str], str]] = []
    for old_edge, rules in ((prefix_edge, prefix_rules), (suffix_edge, suffix_rules)):
        for rule in rules:
            if rule.rule_id in seen:
                new_id = allocator.next_branch_rule_id()
                merged.append(rule.model_copy(update={"rule_id": new_id}))
                seen.add(new_id)
            else:
                new_id = rule.rule_id
                merged.append(rule)
                seen.add(new_id)
            if rule.status != "needs_reorientation":
                provenance.append(((old_edge, rule.rule_id), new_id))
    return tuple(merged), provenance


def _remap_borrowings_after_topology_edit(
    prev: WorkspaceSnapshot,
    new_nodes: Mapping[str, TreeNodeState],
    new_branch_rules: Mapping[str, tuple[OrderedSoundRule, ...]],
    *,
    rule_remap: Mapping[tuple[str, str], Sequence[tuple[str, str]]] | None = None,
    clear_unmapped: bool = True,
    allow_dissolve_bare_after_dsl_fallback: bool = False,
) -> tuple[dict[str, Any], bool]:
    """Remap or clear borrowing ``after_rule``/``before_rule`` references across topology edits.

    Uses exact rule provenance (``rule_remap``) restricted strictly to the same lineage
    (never crossing recipient <-> donor or letting an unrelated parallel-DSL rule steal a
    deleted or ``needs_reorientation`` anchor).
    """
    updated_borrowings = dict(prev.borrowings)
    borrowings_changed = False
    if not prev.borrowings:
        return updated_borrowings, False

    remap_map: Mapping[tuple[str, str], Sequence[tuple[str, str]]] = rule_remap or {}

    def _lineage_rules_for(
        nodes_map: Mapping[str, TreeNodeState],
        rules_map: Mapping[str, tuple[OrderedSoundRule, ...]],
        target_nid: str,
        *,
        exclude_reorient: bool = False,
    ) -> list[tuple[str, OrderedSoundRule]]:
        path: list[str] = []
        cur: str | None = target_nid
        seen_n: set[str] = set()
        while cur is not None and cur not in seen_n:
            seen_n.add(cur)
            path.append(cur)
            n_obj = nodes_map.get(cur)
            if n_obj is None:
                break
            cur = n_obj.parent_id
        path.reverse()
        lineage: list[tuple[str, OrderedSoundRule]] = []
        for idx in range(len(path) - 1):
            ek = f"{path[idx]}->{path[idx + 1]}"
            for r in rules_map.get(ek, ()):
                if exclude_reorient and r.status == "needs_reorientation":
                    continue
                lineage.append((ek, r))
        return lineage

    prev_active_rule_ids: set[str] = set()
    prev_edge_rules: dict[tuple[str, str], OrderedSoundRule] = {}
    prev_rules_by_id: dict[str, list[tuple[str, OrderedSoundRule]]] = defaultdict(list)
    for ek, rtuple in prev.branch_rules.items():
        for r in rtuple:
            prev_active_rule_ids.add(r.rule_id)
            prev_edge_rules[(ek, r.rule_id)] = r
            prev_rules_by_id[r.rule_id].append((ek, r))

    new_active_rule_ids: set[str] = set()
    new_active_edge_rule_keys: set[tuple[str, str]] = set()
    for ek, rtuple in new_branch_rules.items():
        for r in rtuple:
            if r.status == "needs_reorientation":
                continue
            new_active_rule_ids.add(r.rule_id)
            new_active_edge_rule_keys.add((ek, r.rule_id))

    for fid, b_ann in prev.borrowings.items():
        if b_ann.after_rule is None and b_ann.before_rule is None:
            continue
        prev_rec_lin = _lineage_rules_for(prev.nodes, prev.branch_rules, b_ann.taxon_id)
        prev_don_lin = (
            _lineage_rules_for(prev.nodes, prev.branch_rules, b_ann.donor)
            if b_ann.donor in prev.nodes
            else []
        )
        new_rec_lin = _lineage_rules_for(
            new_nodes, new_branch_rules, b_ann.taxon_id, exclude_reorient=True
        )
        new_don_lin = (
            _lineage_rules_for(
                new_nodes, new_branch_rules, b_ann.donor, exclude_reorient=True
            )
            if b_ann.donor in new_nodes
            else []
        )
        prev_rec_keys = {(ek, r.rule_id) for ek, r in prev_rec_lin}
        prev_don_keys = {(ek, r.rule_id) for ek, r in prev_don_lin}
        new_rec_keys = {(ek, r.rule_id) for ek, r in new_rec_lin}
        new_don_keys = {(ek, r.rule_id) for ek, r in new_don_lin}

        def _remap_ref(ref: str | None, *, include_donor: bool) -> str | None:
            if ref is None:
                return None

            if ":" in ref and "->" in ref.rsplit(":", 1)[0]:
                edge_part, rid_part = ref.rsplit(":", 1)
                old_key = (edge_part, rid_part)
                if old_key not in prev_edge_rules:
                    return ref

                in_prev_rec = old_key in prev_rec_keys
                in_prev_don = include_donor and (old_key in prev_don_keys)
                if in_prev_rec and not in_prev_don:
                    allowed_new = new_rec_keys
                elif in_prev_don and not in_prev_rec:
                    allowed_new = new_don_keys
                elif in_prev_rec and in_prev_don:
                    allowed_new = new_rec_keys | new_don_keys
                else:
                    # External/unlinked edge ref: preserve only if unchanged or unambiguously remapped
                    if old_key in new_active_edge_rule_keys:
                        return ref
                    mapped_ext = [
                        nk
                        for nk in remap_map.get(old_key, ())
                        if nk in new_active_edge_rule_keys
                    ]
                    if len(mapped_ext) == 1:
                        return f"{mapped_ext[0][0]}:{mapped_ext[0][1]}"
                    return None if clear_unmapped else ref

                if old_key in allowed_new:
                    return ref
                for new_ek, new_rid in remap_map.get(old_key, ()):
                    if (new_ek, new_rid) in allowed_new:
                        return f"{new_ek}:{new_rid}"
                return None if clear_unmapped else ref

            # Bare rule_id
            prev_rec_hits = [(ek, r.rule_id) for ek, r in prev_rec_lin if r.rule_id == ref]
            prev_don_hits = (
                [(ek, r.rule_id) for ek, r in prev_don_lin if r.rule_id == ref]
                if include_donor
                else []
            )
            if prev_rec_hits or prev_don_hits:
                if prev_rec_hits:
                    if any(old_k in new_rec_keys for old_k in prev_rec_hits):
                        return ref
                    for old_k in prev_rec_hits:
                        for new_ek, new_rid in remap_map.get(old_k, ()):
                            if (new_ek, new_rid) in new_rec_keys:
                                return new_rid
                if prev_don_hits:
                    if any(old_k in new_don_keys for old_k in prev_don_hits):
                        return ref
                    for old_k in prev_don_hits:
                        for new_ek, new_rid in remap_map.get(old_k, ()):
                            if (new_ek, new_rid) in new_don_keys:
                                return new_rid
                if allow_dissolve_bare_after_dsl_fallback and include_donor and new_don_lin:
                    cand_dsls = {
                        " ".join(prev_edge_rules[old_k].dsl.strip().split())
                        for old_k in (*prev_rec_hits, *prev_don_hits)
                        if old_k in prev_edge_rules
                    }
                    for _new_ek, new_r in new_don_lin:
                        if " ".join(new_r.dsl.strip().split()) in cand_dsls:
                            return new_r.rule_id
                return None if clear_unmapped else ref

            # Bare rule_id outside recipient/donor lineages (e.g., donor="?")
            if ref in new_active_rule_ids:
                return ref
            if ref not in prev_active_rule_ids:
                return ref
            mapped_rids = {
                new_rid
                for old_ek, _r in prev_rules_by_id.get(ref, ())
                for new_ek, new_rid in remap_map.get((old_ek, ref), ())
                if (new_ek, new_rid) in new_active_edge_rule_keys
            }
            if len(mapped_rids) == 1:
                return next(iter(mapped_rids))
            return None if clear_unmapped else ref

        new_after = _remap_ref(b_ann.after_rule, include_donor=True)
        new_before = _remap_ref(b_ann.before_rule, include_donor=False)
        if new_after != b_ann.after_rule or new_before != b_ann.before_rule:
            updated_borrowings[fid] = b_ann.model_copy(
                update={
                    "after_rule": new_after,
                    "before_rule": new_before,
                    "updated_at_rev": prev.rev + 1,
                }
            )
            borrowings_changed = True

    return updated_borrowings, borrowings_changed


# =============================================================================
# 3. dissolve_clade
# =============================================================================

def dissolve_clade(
    workspace: FamilyWorkspace,
    *,
    rationale: str,
    node_id: str,
    conflict_evidence_summary: str,
    keep_daughter_rules: bool = False,
) -> dict[str, Any]:
    """Surgically dissolve an internal clade, archiving its failure record and preserving lexical edits."""
    snap = workspace.current_snapshot
    nodes = snap.nodes

    if node_id not in nodes:
        raise ToolInputError(
            f"Unknown node_id {node_id!r}.",
            code="unknown-node",
            remediation=f"Choose a dissolvable internal clade from {sorted(nid for nid, n in nodes.items() if not n.is_leaf and nid != 'Root')}.",
        )
    if node_id == "Root":
        raise ToolInputError(
            "Cannot dissolve 'Root'; only non-Root internal clades can be dissolved.",
            code="invalid-topology-operation",
            remediation="Specify a non-Root internal clade ID, or use revert_workspace.",
        )
    target = nodes[node_id]
    if target.is_leaf:
        raise ToolInputError(
            f"Cannot dissolve leaf taxon {node_id!r}.",
            code="invalid-topology-operation",
            remediation="Specify an internal clade node ID.",
        )
    assert target.parent_id is not None
    parent_id = target.parent_id
    returned_children = target.children
    member_leaves = tuple(sorted(_descendant_leaves(nodes, node_id)))
    archive_id_holder: list[str] = []

    def _apply(prev: WorkspaceSnapshot, alloc: WorkspaceIdAllocator) -> dict[str, Any]:
        new_nodes = dict(prev.nodes)
        new_branch_rules = dict(prev.branch_rules)
        new_proto_lexicons = dict(prev.node_proto_lexicons)

        parent = prev.nodes[parent_id]
        spliced_children: list[str] = []
        for c in parent.children:
            if c == node_id:
                spliced_children.extend(returned_children)
            else:
                spliced_children.append(c)

        new_nodes[parent_id] = parent.model_copy(update={"children": tuple(spliced_children)})
        del new_nodes[node_id]
        new_proto_lexicons.pop(node_id, None)

        clade_edge = f"{parent_id}->{node_id}"
        clade_rules = new_branch_rules.pop(clade_edge, ())
        rule_remap: dict[tuple[str, str], list[tuple[str, str]]] = defaultdict(list)

        for c in returned_children:
            new_nodes[c] = prev.nodes[c].model_copy(update={"parent_id": parent_id})
            daughter_edge = f"{node_id}->{c}"
            new_edge = f"{parent_id}->{c}"
            daughter_rules = new_branch_rules.pop(daughter_edge, ())
            if keep_daughter_rules and clade_rules:
                combined, prov = _merge_rule_tuples_with_provenance(
                    clade_edge, clade_rules, daughter_edge, daughter_rules, alloc
                )
                for old_k, new_rid in prov:
                    rule_remap[old_k].append((new_edge, new_rid))
            else:
                combined = daughter_rules
                for r in daughter_rules:
                    if r.status != "needs_reorientation":
                        rule_remap[(daughter_edge, r.rule_id)].append((new_edge, r.rule_id))
            new_branch_rules[new_edge] = combined

        arch_id = alloc.next_archived_clade_id()
        archive_id_holder.clear()
        archive_id_holder.append(arch_id)

        orig_rat = target.rationale.strip() or f"Clade {node_id} proposed at rev={target.created_at_rev}."
        arch_record = ArchivedCladeRecord(
            archive_id=arch_id,
            dissolved_node_id=node_id,
            member_children=returned_children,
            member_leaf_ids=member_leaves,
            proposed_at_rev=target.created_at_rev,
            dissolved_at_rev=prev.rev + 1,
            original_rationale=orig_rat,
            defining_rules_attempted=tuple(f"{r.rule_id}: {r.dsl}" for r in clade_rules),
            conflict_evidence_summary=conflict_evidence_summary,
            dissolution_rationale=rationale,
        )

        new_focus = _clean_focus_after_node_removal(
            prev.active_focus_node_ids, node_id, parent_id, new_nodes
        )

        # Remap or clear borrowing rule references invalidated when clade_edge rules were
        # removed or daughter rule_ids were reminted by _merge_rule_tuples_with_provenance, while
        # leaving unrelated/unchanged borrowings untouched.
        updated_borrowings, borrowings_changed = _remap_borrowings_after_topology_edit(
            prev,
            new_nodes,
            new_branch_rules,
            rule_remap=rule_remap,
            clear_unmapped=(not keep_daughter_rules),
            allow_dissolve_bare_after_dsl_fallback=True,
        )

        # Strictly leave semantic_shifts, morpheme_patterns, orthography_emendations,
        # promoted_proto_revisions, and cognate_clusters untouched (and borrowings untouched
        # unless a dissolved/reminted rule reference required remapping or clearing).
        delta: dict[str, Any] = {
            "nodes": new_nodes,
            "branch_rules": new_branch_rules,
            "node_proto_lexicons": new_proto_lexicons,
            "archived_clades": (*prev.archived_clades, arch_record),
            "active_focus_node_ids": new_focus,
        }
        if borrowings_changed:
            delta["borrowings"] = updated_borrowings
        return delta

    commit = workspace.commit_mutation(
        "dissolve_clade",
        rationale,
        _apply,
        summary=(
            f"Dissolved clade {node_id}({', '.join(returned_children)}) back into {parent_id}; "
            f"archived rejection rationale."
        ),
    )
    _sync_units_v3_maps_after_topology_change(workspace)
    arch_id = archive_id_holder[0]
    return {
        "rev": commit.rev,
        "status": commit.status,
        "dissolved_node_id": node_id,
        "archive_id": arch_id,
        "parent_id": parent_id,
        "returned_children": returned_children,
        "keep_daughter_rules": keep_daughter_rules,
        "topology_ascii": render_topology_ascii(
            workspace.current_snapshot.nodes, workspace.taxa_by_id
        ),
        "summary": f"Dissolved {node_id} -> {arch_id}; returned {list(returned_children)} to {parent_id}.",
        "board_delta": commit.board_delta,
    }


# =============================================================================
# 4. move_subclade
# =============================================================================

def move_subclade(
    workspace: FamilyWorkspace,
    *,
    rationale: str,
    node_id: str,
    new_parent_id: str,
    dissolve_unary_old_parent: bool = True,
) -> dict[str, Any]:
    """Relocate a taxon or subclade under ``new_parent_id`` with acyclicity & unary collapse checks."""
    snap = workspace.current_snapshot
    nodes = snap.nodes

    if node_id not in nodes:
        raise ToolInputError(
            f"Unknown node_id {node_id!r}.",
            code="unknown-node",
            remediation=f"Choose an existing non-Root node ID from {sorted(k for k in nodes if k != 'Root')}.",
        )
    if new_parent_id not in nodes:
        raise ToolInputError(
            f"Unknown new_parent_id {new_parent_id!r}.",
            code="unknown-node",
            remediation=f"Choose an existing internal node from {sorted(k for k, n in nodes.items() if not n.is_leaf)}.",
        )
    if node_id == "Root":
        raise ToolInputError(
            "Cannot move 'Root'. Use reroot_tree to change root placement.",
            code="invalid-topology-operation",
            remediation="Use reroot_tree to change the root.",
        )
    if nodes[new_parent_id].is_leaf:
        raise ToolInputError(
            f"new_parent_id {new_parent_id!r} is a leaf taxon and cannot accept children.",
            code="invalid-topology-operation",
            remediation="Choose an internal node as new_parent_id, or use propose_clade to create a new clade.",
        )

    target = nodes[node_id]
    assert target.parent_id is not None
    old_parent_id = target.parent_id
    if new_parent_id == old_parent_id:
        raise ToolInputError(
            f"{node_id!r} is already a direct child of {new_parent_id!r}.",
            code="invalid-topology-operation",
            remediation="Specify a different internal node as new_parent_id.",
        )
    if _is_descendant(nodes, node_id, new_parent_id):
        raise ToolInputError(
            f"Moving {node_id!r} under {new_parent_id!r} would create a topology cycle "
            f"({new_parent_id!r} is {node_id!r} or a descendant of {node_id!r}).",
            code="topology-cycle",
            remediation="Choose a new_parent_id outside the subtree rooted at node_id.",
        )

    old_parent = nodes[old_parent_id]
    remaining_old_children = tuple(c for c in old_parent.children if c != node_id)
    if old_parent_id == "Root" and len(remaining_old_children) < 2:
        raise ToolInputError(
            f"Moving {node_id!r} out of 'Root' would leave 'Root' with only {len(remaining_old_children)} child "
            f"({remaining_old_children}); 'Root' must retain >= 2 children.",
            code="invalid-topology-operation",
            remediation="Dissolve the remaining sibling clade or reroot the tree before relocating.",
        )
    if old_parent_id != "Root" and len(remaining_old_children) < 2 and not dissolve_unary_old_parent:
        raise ToolInputError(
            f"Moving {node_id!r} out of {old_parent_id!r} would leave {old_parent_id!r} with only 1 child "
            f"({remaining_old_children[0]!r}); unary internal nodes are forbidden.",
            code="invalid-topology-operation",
            remediation="Set dissolve_unary_old_parent=True to auto-collapse the unary old parent cleanly.",
        )

    collapsed_holder: dict[str, str | None] = {"parent_id": None, "archive_id": None}

    def _apply(prev: WorkspaceSnapshot, alloc: WorkspaceIdAllocator) -> dict[str, Any]:
        new_nodes = dict(prev.nodes)
        new_branch_rules = dict(prev.branch_rules)
        new_proto_lexicons = dict(prev.node_proto_lexicons)
        new_archived = list(prev.archived_clades)

        # Step 1: Detach node_id from old_parent_id and attach under new_parent_id
        rule_remap: dict[tuple[str, str], list[tuple[str, str]]] = defaultdict(list)
        old_moved_edge = f"{old_parent_id}->{node_id}"
        new_moved_edge = f"{new_parent_id}->{node_id}"
        moved_rules = new_branch_rules.pop(old_moved_edge, ())
        new_nodes[node_id] = prev.nodes[node_id].model_copy(update={"parent_id": new_parent_id})
        new_nodes[new_parent_id] = prev.nodes[new_parent_id].model_copy(
            update={"children": (*prev.nodes[new_parent_id].children, node_id)}
        )
        new_branch_rules[new_moved_edge] = moved_rules
        for r in moved_rules:
            if r.status != "needs_reorientation":
                rule_remap[(old_moved_edge, r.rule_id)].append((new_moved_edge, r.rule_id))

        # Step 2: Update or collapse old_parent_id
        if len(remaining_old_children) >= 2:
            new_nodes[old_parent_id] = prev.nodes[old_parent_id].model_copy(
                update={"children": remaining_old_children}
            )
            collapsed_holder["parent_id"] = None
            collapsed_holder["archive_id"] = None
            new_focus = (new_parent_id,)
        else:
            # Collapse unary old_parent_id into its parent (grandparent_id)
            survivor_id = remaining_old_children[0]
            old_p = prev.nodes[old_parent_id]
            assert old_p.parent_id is not None
            grandparent_id = old_p.parent_id
            old_p_leaves = tuple(sorted(_descendant_leaves(prev.nodes, old_parent_id)))

            gp = new_nodes[grandparent_id]
            new_gp_children = tuple(
                survivor_id if c == old_parent_id else c for c in gp.children
            )
            new_nodes[grandparent_id] = gp.model_copy(update={"children": new_gp_children})
            new_nodes[survivor_id] = new_nodes[survivor_id].model_copy(
                update={"parent_id": grandparent_id}
            )
            del new_nodes[old_parent_id]
            new_proto_lexicons.pop(old_parent_id, None)

            gp_edge = f"{grandparent_id}->{old_parent_id}"
            surv_edge = f"{old_parent_id}->{survivor_id}"
            new_surv_edge = f"{grandparent_id}->{survivor_id}"
            gp_to_old = new_branch_rules.pop(gp_edge, ())
            old_to_surv = new_branch_rules.pop(surv_edge, ())
            merged_surv, prov_surv = _merge_rule_tuples_with_provenance(
                gp_edge, gp_to_old, surv_edge, old_to_surv, alloc
            )
            new_branch_rules[new_surv_edge] = merged_surv
            for old_k, new_rid in prov_surv:
                rule_remap[old_k].append((new_surv_edge, new_rid))

            arch_id = alloc.next_archived_clade_id()
            collapsed_holder["parent_id"] = old_parent_id
            collapsed_holder["archive_id"] = arch_id
            new_archived.append(
                ArchivedCladeRecord(
                    archive_id=arch_id,
                    dissolved_node_id=old_parent_id,
                    member_children=old_p.children,
                    member_leaf_ids=old_p_leaves,
                    proposed_at_rev=old_p.created_at_rev,
                    dissolved_at_rev=prev.rev + 1,
                    original_rationale=(
                        old_p.rationale.strip()
                        or f"Clade {old_parent_id} proposed at rev={old_p.created_at_rev}."
                    ),
                    defining_rules_attempted=tuple(f"{r.rule_id}: {r.dsl}" for r in gp_to_old),
                    conflict_evidence_summary=(
                        f"Auto-collapsed unary parent {old_parent_id} after moving {node_id} -> {new_parent_id}."
                    ),
                    dissolution_rationale=rationale,
                )
            )
            new_focus = _clean_focus_after_node_removal(
                (new_parent_id,), old_parent_id, grandparent_id, new_nodes
            )

        updated_borrowings, borrowings_changed = _remap_borrowings_after_topology_edit(
            prev,
            new_nodes,
            new_branch_rules,
            rule_remap=rule_remap,
            clear_unmapped=True,
        )
        delta: dict[str, Any] = {
            "nodes": new_nodes,
            "branch_rules": new_branch_rules,
            "node_proto_lexicons": new_proto_lexicons,
            "archived_clades": tuple(new_archived),
            "active_focus_node_ids": new_focus,
        }
        if borrowings_changed:
            delta["borrowings"] = updated_borrowings
        return delta

    commit = workspace.commit_mutation(
        "move_subclade",
        rationale,
        _apply,
        summary=f"Moved {node_id} from {old_parent_id} to {new_parent_id}",
    )
    _sync_units_v3_maps_after_topology_change(workspace)
    return {
        "rev": commit.rev,
        "status": commit.status,
        "node_id": node_id,
        "old_parent_id": old_parent_id,
        "new_parent_id": new_parent_id,
        "collapsed_unary_parent_id": collapsed_holder["parent_id"],
        "collapsed_archive_id": collapsed_holder["archive_id"],
        "topology_ascii": render_topology_ascii(
            workspace.current_snapshot.nodes, workspace.taxa_by_id
        ),
        "summary": commit.summary,
        "board_delta": commit.board_delta,
    }


# =============================================================================
# 5. diagnose_root_asymmetries (Read-Only, ZERO Branch Lengths)
# =============================================================================

@dataclass(frozen=True)
class _RootCandidateSpec:
    candidate_id: str
    target_mode: Literal["split_edge", "promote_node_to_root"]
    edge_parent_id: str | None
    edge_child_id: str | None
    promote_node_id: str | None
    is_current_root: bool
    primary_subtrees: tuple[frozenset[str], ...]
    oriented_children: dict[str, tuple[str, ...]]
    root_key: str
    pinned_steiner_node: str | None = None


def _build_undirected_tree(
    nodes: Mapping[str, TreeNodeState],
) -> tuple[dict[str, list[str]], dict[tuple[str, str], tuple[str, str]]]:
    """Build unrooted tree adjacency (collapsing binary Root into a direct edge between its 2 children)."""
    adj: dict[str, list[str]] = defaultdict(list)
    edge_origin: dict[tuple[str, str], tuple[str, str]] = {}

    root = nodes["Root"]
    collapse_binary_root = len(root.children) == 2

    for nid, node in nodes.items():
        if node.is_leaf:
            continue
        if nid == "Root" and collapse_binary_root:
            c1, c2 = node.children
            adj[c1].append(c2)
            adj[c2].append(c1)
            edge_origin[(c1, c2)] = ("Root", c2)
            edge_origin[(c2, c1)] = ("Root", c1)
            continue
        for c in node.children:
            adj[nid].append(c)
            adj[c].append(nid)
            edge_origin[(nid, c)] = (nid, c)
            edge_origin[(c, nid)] = (nid, c)

    return dict(adj), edge_origin


def _orient_from_split_edge(
    adj: Mapping[str, Sequence[str]],
    nodes: Mapping[str, TreeNodeState],
    u: str,
    v: str,
) -> tuple[dict[str, tuple[str, ...]], tuple[frozenset[str], frozenset[str]]]:
    """Orient unrooted tree from synthetic root '__R__' inserted between u and v."""
    children: dict[str, tuple[str, ...]] = {"__R__": (u, v)}
    visited = {"__R__", u, v}

    def _dfs(curr: str) -> frozenset[str]:
        kids = [nb for nb in adj[curr] if nb not in visited]
        for k in kids:
            visited.add(k)
        children[curr] = tuple(kids)
        if not kids:
            return frozenset({curr}) if nodes[curr].is_leaf else frozenset()
        leaves: set[str] = set()
        for k in kids:
            leaves.update(_dfs(k))
        return frozenset(leaves)

    leaves_u = _dfs(u)
    leaves_v = _dfs(v)
    return children, (leaves_u, leaves_v)


def _orient_from_promoted_node(
    adj: Mapping[str, Sequence[str]],
    nodes: Mapping[str, TreeNodeState],
    root_node: str,
) -> tuple[dict[str, tuple[str, ...]], tuple[frozenset[str], ...]]:
    """Orient unrooted tree directly from internal node ``root_node`` (root polytomy)."""
    children: dict[str, tuple[str, ...]] = {}
    visited = {root_node}

    def _dfs(curr: str) -> frozenset[str]:
        kids = [nb for nb in adj[curr] if nb not in visited]
        for k in kids:
            visited.add(k)
        children[curr] = tuple(kids)
        if not kids:
            return frozenset({curr}) if nodes[curr].is_leaf else frozenset()
        leaves: set[str] = set()
        for k in kids:
            leaves.update(_dfs(k))
        return frozenset(leaves)

    subtrees: list[frozenset[str]] = []
    root_kids = list(adj[root_node])
    children[root_node] = tuple(root_kids)
    for k in root_kids:
        visited.add(k)
    for k in root_kids:
        subtrees.append(_dfs(k))
    return children, tuple(subtrees)


def _enumerate_root_candidates(
    nodes: Mapping[str, TreeNodeState],
) -> list[_RootCandidateSpec]:
    """Enumerate deduplicated unrooted-edge (split_edge) and internal-node (promote) root candidates."""
    adj, _ = _build_undirected_tree(nodes)
    root = nodes["Root"]
    binary_root = len(root.children) == 2
    candidates: list[_RootCandidateSpec] = []
    seen_bipartitions: set[frozenset[frozenset[str]]] = set()

    # 1. Candidate unrooted edges (split_edge)
    for nid, node in sorted(nodes.items()):
        if node.is_leaf:
            continue
        for child_id in node.children:
            if nid == "Root" and binary_root:
                # Both (Root, c1) and (Root, c2) represent the same unrooted root edge
                u, v = root.children
                oriented, (lu, lv) = _orient_from_split_edge(adj, nodes, u, v)
                bipart = frozenset({lu, lv})
                if bipart in seen_bipartitions:
                    continue
                seen_bipartitions.add(bipart)
                candidates.append(
                    _RootCandidateSpec(
                        candidate_id=f"split_edge:{u}<->{v}",
                        target_mode="split_edge",
                        edge_parent_id="Root",
                        edge_child_id=u,
                        promote_node_id=None,
                        is_current_root=True,
                        primary_subtrees=(lu, lv),
                        oriented_children=oriented,
                        root_key="__R__",
                    )
                )
            else:
                oriented, (lu, lv) = _orient_from_split_edge(adj, nodes, nid, child_id)
                bipart = frozenset({lu, lv})
                if bipart in seen_bipartitions:
                    continue
                seen_bipartitions.add(bipart)
                candidates.append(
                    _RootCandidateSpec(
                        candidate_id=f"split_edge:{nid}->{child_id}",
                        target_mode="split_edge",
                        edge_parent_id=nid,
                        edge_child_id=child_id,
                        promote_node_id=None,
                        is_current_root=False,
                        primary_subtrees=(lu, lv),
                        oriented_children=oriented,
                        root_key="__R__",
                        pinned_steiner_node=(nid if len(node.children) >= 3 else None),
                    )
                )

    # 2. Candidate internal nodes (promote_node_to_root, unrooted degree >= 3)
    for nid, node in sorted(nodes.items()):
        if node.is_leaf:
            continue
        if nid == "Root" and binary_root:
            continue  # binary Root is already represented by its unrooted split_edge
        if len(adj.get(nid, ())) < 3:
            continue
        oriented, subtrees = _orient_from_promoted_node(adj, nodes, nid)
        candidates.append(
            _RootCandidateSpec(
                candidate_id=f"promote_node:{nid}",
                target_mode="promote_node_to_root",
                edge_parent_id=None,
                edge_child_id=None,
                promote_node_id=nid,
                is_current_root=(nid == "Root"),
                primary_subtrees=subtrees,
                oriented_children=oriented,
                root_key=nid,
            )
        )

    return candidates


def _sankoff_directional_cost(
    oriented_children: Mapping[str, tuple[str, ...]],
    root_key: str,
    pat: _CorrespondencePattern,
    *,
    paragoge_symmetric: bool = False,
    pinned_steiner_node: str | None = None,
) -> float:
    """Compute exact minimum directional Sankoff parsimony cost for one pattern on one rooted tree.

    When ``pinned_steiner_node`` is set (for ``split_edge(P -> C_i)`` on a degree ``>= 3``
    polytomy ``P``), pins ``state(P) == state(root_key)`` so inventing an unverified
    ``Former_Root`` Steiner node receives zero free directional-parsimony bonus over
    ``promote_node_to_root(P)``.
    """
    observed = set(pat.reflexes.values())
    states = _candidate_ancestral_states(observed)
    inf = 1e9

    def _dp(u: str) -> dict[str | None, float]:
        kids = oriented_children.get(u, ())
        if not kids:
            # Leaf taxon
            if u not in pat.reflexes:
                return {s: 0.0 for s in states}
            leaf_val = pat.reflexes[u]
            return {s: (0.0 if s == leaf_val else inf) for s in states}

        child_dps = [(k, _dp(k)) for k in kids]
        result: dict[str | None, float] = {}
        for s in states:
            total = 0.0
            for k, cdp in child_dps:
                if u == root_key and pinned_steiner_node is not None and k == pinned_steiner_node:
                    total += cdp.get(s, inf)
                    continue
                best_child = inf
                for s_child, c_cost in cdp.items():
                    if c_cost >= inf:
                        continue
                    step_cost, _ = _directional_change_cost(
                        s,
                        s_child,
                        right_front_ratio=pat.right_front_ratio,
                        word_final_ratio=pat.word_final_ratio,
                        intervocalic_ratio=pat.intervocalic_ratio,
                        paragoge_symmetric=paragoge_symmetric,
                    )
                    cand_total = c_cost + step_cost
                    if cand_total < best_child:
                        best_child = cand_total
                total += best_child
            result[s] = total
        return result

    root_dp = _dp(root_key)
    return min(root_dp.values()) if root_dp else 0.0


def _detect_lost_trigger_witnesses(
    patterns: Sequence[_CorrespondencePattern],
    *,
    active_forms: Sequence[_ActiveForm] = (),
) -> list[dict[str, Any]]:
    """Detect regular word-edge vowel deletion columns while recognizing predictable paragoge.

    Marks a single-survivor word-edge ``[V, None, ...]`` pattern ``paragoge_apocope_symmetric``
    ONLY when:
    1. Across ALL single-survivor word-edge vowel columns for that taxon (``len(present) == 1``
       and ``len(deleted) >= 1``, total ``>= 3``), the vowel is predictable — either a uniform
       default epenthetic vowel (``top_share >= 0.75``) OR an echo-vowel copy of the preceding
       stem vowel (``echo_share >= 0.75``, catching ``puk > puku, pit > piti, tal > tala``); AND
    2. The solo taxon exhibits generalized coda-avoidance / paragogic distribution (low
       obstruent-coda rate ``<= 0.25`` when active forms are available, and final ``-V``
       specifically clustered after stem consonants where peers end in ``C#``) rather than
       diverse unpredictable lexical final vowels.
    """
    from cognate_reconstruction.phonology.conservatism import (
        _clean_non_tone,
        _is_predictable_paragoge_peer,
    )
    from cognate_reconstruction.phonology.features import segment_matches_builtin_class

    obstruent_coda_rate_by_taxon: dict[str, float] = {}
    predictable_paragoge_by_taxon: dict[str, bool] = {}
    confirmed_paragogic_vowels_by_taxon: dict[str, set[str]] = defaultdict(set)
    confirmed_echo_paragogic_taxa: set[str] = set()
    active_taxon_ids: set[str] = set()
    if active_forms:
        by_tid_segs: dict[str, list[tuple[str, ...]]] = defaultdict(list)
        by_tid_clean: dict[str, list[tuple[str, ...]]] = defaultdict(list)
        for af in active_forms:
            if af.segments:
                active_taxon_ids.add(af.taxon_id)
                by_tid_segs[af.taxon_id].append(af.segments)
                cleaned = _clean_non_tone(af.segments)
                if cleaned:
                    by_tid_clean[af.taxon_id].append(cleaned)
        for tid, seg_list in by_tid_segs.items():
            obs_codas = sum(
                1 for segs in seg_list if segment_matches_builtin_class(segs[-1], "OBSTRUENT")
            )
            obs_rate = obs_codas / float(len(seg_list))
            obstruent_coda_rate_by_taxon[tid] = obs_rate
            cleaned_list = by_tid_clean.get(tid, ())
            is_para = _is_predictable_paragoge_peer(cleaned_list)
            predictable_paragoge_by_taxon[tid] = is_para
            if is_para and obs_rate <= 0.25:
                vf_counts = Counter(
                    w[-1] for w in cleaned_list if w and is_vowel_segment(w[-1])
                )
                n_vf = sum(vf_counts.values())
                if n_vf >= 4:
                    top_v, top_cnt = vf_counts.most_common(1)[0]
                    if (top_cnt / float(n_vf)) >= 0.80:
                        confirmed_paragogic_vowels_by_taxon[tid].add(
                            strip_stress_marks(_norm_tok(top_v))
                        )
                    else:
                        confirmed_echo_paragogic_taxa.add(tid)
                else:
                    confirmed_echo_paragogic_taxa.add(tid)

    pattern_taxa: set[str] = set()
    for pat in patterns:
        pattern_taxa.update(pat.reflexes.keys())
    total_active_taxa = max(len(active_taxon_ids), len(pattern_taxa), 1)
    max_paragoge_group_size = max(1, total_active_taxa // 2)

    lost_triggers: list[dict[str, Any]] = []
    # Track per-taxon word-edge vowel distributions across single-taxon and minority
    # multi-taxon [V, None, ...] patterns (1 <= len(non_null_taxa) <= max(1, total // 2))
    # so uniform/echo paragogic clades are discounted while diverse-vowel retention is preserved.
    edge_vowel_counts: dict[str, Counter[str]] = defaultdict(Counter)
    edge_echo_hits: Counter[str] = Counter()
    edge_echo_total: Counter[str] = Counter()
    # raw_entries holds (entry, is_edge_candidate, per_taxon_vowel, per_taxon_echo)
    raw_entries: list[
        tuple[dict[str, Any], bool, dict[str, str], dict[str, tuple[int, int]]]
    ] = []

    for pat in patterns:
        if pat.support < 2:
            continue
        null_taxa = frozenset(t for t, v in pat.reflexes.items() if v is None)
        non_null_taxa = frozenset(t for t, v in pat.reflexes.items() if v is not None)
        if not null_taxa or not non_null_taxa:
            continue
        non_null_vals = {pat.reflexes[t] for t in non_null_taxa if pat.reflexes[t] is not None}
        if not (pat.word_final_ratio >= 0.70 and all(_is_vowel(v) for v in non_null_vals)):
            continue
        # Require gaps on deleted_taxa to genuinely sit word-finally (right_context == "#")
        # on >= 70% of witnesses so medial alignment gaps (e.g. o None h) never fire apocope vetoes.
        if pat.witnesses:
            del_final_hits = sum(
                1
                for w in pat.witnesses
                if all(w.right_context.get(dt) == "#" for dt in null_taxa)
            )
            if (del_final_hits / float(len(pat.witnesses))) < 0.70:
                continue

        preserved_vowel_by_taxon = {
            t: str(pat.reflexes[t]) for t in non_null_taxa if pat.reflexes[t] is not None
        }
        is_edge_candidate = False
        per_taxon_echo: dict[str, tuple[int, int]] = {}
        if (
            1 <= len(non_null_taxa) <= max_paragoge_group_size
            and len(null_taxa) >= len(non_null_taxa)
            and len(non_null_vals) <= 2
            and pat.witnesses
        ):
            n_w = float(len(pat.witnesses))
            all_taxa_edge_shaped = True
            taxon_after_c_flag: dict[str, bool] = {}
            for pres_t in sorted(non_null_taxa):
                t_val = preserved_vowel_by_taxon[pres_t]
                after_c_final = 0
                before_c_init = 0
                peer_c_final_hits = 0
                t_eh = 0
                t_et = 0
                for w in pat.witnesses:
                    ltok = w.left_context.get(pres_t, "#")
                    rtok = w.right_context.get(pres_t, "#")
                    if rtok == "#" and ltok != "#" and not _is_vowel(ltok):
                        after_c_final += 1
                        pv = w.prev_vowel.get(pres_t)
                        if pv is not None:
                            t_et += 1
                            if _norm_tok(pv) == _norm_tok(t_val):
                                t_eh += 1
                        if any(
                            w.right_context.get(dt, "#") == "#"
                            and w.left_context.get(dt, "#") != "#"
                            and not _is_vowel(w.left_context.get(dt, "#"))
                            for dt in null_taxa
                        ):
                            peer_c_final_hits += 1
                    elif ltok == "#" and rtok != "#" and not _is_vowel(rtok):
                        before_c_init += 1

                is_after_c = (
                    (after_c_final / n_w) >= 0.70 and (peer_c_final_hits / n_w) >= 0.65
                )
                is_before_c = (before_c_init / n_w) >= 0.70
                if not (is_after_c or is_before_c):
                    all_taxa_edge_shaped = False
                    break
                taxon_after_c_flag[pres_t] = is_after_c
                per_taxon_echo[pres_t] = (t_eh, t_et)

            if all_taxa_edge_shaped:
                is_edge_candidate = True
                for pres_t, t_val in preserved_vowel_by_taxon.items():
                    edge_vowel_counts[pres_t][t_val] += pat.support
                    if taxon_after_c_flag.get(pres_t, False):
                        t_eh, t_et = per_taxon_echo[pres_t]
                        edge_echo_hits[pres_t] += t_eh
                        edge_echo_total[pres_t] += t_et

        entry = {
            "pattern_id": pat.pattern_id,
            "support": pat.support,
            "deleted_taxa": null_taxa,
            "preserved_taxa": non_null_taxa,
            "preserved_vowel_by_taxon": preserved_vowel_by_taxon,
            "deleted_segments": sorted(non_null_vals),
            "paragoge_apocope_symmetric": False,
            "description": (
                f"{pat.pattern_id} (support={pat.support}): final vowel(s) "
                f"{sorted(non_null_vals)} absent in {sorted(null_taxa)} "
                f"and present in {sorted(non_null_taxa)}."
            ),
        }
        raw_entries.append(
            (entry, is_edge_candidate, preserved_vowel_by_taxon, per_taxon_echo)
        )

    for entry, is_edge_cand, pres_v_map, per_t_echo in raw_entries:
        if is_edge_cand and pres_v_map:
            n_distinct_vals = len(set(pres_v_map.values()))
            all_confirmed = True
            any_echo = False
            any_uniform = False
            taxon_is_echo: dict[str, bool] = {}
            for pres_t, t_val in pres_v_map.items():
                obs_coda_rate = obstruent_coda_rate_by_taxon.get(pres_t, 0.0)
                if obs_coda_rate > 0.25:
                    all_confirmed = False
                    break
                v_counts = edge_vowel_counts.get(pres_t)
                total_edge = sum(v_counts.values()) if v_counts else 0
                top_share = (
                    (v_counts[t_val] / float(total_edge))
                    if (v_counts and total_edge > 0)
                    else 0.0
                )
                is_uniform = total_edge >= 3 and top_share >= 0.75
                taxon_et = edge_echo_total.get(pres_t, 0)
                taxon_echo_share = (
                    (edge_echo_hits.get(pres_t, 0) / float(taxon_et))
                    if taxon_et > 0
                    else 0.0
                )
                pat_eh, pat_et = per_t_echo.get(pres_t, (0, 0))
                pat_echo_share = (pat_eh / float(pat_et)) if pat_et > 0 else 0.0
                is_echo = (
                    taxon_et >= 3
                    and taxon_echo_share >= 0.75
                    and pat_et >= 1
                    and pat_echo_share >= 0.75
                )
                taxon_is_echo[pres_t] = is_echo
                is_paragoge_peer = predictable_paragoge_by_taxon.get(pres_t, False)
                if n_distinct_vals >= 2:
                    # Two distinct vowels in a mixed [V, None] pattern require each taxon to be
                    # individually confirmed as a predictable-paragoge peer when active forms are
                    # available (preventing a genuine vowel-retaining clade like -o in {L03, L15}
                    # from being misclassified as paragogic alongside a -i paragogic clade).
                    if active_forms:
                        if not is_paragoge_peer:
                            all_confirmed = False
                            break
                    elif not is_uniform:
                        all_confirmed = False
                        break
                    any_uniform = True
                else:
                    if not (is_uniform or is_echo or is_paragoge_peer):
                        all_confirmed = False
                        break
                    if is_echo and not is_uniform:
                        any_echo = True
                    else:
                        any_uniform = True
            if all_confirmed:
                entry["paragoge_apocope_symmetric"] = True
                for pres_t, t_val in pres_v_map.items():
                    confirmed_paragogic_vowels_by_taxon[pres_t].add(
                        strip_stress_marks(_norm_tok(t_val))
                    )
                    if taxon_is_echo.get(pres_t, False):
                        confirmed_echo_paragogic_taxa.add(pres_t)
                scope = "single-taxon" if len(pres_v_map) == 1 else "multi-taxon"
                kind = "echo-vowel" if (any_echo and not any_uniform) else "uniform"
                entry["description"] += (
                    f" [discounted: {scope} {kind} word-edge vowel is "
                    "paragoge/apocope-symmetric]"
                )
        lost_triggers.append(entry)

    # Strip confirmed paragogic passenger taxa from mixed word-final [V, None, ...]
    # patterns so downstream rooting evaluates lost-trigger credit/penalties purely
    # on genuine vowel-retaining non-paragogic taxa (and marks any all-passenger
    # residual pattern paragoge_apocope_symmetric=True).
    for entry in lost_triggers:
        if entry["paragoge_apocope_symmetric"]:
            continue
        pres_v_map_e: dict[str, str] = entry["preserved_vowel_by_taxon"]
        if not pres_v_map_e:
            continue
        paragogic_passengers = frozenset(
            t
            for t, v in pres_v_map_e.items()
            if obstruent_coda_rate_by_taxon.get(t, 0.0) <= 0.25
            and (
                t in confirmed_echo_paragogic_taxa
                or strip_stress_marks(_norm_tok(v))
                in confirmed_paragogic_vowels_by_taxon.get(t, ())
            )
        )
        if not paragogic_passengers:
            continue
        non_null_non_paragogic = entry["preserved_taxa"] - paragogic_passengers
        if not non_null_non_paragogic:
            entry["paragoge_apocope_symmetric"] = True
            scope = "single-taxon" if len(pres_v_map_e) == 1 else "multi-taxon"
            entry["description"] += (
                f" [discounted: {scope} confirmed paragogic word-edge vowel is "
                "paragoge/apocope-symmetric]"
            )
        else:
            new_pres_v_map = {
                t: v for t, v in pres_v_map_e.items() if t in non_null_non_paragogic
            }
            new_del_segs = sorted(set(new_pres_v_map.values()))
            entry["preserved_taxa"] = non_null_non_paragogic
            entry["preserved_vowel_by_taxon"] = new_pres_v_map
            entry["deleted_segments"] = new_del_segs
            entry["description"] = (
                f"{entry['pattern_id']} (support={entry['support']}): final vowel(s) "
                f"{new_del_segs} absent in {sorted(entry['deleted_taxa'])} "
                f"and present in {sorted(non_null_non_paragogic)} "
                f"[stripped confirmed paragogic passengers {sorted(paragogic_passengers)}]."
            )
    return lost_triggers


def _extract_paradigm_ir_signals(
    workspace: FamilyWorkspace,
) -> list[dict[str, Any]]:
    """Optional Sturtevant paradigm internal-reconstruction signal extractor (when include_paradigms=True)."""
    wl = workspace.wordlist_input
    if not wl.include_paradigms or not wl.paradigms:
        return []

    from cognate_reconstruction.morphology.internal_reconstruction import (
        analyze_family_paradigms,
    )

    ir_report = analyze_family_paradigms(wl.paradigms)
    signals: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str, str]] = set()
    for sig in ir_report.signals:
        key = (sig.variety_id, sig.neutralized_segment, sig.alternating_segment)
        seen_keys.add(key)
        signals.append(
            {
                "variety_id": sig.variety_id,
                "position": sig.position,
                "citation_final": sig.neutralized_segment,
                "inflected_stem_final": sig.alternating_segment,
                "proposed_underlying_segment": sig.proposed_underlying_segment,
                "alternating_count": sig.alternating_count,
                "non_alternating_count": sig.non_alternating_count,
                "fisher_p_value": sig.fisher_p_value,
                "log_bayes_factor": sig.log_bayes_factor,
                "inferred_direction": sig.directionality_evidence,
            }
        )

    for paradigm in wl.paradigms:
        if len(paradigm.cells) < 2:
            continue
        citation = next((c for c in paradigm.cells if c.is_citation), paradigm.cells[0])
        cit_segs = tuple(
            cleaned
            for s in reattach_standalone_stress_tokens(citation.segments)
            if s not in citation.morphological_boundary_tokens
            and (cleaned := strip_stress_marks(_norm_tok(s)).strip())
        )
        if not cit_segs:
            continue
        cit_final = cit_segs[-1]
        for cell in paradigm.cells:
            if cell.cell_form_id == citation.cell_form_id:
                continue
            cell_segs = tuple(
                cleaned
                for s in reattach_standalone_stress_tokens(cell.segments)
                if s not in cell.morphological_boundary_tokens
                and (cleaned := strip_stress_marks(_norm_tok(s)).strip())
            )
            # Detect stem-final devoicing / loss recovered before a suffix:
            # e.g. citation ends in 't' while suffixed cell has 'd' at len(cit_segs)-1 followed by vowel suffix
            if len(cell_segs) > len(cit_segs) and cell_segs[: len(cit_segs) - 1] == cit_segs[:-1]:
                stem_final = cell_segs[len(cit_segs) - 1]
                if stem_final != cit_final and _VOICED_TO_VOICELESS.get(stem_final) == cit_final:
                    if (paradigm.variety_id, cit_final, stem_final) not in seen_keys:
                        signals.append(
                            {
                                "variety_id": paradigm.variety_id,
                                "concept_id": paradigm.concept_id,
                                "citation_final": cit_final,
                                "inflected_stem_final": stem_final,
                                "inferred_direction": f"*{stem_final} > {cit_final} / _ # (final devoicing neutralized in citation)",
                            }
                        )
                    break
    return signals


def diagnose_root_asymmetries(
    workspace: FamilyWorkspace,
    *,
    include_paradigms: bool = False,
    max_candidates: int = 10,
) -> dict[str, Any]:
    """Score every unrooted edge and internal node purely by comparative asymmetry (ZERO branch lengths)."""
    snap = workspace.current_snapshot
    patterns, mergers = _extract_correspondence_patterns(workspace)
    active_forms = _resolve_active_forms(workspace)
    lost_triggers = _detect_lost_trigger_witnesses(patterns, active_forms=active_forms)
    paradigm_signals = (
        _extract_paradigm_ir_signals(workspace) if include_paradigms else []
    )
    candidates = _enumerate_root_candidates(snap.nodes)

    # Variable patterns for directional Sankoff parsimony
    variable_patterns = [
        p for p in patterns if len(set(p.reflexes.values())) >= 2
    ]
    symmetric_paragoge_pids = frozenset(
        lt["pattern_id"] for lt in lost_triggers if lt.get("paragoge_apocope_symmetric", False)
    )

    # Collect explicit branch-rule merger hints if already authored on branches
    candidate_inv = _collect_workspace_candidate_inventory(workspace)
    branch_merger_notes: list[str] = []
    for edge_key, rules in sorted(snap.branch_rules.items()):
        for r in rules:
            pr = _parse_simple_dsl(r, candidate_inventory=candidate_inv)
            if pr and pr.is_unconditional and not pr.is_deletion and pr.target_tokens != pr.replacement_tokens:
                branch_merger_notes.append(f"{edge_key} {r.rule_id}: {r.dsl}")

    def _contract_candidate_tree(
        oriented_children: Mapping[str, tuple[str, ...]],
        root_key: str,
    ) -> tuple[dict[str, tuple[str, ...]], str, dict[str, frozenset[str]]]:
        """Contract degree-2 unary pass-through nodes and precompute leaf sets per node."""

        def _resolve_unary(u: str) -> str:
            cur = u
            seen: set[str] = set()
            while cur not in seen:
                seen.add(cur)
                kids = oriented_children.get(cur, ())
                if len(kids) == 1:
                    cur = kids[0]
                else:
                    break
            return cur

        c_root = _resolve_unary(root_key)
        c_children: dict[str, tuple[str, ...]] = {}
        stack = [c_root]
        visited: set[str] = set()
        while stack:
            u = stack.pop()
            if u in visited:
                continue
            visited.add(u)
            resolved_kids = tuple(_resolve_unary(k) for k in oriented_children.get(u, ()))
            c_children[u] = resolved_kids
            for rk in resolved_kids:
                if rk not in visited:
                    stack.append(rk)

        leaves_under: dict[str, frozenset[str]] = {}

        def _collect_leaves(u: str) -> frozenset[str]:
            if u in leaves_under:
                return leaves_under[u]
            kids = c_children.get(u, ())
            if not kids:
                res = (
                    frozenset({u})
                    if (u in snap.nodes and snap.nodes[u].is_leaf)
                    else frozenset()
                )
            else:
                acc: set[str] = set()
                for k in kids:
                    acc.update(_collect_leaves(k))
                res = frozenset(acc)
            leaves_under[u] = res
            return res

        _collect_leaves(c_root)
        return c_children, c_root, leaves_under

    # Identify confirmed paragogic taxa (uniform/echo paragoge with low obstruent codas
    # or confirmed in paragoge_apocope_symmetric patterns) so mixed patterns (e.g. paragogic
    # passengers riding alongside a single non-paragogic taxon) strip those passengers cleanly.
    from cognate_reconstruction.phonology.conservatism import (
        _clean_non_tone,
        _is_predictable_paragoge_peer,
    )
    from cognate_reconstruction.phonology.features import segment_matches_builtin_class

    confirmed_paragogic_set: set[str] = set()
    for lt in lost_triggers:
        if lt.get("paragoge_apocope_symmetric", False):
            confirmed_paragogic_set.update(lt["preserved_taxa"])
    if active_forms:
        _by_tid_raw: dict[str, list[tuple[str, ...]]] = defaultdict(list)
        _by_tid_clean: dict[str, list[tuple[str, ...]]] = defaultdict(list)
        for af in active_forms:
            if af.segments:
                _by_tid_raw[af.taxon_id].append(af.segments)
                cleaned = _clean_non_tone(af.segments)
                if cleaned:
                    _by_tid_clean[af.taxon_id].append(cleaned)
        for tid, seg_list in _by_tid_raw.items():
            obs_rate = sum(
                1 for segs in seg_list if segment_matches_builtin_class(segs[-1], "OBSTRUENT")
            ) / float(len(seg_list))
            if obs_rate <= 0.25 and _is_predictable_paragoge_peer(_by_tid_clean.get(tid, ())):
                confirmed_paragogic_set.add(tid)
    confirmed_paragogic_taxa = frozenset(confirmed_paragogic_set)

    # Precompute distinct non-symmetric final-vowel types preserved per lone-survivor taxon
    # (after stripping confirmed_paragogic_taxa passengers) so single-vowel partial-coverage
    # lone survivors cannot fire an unconditioned epenthesis veto, while diverse-vowel lone
    # survivors (e.g. -a/-i/-u) retain full apocope polarity.
    lone_survivor_vowel_types: dict[str, set[str]] = defaultdict(set)
    for lt in lost_triggers:
        if lt.get("paragoge_apocope_symmetric", False):
            continue
        lt_pres_non_para = lt["preserved_taxa"] - confirmed_paragogic_taxa
        if len(lt_pres_non_para) == 1:
            solo_t = next(iter(lt_pres_non_para))
            pres_v_map = lt.get("preserved_vowel_by_taxon")
            if isinstance(pres_v_map, Mapping) and solo_t in pres_v_map:
                lone_survivor_vowel_types[solo_t].add(str(pres_v_map[solo_t]))
            else:
                lone_survivor_vowel_types[solo_t].update(lt["deleted_segments"])

    def _count_dollo_transitions(
        c_children: Mapping[str, tuple[str, ...]],
        c_root: str,
        leaves_under: Mapping[str, frozenset[str]],
        derived_taxa: frozenset[str],
        ancestral_taxa: frozenset[str],
    ) -> int:
        """Return exact Dollo irreversible 1->0 transition count on a candidate rooted tree.

        Under irreversible loss/merger (1 -> 0 allowed; unconditioned split/epenthesis
        0 -> 1 forbidden), every ancestor of an ``ancestral_taxa`` leaf must remain in
        state 1, so the minimum number of 1 -> 0 events equals the number of maximal
        subtrees containing >= 1 leaf of ``derived_taxa`` and 0 leaves of ``ancestral_taxa``.
        """
        transitions = 0

        def _dfs(u: str) -> None:
            nonlocal transitions
            u_leaves = leaves_under.get(u, frozenset())
            if not (u_leaves & derived_taxa):
                return
            if not (u_leaves & ancestral_taxa):
                transitions += 1
                return
            for k in c_children.get(u, ()):
                _dfs(k)

        _dfs(c_root)
        return transitions

    # Contract unary nodes (e.g. Former_Root pass-throughs) once per candidate tree so
    # u_lca, monophyly checks, and exact Dollo-excess baselines share one canonical tree.
    contracted_candidates = [
        _contract_candidate_tree(cand.oriented_children, cand.root_key)
        for cand in candidates
    ]
    min_dollo_by_merger: list[int] = [
        min(
            (
                _count_dollo_transitions(
                    cc, cr, lu, m.merged_taxa, m.distinguishing_taxa
                )
                for cc, cr, lu in contracted_candidates
            ),
            default=0,
        )
        for m in mergers
    ]
    min_dollo_by_lost_trigger: list[int] = [
        min(
            (
                _count_dollo_transitions(
                    cc, cr, lu, lt["deleted_taxa"], lt["preserved_taxa"]
                )
                for cc, cr, lu in contracted_candidates
            ),
            default=0,
        )
        for lt in lost_triggers
    ]

    scored_candidates: list[dict[str, Any]] = []
    for cand_idx, cand in enumerate(candidates):
        c_children, c_root, leaves_under = contracted_candidates[cand_idx]
        all_tree_leaves = leaves_under.get(c_root, frozenset())

        def _find_lca(target_taxa: frozenset[str]) -> str:
            best_u = c_root
            best_sz = len(all_tree_leaves) + 1
            for u, u_leaves in leaves_under.items():
                if target_taxa <= u_leaves and len(u_leaves) < best_sz:
                    best_u = u
                    best_sz = len(u_leaves)
            return best_u

        def _partitions_at_lca(u_lca: str) -> list[frozenset[str]]:
            parts = [
                leaves_under[k]
                for k in c_children.get(u_lca, ())
                if leaves_under.get(k)
            ]
            if u_lca != c_root:
                parent_comp = all_tree_leaves - leaves_under.get(u_lca, frozenset())
                if parent_comp:
                    parts.append(parent_comp)
            return parts

        # 1. Irreversible 2-to-1 Merger Asymmetry
        impossible_splits: list[str] = []
        polarized_mergers: list[str] = []
        merger_score = 0.0

        for m_idx, m in enumerate(mergers):
            u_lca = _find_lca(m.merged_taxa | m.distinguishing_taxa)
            u_parts = _partitions_at_lca(u_lca)
            subtrees_with_merged = [
                idx for idx, st in enumerate(u_parts) if st & m.merged_taxa
            ]
            subtrees_with_dist = [
                idx for idx, st in enumerate(u_parts) if st & m.distinguishing_taxa
            ]
            weight = math.log2(1.0 + min(m.support_a, m.support_b))
            # Soft statistical downweighting (never hard 0.0 erase on multi-taxon clades):
            # scale by (1 - 0.85 * TVD) when statistically significant (p_bonf < 0.02), and
            # suppress impossible_splits when p_bonf < 0.02 and TVD >= 0.65.
            if m.conditioning_p_value < 0.02:
                weight *= max(0.05, 1.0 - 0.85 * m.conditioning_separation)

            if len(subtrees_with_merged) >= 2 and len(subtrees_with_dist) == 1:
                if m.is_conditioned_split:
                    # Statistically significant conditioned split (p_bonf < 0.02, TVD >= 0.65):
                    # suppress impossible_splits veto so a private conditioned sound law does
                    # not force an impossible unconditioned 1-to-2 split penalty.
                    continue
                # Dollo-excess guard: if a polyphyletic parallel merger requires the exact
                # same minimum number of independent mergers across EVERY rooting of this
                # unrooted tree (excess == 0), this rooting adds zero extra mergers and does
                # not force an impossible unconditioned split.
                cand_dollo = _count_dollo_transitions(
                    c_children, c_root, leaves_under, m.merged_taxa, m.distinguishing_taxa
                )
                if cand_dollo <= min_dollo_by_merger[m_idx]:
                    continue
                # Merged taxa span >= 2 branches at u_lca while distinguishing taxa sit inside ONE branch ->
                # forces an IMPOSSIBLE unconditioned 1-to-2 split!
                merger_score -= 12.0 * weight
                impossible_splits.append(
                    f"Splits merged taxa {sorted(m.merged_taxa)} ({m.merged_reflex}) across root while "
                    f"confining distinguishing taxa {sorted(m.distinguishing_taxa)} "
                    f"({m.distinguished_reflexes[0]}/{m.distinguished_reflexes[1]}) to one subtree, "
                    f"forcing impossible unconditioned split {m.merged_reflex} -> "
                    f"{{{m.distinguished_reflexes[0]}, {m.distinguished_reflexes[1]}}} "
                    f"({m.pattern_a_id}[{m.support_a}] + {m.pattern_b_id}[{m.support_b}])."
                )
            elif (
                len(m.merged_taxa) >= 2
                and len(subtrees_with_merged) == 1
                and (set(subtrees_with_dist) - set(subtrees_with_merged))
            ):
                if m.is_conditioned_split and len(m.distinguishing_taxa) == 1:
                    # A statistically significant conditioned split confined to a single leaf
                    # must not pull root placement onto that leaf.
                    continue
                # Monophyly guard: merged_taxa must form a clean clade excluding all
                # distinguishing_taxa (prevents split_edge from getting fake polarized credit
                # by bundling paraphyletic areal-wave taxa alongside distinguishing taxa inside Former_Root).
                lca_m = _find_lca(m.merged_taxa)
                if leaves_under.get(lca_m, frozenset()) & m.distinguishing_taxa:
                    continue
                # Multi-taxon merged clade cleanly confined to one monophyletic branch;
                # contrast preserved outside it! (Single-leaf mergers cannot polarize root.)
                merger_score += 4.0 * weight
                polarized_mergers.append(
                    f"Cleanly polarizes irreversible merger {{{m.distinguished_reflexes[0]}, "
                    f"{m.distinguished_reflexes[1]}}} -> {m.merged_reflex} inside "
                    f"{sorted(m.merged_taxa)} ({m.pattern_a_id}[{m.support_a}] + {m.pattern_b_id}[{m.support_b}])."
                )

        # 2. Lost-Trigger / Counterbleeding Asymmetry (with matching u_lca & monophyly guard)
        lost_trigger_violations: list[str] = []
        lost_trigger_score = 0.0
        for lt_idx, lt in enumerate(lost_triggers):
            if lt.get("paragoge_apocope_symmetric", False):
                # Single-taxon uniform word-edge vowel ([V, None, ...]) is equally explained
                # by single-branch paragoge/prothesis (Ø > V / C _ #) vs multi-branch apocope.
                continue
            lt_del = lt["deleted_taxa"]
            lt_pres = lt["preserved_taxa"]
            u_lca_lt = _find_lca(lt_del | lt_pres)
            lt_parts = _partitions_at_lca(u_lca_lt)
            del_subtrees = [
                idx for idx, st in enumerate(lt_parts) if st & lt_del
            ]
            pres_subtrees = [
                idx for idx, st in enumerate(lt_parts) if st & lt_pres
            ]
            lt_w = math.log2(1.0 + lt["support"])
            remaining_non_para_pres = lt_pres - confirmed_paragogic_taxa
            if len(del_subtrees) >= 2 and len(pres_subtrees) == 1:
                if not remaining_non_para_pres:
                    continue
                if len(remaining_non_para_pres) == 1:
                    solo_t = next(iter(remaining_non_para_pres))
                    if len(lone_survivor_vowel_types.get(solo_t, ())) < 2:
                        continue
                lt_dollo = _count_dollo_transitions(
                    c_children, c_root, leaves_under, lt_del, lt_pres
                )
                if lt_dollo <= min_dollo_by_lost_trigger[lt_idx]:
                    continue
                lost_trigger_score -= 8.0 * lt_w
                lost_trigger_violations.append(
                    f"Rooting splits trigger-deleted taxa {sorted(lt_del)} across root, "
                    f"forcing unconditioned epenthesis of {lt['deleted_segments']} in {sorted(lt_pres)} "
                    f"({lt['pattern_id']})."
                )
            elif (
                len(lt_del) >= 2
                and len(del_subtrees) == 1
                and (set(pres_subtrees) - set(del_subtrees))
            ):
                if not remaining_non_para_pres:
                    continue
                lca_del = _find_lca(lt_del)
                if leaves_under.get(lca_del, frozenset()) & lt_pres:
                    continue
                lost_trigger_score += 1.5 * lt_w

        # 3. Directional Phonetic Naturalness (exact Sankoff directional parsimony; ZERO branch lengths)
        directional_cost_total = 0.0
        for pat in variable_patterns:
            p_cost = _sankoff_directional_cost(
                cand.oriented_children,
                cand.root_key,
                pat,
                paragoge_symmetric=(pat.pattern_id in symmetric_paragoge_pids),
                pinned_steiner_node=cand.pinned_steiner_node,
            )
            directional_cost_total += p_cost * math.log2(1.0 + pat.support)

        # Higher naturalness_score = better (lower directional cost)
        naturalness_score = -directional_cost_total

        # 4. Optional Paradigm IR adjustment (when include_paradigms=True)
        # Group neutralizations by (position, neutralized_segment, proposed_underlying_segment).
        # A single-taxon neutralization (len(sig_taxa) == 1) always falls inside 1 primary
        # subtree on every candidate rooting (vacuous constant offset), so require
        # len(sig_taxa) >= 2 and monophyly strictly below the candidate root.
        paradigm_score = 0.0
        if paradigm_signals and len(cand.primary_subtrees) >= 2:
            grouped_ir: dict[tuple[str, str, str], set[str]] = defaultdict(set)
            for sig in paradigm_signals:
                vid = str(sig.get("variety_id") or "")
                pos = str(sig.get("position") or "stem_final")
                neut = str(sig.get("neutralized_segment") or "")
                und = str(sig.get("proposed_underlying_segment") or "")
                if vid and neut and und:
                    grouped_ir[(pos, neut, und)].add(vid)
            all_cand_leaves = frozenset().union(*cand.primary_subtrees)
            for _ir_key, sig_taxa in grouped_ir.items():
                if len(sig_taxa) < 2:
                    continue
                inno_subtrees = [
                    idx for idx, st in enumerate(cand.primary_subtrees) if st & sig_taxa
                ]
                if len(inno_subtrees) == 1:
                    lca_inno = _find_lca(sig_taxa)
                    other_taxa = all_cand_leaves - sig_taxa
                    if (
                        lca_inno != cand.root_key
                        and not (leaves_under.get(lca_inno, frozenset()) & other_taxa)
                    ):
                        paradigm_score += 1.5 * len(sig_taxa)

        total_score = round(merger_score + lost_trigger_score + naturalness_score + paradigm_score, 4)

        scored_candidates.append(
            {
                "candidate_id": cand.candidate_id,
                "target_mode": cand.target_mode,
                "edge_parent_id": cand.edge_parent_id,
                "edge_child_id": cand.edge_child_id,
                "promote_node_id": cand.promote_node_id,
                "is_current_root": cand.is_current_root,
                "primary_subtrees": [sorted(st) for st in cand.primary_subtrees],
                "total_asymmetry_score": total_score,
                "merger_asymmetry_score": round(merger_score, 3),
                "lost_trigger_score": round(lost_trigger_score, 3),
                "directional_naturalness_score": round(naturalness_score, 3),
                "directional_parsimony_cost": round(directional_cost_total, 3),
                "paradigm_ir_score": round(paradigm_score, 3),
                "impossible_unconditioned_split_count": len(impossible_splits),
                "impossible_split_witnesses": impossible_splits,
                "polarized_merger_witnesses": polarized_mergers,
                "lost_trigger_violations": lost_trigger_violations,
            }
        )

    scored_candidates.sort(
        key=lambda item: (
            item["impossible_unconditioned_split_count"],
            -item["total_asymmetry_score"],
            0
            if item["is_current_root"]
            else (
                1
                if (
                    item["target_mode"] == "promote_node_to_root"
                    and item["promote_node_id"] is not None
                    and len(snap.nodes[item["promote_node_id"]].children) >= 3
                )
                else (2 if item["target_mode"] == "split_edge" else 3)
            ),
            item["candidate_id"],
        )
    )
    for rank_idx, cand_item in enumerate(scored_candidates, start=1):
        cand_item["rank"] = rank_idx

    # Determine honest root ambiguity: top candidate ties another equal-impossible-split
    # candidate closely; when differential merger + lost-trigger signal is negligible, scale
    # tie margin with directional naturalness (which grows linearly with taxon count K) so
    # parsimony noise never forces fake rooting (including polytomy split_edge vs promote_node).
    is_root_ambiguous = False
    ambiguity_reason: str | None = None
    if len(scored_candidates) >= 2:
        top1 = scored_candidates[0]
        imp1 = top1["impossible_unconditioned_split_count"]
        sig1 = top1["merger_asymmetry_score"] + top1["lost_trigger_score"]
        for alt in scored_candidates[1:]:
            imp2 = alt["impossible_unconditioned_split_count"]
            if imp2 != imp1:
                continue
            score_gap = abs(top1["total_asymmetry_score"] - alt["total_asymmetry_score"])
            sig2 = alt["merger_asymmetry_score"] + alt["lost_trigger_score"]
            sig_tol = max(0.75, 0.05 * max(abs(sig1), abs(sig2)))
            if abs(sig1 - sig2) < sig_tol:
                tie_margin = max(
                    0.75, 0.025 * abs(top1["directional_naturalness_score"])
                )
            else:
                tie_margin = 0.75
            if score_gap < tie_margin:
                is_root_ambiguous = True
                ambiguity_reason = (
                    f"Top root candidates {top1['candidate_id']} ({top1['total_asymmetry_score']}) "
                    f"and {alt['candidate_id']} ({alt['total_asymmetry_score']}) tie within margin "
                    f"(gap={score_gap:.3f} < {tie_margin:.3f}); pass declare_root_ambiguous=True on "
                    f"reroot_tree or finalize_reconstruction when retaining an honest root polytomy."
                )
                break
    elif len(scored_candidates) == 1:
        is_root_ambiguous = len(mergers) == 0 and len(lost_triggers) == 0

    if max_candidates <= 0:
        returned_candidates: list[dict[str, Any]] = []
    elif len(scored_candidates) <= max_candidates:
        returned_candidates = list(scored_candidates)
    else:
        returned_candidates = list(scored_candidates[:max_candidates])
        if not any(c.get("is_current_root") for c in returned_candidates):
            current_root_cand = next(
                (
                    c
                    for c in scored_candidates[max_candidates:]
                    if c.get("is_current_root")
                ),
                None,
            )
            if current_root_cand is not None:
                if max_candidates == 1:
                    returned_candidates = [scored_candidates[0], current_root_cand]
                else:
                    returned_candidates = [
                        *scored_candidates[: max_candidates - 1],
                        current_root_cand,
                    ]

    return {
        "rev": snap.rev,
        "uses_branch_lengths": False,
        "detected_merger_pairs": [
            {
                "pattern_a_id": m.pattern_a_id,
                "pattern_b_id": m.pattern_b_id,
                "merged_taxa": sorted(m.merged_taxa),
                "distinguishing_taxa": sorted(m.distinguishing_taxa),
                "merged_reflex": m.merged_reflex,
                "distinguished_reflexes": list(m.distinguished_reflexes),
                "support_a": m.support_a,
                "support_b": m.support_b,
                "shared_contexts": list(m.shared_contexts),
                "conditioning_separation": m.conditioning_separation,
                "conditioning_view": m.conditioning_view,
                "conditioning_p_value": m.conditioning_p_value,
                "is_conditioned_split": m.is_conditioned_split,
            }
            for m in mergers
        ],
        "lost_trigger_witnesses": [
            {
                "pattern_id": lt["pattern_id"],
                "support": lt["support"],
                "deleted_taxa": sorted(lt["deleted_taxa"]),
                "preserved_taxa": sorted(lt["preserved_taxa"]),
                "paragoge_apocope_symmetric": lt.get("paragoge_apocope_symmetric", False),
                "description": lt["description"],
            }
            for lt in lost_triggers
        ],
        "paradigm_ir_signals": paradigm_signals,
        "branch_rule_merger_hints": branch_merger_notes,
        "is_root_ambiguous": is_root_ambiguous,
        "ambiguity_reason": ambiguity_reason,
        "ranked_candidates": returned_candidates,
        "total_candidates_evaluated": len(scored_candidates),
    }


# =============================================================================
# 6. reroot_tree
# =============================================================================

def reroot_tree(
    workspace: FamilyWorkspace,
    *,
    rationale: str,
    asymmetry_evidence_summary: str,
    target_mode: Literal["split_edge", "promote_node_to_root"] = "split_edge",
    edge_parent_id: str | None = None,
    edge_child_id: str | None = None,
    promote_node_id: str | None = None,
    declare_root_ambiguous: bool = False,
) -> dict[str, Any]:
    """Re-orient topology around a split edge or promoted root node (NO branch lengths)."""
    snap = workspace.current_snapshot
    nodes = snap.nodes

    if target_mode == "split_edge":
        if not edge_parent_id or not edge_child_id:
            raise ToolInputError(
                "target_mode='split_edge' requires both edge_parent_id and edge_child_id.",
                code="invalid-topology-operation",
                remediation="Supply an existing directed edge (edge_parent_id, edge_child_id).",
            )
        if edge_parent_id not in nodes:
            raise ToolInputError(
                f"Unknown edge_parent_id {edge_parent_id!r}.",
                code="unknown-node",
                remediation=f"Choose an existing internal node from {sorted(k for k, n in nodes.items() if not n.is_leaf)}.",
            )
        if edge_child_id not in nodes:
            raise ToolInputError(
                f"Unknown edge_child_id {edge_child_id!r}.",
                code="unknown-node",
                remediation=f"Choose a direct child of {edge_parent_id!r}: {list(nodes[edge_parent_id].children)}.",
            )
        if edge_child_id not in nodes[edge_parent_id].children:
            raise ToolInputError(
                f"Edge {edge_parent_id}->{edge_child_id} does not exist in current topology.",
                code="invalid-topology-operation",
                remediation=f"Direct children of {edge_parent_id!r} are {list(nodes[edge_parent_id].children)}.",
            )
    elif target_mode == "promote_node_to_root":
        if not promote_node_id:
            raise ToolInputError(
                "target_mode='promote_node_to_root' requires promote_node_id.",
                code="invalid-topology-operation",
                remediation="Supply an existing internal node ID as promote_node_id.",
            )
        if promote_node_id not in nodes:
            raise ToolInputError(
                f"Unknown promote_node_id {promote_node_id!r}.",
                code="unknown-node",
                remediation=f"Choose an existing internal node from {sorted(k for k, n in nodes.items() if not n.is_leaf)}.",
            )
        if nodes[promote_node_id].is_leaf:
            raise ToolInputError(
                f"Cannot promote leaf taxon {promote_node_id!r} to Root; use split_edge on its incoming edge instead.",
                code="invalid-topology-operation",
                remediation=f"Use target_mode='split_edge' with edge_parent_id={nodes[promote_node_id].parent_id!r}, edge_child_id={promote_node_id!r}.",
            )
    else:
        raise ToolInputError(
            f"Unsupported target_mode {target_mode!r}.",
            code="invalid-topology-operation",
        )

    reversed_edges_holder: list[str] = []
    reorientation_diags_holder: list[str] = []
    preserved_old_root_holder: list[str | None] = [None]

    def _apply(prev: WorkspaceSnapshot, alloc: WorkspaceIdAllocator) -> dict[str, Any]:
        old_nodes = prev.nodes
        old_root = old_nodes["Root"]
        old_root_binary = len(old_root.children) == 2

        # No-op topology confirmation cases (binary root split_edge on Root->child, or promote_node_to_root('Root'))
        if (
            target_mode == "split_edge"
            and edge_parent_id == "Root"
            and old_root_binary
        ) or (
            target_mode == "promote_node_to_root" and promote_node_id == "Root"
        ):
            new_nodes = dict(old_nodes)
            new_nodes["Root"] = old_root.model_copy(
                update={"rationale": f"{rationale} [{asymmetry_evidence_summary}]"}
            )
            new_diags = list(prev.open_diagnostics)
            if declare_root_ambiguous:
                note = f"Root ambiguity declared at rev={prev.rev + 1}: {asymmetry_evidence_summary}"
                new_diags.insert(0, note)
            reversed_edges_holder.clear()
            reorientation_diags_holder.clear()
            preserved_old_root_holder[0] = None
            return {
                "nodes": new_nodes,
                "root_ambiguity_declared": declare_root_ambiguous,
                "open_diagnostics": tuple(new_diags),
                "active_focus_node_ids": ("Root",),
            }

        # Build undirected graph over preserved vertices, collapsing old binary Root when needed
        # Each undirected edge {a, b} carries metadata: (orig_parent, orig_child, rules, merged_collapsed_rules)
        # We track directed edge payloads for both orientations (a -> b) and (b -> a).
        adj: dict[str, list[str]] = defaultdict(list)
        # For any directed edge (u -> v) in the undirected graph:
        # (rules_tuple, was_reversed: bool, forward_provenance: list[((old_edge, old_rid), new_rid)])
        edge_info: dict[
            tuple[str, str],
            tuple[tuple[OrderedSoundRule, ...], bool, list[tuple[tuple[str, str], str]]],
        ] = {}

        old_root_renamed: str | None = None
        if not old_root_binary:
            # Degree >= 3 old Root survives as a clade when Root moves elsewhere!
            old_root_renamed = _mint_unique_internal_id(set(old_nodes.keys()), "Former_Root")
        preserved_old_root_holder[0] = old_root_renamed

        def _map_id(nid: str) -> str:
            if nid == "Root" and old_root_renamed is not None:
                return old_root_renamed
            return nid

        def _add_undirected(
            a: str,
            b: str,
            forward_rules: tuple[OrderedSoundRule, ...],
            reverse_rules: tuple[OrderedSoundRule, ...],
            *,
            reverse_is_reversed: bool = True,
            forward_is_reversed: bool = False,
            forward_prov: list[tuple[tuple[str, str], str]] | None = None,
            reverse_prov: list[tuple[tuple[str, str], str]] | None = None,
        ) -> None:
            adj[a].append(b)
            adj[b].append(a)
            edge_info[(a, b)] = (forward_rules, forward_is_reversed, list(forward_prov or ()))
            edge_info[(b, a)] = (reverse_rules, reverse_is_reversed, list(reverse_prov or ()))

        for nid, node in old_nodes.items():
            if node.is_leaf:
                continue
            if nid == "Root" and old_root_binary:
                c1, c2 = node.children
                r1 = prev.branch_rules.get(f"Root->{c1}", ())
                r2 = prev.branch_rules.get(f"Root->{c2}", ())
                # Traversing c1 -> c2 reverses Root->c1 and keeps Root->c2 forward
                c1_to_c2, prov_12 = _merge_rule_tuples_with_provenance(
                    f"Root->{c1}",
                    tuple(r.model_copy(update={"status": "needs_reorientation"}) for r in r1),
                    f"Root->{c2}",
                    r2,
                    alloc,
                )
                # Traversing c2 -> c1 reverses Root->c2 and keeps Root->c1 forward
                c2_to_c1, prov_21 = _merge_rule_tuples_with_provenance(
                    f"Root->{c2}",
                    tuple(r.model_copy(update={"status": "needs_reorientation"}) for r in r2),
                    f"Root->{c1}",
                    r1,
                    alloc,
                )
                _add_undirected(
                    c1,
                    c2,
                    c1_to_c2,
                    c2_to_c1,
                    forward_is_reversed=bool(r1),
                    reverse_is_reversed=bool(r2),
                    forward_prov=prov_12,
                    reverse_prov=prov_21,
                )
                continue

            u_mapped = _map_id(nid)
            for c in node.children:
                v_mapped = _map_id(c)
                old_edge_uv = f"{nid}->{c}"
                rules_uv = prev.branch_rules.get(old_edge_uv, ())
                rev_rules = tuple(
                    r.model_copy(update={"status": "needs_reorientation"}) for r in rules_uv
                )
                fwd_prov = [
                    ((old_edge_uv, r.rule_id), r.rule_id)
                    for r in rules_uv
                    if r.status != "needs_reorientation"
                ]
                _add_undirected(
                    u_mapped,
                    v_mapped,
                    rules_uv,
                    rev_rules,
                    forward_is_reversed=False,
                    reverse_is_reversed=True,
                    forward_prov=fwd_prov,
                    reverse_prov=[],
                )

        # Now root the undirected graph according to target_mode
        new_nodes: dict[str, TreeNodeState] = {}
        new_branch_rules: dict[str, tuple[OrderedSoundRule, ...]] = {}
        rule_remap: dict[tuple[str, str], list[tuple[str, str]]] = defaultdict(list)
        new_proto_lexicons = dict(prev.node_proto_lexicons)
        reversed_edges: list[str] = []
        reorientation_diags: list[str] = []

        if old_root_renamed is not None and "Root" in new_proto_lexicons:
            moved_lex = new_proto_lexicons.pop("Root")
            new_proto_lexicons[old_root_renamed] = moved_lex.model_copy(
                update={"node_id": old_root_renamed, "status": "needs_revision"}
            )
        else:
            new_proto_lexicons.pop("Root", None)

        def _orig_node_meta(mapped_id: str) -> TreeNodeState:
            if old_root_renamed is not None and mapped_id == old_root_renamed:
                return old_root
            return old_nodes[mapped_id]

        def _build_subtree(curr: str, parent: str) -> None:
            kids = tuple(nb for nb in adj[curr] if nb != parent)
            orig = _orig_node_meta(curr)
            if not kids:
                new_nodes[curr] = orig.model_copy(
                    update={"node_id": curr, "parent_id": parent, "children": (), "is_leaf": True}
                )
                return
            new_nodes[curr] = orig.model_copy(
                update={
                    "node_id": curr,
                    "parent_id": parent,
                    "children": kids,
                    "is_leaf": False,
                }
            )
            for k in kids:
                rules_ck, was_rev, prov_ck = edge_info[(curr, k)]
                edge_key = f"{curr}->{k}"
                new_branch_rules[edge_key] = rules_ck
                for old_k, new_rid in prov_ck:
                    rule_remap[old_k].append((edge_key, new_rid))
                if was_rev and rules_ck:
                    reversed_edges.append(edge_key)
                    reorientation_diags.append(
                        f"Branch {edge_key} reversed during reroot_tree; "
                        f"{len(rules_ck)} rule(s) marked needs_reorientation."
                    )
                elif was_rev:
                    reversed_edges.append(edge_key)
                _build_subtree(k, curr)

        if target_mode == "split_edge":
            assert edge_parent_id is not None and edge_child_id is not None
            u = _map_id(edge_parent_id)
            v = _map_id(edge_child_id)
            # Remove undirected edge {u, v} and insert new "Root" between u and v
            adj[u] = [nb for nb in adj[u] if nb != v]
            adj[v] = [nb for nb in adj[v] if nb != u]
            rules_uv, _, prov_uv = edge_info[(u, v)]

            # Place v and u as Root's two direct children (deterministic order)
            new_nodes["Root"] = TreeNodeState(
                node_id="Root",
                rationale=f"Rerooted via split_edge({edge_parent_id}->{edge_child_id}): {rationale}",
                parent_id=None,
                children=(v, u),
                is_leaf=False,
                created_at_rev=prev.rev + 1,
                origin="agent_proposed",
            )
            # Root -> v preserves original u -> v rules in the forward direction!
            new_branch_rules[f"Root->{v}"] = rules_uv
            for old_k, new_rid in prov_uv:
                rule_remap[old_k].append((f"Root->{v}", new_rid))
            new_branch_rules[f"Root->{u}"] = ()
            _build_subtree(v, "Root")
            _build_subtree(u, "Root")
        else:
            assert promote_node_id is not None
            promoted = _map_id(promote_node_id)
            if promote_node_id in new_proto_lexicons:
                prom_lex = new_proto_lexicons.pop(promote_node_id)
                new_proto_lexicons["Root"] = prom_lex.model_copy(
                    update={"node_id": "Root", "status": "needs_revision"}
                )
            root_kids = tuple(adj[promoted])
            new_nodes["Root"] = TreeNodeState(
                node_id="Root",
                rationale=f"Promoted {promote_node_id} to Root polytomy: {rationale}",
                parent_id=None,
                children=root_kids,
                is_leaf=False,
                created_at_rev=prev.rev + 1,
                origin=old_nodes[promote_node_id].origin,
            )
            for k in root_kids:
                rules_pk, was_rev, prov_pk = edge_info[(promoted, k)]
                edge_key = f"Root->{k}"
                new_branch_rules[edge_key] = rules_pk
                for old_k, new_rid in prov_pk:
                    rule_remap[old_k].append((edge_key, new_rid))
                if was_rev and rules_pk:
                    reversed_edges.append(edge_key)
                    reorientation_diags.append(
                        f"Branch {edge_key} reversed during reroot_tree; "
                        f"{len(rules_pk)} rule(s) marked needs_reorientation."
                    )
                elif was_rev:
                    reversed_edges.append(edge_key)
                _build_subtree(k, promoted)
                # Fix parent_id on direct child k from `promoted` -> `"Root"`
                new_nodes[k] = new_nodes[k].model_copy(update={"parent_id": "Root"})

        # Sync defining_rule_ids on every internal node to match its new incoming branch_rules,
        # and mark any reversed-path internal clade whose descendant leaf set changed as needs_revision.
        for nid, node in list(new_nodes.items()):
            if node.is_leaf or nid == "Root":
                continue
            assert node.parent_id is not None
            incoming_ids = tuple(
                r.rule_id for r in new_branch_rules.get(f"{node.parent_id}->{nid}", ())
            )
            if node.defining_rule_ids != incoming_ids:
                new_nodes[nid] = node.model_copy(update={"defining_rule_ids": incoming_ids})
            orig_id = "Root" if (old_root_renamed is not None and nid == old_root_renamed) else nid
            if (
                nid in new_proto_lexicons
                and orig_id in old_nodes
                and _descendant_leaves(new_nodes, nid) != _descendant_leaves(old_nodes, orig_id)
            ):
                new_proto_lexicons[nid] = new_proto_lexicons[nid].model_copy(
                    update={"status": "needs_revision"}
                )

        new_diags = list(reorientation_diags)
        if declare_root_ambiguous:
            new_diags.insert(
                0,
                f"Root ambiguity declared at rev={prev.rev + 1}: {asymmetry_evidence_summary}",
            )
        new_diags.extend(prev.open_diagnostics)

        reversed_edges_holder.clear()
        reversed_edges_holder.extend(reversed_edges)
        reorientation_diags_holder.clear()
        reorientation_diags_holder.extend(reorientation_diags)

        updated_borrowings, borrowings_changed = _remap_borrowings_after_topology_edit(
            prev,
            new_nodes,
            new_branch_rules,
            rule_remap=rule_remap,
            clear_unmapped=True,
        )
        delta: dict[str, Any] = {
            "nodes": new_nodes,
            "branch_rules": new_branch_rules,
            "node_proto_lexicons": new_proto_lexicons,
            "root_ambiguity_declared": declare_root_ambiguous,
            "open_diagnostics": tuple(new_diags),
            "active_focus_node_ids": ("Root",),
        }
        if borrowings_changed:
            delta["borrowings"] = updated_borrowings
        return delta

    target_desc = (
        f"split_edge({edge_parent_id}->{edge_child_id})"
        if target_mode == "split_edge"
        else f"promote_node_to_root({promote_node_id})"
    )
    commit = workspace.commit_mutation(
        "reroot_tree",
        rationale,
        _apply,
        summary=(
            f"Rerooted tree via {target_desc}"
            + (" [root_ambiguity_declared=True]" if declare_root_ambiguous else "")
        ),
        diagnostics=reorientation_diags_holder,
    )
    _sync_units_v3_maps_after_topology_change(workspace)
    return {
        "rev": commit.rev,
        "status": commit.status,
        "target_mode": target_mode,
        "declare_root_ambiguous": declare_root_ambiguous,
        "preserved_former_root_id": preserved_old_root_holder[0],
        "reversed_edges": tuple(reversed_edges_holder),
        "reorientation_diagnostics": tuple(reorientation_diags_holder),
        "topology_ascii": render_topology_ascii(
            workspace.current_snapshot.nodes, workspace.taxa_by_id
        ),
        "summary": commit.summary,
        "board_delta": commit.board_delta,
    }


# =============================================================================
# 7. revert_workspace
# =============================================================================

def revert_workspace(
    workspace: FamilyWorkspace,
    *,
    rationale: str,
    to_rev: int,
    preserve_lexical_annotations: bool = True,
) -> dict[str, Any]:
    """Atomically roll back to snapshot ``to_rev`` into monotonic ``rev + 1`` preserving audit history."""
    current = workspace.current_snapshot
    if to_rev < 0 or to_rev >= current.rev:
        raise ToolInputError(
            f"Invalid revert target to_rev={to_rev}; must satisfy 0 <= to_rev < current rev ({current.rev}).",
            code="invalid-revert-target",
            remediation=(
                f"Choose an earlier revision in 0..{current.rev - 1}."
                if current.rev > 0
                else "Workspace is already at rev=0; nothing to revert."
            ),
        )

    target_snap = workspace.get_snapshot(to_rev)
    old_rev = current.rev
    breadcrumb = f"Reverted rev {old_rev} -> rev {to_rev}: {rationale}"

    def _apply(prev: WorkspaceSnapshot, alloc: WorkspaceIdAllocator) -> dict[str, Any]:
        # Always preserve ALL archived_clades accumulated up to old_rev (duplicate guard survives rollback!)
        archived_by_id: dict[str, ArchivedCladeRecord] = {}
        ordered_archived: list[ArchivedCladeRecord] = []
        for rec in (*target_snap.archived_clades, *prev.archived_clades):
            if rec.archive_id not in archived_by_id:
                archived_by_id[rec.archive_id] = rec
                ordered_archived.append(rec)

        # Preserve prior revert breadcrumbs and append new breadcrumb
        reverted_notes = (*prev.reverted_history_notes, breadcrumb)

        if preserve_lexical_annotations:
            merged_borrowings = dict(target_snap.borrowings)
            for fid, b in prev.borrowings.items():
                if fid in workspace.forms_by_id:
                    merged_borrowings[fid] = b

            # Preserve latest cognate_clusters (including semantic_shift and agent_edited edits)
            # so cross-concept shift links s* -> cg* and cognacy refinements survive topology revert.
            merged_cognate_clusters = (
                dict(prev.cognate_clusters)
                if prev.cognate_clusters
                else dict(target_snap.cognate_clusters)
            )

            seen_shifts: set[str] = set()
            merged_shifts = []
            valid_cg_ids = set(merged_cognate_clusters.keys())
            for shift in (*target_snap.semantic_shifts, *prev.semantic_shifts):
                if shift.shift_id in seen_shifts:
                    continue
                seen_shifts.add(shift.shift_id)
                if (
                    shift.target_cognate_cluster_id is not None
                    and shift.target_cognate_cluster_id not in valid_cg_ids
                ):
                    shift = shift.model_copy(update={"target_cognate_cluster_id": None})
                merged_shifts.append(shift)

            seen_mps: set[str] = set()
            merged_mps = []
            for mp in (*target_snap.morpheme_patterns, *prev.morpheme_patterns):
                if mp.pattern_id in seen_mps:
                    continue
                seen_mps.add(mp.pattern_id)
                merged_mps.append(mp)

            merged_emendations = dict(target_snap.orthography_emendations)
            for fid, em in prev.orthography_emendations.items():
                form = workspace.forms_by_id.get(fid)
                if form is not None and form.origin == "attested":
                    merged_emendations[fid] = em

            merged_promoted = dict(target_snap.promoted_proto_revisions)
            for key, pr in prev.promoted_proto_revisions.items():
                taxon = workspace.taxa_by_id.get(pr.taxon_id)
                if taxon is not None and taxon.origin == "llm_reconstructed":
                    merged_promoted[key] = pr

            merged_seg_overlays = dict(target_snap.segmentation_overlays)
            for mp in merged_mps:
                if (
                    mp.segmentation_overlay_id
                    and mp.segmentation_overlay_id in prev.segmentation_overlays
                    and mp.segmentation_overlay_id not in merged_seg_overlays
                ):
                    merged_seg_overlays[mp.segmentation_overlay_id] = prev.segmentation_overlays[
                        mp.segmentation_overlay_id
                    ]

            next_active_seg_ov_id = target_snap.active_segmentation_overlay_id
            needs_mp_sync = bool(merged_mps) and (
                tuple(merged_mps) != target_snap.morpheme_patterns
                or merged_emendations != target_snap.orthography_emendations
                or merged_borrowings != target_snap.borrowings
                or next_active_seg_ov_id is None
            )
            if needs_mp_sync:
                from cognate_reconstruction.workspace.lexical_repairs import (
                    synchronize_morpheme_patterns_and_overlays,
                )

                # Prefer target_snap's active overlay if set, else latest preserved mp*'s overlay ID.
                seed_active_id = next_active_seg_ov_id
                if seed_active_id is None:
                    for mp in reversed(merged_mps):
                        if mp.segmentation_overlay_id and mp.segmentation_overlay_id in merged_seg_overlays:
                            seed_active_id = mp.segmentation_overlay_id
                            break
                synced_mps, next_active_seg_ov_id, merged_seg_overlays = (
                    synchronize_morpheme_patterns_and_overlays(
                        workspace,
                        prev_snap=prev,
                        alloc=alloc,
                        morpheme_patterns=merged_mps,
                        orthography_emendations=merged_emendations,
                        borrowings=merged_borrowings,
                        base_active_overlay_id=seed_active_id,
                        base_segmentation_overlays=merged_seg_overlays,
                    )
                )
                merged_mps = list(synced_mps)
        else:
            merged_cognate_clusters = dict(target_snap.cognate_clusters)
            merged_borrowings = dict(target_snap.borrowings)
            merged_shifts = list(target_snap.semantic_shifts)
            merged_mps = list(target_snap.morpheme_patterns)
            merged_emendations = dict(target_snap.orthography_emendations)
            merged_promoted = dict(target_snap.promoted_proto_revisions)
            merged_seg_overlays = dict(target_snap.segmentation_overlays)
            next_active_seg_ov_id = target_snap.active_segmentation_overlay_id

        return {
            "nodes": dict(target_snap.nodes),
            "active_focus_node_ids": target_snap.active_focus_node_ids,
            "branch_rules": dict(target_snap.branch_rules),
            "cognate_clusters": merged_cognate_clusters,
            "borrowings": merged_borrowings,
            "semantic_shifts": tuple(merged_shifts),
            "morpheme_patterns": tuple(merged_mps),
            "orthography_emendations": merged_emendations,
            "promoted_proto_revisions": merged_promoted,
            "node_proto_lexicons": dict(target_snap.node_proto_lexicons),
            "archived_clades": tuple(ordered_archived),
            "reverted_history_notes": reverted_notes,
            "open_diagnostics": target_snap.open_diagnostics,
            "root_ambiguity_declared": target_snap.root_ambiguity_declared,
            "declared_ambiguities": target_snap.declared_ambiguities,
            "final_summary_notes": target_snap.final_summary_notes,
            "active_alignment_overlay_id": target_snap.active_alignment_overlay_id,
            "active_segmentation_overlay_id": next_active_seg_ov_id,
            "segmentation_overlays": merged_seg_overlays,
            "alignment_overlays": dict(target_snap.alignment_overlays),
        }

    commit = workspace.commit_mutation(
        "revert_workspace",
        rationale,
        _apply,
        summary=breadcrumb,
    )
    _sync_units_v3_maps_after_topology_change(workspace)
    return {
        "rev": commit.rev,
        "status": commit.status,
        "reverted_from_rev": old_rev,
        "reverted_to_rev": to_rev,
        "preserve_lexical_annotations": preserve_lexical_annotations,
        "preserved_archived_clade_count": len(workspace.current_snapshot.archived_clades),
        "breadcrumb": breadcrumb,
        "topology_ascii": render_topology_ascii(
            workspace.current_snapshot.nodes, workspace.taxa_by_id
        ),
        "summary": commit.summary,
        "board_delta": commit.board_delta,
    }


__all__ = [
    "diagnose_root_asymmetries",
    "dissolve_clade",
    "move_subclade",
    "propose_clade",
    "reroot_tree",
    "revert_workspace",
    "test_clade_consistency",
]
