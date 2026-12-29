"""Assemble a parent form column by column out of a committed proto-inventory.

The deterministic half of the per-set protocol. A session commits a mapping from
correspondence sets to proto-phonemes; this walks the children's aligned columns,
emits the matched set's value in each, and builds the parent beam out of what
comes back. The per-branch rewrite cascade is *derived* from the same inventory
as a view (`derive_branch_rules`), reported and verified, never the mechanism —
which is why insertion never needs to exist here: a set `⟨Tongan ʔ : Niuean Ø⟩`
reconstructs `*ʔ` because the parent segment comes from the set, not from any
child's string.

Four things in `docs/proto_inventory_design.md` §4.4 are load-bearing and each is
implemented deliberately rather than incidentally.

**An unaccounted column carries through. It does not vanish.** The naive reading
— emit the matched set's value, drop the rest — turns a one-set inventory into
the proto-form `ʔ`, and an empty one into an empty form that
`normalize_and_prune` refuses outright. Carry-through makes assembly
*monotonic*: committing more sets refines a reconstruction, committing none
leaves it where the children are, and there is no cliff between the two. `drop`
stays available for a column the model positively believes is innovation, and is
now what it should always have been — an assertion, not a default.

**An inventory that asserts nothing short-circuits.** When there is no
commitment, no residue disposition and no restoration, the assembler is not
invoked at all and the parent beam is the children's candidates combined,
exactly as an identity rule commit produces today. That is not an ugly special
case: *asserting nothing* is a categorically different act from *asserting
something*, and the alternative was worse — letting each uncommitted column
branch into one candidate per distinct reflex manufactures recombinations no
child ever attested, where today's identity only ever emits forms some child
actually produced. `agent/reconstructor.py::_fallback_step` therefore keeps its
behaviour bit-for-bit.

**Conditioning is evaluated in proto terms, in two passes.** A conditioned split
is conditioned by the neighbouring proto-phonemes, not by any one child's
segments. Pass 1 assigns every unambiguously matched column; pass 2 resolves
conditioned columns against pass-1 neighbours; a conditioned column whose
deciding neighbour is itself still undecided falls to residue and is reported.
Two passes terminate — there is no fixpoint to chase and no cycle to detect.
Adjacency and satisfaction come from `alignment/environments.py`, which is the
same definition the `complementary_candidates` report and the
`non-complementary-split` rejection use.

**Assembly runs over the children's full beams.** 43 of 46 concepts carry more
than one candidate at the Polynesian root; assembling from top candidates alone
would collapse the beam to width 1 and make every intermediate error permanent.
So the Cartesian product over the children's candidates is walked, each tuple is
aligned and assembled into one form, and the results merge and prune through the
existing `normalize_and_prune` with the existing `TIE_BREAK_POLICY`.

Nothing here is a gate. Every count it produces is a report; the only quantity
that reaches the beam is `confidence`, which already weighted it, now attached to
a correspondence instead of a rewrite.
"""

from __future__ import annotations

import hashlib
import heapq
import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from cognate_reconstruction.alignment.environments import (
    ColumnReading,
    UNDECIDED,
    WORD_EDGE_TOKEN,
    _neighbours,
    context_tokens,
    environment_matches,
    readings_from,
)
from cognate_reconstruction.alignment.lingpy_adapter import LingPyAligner
from cognate_reconstruction.alignment.protocol import AlignmentProvider
from cognate_reconstruction.rules.engine import RuleEngine
from cognate_reconstruction.rules.parser import parse_rule
from cognate_reconstruction.schemas.beam import CandidateDerivation, NodeBeamState
from cognate_reconstruction.schemas.common import MORPHOLOGICAL_BOUNDARY_TOKENS
from cognate_reconstruction.schemas.inventory import (
    AlignmentOverride,
    ColumnResolution,
    CommittedProtoInventory,
    CompetingChoice,
    ConceptAssemblyReport,
    CorrespondenceCommitment,
    ResidueDisposition,
    ResiduePolicy,
    SegmentRestoration,
    claim_key,
)
from cognate_reconstruction.schemas.lexicon import LanguageLexicon, LexicalForm
from cognate_reconstruction.schemas.rules import (
    AnchorPolicy,
    AnomalyReport,
    ContextExpression,
    ReconstructionRule,
    RuleEnvironment,
    SegmentExpression,
)
from cognate_reconstruction.schemas.traversal import (
    NodeReconstructionContext,
    ReconstructionDiagnostics,
    ReconstructionStep,
)
from cognate_reconstruction.traversal.assembly_provenance import (
    PeripheralSpanCandidate,
    identify_peripheral_spans,
)
from cognate_reconstruction.traversal.beam import (
    BeamPolicy,
    RawCandidate,
    TIE_BREAK_EPSILON,
    _logsumexp,
    decided_by_tie_break,
    normalize_and_prune,
)
from cognate_reconstruction.traversal.reconstructor import RuleBasedReconstructor
from cognate_reconstruction.alignment.units import (
    MAX_UNIT_TUPLES,
    align_tuple,
    concept_unit_components,
    evidence_map,
    source_analyses,
)
from cognate_reconstruction.traversal.beam import beam_to_lexicon
from cognate_reconstruction.schemas.evidence import FormAnalysis, EvidencePiece, AssemblyWork, digest

RESIDUE_COLUMN_CONFIDENCE = 0.25
"""Mass a column carries when the residue policy resolved it, not a set.

Fixed, named here, and derived from nothing. It is not a probability and should
not look like one: it exists so that within one concept a reading whose columns
are evidenced outranks one whose columns are defaults, and it says nothing
whatsoever about how likely an unexplained column is to be right. The whole
composition it feeds is "normalized heuristic beam mass, not calibrated Bayesian
posteriors", exactly as the rule confidences it replaces were.
"""

RESIDUE_COLUMN_LOG_MASS = math.log(RESIDUE_COLUMN_CONFIDENCE)
RESIDUE_TIE_SECONDARY_PENALTY = 1e-6
"""Tiny deterministic margin (> TIE_BREAK_EPSILON) for minimal witness tie-breaks.

Retained for backward compatibility and tiny equal-arity component witness
tie-breaking (`witness_tie_break_m`) without distorting ~50/50 split probabilities.
"""

RESIDUE_WITNESS_SECONDARY_PENALTY = math.log(0.60 / 0.40)
"""Modest conservative-witness prior (~60/40) for non-witness residue reflexes.

Applied to non-witness reflexes in `_residue_tie_choices` and to non-`cladistic_tie`
(`witness_default`) peripheral spans so runner-up reflexes remain strongly alive
(~40%) in the beam while honoring `residue_witness_child_id` over minor secondary
derivation-count jitter under `_logsumexp` marginalization.
"""

STEM_FIRST_TIE_BREAK_EPSILON = 1e-4
"""Deterministic stem-first tie-break epsilon (> TIE_BREAK_EPSILON) for `d = 2` `cladistic_tie`.

Applied to `retain` on binary (`d = 2`) peripheral spans under `cladistic_tie` so
`drop` (the unaffixed stem) deterministically wins rank-1 over BOTH 1-daughter
prefixes and 1-daughter suffixes without relying on Unicode code-point order, while
keeping probabilities at 0.5000 / 0.5000 to four decimal places (< 0.01% mass shift).
"""

SINGLETON_COMPONENT_CLADISTIC_MARGIN = math.log(2.0)
"""Minimum log-mass margin keeping 1-child singletons below multi-child cognates in `delta_m`."""

RESTORATION_LOG_MASS = 0.0
"""Mass a restored segment carries: none, and deliberately.

A restoration is applied identically to every candidate tuple of its concept, so
whatever number went here would cancel in the ranking. Zero says that plainly
instead of inventing a confidence the model never supplied.
"""


def _tuple_budget(beam_width: int) -> int:
    """How many candidate tuples one concept's frontier may hold.

    The Cartesian product over the children's candidates is bounded by
    `beam_width ** len(children)`, which is fine at the arities real
    classifications have — the Polynesian tree's widest internal node has three
    children — and unbounded in principle. The frontier is pruned to this after
    each child by accumulated child mass, so a tuple is only ever dropped in
    favour of tuples the children themselves scored higher.

    `beam_width ** 2` reproduces the full product exactly at every binary node,
    and at any node whose children's beams are not full — which, measured under
    the oracle, is most of them: the mean candidate count is 1.72 at `tongic` and
    2.76 at `central_eastern`.
    """
    return max(1, beam_width**2)


@dataclass(frozen=True)
class DerivedBranchRules:
    """The per-branch cascade an inventory implies, and what it could not say."""

    rules: tuple[ReconstructionRule, ...] = ()
    rule_set_ids: tuple[str, ...] = ()
    """The `set_id` each rule was derived from, positional against `rules`.

    Provenance rather than decoration: `synthesis/scoring.py` measures rule
    precision and `misdirected_rule_count` against the derived cascade, and a
    derived rule's `directionality_rationale` is the one on the commitment it
    came from. Without this the rationale would be unrecoverable and the
    measurement that speaks most directly to prompt 04's failure would silently
    read every derived rule as unjustified.
    """
    non_invertible_child_ids: tuple[str, ...] = ()
    """Children some committed set assigns a gap against a non-null proto.

    The insertion the DSL cannot write, recorded as a fact rather than raised as
    a rejection. Same convention as `schemas/synthetic.py`'s `invertible: false`,
    so `score-synthetic` compares like with like across the migration.
    """
    boundary_change_child_ids: tuple[str, ...] = ()
    """Children a committed set makes rewrite a morphological boundary.

    `+` and `-` are structural, and `rules/parser.py` refuses them as rule
    targets and as insertions on purpose — a cascade that rewrote them would be
    the harness placing morphs. Since boundaries became alignment material, a
    commitment *can* say something the DSL cannot write: `⟨+ : +⟩ → nothing`
    deletes a boundary, `⟨a : a⟩ → *+` inserts one. The assembly is unaffected
    — a parent form is built from columns, not from these rules — so the rule is
    dropped and the child recorded, exactly as `non_invertible_child_ids`
    records the insertion the DSL cannot write.

    Recorded rather than rejected: a model that reconstructs a boundary where a
    branch lost it has made a claim the evidence may well support, and refusing
    the commit because the *cascade* cannot spell it would be the derived view
    vetoing the committed one.
    """
    unspellable_reflex_child_ids: tuple[str, ...] = ()
    """Children a committed set gives a segment the DSL cannot name.

    A Lexibank segment is an arbitrary token, and the rule DSL reserves `>`,
    `/`, `_`, `#` and whitespace. Where they collide the rule cannot be written
    down at all — `pylexibank`'s grapheme/phoneme spelling puts a literal `/`
    inside a segment, as in `ṅ/ŋ`, and `parse_rule` then reads the segment as an
    environment separator.

    This is not a rare corner. Measured over the 174 local CLDF datasets, 104
    carry at least one such segment, `meloniromance` among them at 2146
    occurrences — so `benchmarks/romance.json` hit this before `hillburmish`
    existed. It went unnoticed because the only families ever run under the
    assembler, `walworthpolynesian` and the synthetic ones, carry none.

    Recorded rather than raised, exactly as the three fields around it are: the
    parent form is assembled from columns, so it assembles either way, and only
    the derived per-branch view loses a rule. A bare `ValueError` out of
    `parse_rule` ended the node instead, and through `_fallback_step` it ended
    the run.
    """
    unconditioned_context_child_ids: tuple[str, ...] = ()
    """Children whose derived rule lost its conditioning environment.

    A commitment's `conditioning` is in proto terms; a derived rule's is in the
    child's own segments, because the rule has to stay applicable to that child's
    forms for the verification to mean anything. Where the child shows a gap in
    the deciding column, or where no single committed set gives that proto token
    a reflex in the child, the rule falls back to its unconditioned form rather
    than reaching past the gap for the next segment — which would be a non-local
    environment the DSL cannot express.
    """


def _render_slot(slot: Sequence[str]) -> str:
    return slot[0] if len(slot) == 1 else "{" + ", ".join(slot) + "}"


def _render_environment(environment: RuleEnvironment) -> str:
    left = (
        " ".join(_render_slot(slot) for slot in environment.left.slots)
        if environment.left
        else ""
    )
    right = (
        " ".join(_render_slot(slot) for slot in environment.right.slots)
        if environment.right
        else ""
    )
    if environment.word_initial:
        left = f"# {left}".strip()
    if environment.word_final:
        right = f"{right} #".strip()
    return f"{left}_{right}".strip()


DSL_RESERVED_CHARACTERS: frozenset[str] = frozenset(">/_#{},$!")
"""What `rules/parser.py` reads as syntax rather than as a segment.

`>` separates target from replacement, `/` introduces the environment, `_` is
the focus marker, `#` is a word boundary, `{`, `}`, `,` delimit inline slot
disjunctions, `$` introduces phoneme class references, and `!` is reserved.
Whitespace splits one segment expression into several and is checked beside them.
"""


def _is_spellable(token: str | None) -> bool:
    """Can this segment appear verbatim in a DSL rule?

    Checked before rendering rather than by catching the parser's complaint,
    so a genuine defect in `_render_rule` still surfaces as an error instead of
    being filed away as an unspellable segment.
    """
    if token is None:
        return True
    return not (
        DSL_RESERVED_CHARACTERS & set(token)
        or any(character.isspace() for character in token)
    )


def _render_rule(target: str, replacement: str | None, environment: RuleEnvironment | None) -> str:
    """Render one derived rule as DSL text the parser accepts back.

    Round-tripping through `parse_rule` rather than building a `ParsedSoundRule`
    directly is what keeps a derived rule structurally comparable to a rule the
    model wrote and to a synthetic answer key's `inverse_rules`, which
    `synthesis/scoring.py` matches with `parse_rule`.
    """
    body = f"{target} > {replacement if replacement else 'Ø'}"
    if environment is None:
        return body
    rendered = _render_environment(environment)
    return body if rendered in {"", "_"} else f"{body} / {rendered}"


def _reflex_of_proto(
    commitments: Sequence[CorrespondenceCommitment],
    token: str,
    child_index: int,
) -> str | None:
    """The one segment `child_index` shows for a proto token, or `None`.

    `None` when no committed set reconstructs the token, when the child shows a
    gap for it, or when several sets reconstruct it with different reflexes — a
    merger, where the proto token has no single spelling in that child. All three
    make the environment unrenderable for that child rather than wrong.
    """
    values = {
        item.reflexes[child_index]
        for item in commitments
        if item.proto_segment == token
    }
    if len(values) != 1:
        return None
    return next(iter(values))


def _is_boundary_only_reflexes(reflexes: Sequence[str | None]) -> bool:
    non_null = [seg for seg in reflexes if seg is not None]
    return bool(non_null) and all(
        seg in MORPHOLOGICAL_BOUNDARY_TOKENS for seg in non_null
    )


def _canonical_structural_boundary(
    reflexes: Sequence[str | None],
    witness_index: int | None,
) -> str:
    if (
        witness_index is not None
        and 0 <= witness_index < len(reflexes)
        and reflexes[witness_index] in MORPHOLOGICAL_BOUNDARY_TOKENS
    ):
        return str(reflexes[witness_index])
    counts = Counter(
        seg for seg in reflexes if seg in MORPHOLOGICAL_BOUNDARY_TOKENS
    )
    return min(
        counts,
        key=lambda tok: (-counts[tok], tok != "+", tok),
    )


def derive_branch_rules(
    commitments: Sequence[CorrespondenceCommitment],
    child_node_ids: Sequence[str],
) -> DerivedBranchRules:
    """Derive the per-branch reflex cascade implied by an inventory.

    Child-to-parent, so each rule is written *reflex > proto*. Six cases, and
    they are exhaustive:

    - the child shows a gap against a non-null proto — no rule, and the child is
      recorded as non-invertible;
    - either side is a morphological boundary — no rule, and the child is
      recorded in `boundary_change_child_ids`; the DSL refuses `+` and `-` as
      targets and as insertions, deliberately;
    - either side carries a character the DSL reserves — no rule, and the child
      is recorded in `unspellable_reflex_child_ids`; a Lexibank segment is an
      arbitrary token and `ṅ/ŋ` is a real one;
    - the child shows material against a null proto — `reflex > Ø`;
    - both present and different — `reflex > proto`;
    - both present and equal — no rule; that is an ordinary identity
      correspondence, not a defect. `⟨+ : +⟩ → *+` lands here, which is why the
      commonest boundary commitment derives nothing and costs nothing.

    Two rules for one child with the same target and environment cannot arise,
    because a (set, conditioning) pair carries exactly one value. That is the
    contradiction case — `f > p / _eː` on Tongan beside `p > f / _e` on Niuean —
    becoming unrepresentable, stated as an invariant a test asserts directly.
    """
    rules: list[ReconstructionRule] = []
    rule_set_ids: list[str] = []
    non_invertible: list[str] = []
    unconditioned: list[str] = []
    boundary_changes: list[str] = []
    unspellable: list[str] = []
    for child_index, child_id in enumerate(child_node_ids):
        explicit_unconditioned_reflexes: set[str] = set()
        fallback_by_reflex: dict[
            str,
            list[tuple[tuple[float, bool, str, str, str], ReconstructionRule, str]],
        ] = defaultdict(list)
        for item in commitments:
            reflex = item.reflexes[child_index]
            proto = item.proto_segment
            if reflex is None:
                if proto is not None and child_id not in non_invertible:
                    non_invertible.append(child_id)
                continue
            if reflex == proto:
                continue
            if (
                reflex in MORPHOLOGICAL_BOUNDARY_TOKENS
                or proto in MORPHOLOGICAL_BOUNDARY_TOKENS
            ):
                if child_id not in boundary_changes:
                    boundary_changes.append(child_id)
                continue
            if not (_is_spellable(reflex) and _is_spellable(proto)):
                if child_id not in unspellable:
                    unspellable.append(child_id)
                continue
            environment = item.conditioning
            fell_back_unconditioned = False
            if environment is not None:
                environment = _child_environment(
                    environment, commitments, child_index
                )
                if environment is not None and not all(
                    _is_spellable(token)
                    for expression in (environment.left, environment.right)
                    if expression is not None
                    for slot in expression.slots
                    for token in slot
                ):
                    # Same outcome as an environment that could not be derived:
                    # the rule falls back to its unconditioned form rather than
                    # being dropped, because the target is still spellable.
                    environment = None
                if environment is None:
                    fell_back_unconditioned = True
                    if child_id not in unconditioned:
                        unconditioned.append(child_id)
            dsl = _render_rule(reflex, proto, environment)
            derived_rule = ReconstructionRule(
                rule=parse_rule(dsl),
                source_child_ids=(child_id,),
                confidence=item.confidence,
            )
            if fell_back_unconditioned:
                fallback_by_reflex[reflex].append(
                    (_column_resolution_key(item), derived_rule, item.set_id)
                )
            else:
                if environment is None:
                    explicit_unconditioned_reflexes.add(reflex)
                rules.append(derived_rule)
                rule_set_ids.append(item.set_id)
        # Deduplicate conflicting unconditioned fallback rules per (child, reflex):
        # never duplicate/contradict an explicit unconditioned rule, and collapse
        # multiple fallen-back rules on the same reflex deterministically.
        for reflex in sorted(fallback_by_reflex):
            if reflex in explicit_unconditioned_reflexes:
                continue
            _key, best_rule, best_set_id = min(
                fallback_by_reflex[reflex], key=lambda entry: entry[0]
            )
            rules.append(best_rule)
            rule_set_ids.append(best_set_id)
    return DerivedBranchRules(
        rules=tuple(rules),
        rule_set_ids=tuple(rule_set_ids),
        non_invertible_child_ids=tuple(non_invertible),
        boundary_change_child_ids=tuple(boundary_changes),
        unspellable_reflex_child_ids=tuple(unspellable),
        unconditioned_context_child_ids=tuple(unconditioned),
    )


def _child_environment(
    environment: RuleEnvironment,
    commitments: Sequence[CorrespondenceCommitment],
    child_index: int,
) -> RuleEnvironment | None:
    """Re-spell a proto environment in one child's own segments, or give up.

    One commitment can therefore derive differently spelled environments for
    different children, which is correct rather than a wart: the derived rule
    stays applicable to that child's forms, which is what makes verifying it
    against the assembler meaningful. In `synthetic_hard`'s `d4` (`a > e / _ i`)
    the proto and child spellings coincide, which is why the distinction does not
    surface there and would have been easy to miss.
    """
    left = environment.left
    right = environment.right
    if left is not None:
        left_slots: list[tuple[str, ...]] = []
        for slot in left.slots:
            mapped = [
                _reflex_of_proto(commitments, token, child_index)
                for token in slot
            ]
            if any(token is None or not _is_spellable(token) for token in mapped):
                return None
            left_slots.append(tuple(sorted(set(mapped))))
        left = ContextExpression(
            slots=tuple(left_slots),
            morphological_boundary_tokens=left.morphological_boundary_tokens,
        )
    if right is not None:
        right_slots: list[tuple[str, ...]] = []
        for slot in right.slots:
            mapped = [
                _reflex_of_proto(commitments, token, child_index)
                for token in slot
            ]
            if any(token is None or not _is_spellable(token) for token in mapped):
                return None
            right_slots.append(tuple(sorted(set(mapped))))
        right = ContextExpression(
            slots=tuple(right_slots),
            morphological_boundary_tokens=right.morphological_boundary_tokens,
        )
    return RuleEnvironment(
        left=left,
        right=right,
        word_initial=environment.word_initial,
        word_final=environment.word_final,
    )


@dataclass(frozen=True)
class ContrastReducingSet:
    """One commitment that gives up a distinction, and which kind."""

    set_id: str
    deletes: bool
    merges: bool
    note: str
    conditioning: RuleEnvironment | None = None


def inventory_contrast_reductions(
    commitments: Sequence[CorrespondenceCommitment],
) -> tuple[ContrastReducingSet, ...]:
    """Which committed sets delete a segment or merge two into one.

    Read straight off the inventory rather than inferred from a mapping, which
    is both more direct than applying a cascade and better evidence: it sees the
    merger *as* a merger. Sets with distinct reflex tuples carrying one `proto_segment`
    that are not linked as a complementary conditioned split via
    `merges_with_set_id` are a merger — a distinction some child makes that the
    parent does not; a non-null reflex against a null `proto_segment` is a
    deletion.

    A count, never a verdict. Contrast loss is ordinary sound change; what the
    commit contract requires is that each such set carries a
    `directionality_rationale` saying which branch innovated.
    """
    by_proto: dict[str, list[CorrespondenceCommitment]] = defaultdict(list)
    for item in commitments:
        if item.proto_segment is not None:
            by_proto[item.proto_segment].append(item)
    merged_notes: dict[tuple[str, str | None], str] = {}
    for proto, items in by_proto.items():
        if len(items) < 2:
            continue
        if len({item.reflexes for item in items}) < 2:
            continue

        # Union-find over explicit conditioned split links (`merges_with_set_id`).
        n_items = len(items)
        split_parent = list(range(n_items))

        def _find(parent: list[int], idx: int) -> int:
            while parent[idx] != idx:
                parent[idx] = parent[parent[idx]]
                idx = parent[idx]
            return idx

        def _union(parent: list[int], a: int, b: int) -> None:
            ra, rb = _find(parent, a), _find(parent, b)
            if ra != rb:
                parent[rb] = ra

        for i in range(n_items):
            if items[i].conditioning is None:
                continue
            for j in range(i + 1, n_items):
                if items[j].conditioning is None:
                    continue
                if (
                    items[i].merges_with_set_id == items[j].set_id
                    or items[j].merges_with_set_id == items[i].set_id
                ):
                    _union(split_parent, i, j)

        def _is_claimed_split(i: int, j: int) -> bool:
            ci, cj = items[i].conditioning, items[j].conditioning
            if ci is None or cj is None or ci == cj:
                return False
            return _find(split_parent, i) == _find(split_parent, j)

        conflicting_indices: set[int] = set()
        for i in range(n_items):
            for j in range(i + 1, n_items):
                if items[i].reflexes == items[j].reflexes:
                    continue
                if _is_claimed_split(i, j):
                    continue
                width = min(len(items[i].reflexes), len(items[j].reflexes))
                if any(
                    items[i].reflexes[k] is not None
                    and items[j].reflexes[k] is not None
                    and items[i].reflexes[k] != items[j].reflexes[k]
                    for k in range(width)
                ):
                    conflicting_indices.add(i)
                    conflicting_indices.add(j)

        if conflicting_indices:
            flagged = [items[idx] for idx in sorted(conflicting_indices)]
            for item in flagged:
                merged_notes[claim_key(item)] = (
                    f"{len(flagged)} committed sets reconstruct {proto!r} without "
                    "a complementary conditioned split between them, so a "
                    "distinction some child makes is not made in the parent"
                )
        else:
            # Zero within-child conflict: check whether distinct segments come
            # from completely disconnected disjoint-witness components (e.g.
            # ('p', None) + (None, 't')), while allowing overlapping partial
            # attestations across 3+ children (e.g. ('p','b',None) + ('p',None,'f')).
            comp_parent = list(range(n_items))
            for i in range(n_items):
                for j in range(i + 1, n_items):
                    if _is_claimed_split(i, j):
                        _union(comp_parent, i, j)
                        continue
                    width = min(len(items[i].reflexes), len(items[j].reflexes))
                    if any(
                        items[i].reflexes[k] is not None
                        and items[j].reflexes[k] is not None
                        for k in range(width)
                    ):
                        _union(comp_parent, i, j)
            non_empty_indices = [
                idx
                for idx, item in enumerate(items)
                if any(reflex is not None for reflex in item.reflexes)
            ]
            roots = {_find(comp_parent, idx) for idx in non_empty_indices}
            all_non_null = {
                reflex
                for idx in non_empty_indices
                for reflex in items[idx].reflexes
                if reflex is not None
            }
            if len(roots) >= 2 and len(all_non_null) >= 2:
                flagged = [items[idx] for idx in non_empty_indices]
                for item in flagged:
                    merged_notes[claim_key(item)] = (
                        f"{len(flagged)} disjoint-witness sets reconstruct {proto!r} "
                        "with no conditioning between them, so non-co-attested "
                        "daughter reflexes collapse in the parent"
                    )
    reductions: list[ContrastReducingSet] = []
    for item in commitments:
        deletes = item.proto_segment is None and any(
            reflex is not None for reflex in item.reflexes
        )
        note = merged_notes.get(claim_key(item))
        if not deletes and note is None:
            continue
        if deletes and note is None:
            note = (
                "every child showing material in this set loses it: the set "
                "reconstructs nothing"
            )
        reductions.append(
            ContrastReducingSet(
                set_id=item.set_id,
                deletes=deletes,
                merges=note is not None and not deletes,
                note=note or "",
                conditioning=item.conditioning,
            )
        )
    return tuple(reductions)


@dataclass(frozen=True)
class AssemblyPlan:
    """A committed inventory, indexed for column matching."""

    child_node_ids: tuple[str, ...]
    commitments: tuple[CorrespondenceCommitment, ...]
    residue_policy: ResiduePolicy
    residue_witness_index: int | None
    dispositions: Mapping[tuple[str, int], ResidueDisposition]
    restorations: Mapping[str, Mapping[int, SegmentRestoration]]
    overrides: Mapping[str, tuple[AlignmentOverride, ...]]
    by_reflexes: Mapping[tuple[str | None, ...], tuple[CorrespondenceCommitment, ...]]
    column_bindings: Mapping[str, object] = field(default_factory=dict)
    unit_orders: tuple = ()
    overlay_ids: tuple = (None, None)
    contract_version: str = "legacy"
    span_dispositions: Mapping[tuple[str, str], Any] = field(default_factory=dict)
    is_persisted_legacy_contract: bool = False

    @property
    def has_legacy_boundary_commitments(self) -> bool:
        return any(
            c.proto_segment in MORPHOLOGICAL_BOUNDARY_TOKENS
            for c in self.commitments
        )

    @property
    def use_legacy_boundary_resolution(self) -> bool:
        return self.has_legacy_boundary_commitments or self.is_persisted_legacy_contract

    @property
    def asserts_nothing(self) -> bool:
        return not (
            self.commitments
            or self.dispositions
            or self.span_dispositions
            or self.restorations
            or self.unit_orders
        )


def build_plan(
    child_node_ids: Sequence[str],
    commitments: Sequence[CorrespondenceCommitment],
    *,
    residue_policy: ResiduePolicy,
    residue_witness_child_id: str | None = None,
    residue_dispositions: Sequence[ResidueDisposition] = (),
    span_dispositions: Sequence[Any] = (),
    restorations: Sequence[SegmentRestoration] = (),
    overrides: Sequence[AlignmentOverride] = (),
    inventory: CommittedProtoInventory | None = None,
) -> AssemblyPlan:
    """Index one inventory for assembly. Pure bookkeeping, no judgement."""
    columns = tuple(child_node_ids)
    by_reflexes: dict[
        tuple[str | None, ...], list[CorrespondenceCommitment]
    ] = defaultdict(list)
    for item in commitments:
        by_reflexes[tuple(item.reflexes)].append(item)
    restored: dict[str, dict[int, SegmentRestoration]] = defaultdict(dict)
    for item in restorations:
        restored[item.concept_id][item.before_evidence_column_id or item.before_column_index] = item
    by_concept: dict[str, list[AlignmentOverride]] = defaultdict(list)
    for item in overrides:
        by_concept[item.concept_id].append(item)
    resolved_span_dispositions = (
        span_dispositions
        if span_dispositions
        else (getattr(inventory.request, "span_dispositions", ()) if inventory else ())
    )
    return AssemblyPlan(
        child_node_ids=columns,
        commitments=tuple(commitments),
        column_bindings={b.column_id: b for b in inventory.column_bindings} if inventory else {},
        unit_orders=inventory.request.unit_orders if inventory else (),
        overlay_ids=(inventory.request.segmentation_overlay_id, inventory.request.alignment_overlay_id) if inventory else (None, None),
        contract_version=inventory.evidence_contract_version if inventory else "legacy",
        is_persisted_legacy_contract=(
            inventory is not None
            and inventory.evidence_contract_version == "legacy"
            and inventory.request.assembly_validation_call_id is not None
        ),
        residue_policy=residue_policy,
        residue_witness_index=(
            columns.index(residue_witness_child_id)
            if residue_witness_child_id is not None
            and residue_witness_child_id in columns
            else None
        ),
        dispositions={
            (item.concept_id, item.evidence_column_id or item.column_index): item
            for item in residue_dispositions
        },
        span_dispositions={
            (item.concept_id, item.peripheral_span_id): item
            for item in resolved_span_dispositions
        },
        restorations={key: dict(value) for key, value in restored.items()},
        overrides={
            key: tuple(value) for key, value in by_concept.items()
        },
        by_reflexes={
            key: tuple(value) for key, value in by_reflexes.items()
        },
    )


@dataclass(frozen=True)
class ColumnOutcome:
    """One resolved column, with the mass it contributes."""

    resolution: ColumnResolution
    log_mass: float
    reading: ColumnReading
    raw_log_mass: float | None = None

    @property
    def effective_raw_log_mass(self) -> float:
        """Pre-normalization per-column log-mass used for cross-component quality."""
        return self.log_mass if self.raw_log_mass is None else self.raw_log_mass


def _residue_outcome(
    plan: AssemblyPlan,
    concept_id: str,
    column_index: int,
    reflexes: tuple[str | None, ...],
    evidence_column_id: str | None = None,
) -> ColumnOutcome:
    disposition = (plan.dispositions.get((concept_id, evidence_column_id))
                   or plan.dispositions.get((concept_id, column_index)))
    if disposition is not None:
        proto = disposition.proto_segment
        return ColumnOutcome(
            resolution=ColumnResolution(
                column_index=column_index,
                reflexes=reflexes,
                proto_segment=proto,
                resolved_by="residue_disposition",
            ),
            log_mass=RESIDUE_COLUMN_LOG_MASS,
            reading=frozenset() if proto is None else frozenset({proto}),
        )
    proto: str | None = None
    if (
        plan.residue_policy is ResiduePolicy.RETAIN_FROM_WITNESS
        and plan.residue_witness_index is not None
    ):
        proto = reflexes[plan.residue_witness_index]
    return ColumnOutcome(
        resolution=ColumnResolution(
            column_index=column_index,
            reflexes=reflexes,
            proto_segment=proto,
            resolved_by="residue_policy",
        ),
        log_mass=RESIDUE_COLUMN_LOG_MASS,
        reading=frozenset() if proto is None else frozenset({proto}),
    )


def _matched_outcome(
    item: CorrespondenceCommitment,
    column_index: int,
    reflexes: tuple[str | None, ...],
    *,
    conditioned: bool,
    competing: Sequence[str] = (),
    rivals: Sequence[CorrespondenceCommitment] = (),
) -> ColumnOutcome:
    proto = item.proto_segment
    return ColumnOutcome(
        resolution=ColumnResolution(
            column_index=column_index,
            reflexes=reflexes,
            set_id=item.set_id,
            proto_segment=proto,
            resolved_by="conditioned_set" if conditioned else "set",
            competing_set_ids=tuple(competing),
            competing_choices=tuple(
                CompetingChoice(
                    set_id=rival.set_id,
                    proto_segment=rival.proto_segment,
                    confidence=rival.confidence,
                    conditioning=rival.conditioning,
                )
                for rival in rivals
            ),
            decided_by_equal_confidence=any(
                rival.confidence == item.confidence
                and rival.proto_segment != item.proto_segment
                for rival in rivals
            ),
        ),
        log_mass=math.log(item.confidence),
        reading=frozenset() if proto is None else frozenset({proto}),
    )


@dataclass(frozen=True)
class ConditionedFiringRecord:
    """Per-commitment firing summary across assembled columns of a node."""

    set_id: str
    conditioning_dsl: str
    proto_segment: str | None
    matched_columns: int
    total_columns: int
    missed_neighbors: tuple[tuple[str, str, int], ...] = ()
    cyclic_columns: tuple[tuple[str, int], ...] = ()


def _aggregate_firing_records(
    records: Sequence[ConditionedFiringRecord],
) -> tuple[ConditionedFiringRecord, ...]:
    """Deterministically merge per-column/per-concept ConditionedFiringRecords."""
    if not records:
        return ()
    grouped: dict[
        tuple[str, str, str | None],
        tuple[int, int, dict[tuple[str, str], int], set[tuple[str, int]]],
    ] = {}
    for rec in records:
        key = (rec.set_id, rec.conditioning_dsl, rec.proto_segment)
        matched, total, missed, cyclic = grouped.get(key, (0, 0, {}, set()))
        matched += rec.matched_columns
        total += rec.total_columns
        for side, proto_token, count in rec.missed_neighbors:
            missed[(side, proto_token)] = missed.get((side, proto_token), 0) + count
        cyclic.update(rec.cyclic_columns)
        grouped[key] = (matched, total, missed, cyclic)
    result: list[ConditionedFiringRecord] = []
    for (set_id, conditioning_dsl, proto_segment) in sorted(
        grouped, key=lambda k: (k[0], k[1], k[2] or "")
    ):
        matched, total, missed, cyclic = grouped[
            (set_id, conditioning_dsl, proto_segment)
        ]
        ordered_missed = tuple(
            (side, proto_token, count)
            for (side, proto_token), count in sorted(
                missed.items(), key=lambda item: (-item[1], item[0][0], item[0][1])
            )
        )
        result.append(
            ConditionedFiringRecord(
                set_id=set_id,
                conditioning_dsl=conditioning_dsl,
                proto_segment=proto_segment,
                matched_columns=matched,
                total_columns=total,
                missed_neighbors=ordered_missed,
                cyclic_columns=tuple(sorted(cyclic)),
            )
        )
    return tuple(result)


def _first_undecided_neighbour(
    readings: Sequence[ColumnReading],
    index: int,
    *,
    forward: bool,
) -> int | None:
    positions = (
        range(index + 1, len(readings)) if forward else range(index - 1, -1, -1)
    )
    for position in positions:
        if readings[position] is None:
            return position
    return None


def _undecided_dependencies(
    env: RuleEnvironment,
    readings: Sequence[ColumnReading],
    index: int,
) -> set[int]:
    deps: set[int] = set()
    if env.left is not None or env.word_initial:
        left_only = RuleEnvironment(left=env.left, word_initial=env.word_initial)
        if environment_matches(left_only, readings, index) == UNDECIDED:
            pos = _first_undecided_neighbour(readings, index, forward=False)
            if pos is not None:
                deps.add(pos)
    if env.right is not None or env.word_final:
        right_only = RuleEnvironment(right=env.right, word_final=env.word_final)
        if environment_matches(right_only, readings, index) == UNDECIDED:
            pos = _first_undecided_neighbour(readings, index, forward=True)
            if pos is not None:
                deps.add(pos)
    return deps


def _tarjan_sccs(
    nodes: Sequence[int],
    deps: Mapping[int, set[int]],
) -> list[list[int]]:
    node_set = set(nodes)
    index_counter = 0
    indices: dict[int, int] = {}
    lowlink: dict[int, int] = {}
    stack: list[int] = []
    on_stack: set[int] = set()
    sccs: list[list[int]] = []

    def strongconnect(v: int) -> None:
        nonlocal index_counter
        indices[v] = index_counter
        lowlink[v] = index_counter
        index_counter += 1
        stack.append(v)
        on_stack.add(v)
        for w in sorted(deps.get(v, ())):
            if w not in node_set:
                continue
            if w not in indices:
                strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif w in on_stack:
                lowlink[v] = min(lowlink[v], indices[w])
        if lowlink[v] == indices[v]:
            comp: list[int] = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                comp.append(w)
                if w == v:
                    break
            sccs.append(sorted(comp))

    for node in sorted(nodes):
        if node not in indices:
            strongconnect(node)
    return sccs


def _record_side_missed_tokens(
    env: RuleEnvironment,
    eval_readings: Sequence[ColumnReading],
    column: int,
    missed_map: dict[tuple[str, str], int],
) -> None:
    if env.left is not None or env.word_initial:
        left_only = RuleEnvironment(left=env.left, word_initial=env.word_initial)
        if environment_matches(left_only, eval_readings, column) is False:
            before, before_complete = _neighbours(eval_readings, column, forward=False)
            left_slots = env.left.slots if env.left is not None else ()
            blamed: frozenset[str] = frozenset()
            for offset, slot in enumerate(reversed(left_slots)):
                if offset >= len(before):
                    blamed = frozenset({WORD_EDGE_TOKEN}) if before_complete else frozenset()
                    break
                if not any(token in before[offset] for token in slot):
                    blamed = before[offset]
                    break
            if not blamed and env.word_initial and len(before) > len(left_slots):
                blamed = before[len(left_slots)]
            if not blamed:
                blamed = (
                    before[0]
                    if before
                    else (frozenset({WORD_EDGE_TOKEN}) if before_complete else frozenset())
                )
            for tok in sorted(blamed):
                missed_map[("left", tok)] = missed_map.get(("left", tok), 0) + 1
    if env.right is not None or env.word_final:
        right_only = RuleEnvironment(right=env.right, word_final=env.word_final)
        if environment_matches(right_only, eval_readings, column) is False:
            after, after_complete = _neighbours(eval_readings, column, forward=True)
            right_slots = env.right.slots if env.right is not None else ()
            blamed = frozenset()
            for offset, slot in enumerate(right_slots):
                if offset >= len(after):
                    blamed = frozenset({WORD_EDGE_TOKEN}) if after_complete else frozenset()
                    break
                if not any(token in after[offset] for token in slot):
                    blamed = after[offset]
                    break
            if not blamed and env.word_final and len(after) > len(right_slots):
                blamed = after[len(right_slots)]
            if not blamed:
                blamed = (
                    after[0]
                    if after
                    else (frozenset({WORD_EDGE_TOKEN}) if after_complete else frozenset())
                )
            for tok in sorted(blamed):
                missed_map[("right", tok)] = missed_map.get(("right", tok), 0) + 1


@dataclass
class _ColumnStats:
    unaccounted: int = 0
    residue_policy_decided: int = 0
    tie_broken: int = 0
    """Historical `columns_decided_by_tie_break`: another distinct set matched."""
    equal_confidence: int = 0
    competing: int = 0
    cyclic_columns: list[tuple[str, int]] = field(default_factory=list)
    firing_records: tuple[ConditionedFiringRecord, ...] = ()


def resolve_columns(
    rows: Sequence[Sequence[str | None]],
    concept_id: str,
    plan: AssemblyPlan,
    *,
    evidence_columns: Sequence = (),
) -> tuple[tuple[ColumnOutcome, ...], _ColumnStats]:
    """Resolve every column of one alignment against a committed inventory.

    Uses a bounded synchronous monotone fixed-point loop ($O(W^2)$ over word
    length $W$). Pass 1 resolves all columns with no conditioned matches (and
    all-gap columns as empty readings). Each subsequent synchronous iteration:

    - fully resolves any deferred column whose conditioned claims all evaluate
      to crisp booleans (no ``UNDECIDED``); and
    - immediately commits the winning ``reading`` of any deferred column whose
      best crisp ``True`` claim strictly dominates every ``UNDECIDED`` claim
      under ``_column_resolution_key``, unblocking acyclic downstream columns
      while finalizing its ``competing_choices`` after the fixed-point finishes.

    If the fixed point stalls with mutually cyclic deferred columns remaining,
    an SCC-based deterministic cycle-breaker breaks ONLY the sink cyclic SCC(s)
    synchronously against pre-cycle readings, records only those actual cyclic
    columns in ``stats.cyclic_columns``, and resumes the fixed-point loop so
    acyclic downstream dependents resolve cleanly.

    Ordering invariant: ``resolve_columns`` executes strictly prior to
    post-column ``_restorations_for`` (``SegmentRestoration`` insertions are
    applied to the assembled sequence afterwards and do not alter column
    conditioning indices).
    """
    width = max((len(row) for row in rows), default=0)
    stats = _ColumnStats()
    reflexes_by_column: dict[int, tuple[str | None, ...]] = {}
    matches_by_column: dict[int, tuple[CorrespondenceCommitment, ...]] = {}
    outcomes: dict[int, ColumnOutcome] = {}
    deferred: list[int] = []
    use_structural_boundaries = not plan.use_legacy_boundary_resolution
    structural_boundary_cols: set[int] = set()

    span_action_by_col: dict[int, tuple[str, int]] = {}
    concept_span_dispositions = {
        span_id: disp
        for (cid, span_id), disp in plan.span_dispositions.items()
        if cid == concept_id
    }
    if concept_span_dispositions and width > 0:
        rows_transposed = [
            tuple(row[c] if c < len(row) else None for row in rows)
            for c in range(width)
        ]
        ev_col_ids = (
            [col.column_id for col in evidence_columns] if evidence_columns else None
        )
        ev_unit_ids = (
            [col.unit_id for col in evidence_columns] if evidence_columns else None
        )
        spans = identify_peripheral_spans(
            concept_id,
            plan.child_node_ids,
            rows_transposed,
            evidence_column_ids=ev_col_ids,
            unit_ids=ev_unit_ids,
            resolved_by_column=None,
            require_boundary_if_multi_unit=False,
        )
        for span in spans:
            disp = concept_span_dispositions.get(span.peripheral_span_id)
            if disp is None:
                continue
            for idx in span.column_indices:
                span_action_by_col.setdefault(
                    idx, (disp.action, span.witness_child_index)
                )

    def column_matches(column, reflexes):
        if plan.contract_version == "legacy":
            return plan.by_reflexes.get(reflexes, ())
        binding = plan.column_bindings.get(evidence_columns[column].column_id)
        if binding is None:
            return ()
        if tuple(binding.reflexes) != reflexes:
            raise ValueError("bound evidence column changed reflexes; re-survey and preview")
        return tuple(item for item in plan.commitments if item.set_id == binding.set_id)

    def _resolve_structural_boundary(
        column: int,
        reflexes: tuple[str | None, ...],
    ) -> tuple[ColumnOutcome, bool]:
        ev_col_id = evidence_columns[column].column_id if evidence_columns else None
        has_explicit_disp = (
            (concept_id, ev_col_id) in plan.dispositions
            or (concept_id, column) in plan.dispositions
            or column in span_action_by_col
        )
        if has_explicit_disp:
            outcome, _ = _resolve_residue(column, reflexes)
            return outcome, False
        structural_boundary_cols.add(column)
        ev_unit_id = (
            evidence_columns[column].unit_id
            if evidence_columns and column < len(evidence_columns)
            else None
        )
        attested_count = sum(r is not None for r in reflexes)
        if attested_count >= 2 or (
            ev_unit_id is not None and ev_unit_id.startswith("boundary:")
        ):
            proto: str | None = _canonical_structural_boundary(
                reflexes, plan.residue_witness_index
            )
        elif (
            plan.residue_policy is ResiduePolicy.RETAIN_FROM_WITNESS
            and plan.residue_witness_index is not None
        ):
            proto = reflexes[plan.residue_witness_index]
        else:
            proto = None
        return (
            ColumnOutcome(
                resolution=ColumnResolution(
                    column_index=column,
                    reflexes=reflexes,
                    proto_segment=proto,
                    resolved_by="residue_policy",
                ),
                log_mass=0.0,
                reading=frozenset() if proto is None else frozenset({proto}),
            ),
            False,
        )

    def _resolve_residue(
        column: int,
        reflexes: tuple[str | None, ...],
    ) -> tuple[ColumnOutcome, bool]:
        outcome = _residue_outcome(
            plan,
            concept_id,
            column,
            reflexes,
            evidence_columns[column].column_id if evidence_columns else None,
        )
        if outcome.resolution.resolved_by == "residue_policy":
            span_action = span_action_by_col.get(column)
            if span_action is not None:
                action, witness_index = span_action
                seg = reflexes[witness_index] if action == "retain" else None
                outcome = ColumnOutcome(
                    resolution=outcome.resolution.model_copy(
                        update={
                            "proto_segment": seg,
                            "resolved_by": "residue_disposition",
                        }
                    ),
                    log_mass=RESIDUE_COLUMN_LOG_MASS,
                    reading=frozenset() if seg is None else frozenset({seg}),
                )
                return outcome, False
        if outcome.resolution.resolved_by == "residue_disposition":
            return outcome, False
        return outcome, True

    def _resolve_unconditioned_matches(
        column: int,
        reflexes: tuple[str | None, ...],
        unconditioned_matches: Sequence[CorrespondenceCommitment],
    ) -> tuple[ColumnOutcome, int, int, int, bool]:
        best = _choose_column_commitment(unconditioned_matches)
        rivals = _competing_choices(best, unconditioned_matches)
        competing = tuple(
            dict.fromkeys(
                item.set_id for item in rivals if item.set_id != best.set_id
            )
        )
        outcome = _matched_outcome(
            best,
            column,
            reflexes,
            conditioned=False,
            competing=competing,
            rivals=rivals,
        )
        return (
            outcome,
            int(bool(competing)),
            int(bool(rivals)),
            int(outcome.resolution.decided_by_equal_confidence),
            False,
        )

    def _resolve_conditioned_column(
        column: int,
        reflexes: tuple[str | None, ...],
        matches: tuple[CorrespondenceCommitment, ...],
        satisfied: Sequence[CorrespondenceCommitment],
    ) -> tuple[ColumnOutcome, int, int, int, bool]:
        # Strict Elsewhere Condition: any satisfied conditioned claim
        # supersedes unconditioned (conditioning=None) claims.
        if satisfied:
            best = _choose_column_commitment(satisfied)
            rivals = _competing_choices(best, satisfied)
            competing = tuple(
                dict.fromkeys(
                    item.set_id for item in rivals if item.set_id != best.set_id
                )
            )
            outcome = _matched_outcome(
                best,
                column,
                reflexes,
                conditioned=True,
                competing=competing,
                rivals=rivals,
            )
            return (
                outcome,
                int(bool(competing)),
                int(bool(rivals)),
                int(outcome.resolution.decided_by_equal_confidence),
                False,
            )
        fallback = [item for item in matches if item.conditioning is None]
        if fallback:
            return _resolve_unconditioned_matches(column, reflexes, fallback)
        outcome, counts_as_unaccounted = _resolve_residue(column, reflexes)
        return outcome, 0, 0, 0, counts_as_unaccounted

    def _record_outcome(
        column: int,
        outcome: ColumnOutcome,
        tie_inc: int,
        comp_inc: int,
        eq_inc: int,
        unacc: bool,
    ) -> None:
        outcomes[column] = outcome
        decided[column] = outcome.reading
        stats.tie_broken += tie_inc
        stats.competing += comp_inc
        stats.equal_confidence += eq_inc
        if unacc:
            stats.unaccounted += 1
            stats.residue_policy_decided += 1

    decided: dict[int, ColumnReading] = {}
    for column in range(width):
        reflexes = tuple(
            row[column] if column < len(row) else None for row in rows
        )
        if all(segment is None for segment in reflexes):
            # Columns skipped as all-gap contribute nothing and are decided as
            # such, so the walk in `environments` steps over them rather than
            # stalling on them.
            decided[column] = frozenset()
            continue
        reflexes_by_column[column] = reflexes
        if use_structural_boundaries and _is_boundary_only_reflexes(reflexes):
            outcome, counts_as_unaccounted = _resolve_structural_boundary(
                column, reflexes
            )
            _record_outcome(column, outcome, 0, 0, 0, counts_as_unaccounted)
            continue
        matches = column_matches(column, reflexes)
        matches_by_column[column] = matches
        if any(item.conditioning is not None for item in matches):
            deferred.append(column)
            decided[column] = None
            continue
        if matches:
            outcome, tie_inc, comp_inc, eq_inc, unacc = (
                _resolve_unconditioned_matches(column, reflexes, matches)
            )
            _record_outcome(column, outcome, tie_inc, comp_inc, eq_inc, unacc)
        else:
            outcome, counts_as_unaccounted = _resolve_residue(column, reflexes)
            _record_outcome(column, outcome, 0, 0, 0, counts_as_unaccounted)

    # Crisp synchronous monotone fixed-point loop with SCC-scoped cycle breaking.
    remaining_deferred = list(deferred)
    pending_rivals: list[int] = []
    cyclic_column_set: set[int] = set()
    pre_cycle_readings_by_col: dict[int, tuple[ColumnReading, ...]] = {}

    while remaining_deferred:
        readings = readings_from(rows, decided)
        newly_resolved: list[tuple[int, ColumnOutcome, int, int, int, bool]] = []
        newly_committed_readings: list[tuple[int, ColumnReading]] = []
        for column in remaining_deferred:
            reflexes = reflexes_by_column[column]
            matches = matches_by_column[column]
            conditioned_items = [
                item for item in matches if item.conditioning is not None
            ]
            verdicts = [
                (item, environment_matches(item.conditioning, readings, column))
                for item in conditioned_items
            ]
            satisfied = [item for item, verdict in verdicts if verdict is True]
            undecided = [item for item, verdict in verdicts if verdict == UNDECIDED]
            if not undecided:
                outcome, tie_inc, comp_inc, eq_inc, unacc = (
                    _resolve_conditioned_column(column, reflexes, matches, satisfied)
                )
                newly_resolved.append(
                    (column, outcome, tie_inc, comp_inc, eq_inc, unacc)
                )
            elif satisfied:
                best_satisfied = _choose_column_commitment(satisfied)
                best_key = _column_resolution_key(best_satisfied)
                if all(best_key < _column_resolution_key(u) for u in undecided):
                    reading = (
                        frozenset()
                        if best_satisfied.proto_segment is None
                        else frozenset({best_satisfied.proto_segment})
                    )
                    newly_committed_readings.append((column, reading))

        if newly_resolved or newly_committed_readings:
            resolved_cols: set[int] = set()
            for column, outcome, tie_inc, comp_inc, eq_inc, unacc in newly_resolved:
                _record_outcome(column, outcome, tie_inc, comp_inc, eq_inc, unacc)
                resolved_cols.add(column)
            for column, reading in newly_committed_readings:
                decided[column] = reading
                pending_rivals.append(column)
                resolved_cols.add(column)
            remaining_deferred = [
                col for col in remaining_deferred if col not in resolved_cols
            ]
            continue

        # Stalled: compute undecided dependency graph and break ONLY sink cyclic SCC(s).
        pre_cycle_readings = readings
        deps: dict[int, set[int]] = {}
        remaining_set = set(remaining_deferred)
        for column in remaining_deferred:
            col_deps: set[int] = set()
            for item in matches_by_column[column]:
                if item.conditioning is None:
                    continue
                if environment_matches(item.conditioning, pre_cycle_readings, column) == UNDECIDED:
                    col_deps.update(
                        d
                        for d in _undecided_dependencies(
                            item.conditioning, pre_cycle_readings, column
                        )
                        if d in remaining_set
                    )
            deps[column] = col_deps

        sccs = _tarjan_sccs(remaining_deferred, deps)
        cyclic_sccs = [
            comp
            for comp in sccs
            if len(comp) >= 2 or (len(comp) == 1 and comp[0] in deps.get(comp[0], ()))
        ]
        sink_cyclic_sccs = [
            comp
            for comp in cyclic_sccs
            if not any(
                dep not in set(comp)
                for col in comp
                for dep in deps.get(col, ())
            )
        ]
        to_break_sccs = sink_cyclic_sccs or cyclic_sccs or [sorted(remaining_deferred)]
        cols_to_break = sorted({col for comp in to_break_sccs for col in comp})

        cycle_resolved: list[tuple[int, ColumnOutcome, int, int, int, bool]] = []
        for column in cols_to_break:
            stats.cyclic_columns.append((concept_id, column))
            cyclic_column_set.add(column)
            pre_cycle_readings_by_col[column] = pre_cycle_readings
            reflexes = reflexes_by_column[column]
            matches = matches_by_column[column]
            satisfied = [
                item
                for item in matches
                if item.conditioning is not None
                and environment_matches(item.conditioning, pre_cycle_readings, column)
                is True
            ]
            outcome, tie_inc, comp_inc, eq_inc, unacc = _resolve_conditioned_column(
                column, reflexes, matches, satisfied
            )
            cycle_resolved.append((column, outcome, tie_inc, comp_inc, eq_inc, unacc))
        broken_set = set(cols_to_break)
        for column, outcome, tie_inc, comp_inc, eq_inc, unacc in cycle_resolved:
            _record_outcome(column, outcome, tie_inc, comp_inc, eq_inc, unacc)
        remaining_deferred = [
            col for col in remaining_deferred if col not in broken_set
        ]

    # Finalize competing_choices for columns whose winning reading committed early.
    if pending_rivals:
        final_readings_for_rivals = readings_from(rows, decided)
        for column in pending_rivals:
            reflexes = reflexes_by_column[column]
            matches = matches_by_column[column]
            satisfied = [
                item
                for item in matches
                if item.conditioning is not None
                and environment_matches(
                    item.conditioning, final_readings_for_rivals, column
                )
                is True
            ]
            outcome, tie_inc, comp_inc, eq_inc, unacc = _resolve_conditioned_column(
                column, reflexes, matches, satisfied
            )
            _record_outcome(column, outcome, tie_inc, comp_inc, eq_inc, unacc)

    # Per-conditioned-claim firing diagnostics across deferred columns.
    if deferred:
        final_readings = readings_from(rows, decided)
        firing_counts: dict[
            tuple[str, str, str | None],
            list[Any],
        ] = {}
        for column in deferred:
            eval_readings = pre_cycle_readings_by_col.get(column, final_readings)
            for item in matches_by_column[column]:
                env = item.conditioning
                if env is None:
                    continue
                dsl = env.to_dsl()
                key = (item.set_id, dsl, item.proto_segment)
                bucket = firing_counts.get(key)
                if bucket is None:
                    bucket = [0, 0, {}, set()]
                    firing_counts[key] = bucket
                bucket[1] += 1  # total_columns
                if column in cyclic_column_set:
                    bucket[3].add((concept_id, column))
                verdict = environment_matches(env, eval_readings, column)
                if verdict is True:
                    bucket[0] += 1  # matched_columns
                elif verdict is False:
                    _record_side_missed_tokens(env, eval_readings, column, bucket[2])
        stats.firing_records = tuple(
            ConditionedFiringRecord(
                set_id=set_id,
                conditioning_dsl=dsl,
                proto_segment=proto_segment,
                matched_columns=matched,
                total_columns=total,
                missed_neighbors=tuple(
                    (side, proto_token, count)
                    for (side, proto_token), count in sorted(
                        missed_map.items(),
                        key=lambda entry: (-entry[1], entry[0][0], entry[0][1]),
                    )
                ),
                cyclic_columns=tuple(sorted(cyclic_coords)),
            )
            for (set_id, dsl, proto_segment), (
                matched,
                total,
                missed_map,
                cyclic_coords,
            ) in sorted(
                firing_counts.items(),
                key=lambda entry: (entry[0][0], entry[0][1], entry[0][2] or ""),
            )
        )

    if evidence_columns:
        for column, outcome in tuple(outcomes.items()):
            evidence = evidence_columns[column]
            is_unmatched_phonological = (
                outcome.resolution.resolved_by == "residue_policy"
                and column not in structural_boundary_cols
            )
            resolution = outcome.resolution.model_copy(update={
                "evidence_column_id": evidence.column_id, "unit_id": evidence.unit_id,
                "source_positions": evidence.sources,
                "unmatched_reason": (
                    "no commitment for this exact evidence column"
                    if is_unmatched_phonological
                    else None
                )})
            outcomes[column] = ColumnOutcome(
                resolution,
                outcome.log_mass,
                outcome.reading,
                raw_log_mass=outcome.raw_log_mass,
            )
    ordered = tuple(outcomes[column] for column in sorted(outcomes))
    return ordered, stats


def _choice_identity(
    item: CorrespondenceCommitment,
) -> tuple[str, str | None, str | None]:
    """What makes two applicable claims different choices.

    Not `set_id` alone: units-v2 lets one local set carry several conditioned
    values, and two of them can hold in the same column. Confidence and
    rationale are not part of it — they grade a choice, they do not make it a
    different one.
    """
    return (*claim_key(item), item.proto_segment)


def _competing_choices(
    best: CorrespondenceCommitment,
    satisfied: Sequence[CorrespondenceCommitment],
) -> tuple[CorrespondenceCommitment, ...]:
    """Distinct applicable choices other than the one the column emitted.

    Ordered by the resolution key, so the runner-up comes first. A duplicate of
    the winner's choice identity, or of an already-listed rival, is not a
    second competitor.
    """
    seen = {_choice_identity(best)}
    rivals: list[CorrespondenceCommitment] = []
    for item in sorted(satisfied, key=_column_resolution_key):
        identity = _choice_identity(item)
        if identity in seen:
            continue
        seen.add(identity)
        rivals.append(item)
    return tuple(rivals)


def _column_resolution_key(
    item: CorrespondenceCommitment,
) -> tuple[float, bool, str, str, str]:
    return (
        -item.confidence,
        item.proto_segment is not None,
        item.proto_segment or "",
        item.set_id,
        claim_key(item)[1] or "",
    )


def _choose_column_commitment(
    satisfied: Sequence[CorrespondenceCommitment],
) -> CorrespondenceCommitment:
    """Pick among committed sets that all match one column.

    By mass first, and where the mass is equal by `TIE_BREAK_POLICY` — ascending
    lexicographic order of the proto segment, which is arbitrary and says so.
    The model gets a chance at it before this does: `test_proto_assembly` lists
    every such column so a session can condition one of the sets, split a set, or
    say in its summary that the evidence does not decide.
    """
    return min(satisfied, key=_column_resolution_key)


@dataclass(frozen=True)
class _ComponentDistribution:
    """Lightweight view over one component's candidates for a single child."""

    candidates: tuple[Any, ...]


def _is_structural_boundary_outcome(outcome: ColumnOutcome) -> bool:
    seg = outcome.resolution.proto_segment
    return (
        seg is not None
        and seg in MORPHOLOGICAL_BOUNDARY_TOKENS
        and _is_boundary_only_reflexes(outcome.resolution.reflexes)
    )


def _filter_structural_boundary_entries(
    entries: Sequence[tuple[bool, Any]],
    *,
    structural_boundaries: bool,
    boundary_tokens: Sequence[str | None] | None = None,
) -> list[Any]:
    """Keep structural boundary entries ONLY between two non-empty material entries.

    When consecutive structural boundaries are adjacent, retain a single
    boundary and prefer ``'+'`` over ``'-'`` (matching workspace assembly
    boundary sanitization).
    """
    if not structural_boundaries:
        return [payload for _is_boundary, payload in entries]
    filtered: list[Any] = []
    pending_boundary: Any | None = None
    pending_token: str | None = None
    for idx, (is_boundary, payload) in enumerate(entries):
        if is_boundary:
            tok = (
                boundary_tokens[idx]
                if boundary_tokens is not None
                else (payload if isinstance(payload, str) else None)
            )
            if filtered:
                if pending_boundary is None:
                    pending_boundary = payload
                    pending_token = tok
                elif tok == "+" and pending_token == "-":
                    pending_boundary = payload
                    pending_token = tok
        else:
            if pending_boundary is not None:
                filtered.append(pending_boundary)
                pending_boundary = None
                pending_token = None
            filtered.append(payload)
    return filtered


def _prune_dangling_structural_boundaries(
    outcomes: Sequence[ColumnOutcome],
    restorations: Mapping[int, SegmentRestoration],
    *,
    structural_boundaries: bool = True,
) -> tuple[ColumnOutcome, ...]:
    """Clear proto_segment on leading, trailing, or doubled structural boundaries."""
    if not structural_boundaries or not outcomes:
        return tuple(outcomes)
    by_column = {outcome.resolution.column_index: outcome for outcome in outcomes}
    entries: list[tuple[bool, int | None]] = []
    tokens: list[str | None] = []
    for position in sorted(set(by_column) | set(restorations)):
        restoration = restorations.get(position)
        if restoration is not None:
            entries.append((False, None))
            tokens.append(None)
        outcome = by_column.get(position)
        if outcome is not None and outcome.resolution.proto_segment is not None:
            entries.append((_is_structural_boundary_outcome(outcome), position))
            tokens.append(outcome.resolution.proto_segment)
    kept_positions = {
        pos
        for pos in _filter_structural_boundary_entries(
            entries,
            structural_boundaries=True,
            boundary_tokens=tokens,
        )
        if pos is not None
    }
    pruned: list[ColumnOutcome] = []
    for outcome in outcomes:
        col_idx = outcome.resolution.column_index
        if (
            _is_structural_boundary_outcome(outcome)
            and col_idx not in kept_positions
        ):
            pruned.append(
                ColumnOutcome(
                    resolution=outcome.resolution.model_copy(
                        update={"proto_segment": None}
                    ),
                    log_mass=outcome.log_mass,
                    reading=frozenset(),
                    raw_log_mass=outcome.raw_log_mass,
                )
            )
        else:
            pruned.append(outcome)
    return tuple(pruned)


def _assemble_segments(
    outcomes: Sequence[ColumnOutcome],
    restorations: Mapping[int, SegmentRestoration],
    *,
    structural_boundaries: bool = True,
) -> tuple[str, ...]:
    """Concatenate the resolved columns, inserting restorations by index.

    Restoration indices are into the alignment under the committed overlays and
    are unaffected by other restorations, so however many are committed the
    insertion order is deterministic and independent of them. An index past the
    last resolved column appends, which is how a lost word-final segment is
    restored. When ``structural_boundaries=True``, structural morpheme boundary
    tokens (``+`` / ``-``) are emitted only between two non-empty emitted
    material runs (never dangling at word edges or doubled).
    """
    by_column = {outcome.resolution.column_index: outcome for outcome in outcomes}
    entries: list[tuple[bool, str]] = []
    for position in sorted(set(by_column) | set(restorations)):
        restoration = restorations.get(position)
        if restoration is not None:
            entries.append((False, restoration.proto_segment))
        outcome = by_column.get(position)
        if outcome is not None and outcome.resolution.proto_segment is not None:
            entries.append(
                (
                    _is_structural_boundary_outcome(outcome),
                    outcome.resolution.proto_segment,
                )
            )
    return tuple(
        _filter_structural_boundary_entries(
            entries, structural_boundaries=structural_boundaries
        )
    )


def _column_tied_alternatives(
    outcome: ColumnOutcome,
    threshold: float,
) -> tuple[str | None, ...]:
    """Competing proto-segments for one tied or low-confidence column outcome."""
    resolution = outcome.resolution
    if resolution.resolved_by not in {"set", "conditioned_set"}:
        return (resolution.proto_segment,)
    confidence = math.exp(outcome.log_mass)
    choices: list[str | None] = [resolution.proto_segment]
    if resolution.decided_by_equal_confidence:
        for rival in resolution.competing_choices:
            if (
                math.isclose(rival.confidence, confidence, abs_tol=1e-12)
                and rival.proto_segment not in choices
            ):
                choices.append(rival.proto_segment)
    if confidence <= threshold + 1e-12 and len(set(resolution.reflexes)) > 1:
        for rival in resolution.competing_choices:
            if rival.confidence <= threshold + 1e-12 and rival.proto_segment not in choices:
                choices.append(rival.proto_segment)
        for reflex in sorted(
            set(resolution.reflexes),
            key=lambda token: (token is not None, token or ""),
        ):
            if (
                reflex in MORPHOLOGICAL_BOUNDARY_TOKENS
                and not (resolution.unit_id or "").startswith("boundary:")
            ):
                continue
            if reflex not in choices:
                choices.append(reflex)
    return tuple(choices)


@dataclass(frozen=True)
class _ColumnChoice:
    """One candidate proto-segment emission, its log-mass, and provenance for a column."""

    proto_segment: str | None
    log_mass: float
    set_id: str | None = None
    is_committed: bool = False
    raw_log_mass: float | None = None


def _residue_tie_choices(outcome: ColumnOutcome) -> tuple[_ColumnChoice, ...]:
    """Expand a single-unit `retain_from_witness` residue column with >= 2 reflexes.

    Starts with `resolution.proto_segment` (choice 0, the declared witness reflex)
    at `RESIDUE_COLUMN_LOG_MASS`, and appends every other distinct reflex attested
    across children at `RESIDUE_COLUMN_LOG_MASS - RESIDUE_WITNESS_SECONDARY_PENALTY`
    (~60/40 witness vs runner-up prior, so runner-up reflexes stay strongly alive
    in the beam while honoring `residue_witness_child_id` over minor derivation-count
    jitter).
    """
    resolution = outcome.resolution
    if len(set(resolution.reflexes)) <= 1:
        return (_ColumnChoice(resolution.proto_segment, outcome.log_mass),)
    is_boundary_unit = (resolution.unit_id or "").startswith("boundary:")
    ordered: list[str | None] = [resolution.proto_segment]
    for reflex in sorted(
        set(resolution.reflexes),
        key=lambda token: (token is not None, token or ""),
    ):
        if reflex in MORPHOLOGICAL_BOUNDARY_TOKENS and not is_boundary_unit:
            continue
        if reflex not in ordered:
            ordered.append(reflex)
    if len(ordered) <= 1:
        return (_ColumnChoice(resolution.proto_segment, outcome.log_mass),)
    return tuple(
        _ColumnChoice(
            segment,
            RESIDUE_COLUMN_LOG_MASS
            if idx == 0
            else RESIDUE_COLUMN_LOG_MASS - RESIDUE_WITNESS_SECONDARY_PENALTY,
            set_id=None,
            is_committed=False,
        )
        for idx, segment in enumerate(ordered)
    )


def _committed_choices(
    outcome: ColumnOutcome,
    *,
    policy: BeamPolicy,
) -> tuple[_ColumnChoice, ...]:
    """Build per-column outcome choices for a committed (`set`/`conditioned_set`) column.

    Order of operations (Guard #1):
      1. Base winner was already resolved on raw confidence in `resolve_columns`.
      2. Expand competing choices on raw confidence (`soft_unequal_alternatives`
         or legacy `tied_confidence_threshold`).
      3. Optionally normalize committed column log-masses so `sum(p_i) = 1.0`.
    """
    resolution = outcome.resolution
    raw_c = math.exp(outcome.log_mass)
    if not policy.soft_unequal_alternatives:
        if policy.tied_confidence_threshold is None:
            choices: tuple[_ColumnChoice, ...] = (
                _ColumnChoice(
                    resolution.proto_segment,
                    outcome.log_mass,
                    set_id=resolution.set_id,
                    is_committed=True,
                ),
            )
        else:
            rival_set_by_seg: dict[str | None, str] = {}
            for rival in resolution.competing_choices:
                rival_set_by_seg.setdefault(rival.proto_segment, rival.set_id)
            segments = _column_tied_alternatives(
                outcome, policy.tied_confidence_threshold
            )
            legacy_entries: list[_ColumnChoice] = []
            for idx, segment in enumerate(segments):
                if idx == 0:
                    legacy_entries.append(
                        _ColumnChoice(
                            segment,
                            outcome.log_mass,
                            set_id=resolution.set_id,
                            is_committed=True,
                        )
                    )
                elif segment in rival_set_by_seg:
                    legacy_entries.append(
                        _ColumnChoice(
                            segment,
                            outcome.log_mass,
                            set_id=rival_set_by_seg[segment],
                            is_committed=True,
                        )
                    )
                else:
                    legacy_entries.append(
                        _ColumnChoice(
                            segment,
                            outcome.log_mass,
                            set_id=None,
                            is_committed=False,
                        )
                    )
            choices = tuple(legacy_entries)
    else:
        soft_qualifies = raw_c < 1.0 - 1e-12 and (
            policy.tied_confidence_threshold is None
            or raw_c <= policy.tied_confidence_threshold + 1e-12
        )
        seen: set[str | None] = {resolution.proto_segment}
        equal_committed_rivals: list[tuple[str | None, str]] = []
        unequal_committed_rivals: list[tuple[str | None, str, float]] = []
        if resolution.decided_by_equal_confidence:
            for rival in resolution.competing_choices:
                if (
                    math.isclose(rival.confidence, raw_c, abs_tol=1e-12)
                    and rival.proto_segment not in seen
                ):
                    seen.add(rival.proto_segment)
                    equal_committed_rivals.append((rival.proto_segment, rival.set_id))
        if soft_qualifies:
            for rival in resolution.competing_choices:
                if rival.proto_segment not in seen:
                    seen.add(rival.proto_segment)
                    if math.isclose(rival.confidence, raw_c, abs_tol=1e-12):
                        equal_committed_rivals.append(
                            (rival.proto_segment, rival.set_id)
                        )
                    else:
                        unequal_committed_rivals.append(
                            (rival.proto_segment, rival.set_id, min(rival.confidence, raw_c))
                        )
        reflex_rivals: list[str | None] = []
        if soft_qualifies and len(set(resolution.reflexes)) > 1:
            is_boundary_unit = (resolution.unit_id or "").startswith("boundary:")
            for reflex in sorted(
                set(resolution.reflexes),
                key=lambda token: (token is not None, token or ""),
            ):
                if reflex in MORPHOLOGICAL_BOUNDARY_TOKENS and not is_boundary_unit:
                    continue
                if reflex not in seen:
                    seen.add(reflex)
                    reflex_rivals.append(reflex)

        total_rivals = (
            len(equal_committed_rivals)
            + len(unequal_committed_rivals)
            + len(reflex_rivals)
        )
        if total_rivals == 0:
            choices = (
                _ColumnChoice(
                    resolution.proto_segment,
                    outcome.log_mass,
                    set_id=resolution.set_id,
                    is_committed=True,
                ),
            )
        else:
            entries: list[_ColumnChoice] = [
                _ColumnChoice(
                    resolution.proto_segment,
                    math.log(max(1e-12, raw_c)),
                    set_id=resolution.set_id,
                    is_committed=True,
                )
            ]
            for seg, rival_set_id in equal_committed_rivals:
                entries.append(
                    _ColumnChoice(
                        seg,
                        math.log(max(1e-12, raw_c)),
                        set_id=rival_set_id,
                        is_committed=True,
                    )
                )

            n_unequal = len(unequal_committed_rivals) + len(reflex_rivals)
            residual = max(0.0, 1.0 - raw_c)
            share = residual / n_unequal if n_unequal > 0 else 0.0
            strict_below_winner = raw_c * (1.0 - 1e-6)

            committed_masses: list[float] = []
            if unequal_committed_rivals:
                # Allocate unequal committed rivals within their share of the
                # `(1 - raw_c)` residual budget, proportional to each rival's
                # raw confidence and strictly below `raw_c`.
                committed_budget = residual * (
                    len(unequal_committed_rivals) / n_unequal
                )
                conf_sum = sum(conf for _, _, conf in unequal_committed_rivals)
                for seg, rival_set_id, rival_conf in unequal_committed_rivals:
                    alloc = (
                        committed_budget * (rival_conf / conf_sum)
                        if conf_sum > 0.0
                        else share
                    )
                    mass = max(1e-12, min(alloc, rival_conf, strict_below_winner))
                    committed_masses.append(mass)
                    entries.append(
                        _ColumnChoice(
                            seg,
                            math.log(mass),
                            set_id=rival_set_id,
                            is_committed=True,
                        )
                    )

            # Unconditional Guard #3 cap: uncommitted daughter reflexes never
            # tie or outrank an explicit commitment or a committed rival, and
            # never exceed RESIDUE_COLUMN_CONFIDENCE.
            reflex_cap = min(share, RESIDUE_COLUMN_CONFIDENCE, strict_below_winner)
            if committed_masses:
                reflex_cap = min(reflex_cap, min(committed_masses) * (1.0 - 1e-6))
            reflex_mass = max(1e-12, reflex_cap)
            reflex_log_mass = math.log(reflex_mass)
            for seg in reflex_rivals:
                entries.append(
                    _ColumnChoice(
                        seg,
                        reflex_log_mass,
                        set_id=None,
                        is_committed=False,
                    )
                )
            choices = tuple(entries)

    if policy.normalize_column_outcomes:
        normalizer = _logsumexp(choice.log_mass for choice in choices)
        choices = tuple(
            _ColumnChoice(
                choice.proto_segment,
                choice.log_mass - normalizer,
                set_id=choice.set_id,
                is_committed=choice.is_committed,
                raw_log_mass=choice.log_mass,
            )
            for choice in choices
        )
    return choices


def _gapped_presence_toggle_signature(
    outcome: ColumnOutcome,
    choices: tuple[_ColumnChoice, ...],
) -> tuple[str | None, tuple[bool, ...], tuple[bool, ...], bool] | None:
    """Signature for contiguous lock-step grouping of gapped presence/absence columns.

    Returns `None` for any full-witness (gapless) column or any non-binary /
    non-presence-toggle column so full-witness columns and reversed-polarity
    gapped columns always vary independently. Includes `resolved_by ==
    "residue_policy"` so committed gapped columns never lock-step with adjacent
    uncommitted `residue_policy` gapped columns.
    """
    gap_pattern = tuple(reflex is None for reflex in outcome.resolution.reflexes)
    if not any(gap_pattern):
        return None
    if len(choices) != 2:
        return None
    polarity = tuple(choice.proto_segment is None for choice in choices)
    if polarity not in ((False, True), (True, False)):
        return None
    return (
        outcome.resolution.unit_id,
        gap_pattern,
        polarity,
        outcome.resolution.resolved_by == "residue_policy",
    )


def _expand_tied_outcomes(
    outcomes: tuple[ColumnOutcome, ...],
    threshold: float | None,
    *,
    policy: BeamPolicy | None = None,
    residue_policy: ResiduePolicy | None = None,
    truncation_counter: list[int] | None = None,
    child_ids: Sequence[str] = (),
    max_variants: int = MAX_UNIT_TUPLES,
) -> tuple[tuple[ColumnOutcome, ...], ...]:
    """Expand tied/low-confidence columns into competing outcome tuples when enabled.

    Contiguous gapped presence/absence columns within the same unit that share
    both child gap pattern and toggle polarity vary together so a multi-segment
    one-sided morpheme toggles as one piece without lock-stepping full-witness
    columns. Outer single-witness peripheral spans (including `+`/`-`-bounded
    affix spans across split units) toggle atomically in lock-step under either
    `witness_default` or `cladistic_tie`. When combinations exceed
    `MAX_UNIT_TUPLES`, prefix expansion prunes best-first by accumulated
    log-mass so early columns are never starved.
    """
    active_policy = (
        policy
        if policy is not None
        else BeamPolicy(tied_confidence_threshold=threshold)
    )
    has_outcome_expansion = (
        active_policy.normalize_column_outcomes
        or active_policy.soft_unequal_alternatives
        or active_policy.expand_single_unit_residue_ties
        or active_policy.tied_confidence_threshold is not None
    )
    if not has_outcome_expansion or not outcomes:
        return (outcomes,)

    distinct_units = {
        outcome.resolution.unit_id
        for outcome in outcomes
        if outcome.resolution.unit_id is not None
    }
    allow_span_tie = (
        active_policy.expand_single_unit_residue_ties
        and residue_policy is not ResiduePolicy.DROP
    )
    allow_residue_tie = allow_span_tie and len(distinct_units) <= 1

    span_choices_by_col: dict[int, tuple[_ColumnChoice, ...]] = {}
    span_index_by_col: dict[int, int] = {}
    if allow_span_tie:
        effective_child_ids = (
            tuple(child_ids)
            if child_ids
            else tuple(
                f"child_{i}"
                for i in range(
                    max(
                        (len(outcome.resolution.reflexes) for outcome in outcomes),
                        default=0,
                    )
                )
            )
        )
        peripheral_spans: tuple[PeripheralSpanCandidate, ...] = (
            identify_peripheral_spans(
                "",
                effective_child_ids,
                [outcome.resolution.reflexes for outcome in outcomes],
                evidence_column_ids=[
                    outcome.resolution.evidence_column_id for outcome in outcomes
                ],
                unit_ids=[outcome.resolution.unit_id for outcome in outcomes],
                resolved_by_column=[
                    outcome.resolution.resolved_by for outcome in outcomes
                ],
                require_boundary_if_multi_unit=True,
            )
        )
        for span_idx, span in enumerate(peripheral_spans):
            span_len = len(span.column_indices)
            d = span.stem_attested_child_count
            w = span.witness_child_index
            is_currently_retained = (
                outcomes[span.column_indices[0]].resolution.proto_segment is not None
            )
            if active_policy.peripheral_residue_policy == "cladistic_tie":
                drop_col_mass = math.log((d - 1.0) / d) / span_len
                if d > 2:
                    retain_col_mass = math.log(1.0 / d) / span_len
                else:
                    retain_col_mass = (
                        math.log(1.0 / d) - STEM_FIRST_TIE_BREAK_EPSILON
                    ) / span_len
                choice0_is_retain = False
                mass0 = drop_col_mass
                mass1 = retain_col_mass
            else:
                choice0_is_retain = is_currently_retained
                mass0 = RESIDUE_COLUMN_LOG_MASS
                mass1 = RESIDUE_COLUMN_LOG_MASS - (
                    RESIDUE_WITNESS_SECONDARY_PENALTY / span_len
                )

            for col_idx in span.column_indices:
                seg = outcomes[col_idx].resolution.reflexes[w]
                seg0 = seg if choice0_is_retain else None
                seg1 = None if choice0_is_retain else seg
                span_choices_by_col[col_idx] = (
                    _ColumnChoice(seg0, mass0, set_id=None, is_committed=False),
                    _ColumnChoice(seg1, mass1, set_id=None, is_committed=False),
                )
                span_index_by_col[col_idx] = span_idx

    per_column: list[tuple[_ColumnChoice, ...]] = []
    for idx, outcome in enumerate(outcomes):
        resolved_by = outcome.resolution.resolved_by
        if idx in span_choices_by_col:
            per_column.append(span_choices_by_col[idx])
        elif resolved_by in {"set", "conditioned_set"}:
            per_column.append(_committed_choices(outcome, policy=active_policy))
        elif allow_residue_tie and resolved_by == "residue_policy":
            per_column.append(_residue_tie_choices(outcome))
        else:
            # Guard #5: never normalize residue_policy, residue_disposition, or restoration.
            per_column.append(
                (
                    _ColumnChoice(
                        outcome.resolution.proto_segment,
                        outcome.log_mass,
                        set_id=outcome.resolution.set_id,
                        is_committed=False,
                    ),
                )
            )

    base_variant: list[ColumnOutcome] = []
    for outcome, choices in zip(outcomes, per_column, strict=True):
        choice0 = choices[0]
        choice0_raw = (
            choice0.log_mass if choice0.raw_log_mass is None else choice0.raw_log_mass
        )
        outcome_raw = outcome.effective_raw_log_mass
        if (
            choice0.proto_segment != outcome.resolution.proto_segment
            or abs(choice0.log_mass - outcome.log_mass) > 1e-15
            or abs(choice0_raw - outcome_raw) > 1e-15
        ):
            resolution = (
                outcome.resolution.model_copy(
                    update={"proto_segment": choice0.proto_segment}
                )
                if choice0.proto_segment != outcome.resolution.proto_segment
                else outcome.resolution
            )
            reading = (
                frozenset()
                if choice0.proto_segment is None
                else frozenset({choice0.proto_segment})
            )
            base_variant.append(
                ColumnOutcome(
                    resolution=resolution,
                    log_mass=choice0.log_mass,
                    reading=reading,
                    raw_log_mass=choice0_raw,
                )
            )
        else:
            base_variant.append(outcome)

    if all(len(choices) <= 1 for choices in per_column):
        return (tuple(base_variant),)

    groups: list[
        tuple[
            list[int],
            int,
            Any,
        ]
    ] = []
    for idx, (outcome, choices) in enumerate(zip(outcomes, per_column, strict=True)):
        if len(choices) <= 1:
            continue
        if idx in span_index_by_col:
            group_sig: Any = ("peripheral_span", span_index_by_col[idx])
        else:
            group_sig = _gapped_presence_toggle_signature(outcome, choices)
        if (
            group_sig is not None
            and groups
            and groups[-1][2] == group_sig
            and groups[-1][0][-1] == idx - 1
        ):
            groups[-1][0].append(idx)
        else:
            groups.append(([idx], len(choices), group_sig))

    # Best-first beam-pruned prefix expansion by accumulated log-mass so early
    # columns are never starved when combinations exceed MAX_UNIT_TUPLES.
    # When max_group_deviations is set, subordinate deviations (Δg = 1 per
    # group with base_mass - choice_mass >= TIE_BREAK_EPSILON) are bounded
    # while exact ties (Δg = 0) are never asymmetrically suppressed.
    max_dev = active_policy.max_group_deviations
    variant_cap = max(1, max_variants)
    frontier: list[tuple[tuple[int, ...], float, int]] = [((), 0.0, 0)]
    truncated = False
    for indices, choice_count, group_sig in groups:
        group_masses = [
            sum(per_column[col_idx][choice_idx].log_mass for col_idx in indices)
            for choice_idx in range(choice_count)
        ]
        base_mass = group_masses[0]
        is_cladistic_peripheral = (
            active_policy.peripheral_residue_policy == "cladistic_tie"
            and isinstance(group_sig, tuple)
            and len(group_sig) == 2
            and group_sig[0] == "peripheral_span"
        )
        if is_cladistic_peripheral:
            # Peripheral spans under `cladistic_tie` are exempt from consuming
            # the `max_group_deviations` budget at both d = 2 and d > 2 so core
            # phonological alternatives are never starved.
            is_subordinate = [False] * choice_count
        else:
            is_subordinate = [
                choice_idx != 0
                and (base_mass - group_masses[choice_idx]) >= TIE_BREAK_EPSILON
                for choice_idx in range(choice_count)
            ]
        if len(frontier) * choice_count > variant_cap:
            # Bounded min-heap keeps memory O(variant_cap) while preserving the
            # base variant (all choice_idx == 0) unconditionally.
            base_entry: tuple[tuple[int, ...], float, int] | None = None
            heap: list[tuple[float, tuple[int, ...], int]] = []
            for partial, score, dev_count in frontier:
                for choice_idx in range(choice_count):
                    next_dev = dev_count + (1 if is_subordinate[choice_idx] else 0)
                    if max_dev is not None and next_dev > max_dev:
                        continue
                    nxt_partial = (*partial, choice_idx)
                    nxt_score = score + group_masses[choice_idx]
                    if all(c == 0 for c in nxt_partial):
                        base_entry = (nxt_partial, nxt_score, next_dev)
                        continue
                    # Invert partial tuple via negative indices for deterministic
                    # min-heap tie-breaking (prefer lexicographically smaller).
                    heap_item = (
                        nxt_score,
                        tuple(-c for c in nxt_partial),
                        next_dev,
                    )
                    keep_non_base = max(0, variant_cap - (1 if base_entry is not None else 0))
                    if len(heap) < keep_non_base:
                        heapq.heappush(heap, heap_item)
                    elif keep_non_base > 0 and heap_item > heap[0]:
                        truncated = True
                        heapq.heapreplace(heap, heap_item)
                    else:
                        truncated = True
            next_frontier: list[tuple[tuple[int, ...], float, int]] = []
            if base_entry is not None:
                next_frontier.append(base_entry)
            for sc, neg_partial, dv in heap:
                next_frontier.append((tuple(-c for c in neg_partial), sc, dv))
            next_frontier.sort(key=lambda item: (-item[1], item[0]))
            frontier = next_frontier[:variant_cap]
        else:
            expanded: list[tuple[tuple[int, ...], float, int]] = []
            for partial, score, dev_count in frontier:
                for choice_idx in range(choice_count):
                    next_dev = dev_count + (1 if is_subordinate[choice_idx] else 0)
                    if max_dev is not None and next_dev > max_dev:
                        continue
                    expanded.append(
                        (
                            (*partial, choice_idx),
                            score + group_masses[choice_idx],
                            next_dev,
                        )
                    )
            if len(expanded) > variant_cap:
                truncated = True
                expanded.sort(key=lambda item: (-item[1], item[0]))
                frontier = expanded[:variant_cap]
            else:
                frontier = expanded
    if truncated and truncation_counter is not None:
        truncation_counter[0] += 1

    # Always keep the base variant (choice_index == 0 everywhere) at index 0.
    frontier.sort(key=lambda item: (any(choice != 0 for choice in item[0]), -item[1], item[0]))

    variants: list[tuple[ColumnOutcome, ...]] = []
    for combo, _score, _dev_count in frontier:
        current = list(base_variant)
        for (indices, _count, _sig), choice_index in zip(groups, combo, strict=True):
            if choice_index == 0:
                continue
            for col_idx in indices:
                base = outcomes[col_idx]
                best_log_mass = per_column[col_idx][0].log_mass
                chosen = per_column[col_idx][choice_index]
                base_resolved_by = base.resolution.resolved_by
                # Guard #4 + [MED-3] + [R2-LOW-3]: never mark
                # decided_by_equal_confidence on residue_policy or non-equal
                # variants, and clear set_id / set truthful resolved_by on
                # uncommitted soft-mode reflex substitutions.
                is_equal_mass = abs(chosen.log_mass - best_log_mass) < TIE_BREAK_EPSILON
                if base_resolved_by == "residue_policy":
                    equal_flag = False
                    resolved_by = "residue_policy"
                    set_id = None
                elif chosen.is_committed:
                    equal_flag = is_equal_mass
                    resolved_by = base_resolved_by
                    set_id = chosen.set_id
                else:
                    equal_flag = (
                        is_equal_mass and not active_policy.soft_unequal_alternatives
                    )
                    resolved_by = (
                        "residue_policy"
                        if active_policy.soft_unequal_alternatives
                        else base_resolved_by
                    )
                    set_id = None
                chosen_raw = (
                    chosen.log_mass
                    if chosen.raw_log_mass is None
                    else chosen.raw_log_mass
                )
                current[col_idx] = ColumnOutcome(
                    resolution=base.resolution.model_copy(
                        update={
                            "proto_segment": chosen.proto_segment,
                            "set_id": set_id,
                            "resolved_by": resolved_by,
                            "decided_by_equal_confidence": equal_flag,
                        }
                    ),
                    log_mass=chosen.log_mass,
                    reading=(
                        frozenset()
                        if chosen.proto_segment is None
                        else frozenset({chosen.proto_segment})
                    ),
                    raw_log_mass=chosen_raw,
                )
        variants.append(tuple(current))
    return tuple(variants)



@dataclass(frozen=True)
class ConceptAssembly:
    """One concept's winning assembly, and everything a report needs from it."""

    report: ConceptAssemblyReport
    residue_policy_columns: int
    tie_broken_columns: int
    equal_confidence_columns: int
    competing_choice_columns: int
    anchors_available: bool
    conditioned_firing_records: tuple[ConditionedFiringRecord, ...] = ()
    cyclic_columns: tuple[tuple[str, int], ...] = ()


@dataclass(frozen=True)
class _CappedDistribution:
    """Lightweight read-only top-k view over a reconstructed child's candidates."""

    concept_id: str
    candidates: tuple[Any, ...]


def _cap_and_renormalize_distribution(
    dist: Any,
    top_k: int,
) -> _CappedDistribution:
    """Truncate a child distribution to top-k and renormalize retained mass to 1.0.

    Sets each retained candidate's `probability` to sum to `1.0` and `log_score`
    to `min(0.0, math.log(prob))` without mutating the source `NodeBeamState`, so
    wide-beam internal clades contribute `1.0` total attestation mass on par with
    leaves.
    """
    retained = dist.candidates[:top_k]
    total_prob = math.fsum(cand.probability for cand in retained)
    if total_prob > 0.0 and all(cand.probability > 0.0 for cand in retained):
        renormalized = []
        for cand in retained:
            prob = min(1.0, max(0.0, cand.probability / total_prob))
            log_prob = min(0.0, math.log(prob))
            renormalized.append(
                cand.model_copy(update={"probability": prob, "log_score": log_prob})
            )
    else:
        normalizer = _logsumexp(cand.log_score for cand in retained)
        renormalized = []
        for cand in retained:
            log_prob = min(0.0, cand.log_score - normalizer)
            prob = math.exp(log_prob)
            renormalized.append(
                cand.model_copy(update={"probability": prob, "log_score": log_prob})
            )
    return _CappedDistribution(
        concept_id=dist.concept_id,
        candidates=tuple(renormalized),
    )


class ProtoInventoryAssembler:
    """Build a parent beam from a committed inventory and the children's beams.

    Mirrors `RuleBasedReconstructor`'s constructor and `reconstruct` shape so the
    agent layer can pick a path by commit shape and nothing else changes. The
    anchor policy behaves as it does there, one step later: a candidate tuple is
    assembled into a form first, and the form is then compared to the concept's
    anchors, with a unique exact match taking the boost before
    `normalize_and_prune`.
    """

    def __init__(
        self,
        *,
        beam_width: int = 5,
        anchor_policy: AnchorPolicy | str = AnchorPolicy.ADVISORY,
        anchor_match_factor: float = 100.0,
        aligner: AlignmentProvider | None = None,
        engine: RuleEngine | None = None,
        max_candidate_tuples: int | None = None,
        semantic_cache: dict | None = None,
        tied_confidence_threshold: float | None = None,
        beam_policy: BeamPolicy | None = None,
        normalize_column_outcomes: bool | None = None,
        soft_unequal_alternatives: bool | None = None,
        expand_single_unit_residue_ties: bool | None = None,
        survey_child_beam_top_k: int | None = None,
        max_group_deviations: int | None = None,
        peripheral_residue_policy: Literal["witness_default", "cladistic_tie"]
        | None = None,
    ) -> None:
        if beam_width < 1:
            raise ValueError("beam_width must be positive")
        if not math.isfinite(anchor_match_factor) or anchor_match_factor < 1.0:
            raise ValueError("anchor_match_factor must be finite and at least 1")
        if max_candidate_tuples is not None and max_candidate_tuples < 1:
            raise ValueError("max_candidate_tuples must be positive")
        if tied_confidence_threshold is not None and (
            isinstance(tied_confidence_threshold, bool)
            or not isinstance(tied_confidence_threshold, (int, float))
            or not math.isfinite(tied_confidence_threshold)
            or not (0.0 < tied_confidence_threshold <= 1.0)
        ):
            raise ValueError("tied_confidence_threshold must be in (0, 1]")
        if beam_policy is not None:
            if not isinstance(beam_policy, BeamPolicy):
                raise ValueError("beam_policy must be a BeamPolicy instance")
            if (
                normalize_column_outcomes is not None
                and normalize_column_outcomes != beam_policy.normalize_column_outcomes
            ):
                raise ValueError(
                    "normalize_column_outcomes disagrees with supplied beam_policy"
                )
            if (
                soft_unequal_alternatives is not None
                and soft_unequal_alternatives != beam_policy.soft_unequal_alternatives
            ):
                raise ValueError(
                    "soft_unequal_alternatives disagrees with supplied beam_policy"
                )
            if (
                expand_single_unit_residue_ties is not None
                and expand_single_unit_residue_ties
                != beam_policy.expand_single_unit_residue_ties
            ):
                raise ValueError(
                    "expand_single_unit_residue_ties disagrees with supplied beam_policy"
                )
            if (
                tied_confidence_threshold is not None
                and tied_confidence_threshold != beam_policy.tied_confidence_threshold
            ):
                raise ValueError(
                    "tied_confidence_threshold disagrees with supplied beam_policy"
                )
            if (
                survey_child_beam_top_k is not None
                and survey_child_beam_top_k != beam_policy.survey_child_beam_top_k
            ):
                raise ValueError(
                    "survey_child_beam_top_k disagrees with supplied beam_policy"
                )
            if (
                max_group_deviations is not None
                and max_group_deviations != beam_policy.max_group_deviations
            ):
                raise ValueError(
                    "max_group_deviations disagrees with supplied beam_policy"
                )
            if (
                peripheral_residue_policy is not None
                and peripheral_residue_policy != beam_policy.peripheral_residue_policy
            ):
                raise ValueError(
                    "peripheral_residue_policy disagrees with supplied beam_policy"
                )
            resolved_policy = beam_policy
        else:
            resolved_policy = BeamPolicy(
                normalize_column_outcomes=bool(normalize_column_outcomes),
                soft_unequal_alternatives=bool(soft_unequal_alternatives),
                expand_single_unit_residue_ties=bool(expand_single_unit_residue_ties),
                tied_confidence_threshold=tied_confidence_threshold,
                survey_child_beam_top_k=survey_child_beam_top_k,
                max_group_deviations=max_group_deviations,
                peripheral_residue_policy=(
                    "witness_default"
                    if peripheral_residue_policy is None
                    else peripheral_residue_policy
                ),
            )
        self.beam_width = beam_width
        self.aligner = aligner or LingPyAligner()
        self.engine = engine or RuleEngine()
        self.anchor_policy = AnchorPolicy(anchor_policy)
        self.anchor_match_factor = anchor_match_factor
        self.anchor_match_log_boost = (
            math.log(anchor_match_factor)
            if self.anchor_policy is AnchorPolicy.SCORED
            else 0.0
        )
        self.max_candidate_tuples = max_candidate_tuples or _tuple_budget(beam_width)
        self.semantic_cache = semantic_cache
        self.beam_policy = resolved_policy
        self.tied_confidence_threshold = resolved_policy.tied_confidence_threshold
        self.normalize_column_outcomes = resolved_policy.normalize_column_outcomes
        self.soft_unequal_alternatives = resolved_policy.soft_unequal_alternatives
        self.expand_single_unit_residue_ties = (
            resolved_policy.expand_single_unit_residue_ties
        )
        self.peripheral_residue_policy = resolved_policy.peripheral_residue_policy
        self.last_variant_truncation_count: int = 0
        self.last_truncated_concept_ids: tuple[str, ...] = ()
        self.last_truncated_tuple_concepts: tuple[str, ...] = ()
        self.last_retained_tuple_mass: dict[str, float] = {}
        self.last_conditioned_firing_records: tuple[ConditionedFiringRecord, ...] = ()
        self.last_cyclic_columns: tuple[tuple[str, int], ...] = ()
        self._fallback_concept_firing: dict[
            str, tuple[list[ConditionedFiringRecord], list[tuple[str, int]]]
        ] = {}
        # Identity is not assembly. An inventory that asserts nothing is walked
        # through the existing rule path with no rules, which is what keeps the
        # empty commit and the node-failure fallback bit-for-bit identical to
        # what they produce today.
        self._identity = RuleBasedReconstructor(
            beam_width=beam_width,
            anchor_policy=self.anchor_policy,
            anchor_match_factor=anchor_match_factor,
            engine=self.engine,
            aligner=self.aligner,
        )

    def align_candidate_tuple(
        self,
        concept_id: str,
        segments_by_child: Mapping[str, tuple[str, ...]],
        plan: AssemblyPlan,
        cache: dict[tuple, tuple[tuple[str | None, ...], ...]],
    ) -> tuple[tuple[str | None, ...], ...]:
        """Align one candidate tuple, positional against `child_node_ids`.

        Caching by candidate tuple is a requirement rather than an optimisation:
        assembly runs over the children's full beams, so a node aligns up to
        `beam_width ** children` tuples per concept and many of them repeat —
        every tuple that differs only in a child which contributes the same
        string, and every concept whose children happen to share a form.

        A child that does not attest the concept contributes an all-gap row, so
        the width of the returned rows always matches `child_node_ids`. That is
        what `build_correspondence_sets` does with an absent node, and it is
        right on the evidence: neither a gap nor an absence attests anything.
        """
        key = (digest([plan.overlay_ids, [o.model_dump(mode="json") for o in plan.overrides.get(concept_id, ())]]), tuple(
            (child_id, segments_by_child.get(child_id))
            for child_id in plan.child_node_ids
        ))
        cached = cache.get(key)
        if cached is not None:
            return cached
        override = self._matching_override(concept_id, segments_by_child, plan)
        if override is not None:
            rows = override.rows
            cache[key] = rows
            return rows
        present = [
            (child_id, segments_by_child[child_id])
            for child_id in plan.child_node_ids
            if child_id in segments_by_child
        ]
        lexicons = [
            LanguageLexicon(
                variety_id=child_id,
                name=child_id,
                forms=(
                    LexicalForm(
                        form_id=f"assembly:{child_id}:{concept_id}",
                        variety_id=child_id,
                        concept_id=concept_id,
                        segments=segments,
                    ),
                ),
            )
            for child_id, segments in present
        ]
        alignment_map = self.aligner.align_multiple(
            lexicons,
            legacy_boundary_blocks=plan.is_persisted_legacy_contract,
        )
        aligned = {
            member.variety_id: member.aligned_segments
            for alignment in alignment_map.alignments
            for member in alignment.members
            if not member.is_anchor
        }
        width = max((len(row) for row in aligned.values()), default=0)
        rows = tuple(
            aligned.get(child_id, (None,) * width)
            for child_id in plan.child_node_ids
        )
        cache[key] = rows
        return rows

    @staticmethod
    def _matching_override(
        concept_id: str,
        segments_by_child: Mapping[str, tuple[str, ...]],
        plan: AssemblyPlan,
    ) -> AlignmentOverride | None:
        """The override laid over exactly these strings, if the model made one.

        An override is one concept's alignment of specific forms. It applies to
        a candidate tuple whose gapless rows are those forms and to no other, so
        a realignment can never silently re-lay a reading the model never looked
        at.
        """
        for override in plan.overrides.get(concept_id, ()):
            gapless = {
                child_id: tuple(
                    segment for segment in row if segment is not None
                )
                for child_id, row in zip(
                    plan.child_node_ids, override.rows, strict=False
                )
            }
            expected = {
                child_id: segments
                for child_id, segments in gapless.items()
                if segments
            }
            if expected == dict(segments_by_child):
                return override
        return None

    def _candidate_tuples(
        self,
        distributions: Sequence[tuple[str, object]],
        *,
        preserve_all: bool = False,
        truncation_info: dict[str, Any] | None = None,
    ) -> list[tuple[tuple[str, str, tuple[str, ...], float], ...]]:
        """Best-first bounded Cartesian product over the attesting children's beams.

        When the full Cartesian product fits within ``limit`` (``MAX_UNIT_TUPLES``
        under ``preserve_all=True``, else ``self.max_candidate_tuples``), all
        tuples are enumerated identically. When exceeded (e.g. wide polytomies),
        a deterministic best-first heap enumerates the top-``limit`` tuples in
        descending order of summed child log-scores without crashing, records
        ``retained_tuple_mass``, and renormalizes retained tuple weights so total
        log-mass is preserved.
        """
        if not distributions:
            if truncation_info is not None:
                truncation_info["truncated"] = False
                truncation_info["retained_tuple_mass"] = 1.0
                truncation_info["renorm_shift"] = 0.0
            return [()]
        limit = MAX_UNIT_TUPLES if preserve_all else self.max_candidate_tuples
        ordered_children = [
            (
                child_id,
                tuple(
                    sorted(
                        distribution.candidates,
                        key=lambda c: (-c.log_score, c.segments, c.candidate_id),
                    )
                ),
            )
            for child_id, distribution in distributions
        ]
        if any(not cands for _cid, cands in ordered_children):
            if truncation_info is not None:
                truncation_info["truncated"] = False
                truncation_info["retained_tuple_mass"] = 0.0
                truncation_info["renorm_shift"] = 0.0
            return []

        required = math.prod(len(cands) for _cid, cands in ordered_children)
        if required <= limit:
            frontier: list[
                tuple[tuple[tuple[str, str, tuple[str, ...], float], ...], float]
            ] = [((), 0.0)]
            for child_id, cands in ordered_children:
                frontier = [
                    (
                        (
                            *partial,
                            (
                                child_id,
                                candidate.candidate_id,
                                candidate.segments,
                                candidate.log_score,
                            ),
                        ),
                        score + candidate.log_score,
                    )
                    for partial, score in frontier
                    for candidate in cands
                ]
            frontier.sort(
                key=lambda item: (
                    -item[1],
                    tuple(entry[2] for entry in item[0]),
                    tuple(entry[1] for entry in item[0]),
                )
            )
            if truncation_info is not None:
                truncation_info["truncated"] = False
                truncation_info["retained_tuple_mass"] = 1.0
                truncation_info["renorm_shift"] = 0.0
            return [partial for partial, _score in frontier]

        # Best-first k-way Cartesian product via min-heap on (-score, seg_key, idx).
        k = len(ordered_children)
        start_idx = (0,) * k
        start_score = math.fsum(
            ordered_children[i][1][0].log_score for i in range(k)
        )
        start_segs = tuple(ordered_children[i][1][0].segments for i in range(k))
        start_cids = tuple(ordered_children[i][1][0].candidate_id for i in range(k))
        heap: list[
            tuple[float, tuple[tuple[str, ...], ...], tuple[str, ...], tuple[int, ...]]
        ] = [(-start_score, start_segs, start_cids, start_idx)]
        seen: set[tuple[int, ...]] = {start_idx}
        selected: list[tuple[tuple[tuple[str, str, tuple[str, ...], float], ...], float]] = []
        while heap and len(selected) < limit:
            neg_score, _segs, _cids, idx = heapq.heappop(heap)
            score = -neg_score
            entry = tuple(
                (
                    ordered_children[i][0],
                    ordered_children[i][1][idx[i]].candidate_id,
                    ordered_children[i][1][idx[i]].segments,
                    ordered_children[i][1][idx[i]].log_score,
                )
                for i in range(k)
            )
            selected.append((entry, score))
            for i in range(k):
                nxt_pos = idx[i] + 1
                if nxt_pos >= len(ordered_children[i][1]):
                    continue
                nxt_idx = idx[:i] + (nxt_pos,) + idx[i + 1 :]
                if nxt_idx in seen:
                    continue
                seen.add(nxt_idx)
                nxt_score = math.fsum(
                    ordered_children[j][1][nxt_idx[j]].log_score for j in range(k)
                )
                nxt_segs = tuple(
                    ordered_children[j][1][nxt_idx[j]].segments for j in range(k)
                )
                nxt_cids = tuple(
                    ordered_children[j][1][nxt_idx[j]].candidate_id for j in range(k)
                )
                heapq.heappush(heap, (-nxt_score, nxt_segs, nxt_cids, nxt_idx))

        total_log_mass = sum(
            _logsumexp(c.log_score for c in cands)
            for _cid, cands in ordered_children
        )
        retained_log_mass = _logsumexp(score for _entry, score in selected)
        log_ratio = min(0.0, retained_log_mass - total_log_mass)
        retained_mass = min(1.0, max(0.0, math.exp(log_ratio)))
        renorm_shift = max(0.0, total_log_mass - retained_log_mass)
        if truncation_info is not None:
            truncation_info["truncated"] = True
            truncation_info["retained_tuple_mass"] = retained_mass
            truncation_info["renorm_shift"] = renorm_shift
        return [entry for entry, _score in selected]

    def _assemble_component(
        self,
        parent_node_id: str,
        concept_id: str,
        distributions: Sequence[tuple[str, object]],
        plan: AssemblyPlan,
        *,
        comp_unit_order: Any | None,
        anchor_segments: Mapping[str, tuple[str, ...]],
        derived: DerivedBranchRules,
        cache: dict[tuple, tuple[tuple[str | None, ...], ...]],
    ) -> tuple[
        list[RawCandidate],
        dict[tuple[tuple[str, ...], str], tuple[float, ConceptAssembly]],
        dict[tuple[tuple[str, ...], str], list[float]],
        dict[tuple[tuple[str, ...], str], tuple[float, int]],
    ]:
        """Assemble all candidate tuples within one connected unit component.

        Column resolution (`resolve_columns`) runs strictly before post-column
        `_restorations_for` (`SegmentRestoration`) insertions are spliced into
        the assembled segment sequence.
        """
        raw: list[RawCandidate] = []
        best: dict[tuple[tuple[str, ...], str], tuple[float, ConceptAssembly]] = {}
        base_scores_by_key: dict[tuple[tuple[str, ...], str], list[float]] = {}
        best_col_stats: dict[tuple[tuple[str, ...], str], tuple[float, int]] = {}
        pass_through = len(distributions) < 2
        structural_boundaries = not plan.use_legacy_boundary_resolution
        analyses_by_id = {
            candidate.candidate_id: candidate.analysis
            for _, distribution in distributions
            for candidate in distribution.candidates
        }
        truncation_info: dict[str, Any] = {}
        candidate_tuples = self._candidate_tuples(
            distributions,
            preserve_all=plan.contract_version != "legacy",
            truncation_info=truncation_info,
        )
        tuple_renorm_shift = float(truncation_info.get("renorm_shift", 0.0))
        if truncation_info.get("truncated"):
            if concept_id not in self.last_truncated_tuple_concepts:
                self.last_truncated_tuple_concepts = (
                    *self.last_truncated_tuple_concepts,
                    concept_id,
                )
            retained = float(truncation_info.get("retained_tuple_mass", 1.0))
            prev_retained = self.last_retained_tuple_mass.get(concept_id)
            self.last_retained_tuple_mass[concept_id] = (
                retained if prev_retained is None else min(prev_retained, retained)
            )

        # Bound per-tuple variant expansion on large polytomies and bound
        # RawCandidate materialization via a per-key top-K accumulator so
        # worst-case memory never reaches 16.7M RawCandidate objects.
        num_tuples = len(candidate_tuples)
        per_tuple_variant_cap = (
            MAX_UNIT_TUPLES
            if num_tuples <= 64
            else max(
                self.beam_width * 8,
                min(MAX_UNIT_TUPLES, (MAX_UNIT_TUPLES * 8) // num_tuples),
            )
        )
        max_raw_direct = max(MAX_UNIT_TUPLES, self.beam_width * 128)
        max_bounded_keys = max(256, self.beam_width * 32)
        max_derivations_per_key = max(16, self.beam_width * 4)
        bounded_mode = False
        # When bounded_mode activates, accumulate per report_key:
        # [running_lse, min_heap[(log_score, deriv_id, assembled, derivation)], count]
        bounded_keys: dict[
            tuple[tuple[str, ...], str],
            list[Any],
        ] = {}

        def _lse2(a: float, b: float) -> float:
            hi = a if a >= b else b
            lo = b if a >= b else a
            return hi + math.log1p(math.exp(lo - hi))

        def _push_bounded(
            rk: tuple[tuple[str, ...], str],
            assembled_segs: tuple[str, ...],
            score: float,
            derivation: CandidateDerivation,
        ) -> None:
            slot = bounded_keys.get(rk)
            if slot is None:
                bounded_keys[rk] = [
                    score,
                    [(score, derivation.derivation_id, assembled_segs, derivation)],
                    1,
                ]
            else:
                slot[0] = _lse2(slot[0], score)
                slot[2] += 1
                heap = slot[1]
                item = (score, derivation.derivation_id, assembled_segs, derivation)
                if len(heap) < max_derivations_per_key:
                    heapq.heappush(heap, item)
                elif item > heap[0]:
                    heapq.heapreplace(heap, item)
            if len(bounded_keys) > max_bounded_keys * 2:
                top_rks = set(
                    heapq.nlargest(
                        max_bounded_keys,
                        bounded_keys,
                        key=lambda k: (bounded_keys[k][0], k[0], k[1]),
                    )
                )
                for evict_rk in list(bounded_keys):
                    if evict_rk not in top_rks:
                        del bounded_keys[evict_rk]
                        best.pop(evict_rk, None)
                        base_scores_by_key.pop(evict_rk, None)
                        best_col_stats.pop(evict_rk, None)

        for tuple_index, candidate_tuple in enumerate(candidate_tuples):
            self.work_counts["candidate_tuples"] += 1
            analysis = None
            evidence_columns = ()
            segments_by_child = {
                child_id: segments
                for child_id, _candidate_id, segments, _score in candidate_tuple
            }
            child_score = (
                sum(score for *_rest, score in candidate_tuple)
                + tuple_renorm_shift
            )
            if pass_through:
                active_restorations = {}
                forms = ()
                stats = _ColumnStats()
                rows: tuple[tuple[str | None, ...], ...] = ()
                base_outcomes: tuple[ColumnOutcome, ...] = ()
                outcome_variants: tuple[tuple[ColumnOutcome, ...], ...] = ((),)
            else:
                if plan.contract_version == "units-v2":
                    forms = tuple(
                        LexicalForm(
                            form_id=candidate_id,
                            variety_id=child_id,
                            concept_id=concept_id,
                            segments=segments,
                            analysis=analyses_by_id[candidate_id],
                        )
                        for child_id, candidate_id, segments, _ in candidate_tuple
                    )
                    forms = tuple(
                        f.model_copy(update={"analysis": source_analyses(f)[0]})
                        for f in forms
                    )
                    reading = align_tuple(
                        forms,
                        plan.child_node_ids,
                        self.aligner,
                        unit_order=comp_unit_order,
                        overrides=plan.overrides.get(concept_id, ()),
                        overlay_ids=plan.overlay_ids,
                        cache=cache,
                        counters=self.work_counts,
                    )
                    rows = tuple(member.aligned_segments for member in reading.members)
                    evidence_columns = reading.evidence_columns
                else:
                    forms = ()
                    rows = self.align_candidate_tuple(
                        concept_id, segments_by_child, plan, cache
                    )
                base_outcomes, stats = resolve_columns(
                    rows, concept_id, plan, evidence_columns=evidence_columns
                )
                if tuple_index == 0 and (stats.firing_records or stats.cyclic_columns):
                    fb_records, fb_cyclic = self._fallback_concept_firing.setdefault(
                        concept_id, ([], [])
                    )
                    fb_records.extend(stats.firing_records)
                    fb_cyclic.extend(stats.cyclic_columns)
                active_restorations = _restorations_for(
                    plan, concept_id, evidence_columns
                )
                truncation_counter = [0]
                outcome_variants = _expand_tied_outcomes(
                    base_outcomes,
                    self.tied_confidence_threshold,
                    policy=self.beam_policy,
                    residue_policy=plan.residue_policy,
                    truncation_counter=truncation_counter,
                    child_ids=plan.child_node_ids,
                    max_variants=per_tuple_variant_cap,
                )
                if truncation_counter[0]:
                    self.last_variant_truncation_count += truncation_counter[0]
                    if concept_id not in self.last_truncated_concept_ids:
                        self.last_truncated_concept_ids = (
                            *self.last_truncated_concept_ids,
                            concept_id,
                        )
            for variant_index, outcomes in enumerate(outcome_variants):
                analysis = None
                if pass_through:
                    assembled = next(iter(segments_by_child.values()))
                    column_mass = 0.0
                    raw_column_mass = 0.0
                    effective_outcomes = outcomes
                else:
                    effective_outcomes = _prune_dangling_structural_boundaries(
                        outcomes,
                        active_restorations,
                        structural_boundaries=structural_boundaries,
                    )
                    assembled = _assemble_segments(
                        effective_outcomes,
                        active_restorations,
                        structural_boundaries=structural_boundaries,
                    )
                    column_mass = sum(
                        outcome.log_mass for outcome in effective_outcomes
                    ) + (RESTORATION_LOG_MASS * len(active_restorations))
                    raw_column_mass = sum(
                        outcome.effective_raw_log_mass
                        for outcome in effective_outcomes
                    ) + (RESTORATION_LOG_MASS * len(active_restorations))
                if plan.contract_version == "units-v2" and assembled:
                    if pass_through:
                        analysis = analyses_by_id[candidate_tuple[0][1]]
                    else:
                        analysis = _assembled_analysis(
                            effective_outcomes,
                            evidence_columns,
                            active_restorations,
                            forms,
                            structural_boundaries=structural_boundaries,
                        )
                        analysis = analysis.model_copy(
                            update={
                                "order_status": (
                                    "model_claim"
                                    if comp_unit_order is not None
                                    else "unresolved"
                                    if len(analysis.pieces) > 1
                                    else "source"
                                )
                            }
                        )
                if not assembled:
                    # Preserve deliberate whole-concept deletion ([R2-MED-2],
                    # Carbon #2 P1 #3): stop on empty variant 0 unless either
                    # (a) a committed column has a genuine competing non-empty
                    # retention alternative (equal-confidence, within
                    # tied_confidence_threshold, or near-tie <= 0.25 gap), or
                    # (b) no committed column was explicitly deleted without
                    # its own gated competing retention and a RETAIN_FROM_WITNESS
                    # residue column offers non-empty retention variants.
                    if variant_index == 0:
                        def _has_gated_competing_retention(
                            outcome: ColumnOutcome,
                        ) -> bool:
                            if outcome.resolution.resolved_by not in {
                                "set",
                                "conditioned_set",
                            }:
                                return False
                            o_conf = math.exp(outcome.effective_raw_log_mass)
                            return any(
                                c.proto_segment is not None
                                and c.proto_segment
                                not in MORPHOLOGICAL_BOUNDARY_TOKENS
                                and (
                                    (
                                        outcome.resolution.decided_by_equal_confidence
                                        and math.isclose(
                                            c.confidence, o_conf, abs_tol=1e-12
                                        )
                                    )
                                    or (
                                        self.tied_confidence_threshold
                                        is not None
                                        and o_conf
                                        <= self.tied_confidence_threshold + 1e-12
                                    )
                                    or (o_conf - c.confidence <= 0.25 + 1e-12)
                                )
                                for c in outcome.resolution.competing_choices
                            )

                        has_competing_committed_retention = any(
                            _has_gated_competing_retention(o)
                            for o in base_outcomes
                        )
                        has_uncontested_committed_deletion = any(
                            o.resolution.resolved_by in {"set", "conditioned_set"}
                            and o.resolution.proto_segment is None
                            and not _has_gated_competing_retention(o)
                            for o in base_outcomes
                        )
                        has_residue_retention = (
                            (
                                any(
                                    o.resolution.proto_segment is not None
                                    and o.resolution.proto_segment
                                    not in MORPHOLOGICAL_BOUNDARY_TOKENS
                                    for o in base_outcomes
                                )
                                or not has_uncontested_committed_deletion
                            )
                            and plan.residue_policy
                            is ResiduePolicy.RETAIN_FROM_WITNESS
                            and (
                                self.beam_policy.peripheral_residue_policy
                                == "cladistic_tie"
                                or self.beam_policy.expand_single_unit_residue_ties
                            )
                            and any(
                                o.resolution.resolved_by == "residue_policy"
                                and any(
                                    r is not None
                                    and r not in MORPHOLOGICAL_BOUNDARY_TOKENS
                                    for r in o.resolution.reflexes
                                )
                                for o in base_outcomes
                            )
                        )
                        if not (
                            has_competing_committed_retention
                            or has_residue_retention
                        ):
                            break
                    continue
                matched_anchors = tuple(
                    sorted(
                        anchor_id
                        for anchor_id, expected in anchor_segments.items()
                        if expected == assembled
                    )
                )
                base_score = child_score + column_mass
                log_score = (
                    base_score
                    + len(matched_anchors) * self.anchor_match_log_boost
                )
                base_derivation_id = (
                    f"{parent_node_id}:{concept_id}:"
                    + ":".join(
                        candidate_id
                        for _child, candidate_id, *_rest in candidate_tuple
                    )
                )
                derivation = CandidateDerivation(
                    derivation_id=(
                        base_derivation_id
                        if variant_index == 0
                        else f"{base_derivation_id}:tie{variant_index}"
                    ),
                    analysis=analysis,
                    alignment_ids=tuple(c.column_id for c in evidence_columns),
                    child_candidate_ids=tuple(
                        candidate_id
                        for _child, candidate_id, *_rest in candidate_tuple
                    ),
                    rule_ids=(),
                    supporting_child_ids=tuple(
                        child_id for child_id, *_rest in candidate_tuple
                    ),
                    note=(
                        "children passed through: fewer than two attest this "
                        "concept"
                        if pass_through
                        else "assembled per correspondence set"
                        if variant_index == 0
                        else "assembled per correspondence set (tied alternative retained)"
                    ),
                )
                report_key = (
                    assembled,
                    analysis.compatibility_key() if analysis else "",
                )
                if not bounded_mode and len(raw) >= max_raw_direct:
                    bounded_mode = True
                    for prev_segs, prev_score, prev_deriv in raw:
                        prev_rk = (
                            prev_segs,
                            prev_deriv.analysis.compatibility_key()
                            if prev_deriv.analysis
                            else "",
                        )
                        _push_bounded(prev_rk, prev_segs, prev_score, prev_deriv)
                    raw.clear()
                if bounded_mode:
                    _push_bounded(report_key, assembled, log_score, derivation)
                else:
                    raw.append((assembled, log_score, derivation))

                if bounded_mode and report_key not in bounded_keys:
                    continue
                if bounded_mode:
                    # Keep running log-sum-exp in a 1-element list to bound memory.
                    existing_base = base_scores_by_key.get(report_key)
                    if existing_base is None:
                        base_scores_by_key[report_key] = [base_score]
                    else:
                        existing_base[0] = _lse2(existing_base[0], base_score)
                else:
                    base_scores_by_key.setdefault(report_key, []).append(base_score)
                previous = best.get(report_key)
                if previous is not None and log_score <= previous[0]:
                    continue
                variant_equal_confidence = (
                    stats.equal_confidence
                    if variant_index == 0
                    else sum(
                        outcome.resolution.decided_by_equal_confidence
                        for outcome in effective_outcomes
                    )
                )
                variant_unaccounted = (
                    stats.unaccounted
                    if variant_index == 0
                    else sum(
                        outcome.resolution.resolved_by == "residue_policy"
                        and (
                            plan.use_legacy_boundary_resolution
                            or not _is_boundary_only_reflexes(
                                outcome.resolution.reflexes
                            )
                        )
                        for outcome in effective_outcomes
                    )
                )
                variant_residue_policy = (
                    stats.residue_policy_decided
                    if variant_index == 0
                    else variant_unaccounted
                )
                report = ConceptAssemblyReport(
                    unit_ids=tuple(
                        dict.fromkeys(c.unit_id for c in evidence_columns)
                    ),
                    unmatched_columns=tuple(
                        o.resolution
                        for o in effective_outcomes
                        if o.resolution.resolved_by == "residue_policy"
                        and (
                            plan.use_legacy_boundary_resolution
                            or not _is_boundary_only_reflexes(
                                o.resolution.reflexes
                            )
                        )
                    )[:8]
                    if plan.contract_version == "units-v2"
                    else (),
                    concept_id=concept_id,
                    alignment_id=_assembly_alignment_id(
                        parent_node_id, concept_id, segments_by_child, plan
                    ),
                    assembled_segments=assembled,
                    columns=tuple(
                        outcome.resolution for outcome in effective_outcomes
                    ),
                    unaccounted_column_count=variant_unaccounted,
                    column_count=len(effective_outcomes),
                    matched_anchor_ids=matched_anchors,
                    cross_branch_assembled=(
                        not pass_through
                        and not (
                            variant_index > 0
                            and assembled in segments_by_child.values()
                        )
                        and _no_child_reproduces(
                            assembled, segments_by_child, derived, self.engine
                        )
                    ),
                )
                best[report_key] = (
                    log_score,
                    ConceptAssembly(
                        report=report,
                        residue_policy_columns=variant_residue_policy,
                        tie_broken_columns=stats.tie_broken,
                        equal_confidence_columns=variant_equal_confidence,
                        competing_choice_columns=stats.competing,
                        anchors_available=bool(anchor_segments),
                        conditioned_firing_records=stats.firing_records,
                        cyclic_columns=tuple(stats.cyclic_columns),
                    ),
                )
                best_col_stats[report_key] = (raw_column_mass, len(effective_outcomes))
        if bounded_mode:
            if len(bounded_keys) > max_bounded_keys:
                top_rks = set(
                    heapq.nlargest(
                        max_bounded_keys,
                        bounded_keys,
                        key=lambda k: (bounded_keys[k][0], k[0], k[1]),
                    )
                )
                for evict_rk in list(bounded_keys):
                    if evict_rk not in top_rks:
                        del bounded_keys[evict_rk]
                        best.pop(evict_rk, None)
                        base_scores_by_key.pop(evict_rk, None)
                        best_col_stats.pop(evict_rk, None)
            for _rk, (total_lse, heap, count) in bounded_keys.items():
                ordered_items = sorted(heap, key=lambda entry: (-entry[0], entry[1]))
                if count == len(ordered_items):
                    for sc, _did, segs, deriv in ordered_items:
                        raw.append((segs, sc, deriv))
                else:
                    kept_lse = _logsumexp(entry[0] for entry in ordered_items)
                    shift = total_lse - kept_lse
                    for sc, _did, segs, deriv in ordered_items:
                        raw.append((segs, sc + shift, deriv))
        return raw, best, base_scores_by_key, best_col_stats

    def assemble_concept(
        self,
        parent_node_id: str,
        concept_id: str,
        distributions: Sequence[tuple[str, object]],
        plan: AssemblyPlan,
        *,
        anchors: Sequence[LexicalForm],
        derived: DerivedBranchRules,
        cache: dict[tuple, tuple[tuple[str | None, ...], ...]],
    ) -> tuple[list[RawCandidate], dict[tuple[tuple[str, ...], str], ConceptAssembly]]:
        """Assemble every candidate tuple of one concept into a parent form.

        Returns the raw candidates for `normalize_and_prune` and, per distinct
        assembled form, the report for the highest-scoring tuple that produced
        it. Keyed by form rather than by tuple because two tuples can assemble
        to one string, `normalize_and_prune` merges their mass, and the merged
        form can then outrank the single best tuple — so the caller has to look
        the report up by the form the beam actually reports, or the report and
        the beam would describe different reconstructions.

        A concept fewer than two children attest is passed
        through unchanged: there is no correspondence to read, the reflex tuple
        could match no set, and every column would fall to a residue policy whose
        witness may not even be the attesting child. Today's identity does the
        same thing, and it only ever emits forms some child actually produced.

        Under `units-v2`, when a concept's child candidates partition into two
        or more disjoint unit co-occurrence components (distinct lexemes or
        unmerged cognate sets), each component is assembled independently as a
        competing etymon candidate rather than concatenating disjoint units into
        one chimeric string.
        """
        anchor_segments = {anchor.form_id: anchor.segments for anchor in anchors}
        self.work_counts = getattr(
            self,
            "work_counts",
            {"candidate_tuples": 0, "alignment_calls": 0, "cache_hits": 0},
        )
        explicit_order = next(
            (c for c in plan.unit_orders if c.concept_id == concept_id), None
        )
        if plan.contract_version != "units-v2" or len(distributions) < 2:
            raw, best, _, _ = self._assemble_component(
                parent_node_id,
                concept_id,
                distributions,
                plan,
                comp_unit_order=explicit_order,
                anchor_segments=anchor_segments,
                derived=derived,
                cache=cache,
            )
            return raw, {form: entry[1] for form, entry in best.items()}

        def _candidate_analysis(child_id: str, candidate: Any) -> FormAnalysis:
            if candidate.analysis is not None:
                return candidate.analysis
            return source_analyses(
                LexicalForm(
                    form_id=candidate.candidate_id,
                    variety_id=child_id,
                    concept_id=concept_id,
                    segments=candidate.segments,
                )
            )[0]

        by_child = {
            child_id: tuple((child_id, cand) for cand in dist.candidates)
            for child_id, dist in distributions
            if dist.candidates
        }
        components = concept_unit_components(
            by_child,
            plan.child_node_ids,
            get_analysis=lambda pair: _candidate_analysis(pair[0], pair[1]),
        )
        if len(components) <= 1:
            raw, best, _, _ = self._assemble_component(
                parent_node_id,
                concept_id,
                distributions,
                plan,
                comp_unit_order=explicit_order,
                anchor_segments=anchor_segments,
                derived=derived,
                cache=cache,
            )
            return raw, {form: entry[1] for form, entry in best.items()}

        merged_raw: list[RawCandidate] = []
        merged_best: dict[tuple[tuple[str, ...], str], tuple[float, ConceptAssembly]] = {}
        witness_child_id = (
            plan.child_node_ids[plan.residue_witness_index]
            if (
                plan.residue_policy is ResiduePolicy.RETAIN_FROM_WITNESS
                and plan.residue_witness_index is not None
            )
            else None
        )
        comp_entries: list[
            tuple[
                list[RawCandidate],
                dict[tuple[tuple[str, ...], str], tuple[float, ConceptAssembly]],
                float,
                float,
                bool,
            ]
        ] = []
        for comp in components:
            comp_distributions = tuple(
                (
                    child_id,
                    _ComponentDistribution(
                        candidates=tuple(
                            cand for _ch, cand in comp.forms_by_child[child_id]
                        )
                    ),
                )
                for child_id in comp.attesting_child_ids
            )
            comp_unit_order = (
                explicit_order
                if (
                    explicit_order is not None
                    and len(comp_distributions) >= 2
                    and (comp.unit_ids & set(explicit_order.unit_ids))
                )
                else None
            )
            comp_raw, comp_best, base_scores_by_key, best_col_stats = (
                self._assemble_component(
                    parent_node_id,
                    concept_id,
                    comp_distributions,
                    plan,
                    comp_unit_order=comp_unit_order,
                    anchor_segments=anchor_segments,
                    derived=derived,
                    cache=cache,
                )
            )
            if not comp_raw:
                continue
            attestation_mass = max(
                1e-12,
                sum(
                    cand.probability
                    for _ch, dist in comp_distributions
                    for cand in dist.candidates
                ),
            )
            grouped_base_scores = {
                rk: _logsumexp(scores)
                for rk, scores in base_scores_by_key.items()
            }
            winning_key = min(
                grouped_base_scores,
                key=lambda rk: (-grouped_base_scores[rk], rk[0], rk[1]),
            )
            max_base_m = grouped_base_scores[winning_key]
            is_singleton = len(comp_distributions) < 2
            if is_singleton:
                evidence_quality_m = RESIDUE_COLUMN_LOG_MASS
            else:
                top_col_mass, top_col_count = best_col_stats[winning_key]
                evidence_quality_m = (
                    top_col_mass / top_col_count
                    if top_col_count > 0
                    else RESIDUE_COLUMN_LOG_MASS
                )
            witness_tie_break_m = (
                RESIDUE_TIE_SECONDARY_PENALTY
                if (
                    witness_child_id is not None
                    and witness_child_id in comp.attesting_child_ids
                )
                else 0.0
            )
            target_score_m = (
                math.log(attestation_mass)
                + evidence_quality_m
                + witness_tie_break_m
            )
            comp_entries.append(
                (comp_raw, comp_best, max_base_m, target_score_m, is_singleton)
            )

        multi_scores = [
            target_score
            for _raw, _best, _max_base, target_score, is_singleton in comp_entries
            if not is_singleton
        ]
        singleton_scores = [
            target_score
            for _raw, _best, _max_base, target_score, is_singleton in comp_entries
            if is_singleton
        ]
        if multi_scores and singleton_scores:
            min_multi_score = min(multi_scores)
            max_singleton_score = max(singleton_scores)
            singleton_shift = min(
                0.0,
                (min_multi_score - SINGLETON_COMPONENT_CLADISTIC_MARGIN)
                - max_singleton_score,
            )
        else:
            singleton_shift = 0.0

        for comp_raw, comp_best, max_base_m, target_score_m, is_singleton in comp_entries:
            delta_m = (
                -max_base_m
                + target_score_m
                + (singleton_shift if is_singleton else 0.0)
            )
            for assembled, log_score, derivation in comp_raw:
                merged_raw.append((assembled, log_score + delta_m, derivation))
            for rk, (score, assembly) in comp_best.items():
                shifted_score = score + delta_m
                prev = merged_best.get(rk)
                if prev is None or shifted_score > prev[0]:
                    merged_best[rk] = (shifted_score, assembly)
        return merged_raw, {form: entry[1] for form, entry in merged_best.items()}

    def reconstruct(
        self,
        parent_node_id: str,
        children: Sequence[NodeBeamState],
        *,
        inventory: CommittedProtoInventory,
        anomalies: Sequence[AnomalyReport] = (),
        anchors: Sequence[LexicalForm] = (),
        evidence_context: NodeReconstructionContext | None = None,
        inspected_concept_ids: Sequence[str] | None = None,
        overrides: Sequence[AlignmentOverride] = (),
        override_singleton_sets_created: int = 0,
        held_out_unaccounted_column_rate: float | None = None,
    ) -> ReconstructionStep:
        """Combine child beams under a committed proto-inventory."""
        child_beams = tuple(children)
        if len(child_beams) < 2:
            raise ValueError("reconstruction requires at least two child beams")
        child_ids = tuple(child.node_id for child in child_beams)
        if len(set(child_ids)) != len(child_ids):
            raise ValueError("child beam node IDs must be unique")
        request = inventory.request
        if inventory.evidence_contract_version == "units-v1":
            raise ValueError("units-v1 execution requires the original checkout; units-v2 count/scope semantics cannot replay it safely")
        verification_cache = {} if self.semantic_cache is None else self.semantic_cache
        verification_work = AssemblyWork()
        if tuple(request.child_node_ids) != child_ids:
            raise ValueError(
                "the committed inventory's child_node_ids do not match the "
                f"child beams: {list(request.child_node_ids)} against "
                f"{list(child_ids)}"
            )
        if inventory.evidence_contract_version == "units-v2":
            reading, verification_work = evidence_map(
                tuple(beam_to_lexicon(beam) for beam in child_beams),
                self.aligner,
                unit_orders=request.unit_orders,
                overrides=overrides,
                overlay_ids=(
                    request.segmentation_overlay_id,
                    request.alignment_overlay_id,
                ),
                cache=verification_cache,
                survey_child_beam_top_k=self.beam_policy.survey_child_beam_top_k,
            )
            if reading.evidence_revision != inventory.evidence_revision:
                raise ValueError("units-v2 evidence changed since preview; re-survey and preview these exact candidate analyses/overlays")
        plan = build_plan(
            child_ids,
            request.commitments,
            residue_policy=request.residue_policy,
            residue_witness_child_id=request.residue_witness_child_id,
            residue_dispositions=request.residue_dispositions,
            span_dispositions=getattr(request, "span_dispositions", ()),
            restorations=request.restorations,
            overrides=overrides,
            inventory=inventory,
        )
        self.work_counts = {"projected_columns": verification_work.projected_columns, "candidate_tuples": 0, "alignment_calls": verification_work.alignment_calls,
                            "cache_hits": verification_work.cache_hits}
        self.last_variant_truncation_count = 0
        self.last_truncated_concept_ids = ()
        self.last_truncated_tuple_concepts = ()
        self.last_retained_tuple_mass = {}
        self.last_conditioned_firing_records = ()
        self.last_cyclic_columns = ()
        self._fallback_concept_firing = {}
        pruned_candidates = 0
        if plan.asserts_nothing:
            return self._identity_step(
                parent_node_id,
                child_beams,
                inventory,
                anomalies=anomalies,
                anchors=anchors,
                evidence_context=evidence_context,
                inspected_concept_ids=inspected_concept_ids,
                overrides=overrides,
                override_singleton_sets_created=override_singleton_sets_created,
            )

        derived = derive_branch_rules(request.commitments, child_ids)
        distributions_by_child = tuple(
            {
                distribution.concept_id: distribution
                for distribution in child.distributions
            }
            for child in child_beams
        )
        concept_ids = sorted(
            set().union(
                *(set(distributions) for distributions in distributions_by_child)
            )
        )
        anchors_by_concept: dict[str, list[LexicalForm]] = defaultdict(list)
        active_anchors = () if self.anchor_policy is AnchorPolicy.IGNORE else anchors
        for anchor in active_anchors:
            anchors_by_concept[anchor.concept_id].append(anchor)

        cache = verification_cache
        output_distributions = []
        reports: list[ConceptAssemblyReport] = []
        tie_broken_concepts = 0
        assembled_columns = 0
        unaccounted_columns = 0
        residue_policy_columns = 0
        tie_broken_columns = 0
        equal_confidence_columns = 0
        competing_choice_columns = 0
        cross_branch_concepts = 0
        assembled_concepts = 0
        anchor_mismatches = 0
        collected_firing: list[ConditionedFiringRecord] = []
        collected_cyclic: list[tuple[str, int]] = []
        top_k = self.beam_policy.survey_child_beam_top_k
        for concept_id in concept_ids:
            available = []
            for child, distributions in zip(
                child_beams, distributions_by_child, strict=True
            ):
                if concept_id not in distributions:
                    continue
                dist = distributions[concept_id]
                if (
                    top_k is not None
                    and child.source_child_ids is not None
                    and len(dist.candidates) > top_k
                ):
                    dist = _cap_and_renormalize_distribution(dist, top_k)
                available.append((child.node_id, dist))
            raw, assemblies = self.assemble_concept(
                parent_node_id,
                concept_id,
                available,
                plan,
                anchors=anchors_by_concept[concept_id],
                derived=derived,
                cache=cache,
            )
            if not raw:
                fallback = self._fallback_concept_firing.get(concept_id)
                if fallback is not None:
                    collected_firing.extend(fallback[0])
                    collected_cyclic.extend(fallback[1])
                continue
            distribution = normalize_and_prune(
                parent_node_id, concept_id, raw, beam_width=self.beam_width
            )
            pruned_candidates += max(0, len(assemblies) - len(distribution.candidates))
            output_distributions.append(distribution)
            tie_broken_concepts += decided_by_tie_break(distribution)
            # The report for the form the beam reports, not for the tuple that
            # scored highest before merging.
            winner = distribution.candidates[0]
            assembly = assemblies.get((winner.segments, winner.analysis.compatibility_key() if winner.analysis else ""))
            if assembly is None:
                continue
            reports.append(assembly.report)
            collected_firing.extend(assembly.conditioned_firing_records)
            collected_cyclic.extend(assembly.cyclic_columns)
            assembled_columns += assembly.report.column_count
            unaccounted_columns += assembly.report.unaccounted_column_count
            residue_policy_columns += assembly.residue_policy_columns
            tie_broken_columns += assembly.tie_broken_columns
            equal_confidence_columns += assembly.equal_confidence_columns
            competing_choice_columns += assembly.competing_choice_columns
            if assembly.report.column_count:
                assembled_concepts += 1
                cross_branch_concepts += assembly.report.cross_branch_assembled
            if assembly.anchors_available and not assembly.report.matched_anchor_ids:
                anchor_mismatches += 1

        self.last_conditioned_firing_records = _aggregate_firing_records(
            collected_firing
        )
        self.last_cyclic_columns = tuple(sorted(set(collected_cyclic)))

        output_beam = NodeBeamState(
            node_id=parent_node_id,
            distributions=tuple(output_distributions),
            beam_width=self.beam_width,
            source_child_ids=child_ids,
        )
        concept_count = len(output_distributions)
        supports = [item.support for item in request.commitments]
        proto_phonemes = inventory.proto_phonemes or tuple(
            sorted(
                {
                    item.proto_segment
                    for item in request.commitments
                    if item.proto_segment is not None
                }
            )
        )
        diagnostics = ReconstructionDiagnostics(
            assembly_work=AssemblyWork(**self.work_counts, pruned_candidates=pruned_candidates) if inventory.evidence_contract_version == "units-v2" else None,
            # Every rule counter below is zero because an inventory commits no
            # rules. The cascade it *derives* lives on the commit, where
            # `inspect-run` reads it; putting derived-rule counts here would
            # report a view as if the session had written it.
            rule_count=0,
            rule_complexity_cost=0,
            rule_results_evaluated=0,
            successful_applications=0,
            target_absent=0,
            context_mismatches=0,
            anchor_mismatches=anchor_mismatches,
            applicable_rule_results=0,
            rule_coverage=0.0,
            anomaly_count=len(anomalies),
            anomaly_rate=len(anomalies) / concept_count if concept_count else 0.0,
            contrast_reducing_rule_count=None,
            contrast_reducing_set_count=len(
                inventory_contrast_reductions(request.commitments)
            ),
            identity_reconstruction=inventory.identity_reconstruction,
            # Retired rather than reimplemented: one candidate tuple assembles
            # into exactly one parent form, so branch divergence about the parent
            # is structurally impossible and the metric's subject is gone.
            child_convergence_rate=None,
            divergent_concept_count=None,
            mean_branch_support=None,
            concepts_inspected=(
                len(set(inspected_concept_ids) & set(concept_ids))
                if inspected_concept_ids is not None
                else None
            ),
            concepts_available=len(concept_ids),
            tie_broken_concept_count=tie_broken_concepts,
            committed_set_count=len(request.commitments),
            proto_phoneme_count=len(proto_phonemes),
            assembled_column_count=assembled_columns,
            unaccounted_column_count=unaccounted_columns,
            unaccounted_column_rate=(
                unaccounted_columns / assembled_columns if assembled_columns else 0.0
            ),
            cross_branch_assembly_rate=(
                cross_branch_concepts / assembled_concepts
                if assembled_concepts
                else 0.0
            ),
            columns_decided_by_residue_policy=residue_policy_columns,
            columns_decided_by_tie_break=tie_broken_columns,
            columns_with_competing_choices=competing_choice_columns,
            columns_decided_by_equal_confidence=equal_confidence_columns,
            mean_set_support=(sum(supports) / len(supports) if supports else 0.0),
            restored_segment_count=len(request.restorations),
            alignment_overrides=len({item.concept_id for item in overrides}),
            override_singleton_sets_created=override_singleton_sets_created,
            held_out_unaccounted_column_rate=held_out_unaccounted_column_rate,
        )
        maps, map_failure = self._identity._correspondence_maps(
            child_ids, evidence_context
        )
        if map_failure is not None:
            diagnostics = diagnostics.model_copy(
                update={"correspondence_map_failure": map_failure}
            )
        return ReconstructionStep(
            parent_node_id=parent_node_id,
            child_node_ids=child_ids,
            input_beams=child_beams,
            correspondence_maps=maps,
            output_beam=output_beam,
            assembly_reports=tuple(reports),
            anomaly_reports=tuple(anomalies),
            diagnostics=diagnostics,
        )

    def _identity_step(
        self,
        parent_node_id: str,
        child_beams: tuple[NodeBeamState, ...],
        inventory: CommittedProtoInventory,
        *,
        anomalies: Sequence[AnomalyReport],
        anchors: Sequence[LexicalForm],
        evidence_context: NodeReconstructionContext | None,
        inspected_concept_ids: Sequence[str] | None,
        overrides: Sequence[AlignmentOverride],
        override_singleton_sets_created: int,
    ) -> ReconstructionStep:
        """An inventory that asserts nothing, walked through the identity path.

        Bit-for-bit what a `rules: []` commit produces, with the inventory
        counters filled in so a reader can still tell that this node committed an
        empty inventory rather than that it predates the protocol.
        """
        step = self._identity.reconstruct(
            parent_node_id,
            child_beams,
            anomalies=anomalies,
            anchors=anchors,
            evidence_context=evidence_context,
            inspected_concept_ids=inspected_concept_ids,
        )
        return step.model_copy(
            update={
                "diagnostics": step.diagnostics.model_copy(
                    update={
                        "committed_set_count": 0,
                        "proto_phoneme_count": 0,
                        "assembled_column_count": 0,
                        "unaccounted_column_count": 0,
                        "unaccounted_column_rate": 0.0,
                        "cross_branch_assembly_rate": 0.0,
                        "columns_decided_by_residue_policy": 0,
                        "columns_decided_by_tie_break": 0,
                        "columns_with_competing_choices": 0,
                        "columns_decided_by_equal_confidence": 0,
                        "mean_set_support": 0.0,
                        "restored_segment_count": 0,
                        "contrast_reducing_set_count": 0,
                        "contrast_reducing_rule_count": None,
                        "alignment_overrides": len(
                            {item.concept_id for item in overrides}
                        ),
                        "override_singleton_sets_created": (
                            override_singleton_sets_created
                        ),
                        "identity_reconstruction": (
                            inventory.identity_reconstruction
                        ),
                    }
                )
            }
        )




def _restorations_for(plan, concept_id, evidence_columns):
    named = {column.column_id: index for index, column in enumerate(evidence_columns)}
    comp_units = {column.unit_id for column in evidence_columns}
    found = {}
    for position, restoration in plan.restorations.get(concept_id, {}).items():
        if (
            evidence_columns
            and restoration.unit_id is not None
            and restoration.unit_id not in comp_units
        ):
            continue
        if isinstance(position, int):
            if not evidence_columns or position <= len(evidence_columns):
                found[position] = restoration
        elif position in named:
            found[named[position]] = restoration
    return found

def _assembled_analysis(
    outcomes,
    evidence_columns,
    restorations,
    forms,
    *,
    structural_boundaries: bool = True,
):
    metadata = {piece.unit_id: piece for form in forms for piece in form.analysis.pieces}
    by_column = {o.resolution.column_index: o for o in outcomes}
    raw_entries: list[tuple[bool, tuple[str, Any, ...]]] = []
    raw_tokens: list[str | None] = []
    for column in sorted(set(by_column) | set(restorations)):
        restoration = restorations.get(column)
        if restoration is not None:
            raw_entries.append((False, ("restoration", column, restoration)))
            raw_tokens.append(None)
        outcome = by_column.get(column)
        if outcome is None or outcome.resolution.proto_segment is None:
            continue
        evidence = evidence_columns[column]
        original = metadata.get(evidence.unit_id)
        raw_entries.append(
            (
                _is_structural_boundary_outcome(outcome),
                (
                    "column",
                    evidence.unit_id,
                    original.cognate_set_id if original else None,
                    original.kind if original else "whole",
                    evidence.sources,
                    (evidence.column_id,),
                ),
            )
        )
        raw_tokens.append(outcome.resolution.proto_segment)

    filtered_entries = _filter_structural_boundary_entries(
        raw_entries,
        structural_boundaries=structural_boundaries,
        boundary_tokens=raw_tokens,
    )
    # Resolve unit_id for restorations so a restoration with unit_id=None
    # inserted strictly inside a multi-column unit merges cleanly into its
    # enclosing unit piece rather than splitting it into duplicate unit_ids.
    emitted: list[tuple[str, str | None, str, tuple, tuple]] = []
    for pos, entry in enumerate(filtered_entries):
        if entry[0] == "column":
            _, unit_id, cognate, kind, sources, column_ids = entry
            emitted.append((unit_id, cognate, kind, sources, column_ids))
            continue
        _, column, restoration = entry
        if restoration.unit_id is not None:
            claimed = metadata.get(restoration.unit_id)
            emitted.append(
                (
                    restoration.unit_id,
                    claimed.cognate_set_id if claimed else None,
                    claimed.kind if claimed else "restoration",
                    (),
                    (),
                )
            )
            continue
        prev_unit = next(
            (filtered_entries[j][1] for j in range(pos - 1, -1, -1) if filtered_entries[j][0] == "column"),
            None,
        )
        next_unit = next(
            (filtered_entries[j][1] for j in range(pos + 1, len(filtered_entries)) if filtered_entries[j][0] == "column"),
            None,
        )
        if prev_unit is not None and prev_unit == next_unit:
            enclosing = metadata.get(prev_unit)
            emitted.append(
                (
                    prev_unit,
                    enclosing.cognate_set_id if enclosing else None,
                    enclosing.kind if enclosing else "whole",
                    (),
                    (),
                )
            )
        else:
            emitted.append(
                (
                    f"restoration:{forms[0].concept_id}:{column}",
                    None,
                    "restoration",
                    (),
                    (),
                )
            )

    pieces: list[EvidencePiece] = []
    seen_closed_units: set[str] = set()
    occurrence_counts: dict[str, int] = defaultdict(int)
    last_raw_unit: str | None = None
    for index, (unit, cognate, kind, sources, column_ids) in enumerate(emitted):
        if pieces and last_raw_unit == unit:
            previous = pieces.pop()
            pieces.append(
                previous.model_copy(
                    update={
                        "segment_indices": (*previous.segment_indices, index),
                        "sources": tuple(dict.fromkeys((*previous.sources, *sources))),
                        "column_ids": (*previous.column_ids, *column_ids),
                    }
                )
            )
        else:
            if pieces and last_raw_unit is not None:
                seen_closed_units.add(last_raw_unit)
                seen_closed_units.add(pieces[-1].unit_id)
            piece_unit_id = unit
            if piece_unit_id in seen_closed_units:
                occurrence_counts[unit] += 1
                piece_unit_id = f"{unit}#{occurrence_counts[unit] + 1}"
                while piece_unit_id in seen_closed_units:
                    occurrence_counts[unit] += 1
                    piece_unit_id = f"{unit}#{occurrence_counts[unit] + 1}"
            pieces.append(
                EvidencePiece(
                    unit_id=piece_unit_id,
                    cognate_set_id=cognate,
                    kind=kind,
                    segment_indices=(index,),
                    sources=sources,
                    column_ids=column_ids,
                )
            )
            last_raw_unit = unit
    return FormAnalysis(pieces=tuple(pieces), claim="approved_assembly")

def _assembly_alignment_id(
    parent_node_id: str,
    concept_id: str,
    segments_by_child: Mapping[str, tuple[str, ...]],
    plan: AssemblyPlan,
) -> str:
    """Name the alignment one assembly used, reproducibly.

    Derived from the parent, the concept, and the exact strings aligned, so two
    readers of the same record resolve it to the same columns without the rows
    being carried in the report.
    """
    material = "\0".join(
        f"{child_id}\t{' '.join(segments_by_child.get(child_id, ()))}"
        for child_id in plan.child_node_ids
    )
    digest = hashlib.sha256(material.encode()).hexdigest()[:12]
    return f"asm:{parent_node_id}:{concept_id}:{digest}"


def _no_child_reproduces(
    assembled: tuple[str, ...],
    segments_by_child: Mapping[str, tuple[str, ...]],
    derived: DerivedBranchRules,
    engine: RuleEngine,
) -> bool:
    """Is this concept cross-branch assembled?

    True when *no* single child's derived cascade, applied to that child's own
    form, reproduces the assembled parent form. Stated this way it is decidable
    in one pass with no prior knowledge of which concepts mixed — and its
    converse is the verification of the derived rules: on every concept where
    some child does reproduce the assembled form, that child's rules are
    confirmed against the assembler rather than assumed to agree with it.
    """
    for child_id, segments in segments_by_child.items():
        rules = tuple(
            rule.rule
            for rule in derived.rules
            if child_id in rule.source_child_ids
        )
        form = LexicalForm(
            form_id=f"verify:{child_id}",
            variety_id=child_id,
            concept_id="verify",
            segments=segments,
        )
        transformed, _reports = engine.apply_rules(rules, (form,))
        if transformed[0].segments == assembled:
            return False
    return True


__all__ = [
    "RESIDUE_COLUMN_CONFIDENCE",
    "RESIDUE_COLUMN_LOG_MASS",
    "RESIDUE_TIE_SECONDARY_PENALTY",
    "RESIDUE_WITNESS_SECONDARY_PENALTY",
    "RESTORATION_LOG_MASS",
    "SINGLETON_COMPONENT_CLADISTIC_MARGIN",
    "STEM_FIRST_TIE_BREAK_EPSILON",
    "AssemblyPlan",
    "BeamPolicy",
    "ColumnOutcome",
    "ConditionedFiringRecord",
    "ContrastReducingSet",
    "DerivedBranchRules",
    "ProtoInventoryAssembler",
    "build_plan",
    "derive_branch_rules",
    "inventory_contrast_reductions",
    "resolve_columns",
]
