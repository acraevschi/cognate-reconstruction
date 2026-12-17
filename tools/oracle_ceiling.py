"""Oracle ceiling for the deterministic reconstruction layer.

Gives every branch the best child-to-parent rule set that a chosen oracle can
write, computed against the withheld gold proto-forms, then runs the real
`RuleBasedReconstructor` bottom-up. This measures the harness, not the model:
it is the accuracy a flawless hypothesis manager would obtain.

Two numbers matter, and it is the gap between them that this exists to watch:

    top   -- the parent form the beam actually reports
    beam  -- whether the correct form is anywhere in the beam at all

A large gap means the combination/selection step is discarding answers the
system already computed.

**Three oracles, and they are not interchangeable.** `--oracle context_free` is
the original: one target per source segment, globally, which is strictly weaker
than the DSL. Every baseline recorded in `docs/analysis_tools.md` and every
figure pinned by the regression test was measured with it, so it keeps its
identity and stays the default. `--oracle contextual` searches the DSL's own
environment vocabulary as well, and is >= the context-free measure per branch by
construction. It lands *beside* the first, never in place of it: silently
redefining the default would make every recorded before/after uncomparable,
which is the failure `tools/_bootstrap.py` exists to prevent at one remove.

`--oracle assembly` asks the same question of the other architecture. There is
no per-branch cascade to write: the committed object is one proto-phoneme per
correspondence set at a node, and the parent form is assembled column by column
from the children's beams by the real `ProtoInventoryAssembler`. So the number
is not comparable to the two above by subtraction -- the two beams contain
different kinds of thing, which `docs/proto_inventory_design.md` §7.3 says in as
many words -- and it is reported beside them because during the migration both
architectures exist and a reader needs the before and the after in one place.

None of the three is a target. An oracle bounds the architecture and a miss
under one is not a structural limit -- see the note on the contextual builder
below, and the two claims `oracle_commitments` deliberately withholds.

`measure()` is importable by the regression test in `tests/workbench`, so the
number the suite pins and the number this script prints come from one
implementation. The script stays the runnable form for the full benchmark.

Usage:
    python tools/oracle_ceiling.py <benchmark-input.json> [--beam-width 5]
    python tools/oracle_ceiling.py polynesian --json
    python tools/oracle_ceiling.py polynesian --oracle contextual
    python tools/oracle_ceiling.py polynesian --oracle assembly
    python tools/oracle_ceiling.py synthetic_hard --gold-node east
"""

from __future__ import annotations

import argparse
import collections
import functools
import hashlib
import sys
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import _bootstrap  # noqa: F401  (bind to this checkout; see module)

from cognate_reconstruction.alignment.correspondence_sets import (
    unit_set_id,
    unit_set_id_map,
)
from cognate_reconstruction.alignment.environments import (
    WORD_EDGE_TOKEN,
    context_tokens,
    environment_matches,
    readings_from,
)
from cognate_reconstruction.alignment.units import evidence_map
from cognate_reconstruction.evaluation.forward import build_etymon_cluster_split
from cognate_reconstruction.evaluation.metrics import compare_to_nearest
from cognate_reconstruction.rules.engine import RuleEngine
from cognate_reconstruction.rules.parser import parse_rule, NoOpRuleError
from cognate_reconstruction.schemas.evidence import ColumnBinding
from cognate_reconstruction.schemas.ingestion import WorkbenchPayload
from cognate_reconstruction.schemas.lexicon import LexicalForm
from cognate_reconstruction.schemas.inventory import (
    CommitProtoInventoryArgs,
    CommittedProtoInventory,
    CorrespondenceCommitment,
    ResiduePolicy,
    derive_set_id,
)
from cognate_reconstruction.schemas.rules import (
    ReconstructionRule,
    RuleEnvironment,
    SegmentExpression,
)
from cognate_reconstruction.traversal.assembler import (
    ProtoInventoryAssembler,
    build_plan,
)
from cognate_reconstruction.traversal.beam import beam_to_lexicon, make_leaf_beam
from cognate_reconstruction.traversal.reconstructor import RuleBasedReconstructor
from cognate_reconstruction.tree import assign_node_ids, parse_newick, postorder_groups

CONTEXT_FREE = "context_free"
CONTEXTUAL = "contextual"
ASSEMBLY = "assembly"

BRANCH_ORACLES = (CONTEXT_FREE, CONTEXTUAL)
"""The two that write a per-branch rewrite cascade.

`assembly` is not among them and cannot be: it commits one value per
correspondence set at a node, which is not a property of any single branch.
`tools/branch_recoverability.py` asks a per-branch question and offers these.
"""

ORACLES = (*BRANCH_ORACLES, ASSEMBLY)

CYCLE_BREAKING_DROP = "drop"
CYCLE_BREAKING_GREEDY = "greedy"
CYCLE_BREAKING_MODES = (CYCLE_BREAKING_DROP, CYCLE_BREAKING_GREEDY)

CV_RULE_FILTERS = ("none", "majority_min3", "ge2hit")

ORACLE_CEILING_VERSION_V1 = "ceiling-v1"
ORACLE_CEILING_VERSION_V2_GREEDY = "ceiling-v2-greedy"


def _oracle_ceiling_version(cycle_breaking: str) -> str:
    return (
        ORACLE_CEILING_VERSION_V2_GREEDY
        if cycle_breaking == CYCLE_BREAKING_GREEDY
        else ORACLE_CEILING_VERSION_V1
    )


@functools.lru_cache(maxsize=16384)
def _align_pair_cached(
    left: tuple[str, ...], right: tuple[str, ...]
) -> tuple[tuple[str | None, ...], tuple[str | None, ...]]:
    from lingpy import Multiple

    multiple = Multiple([list(left), list(right)])
    multiple.prog_align(model="sca", mode="global")
    rows = [
        tuple(None if token == "-" else str(token) for token in row)
        for row in multiple.alm_matrix
    ]
    return rows[0], rows[1]


def align_pair(left: tuple[str, ...], right: tuple[str, ...]):
    """SCA-align two token sequences, returning both rows with None for gaps."""
    row0, row1 = _align_pair_cached(tuple(left), tuple(right))
    return list(row0), list(row1)


def oracle_map(forms: dict[str, tuple[str, ...]], gold: dict[str, tuple[str, ...]]):
    """Best single-valued segment map from these forms onto the gold forms."""
    counts: dict[str, collections.Counter] = collections.defaultdict(
        collections.Counter
    )
    for concept_id in sorted(forms):
        if concept_id not in gold:
            continue
        segments = forms[concept_id]
        source_row, gold_row = align_pair(segments, gold[concept_id])
        for source, target in zip(source_row, gold_row, strict=True):
            if source is not None:
                counts[source][target] += 1
    return {
        source: max(
            counter,
            key=lambda target: (
                counter[target],
                target == source,
                target is not None,
                target or "",
            ),
        )
        for source, counter in counts.items()
    }


def _tarjan_scc(graph: Mapping[str, set[str]]) -> list[list[str]]:
    """Return strongly connected components of a directed graph deterministically."""
    index = 0
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    sccs: list[list[str]] = []

    def strongconnect(vertex: str) -> None:
        nonlocal index
        indices[vertex] = index
        lowlink[vertex] = index
        index += 1
        stack.append(vertex)
        on_stack.add(vertex)

        for neighbor in sorted(graph.get(vertex, ())):
            if neighbor not in graph:
                continue
            if neighbor not in indices:
                strongconnect(neighbor)
                lowlink[vertex] = min(lowlink[vertex], lowlink[neighbor])
            elif neighbor in on_stack:
                lowlink[vertex] = min(lowlink[vertex], indices[neighbor])

        if lowlink[vertex] == indices[vertex]:
            scc: list[str] = []
            while True:
                member = stack.pop()
                on_stack.remove(member)
                scc.append(member)
                if member == vertex:
                    break
            sccs.append(sorted(scc))

    for vertex in sorted(graph):
        if vertex not in indices:
            strongconnect(vertex)
    return sccs


def _order_sources_with_dropped(
    produced: dict[str, set[str | None]],
    *,
    cycle_breaking: Literal["drop", "greedy"] = CYCLE_BREAKING_DROP,
    source_support: Mapping[str, int] | None = None,
) -> tuple[list[str], tuple[str, ...]]:
    """Order rule sources and return `(ordered_sources, dropped_sources)`."""
    if cycle_breaking not in CYCLE_BREAKING_MODES:
        raise ValueError(
            f"unknown cycle_breaking {cycle_breaking!r}; choose from {CYCLE_BREAKING_MODES}"
        )

    if cycle_breaking == CYCLE_BREAKING_DROP:
        active = set(produced)
        adj = {
            source: {
                target
                for target in produced[source]
                if target is not None and target != source and target in active
            }
            for source in active
        }
        cyclic = {
            vertex
            for scc in _tarjan_scc(adj)
            if len(scc) >= 2
            for vertex in scc
        }
        dropped: tuple[str, ...] = tuple(sorted(cyclic))
        if dropped:
            # Drop only rules inside genuine cyclic SCCs so unrelated acyclic
            # rules (e.g. unconditioned defaults or acyclic feeders) survive.
            print(
                f"  [cycle] unorderable rules dropped: {list(dropped)}",
                file=sys.stderr,
            )
            active -= cyclic
        remaining = {source: set(produced[source]) for source in active}
        ordered: list[str] = []
        while remaining:
            free = [
                source
                for source, targets in remaining.items()
                if not ((targets - {source}) & remaining.keys())
            ]
            if not free:
                raise RuntimeError(
                    f"unexpected cycle remaining after dropping cyclic SCCs: {sorted(remaining)}"
                )
            for source in sorted(free):
                ordered.append(source)
                remaining.pop(source)
        return ordered, dropped

    # Greedy Tarjan-SCC cycle breaking: iteratively drop the minimum-support
    # source inside any non-trivial SCC until the dependency graph is a DAG,
    # preserving upstream non-cyclic feeders and surviving cycle members.
    active = set(produced)
    dropped_list: list[str] = []
    support_map = source_support or {}
    while True:
        adj = {
            source: {
                target
                for target in produced[source]
                if target is not None and target != source and target in active
            }
            for source in active
        }
        nontrivial = [scc for scc in _tarjan_scc(adj) if len(scc) >= 2]
        if not nontrivial:
            break
        _, victim = min(
            (support_map.get(source, 0), source)
            for scc in nontrivial
            for source in scc
        )
        active.remove(victim)
        dropped_list.append(victim)

    remaining = {source: set(produced[source]) for source in active}
    ordered = []
    while remaining:
        free = [
            source
            for source, targets in remaining.items()
            if not ((targets - {source}) & remaining.keys())
        ]
        if not free:
            raise RuntimeError(
                f"unexpected cycle remaining after SCC breaking: {sorted(remaining)}"
            )
        for source in sorted(free):
            ordered.append(source)
            remaining.pop(source)
    return ordered, tuple(sorted(dropped_list))


def _order_sources(
    produced: dict[str, set[str | None]],
    *,
    cycle_breaking: Literal["drop", "greedy"] = CYCLE_BREAKING_DROP,
    source_support: Mapping[str, int] | None = None,
) -> list[str]:
    """Order rule sources so no source's output is consumed by a later rule.

    The general form of `order_rules`, taking every replacement a source's rules
    emit rather than a single one, because the contextual oracle writes several
    rules per source. A source is free to be emitted once nothing it produces is
    still a pending source.
    """
    ordered, _ = _order_sources_with_dropped(
        produced,
        cycle_breaking=cycle_breaking,
        source_support=source_support,
    )
    return ordered


def order_rules(
    mapping: dict[str, str | None],
    *,
    cycle_breaking: Literal["drop", "greedy"] = CYCLE_BREAKING_DROP,
    source_support: Mapping[str, int] | None = None,
) -> list[tuple[str, str | None]]:
    """Order x>y rules so no rule consumes another rule's output.

    Rules are an ordered cascade, so a rule mapping k>t placed before one
    mapping t>s would turn every original k into s. A rule whose target is
    another rule's replacement must therefore run first. Cycles (a true swap)
    cannot be expressed without a scratch symbol and are broken according to
    ``cycle_breaking`` (``"drop"`` by default, or ``"greedy"`` via Tarjan SCC).

    So the documented example orders the chain shift from its far end:

        order_rules({"k": "t", "t": "s"})  ->  [("t", "s"), ("k", "t")]

    This ran backwards from `febf03b` to 2026-08-22 -- it emitted a source once
    nothing mapped *into* it, which is the other direction -- and cost Hawaiian
    seven of 46 forms, because `*t > k` and `*k > ʔ` make its oracle map a chain
    shift and the reversed order turned `ʔ a k a` into `t a t a` rather than
    gold `k a t a`. `tests/workbench/test_oracle_ceiling_regression.py` now pins
    this docstring's own example.
    """
    changing = {
        source: target for source, target in mapping.items() if source != target
    }
    order = _order_sources(
        {source: {target} for source, target in changing.items()},
        cycle_breaking=cycle_breaking,
        source_support=source_support,
    )
    return [(source, changing[source]) for source in order]


BOUNDARIES = {"+", "-"}


def _render(source: str, target: str | None, environment: "Environment | None") -> str:
    change = f"{source} > {target if target else 'Ø'}"
    if environment is None:
        return change
    left = " ".join(part for part in (
        "#" if environment.word_initial else "", environment.left or "",
    ) if part)
    right = " ".join(part for part in (
        environment.right or "", "#" if environment.word_final else "",
    ) if part)
    return f"{change} / {left}_{right}"


def _rule(child_id: str, text: str) -> ReconstructionRule | None:
    try:
        parsed = parse_rule(text)
    except (NoOpRuleError, ValueError):
        return None
    return ReconstructionRule(
        rule=parsed, source_child_ids=(child_id,), confidence=1.0
    )


def _writable(mapping: dict[str, str | None]) -> dict[str, str | None]:
    # Morphological boundaries may constrain a context but cannot be targets or
    # replacements, so the oracle simply cannot touch them. That is a real limit
    # of the DSL and is left visible rather than worked around.
    return {
        source: target
        for source, target in mapping.items()
        if source not in BOUNDARIES and target not in BOUNDARIES
    }


def _oracle_map_by_etymon(
    observations: Mapping[str, Sequence["Occurrence"]],
) -> dict[str, str | None]:
    """Select the modal target per source by distinct-etymon clean support."""
    result: dict[str, str | None] = {}
    for source, occs in observations.items():
        if not occs:
            continue
        raw_counts = collections.Counter(occ.target for occ in occs)
        best_target = max(
            raw_counts,
            key=lambda target: (
                _etymon_rule_support(occs, target)[0],
                raw_counts[target],
                target == source,
                target is not None,
                target or "",
            ),
        )
        result[source] = best_target
    return result


def _build_context_free_rules_with_meta(
    child_id: str,
    mapping: dict[str, str | None],
    *,
    cycle_breaking: Literal["drop", "greedy"] = CYCLE_BREAKING_DROP,
    source_support: Mapping[str, int] | None = None,
    observations: Mapping[str, Sequence["Occurrence"]] | None = None,
    cv_rule_filter: Literal["none", "majority_min3", "ge2hit"] = "none",
) -> tuple[list[ReconstructionRule], tuple[str, ...], set[str]]:
    if cv_rule_filter != "none" and observations is not None:
        writable = _writable(_oracle_map_by_etymon(observations))
    else:
        writable = _writable(mapping)
    filtered_sources: set[str] = set()
    if cv_rule_filter != "none":
        obs = observations or {}
        for source, target in list(writable.items()):
            if source == target:
                continue
            hits, total = _etymon_rule_support(obs.get(source, ()), target)
            if not _passes_cv_rule_filter(hits, total, cv_rule_filter):
                filtered_sources.add(source)
                del writable[source]
    changing = {
        source: target for source, target in writable.items() if source != target
    }
    ordered, dropped = _order_sources_with_dropped(
        {source: {target} for source, target in changing.items()},
        cycle_breaking=cycle_breaking,
        source_support=source_support,
    )
    rules: list[ReconstructionRule] = []
    for source in ordered:
        rule = _rule(child_id, _render(source, changing[source], None))
        if rule is not None:
            rules.append(rule)
    return rules, dropped, filtered_sources


def build_rules(
    child_id: str,
    mapping: dict[str, str],
    *,
    cycle_breaking: Literal["drop", "greedy"] = CYCLE_BREAKING_DROP,
    source_support: Mapping[str, int] | None = None,
) -> list[ReconstructionRule]:
    """The context-free cascade: one rule per changed source segment."""
    rules, _, _ = _build_context_free_rules_with_meta(
        child_id,
        mapping,
        cycle_breaking=cycle_breaking,
        source_support=source_support,
    )
    return rules


# --------------------------------------------------------------------------
# The context-sensitive oracle.
#
# A rule writer as strong as the rule language, which the context-free one is
# not. It exists to keep "the architecture cannot reach this form" from being
# asserted on the strength of a measure that was never able to say it.
#
# It is also emphatically not a plausible analysis: on Polynesian it writes
# several times as many rules as the context-free oracle, many conditioned on a
# single word. That is what an oracle is for -- it bounds the architecture and
# is not a target. Quoting its top-1 as "what a good model should get" is the
# same category error as quoting a context-free miss as a structural limit.
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Environment:
    """One environment the DSL can spell, over single tokens and word edges."""

    left: str | None = None
    right: str | None = None
    word_initial: bool = False
    word_final: bool = False

    @property
    def parts(self) -> int:
        return sum(
            (self.left is not None, self.right is not None,
             self.word_initial, self.word_final)
        )


@dataclass(frozen=True)
class Occurrence:
    """One aligned column, with the child-side neighbours a rule could name."""

    target: str | None
    left: str | None
    right: str | None
    word_initial: bool
    word_final: bool
    etymon_id: str | None = None

    def matches(self, environment: Environment) -> bool:
        if environment.word_initial and not self.word_initial:
            return False
        if environment.word_final and not self.word_final:
            return False
        if environment.left is not None and self.left != environment.left:
            return False
        if environment.right is not None and self.right != environment.right:
            return False
        return True


def _passes_cv_rule_filter(
    hits: int,
    total: int,
    cv_rule_filter: Literal["none", "majority_min3", "ge2hit"],
) -> bool:
    if cv_rule_filter == "none":
        return True
    if cv_rule_filter == "majority_min3":
        return total >= 3 and (2 * hits) > total
    if cv_rule_filter == "ge2hit":
        return hits >= 2 and (2 * hits) > total
    raise ValueError(
        f"unknown cv_rule_filter {cv_rule_filter!r}; choose from {CV_RULE_FILTERS}"
    )


def _etymon_rule_support(
    occurrences: Sequence[Occurrence], target: str | None
) -> tuple[int, int]:
    """Count `(x, n)` in distinct etyma for `source -> target` over `occurrences`."""
    if not occurrences:
        return 0, 0
    by_etymon: dict[str, list[str | None]] = collections.defaultdict(list)
    for index, item in enumerate(occurrences):
        key = item.etymon_id if item.etymon_id is not None else f"__occ_{index}"
        by_etymon[key].append(item.target)
    total = len(by_etymon)
    hits = sum(
        1 for targets in by_etymon.values() if all(value == target for value in targets)
    )
    return hits, total


def observe(
    forms: dict[str, tuple[str, ...]],
    gold: dict[str, tuple[str, ...]],
    *,
    etymon_ids: Mapping[str, str] | None = None,
) -> dict[str, list[Occurrence]]:
    """Every source segment's aligned gold target, with its child-side context.

    Neighbours are read from the child form itself, not from the aligned row:
    the rule engine matches contexts against the form it is applying to, and a
    gap in the alignment is not a token there.
    """
    occurrences: dict[str, list[Occurrence]] = collections.defaultdict(list)
    for concept_id in sorted(forms):
        if concept_id not in gold:
            continue
        segments = forms[concept_id]
        source_row, gold_row = align_pair(segments, gold[concept_id])
        etymon_id = (
            etymon_ids.get(concept_id, concept_id)
            if etymon_ids is not None
            else concept_id
        )
        index = -1
        for source, target in zip(source_row, gold_row, strict=True):
            if source is None:
                continue
            index += 1
            occurrences[source].append(
                Occurrence(
                    target=target,
                    left=segments[index - 1] if index > 0 else None,
                    right=(
                        segments[index + 1]
                        if index + 1 < len(segments)
                        else None
                    ),
                    word_initial=index == 0,
                    word_final=index + 1 == len(segments),
                    etymon_id=etymon_id,
                )
            )
    return dict(occurrences)


def candidate_environments(occurrences: list[Occurrence]) -> list[Environment]:
    """The bounded space this oracle searches: what the DSL can actually spell.

    Word-initial, word-final, a single left token, a single right token, and the
    four two-part combinations of those. Multi-token contexts are expressible
    and deliberately not searched -- the space is bounded so the oracle stays a
    measurement rather than a search problem.
    """
    lefts = sorted({item.left for item in occurrences if item.left is not None})
    rights = sorted({item.right for item in occurrences if item.right is not None})
    environments = [
        Environment(word_initial=True),
        Environment(word_final=True),
        *(Environment(left=left) for left in lefts),
        *(Environment(right=right) for right in rights),
        Environment(word_initial=True, word_final=True),
        *(Environment(word_initial=True, right=right) for right in rights),
        *(Environment(left=left, word_final=True) for left in lefts),
        *(
            Environment(left=left, right=right)
            for left in lefts
            for right in rights
        ),
    ]
    return environments


def _select_conditioned_splits(
    source: str,
    occurrences: list[Occurrence],
    default: str | None,
    *,
    cv_rule_filter: Literal["none", "majority_min3", "ge2hit"] = "none",
) -> list[tuple[str | None, Environment]]:
    exceptions = [item for item in occurrences if item.target != default]
    if not exceptions:
        return []

    usable: list[tuple[int, int, str, str | None, Environment]] = []
    for environment in candidate_environments(occurrences):
        matched = [item for item in occurrences if item.matches(environment)]
        if not matched:
            continue
        targets = {item.target for item in matched}
        if len(targets) != 1:
            continue
        target = targets.pop()
        if target == default:
            continue
        if cv_rule_filter != "none":
            if target == source or target in BOUNDARIES:
                continue
            hits, total = _etymon_rule_support(matched, target)
            if not _passes_cv_rule_filter(hits, total, cv_rule_filter):
                continue
        usable.append(
            (-len(matched), -environment.parts, _render(source, target, environment),
             target, environment)
        )

    selected: list[tuple[str | None, Environment]] = []
    covered: set[int] = set()
    outstanding = {id(item) for item in exceptions}
    for _, _, _, target, environment in sorted(usable, key=lambda item: item[:3]):
        matched = {
            id(item) for item in exceptions if item.matches(environment)
        }
        if not matched - covered:
            continue
        selected.append((target, environment))
        covered |= matched
        if covered >= outstanding:
            break
    # Most specific first: every selected environment is pure over the observed
    # data, but two of them can still overlap on a token the cascade produces
    # later, and the narrower statement is the one that should win there.
    selected.sort(key=lambda item: -item[1].parts)
    return selected


def _conditioned_rules_with_stats(
    source: str,
    occurrences: list[Occurrence],
    *,
    cv_rule_filter: Literal["none", "majority_min3", "ge2hit"] = "none",
) -> tuple[list[tuple[str | None, Environment]], str | None, bool, tuple[Environment, ...]]:
    if cv_rule_filter not in CV_RULE_FILTERS:
        raise ValueError(
            f"unknown cv_rule_filter {cv_rule_filter!r}; choose from {CV_RULE_FILTERS}"
        )
    raw_counts = collections.Counter(item.target for item in occurrences)
    default = max(
        raw_counts,
        key=lambda target: (
            raw_counts[target],
            target == source,
            target is not None,
            target or "",
        ),
    )
    default_filtered = False
    selected = _select_conditioned_splits(
        source, occurrences, default, cv_rule_filter=cv_rule_filter
    )

    if cv_rule_filter != "none" and default != source:
        remaining = [
            item
            for item in occurrences
            if not any(item.matches(environment) for _, environment in selected)
        ]
        if not remaining or not _passes_cv_rule_filter(
            *_etymon_rule_support(remaining, default), cv_rule_filter
        ):
            default = source
            default_filtered = True
            # Re-run conditioned selection against default=source so pure,
            # filter-passing conditioned rules for the former plurality target
            # are preserved rather than silently discarded.
            selected = _select_conditioned_splits(
                source, occurrences, source, cv_rule_filter=cv_rule_filter
            )

    rejected_envs: tuple[Environment, ...] = ()
    if cv_rule_filter != "none" and not default_filtered:
        unfiltered = _select_conditioned_splits(
            source, occurrences, default, cv_rule_filter="none"
        )
        selected_set = {(target, env) for target, env in selected}
        rejected_envs = tuple(
            env
            for target, env in unfiltered
            if target not in BOUNDARIES and (target, env) not in selected_set
        )

    return selected, default, default_filtered, rejected_envs


def conditioned_rules(
    source: str,
    occurrences: list[Occurrence],
    *,
    cv_rule_filter: Literal["none", "majority_min3", "ge2hit"] = "none",
) -> tuple[list[tuple[str | None, Environment]], str | None]:
    """Conditioned splits of one source segment, plus its unconditioned default.

    An environment is usable only if it is *pure*: every occurrence it matches
    shares one gold target. A mixed environment would be a rule that is wrong
    somewhere it fires, and the point of an oracle is to be right wherever it
    can be, not to guess.
    """
    selected, default, _, _ = _conditioned_rules_with_stats(
        source, occurrences, cv_rule_filter=cv_rule_filter
    )
    return selected, default


def _build_contextual_rules_full(
    child_id: str,
    forms: dict[str, tuple[str, ...]],
    gold: dict[str, tuple[str, ...]],
    *,
    cycle_breaking: Literal["drop", "greedy"] = CYCLE_BREAKING_DROP,
    cv_rule_filter: Literal["none", "majority_min3", "ge2hit"] = "none",
    etymon_ids: Mapping[str, str] | None = None,
) -> tuple[
    list[ReconstructionRule],
    tuple[str, ...],
    set[str],
    set[str],
    dict[str, tuple[Environment, ...]],
    dict[str, tuple[Environment, ...]],
    dict[str, bool],
    set[str],
    dict[str, tuple[Environment, ...]],
]:
    observations = observe(forms, gold, etymon_ids=etymon_ids)
    conditioned: dict[str, list[tuple[str | None, Environment]]] = {}
    defaults: dict[str, str | None] = {}
    filtered_sources: set[str] = set()
    rejected_envs_by_source: dict[str, tuple[Environment, ...]] = {}
    for source, occurrences in sorted(observations.items()):
        if source in BOUNDARIES:
            continue
        splits, default, default_filtered, rejected_envs = _conditioned_rules_with_stats(
            source, occurrences, cv_rule_filter=cv_rule_filter
        )
        if default_filtered:
            filtered_sources.add(source)
        if rejected_envs:
            rejected_envs_by_source[source] = rejected_envs
        # A boundary cannot be a replacement, though it may still condition one.
        splits = [item for item in splits if item[0] not in BOUNDARIES]
        if default in BOUNDARIES:
            default = source
        conditioned[source] = splits
        defaults[source] = default

    # Order at individual-rule granularity so:
    # 1. conditioned rules of a source precede its unconditioned default,
    # 2. a rule whose target is another rule's replacement runs first (counterfeeding),
    # 3. a conditioned rule runs before any rule rewriting its left/right context token (bleeding).
    candidate_items: list[
        tuple[str, str, str | None, Environment | None, ReconstructionRule, int]
    ] = []
    for source in sorted(defaults):
        occs = observations[source]
        for idx, (target, environment) in enumerate(conditioned[source]):
            if target == source:
                continue
            rule = _rule(child_id, _render(source, target, environment))
            if rule is None:
                continue
            support = sum(
                1 for occ in occs if occ.matches(environment) and occ.target == target
            )
            candidate_items.append(
                (f"{source}#c{idx}", source, target, environment, rule, support)
            )
        if defaults[source] != source:
            rule = _rule(child_id, _render(source, defaults[source], None))
            if rule is not None:
                support = sum(1 for occ in occs if occ.target != source)
                candidate_items.append(
                    (
                        f"{source}#default",
                        source,
                        defaults[source],
                        None,
                        rule,
                        support,
                    )
                )

    # Index attested positions on this branch's aligned corpus so dependency
    # edges reflect real corpus interactions rather than bare-symbol collisions.
    occ_at: dict[tuple[str, int], Occurrence] = {}
    positions_by_token: dict[str, list[tuple[str, int]]] = collections.defaultdict(list)
    seqs: dict[str, tuple[str, ...]] = {}
    for concept_id in sorted(forms):
        if concept_id not in gold:
            continue
        seq = forms[concept_id]
        seqs[concept_id] = seq
        length = len(seq)
        for pos_idx, token in enumerate(seq):
            occ_at[(concept_id, pos_idx)] = Occurrence(
                target=None,
                left=seq[pos_idx - 1] if pos_idx > 0 else None,
                right=seq[pos_idx + 1] if pos_idx + 1 < length else None,
                word_initial=pos_idx == 0,
                word_final=pos_idx + 1 == length,
            )
            positions_by_token[token].append((concept_id, pos_idx))

    cond_envs_by_source: dict[str, list[Environment]] = collections.defaultdict(list)
    for _, sa, _, ea, _, _ in candidate_items:
        if ea is not None:
            cond_envs_by_source[sa].append(ea)

    matches: dict[str, list[tuple[str, int]]] = {}
    match_sets: dict[str, set[tuple[str, int]]] = {}
    for ka, sa, _, ea, _, _ in candidate_items:
        if ea is not None:
            matched_pos = [
                pos
                for pos in positions_by_token.get(sa, ())
                if occ_at[pos].matches(ea)
            ]
        else:
            cond_envs = cond_envs_by_source.get(sa, ())
            matched_pos = (
                [
                    pos
                    for pos in positions_by_token.get(sa, ())
                    if not any(occ_at[pos].matches(env) for env in cond_envs)
                ]
                if cond_envs
                else list(positions_by_token.get(sa, ()))
            )
        matches[ka] = matched_pos
        match_sets[ka] = set(matched_pos)

    rewrites_at: dict[tuple[str, int], set[str]] = collections.defaultdict(set)
    deletable_at: set[tuple[str, int]] = set()
    for k_item, _, t_item, _, _, _ in candidate_items:
        for pos in matches[k_item]:
            if t_item is None:
                deletable_at.add(pos)
            else:
                rewrites_at[pos].add(t_item)

    left_ctx_cache: dict[tuple[str, int], list[tuple[str | None, bool]]] = {}
    right_ctx_cache: dict[tuple[str, int], list[tuple[str | None, bool]]] = {}

    def _possible_left_contexts(
        cid: str, pos_idx: int
    ) -> list[tuple[str | None, bool]]:
        cached = left_ctx_cache.get((cid, pos_idx))
        if cached is not None:
            return cached
        seq = seqs[cid]
        options: list[tuple[str | None, bool]] = []
        seen: set[tuple[str | None, bool]] = set()
        p = pos_idx - 1
        while True:
            if p < 0:
                item = (None, True)
                if item not in seen:
                    seen.add(item)
                    options.append(item)
                break
            tok = seq[p]
            item = (tok, False)
            if item not in seen:
                seen.add(item)
                options.append(item)
            for rw in rewrites_at.get((cid, p), ()):
                rw_item = (rw, False)
                if rw_item not in seen:
                    seen.add(rw_item)
                    options.append(rw_item)
            if (cid, p) not in deletable_at:
                break
            p -= 1
        left_ctx_cache[(cid, pos_idx)] = options
        return options

    def _possible_right_contexts(
        cid: str, pos_idx: int
    ) -> list[tuple[str | None, bool]]:
        cached = right_ctx_cache.get((cid, pos_idx))
        if cached is not None:
            return cached
        seq = seqs[cid]
        length = len(seq)
        options: list[tuple[str | None, bool]] = []
        seen: set[tuple[str | None, bool]] = set()
        p = pos_idx + 1
        while True:
            if p >= length:
                item = (None, True)
                if item not in seen:
                    seen.add(item)
                    options.append(item)
                break
            tok = seq[p]
            item = (tok, False)
            if item not in seen:
                seen.add(item)
                options.append(item)
            for rw in rewrites_at.get((cid, p), ()):
                rw_item = (rw, False)
                if rw_item not in seen:
                    seen.add(rw_item)
                    options.append(rw_item)
            if (cid, p) not in deletable_at:
                break
            p += 1
        right_ctx_cache[(cid, pos_idx)] = options
        return options

    def _can_satisfy_env(pos: tuple[str, int], env: Environment) -> bool:
        if occ_at[pos].matches(env):
            return True
        cid, pos_idx = pos
        if env.word_initial or env.left is not None:
            l_opts = _possible_left_contexts(cid, pos_idx)
            if not any(
                (not env.word_initial or wi)
                and (env.left is None or tok == env.left)
                for tok, wi in l_opts
            ):
                return False
        if env.word_final or env.right is not None:
            r_opts = _possible_right_contexts(cid, pos_idx)
            if not any(
                (not env.word_final or wf)
                and (env.right is None or tok == env.right)
                for tok, wf in r_opts
            ):
                return False
        return True

    by_key = {item[0]: item for item in candidate_items}
    deps: dict[str, set[str | None]] = {item[0]: set() for item in candidate_items}
    for ka, sa, ta, ea, _, _ in candidate_items:
        ms_a = matches[ka]
        mset_a = match_sets[ka]
        for kb, sb, tb, eb, _, _ in candidate_items:
            if ka == kb:
                continue
            # 1. Specificity: conditioned rule of a source precedes its default.
            if sa == sb and ea is not None and eb is None:
                deps[kb].add(ka)
            # 2. Direct & 2-rule cooperative counterfeeding: ka writes ta == sb,
            #    and kb would fire at an attested ka match if kb ran after ka
            #    (either in the original context or after active neighbor
            #    rewrites/deletions create eb's environment).
            if ta is not None and ta == sb and sa != sb:
                if eb is None:
                    if ms_a:
                        deps[ka].add(kb)
                elif any(_can_satisfy_env(pos, eb) for pos in ms_a):
                    deps[ka].add(kb)
            if ea is None:
                continue
            # 3. Bleeding prevention: sb appears in a neighbor position required
            #    by ea at an attested ka match AND kb actually matches at that
            #    neighbor position, so running kb first would bleed ka.
            mset_b = match_sets[kb]
            if (
                ea.left == sb
                and any(
                    pos_idx > 0 and (cid, pos_idx - 1) in mset_b
                    for cid, pos_idx in ms_a
                )
            ) or (
                ea.right == sb
                and any(
                    pos_idx + 1 < len(seqs[cid]) and (cid, pos_idx + 1) in mset_b
                    for cid, pos_idx in ms_a
                )
            ):
                deps[kb].add(ka)
                continue
            # 4. Context-feeding prevention: kb rewriting sb -> tb (or deleting
            #    sb across contiguous deletable tokens) at an attested kb match
            #    would make a neighbor sa token (not matched by ka) satisfy ea,
            #    falsely feeding ka if kb ran first.
            can_feed_left = (
                ea.left == tb
                if tb is not None
                else (ea.left is not None or ea.word_initial)
            )
            can_feed_right = (
                ea.right == tb
                if tb is not None
                else (ea.right is not None or ea.word_final)
            )
            if not (can_feed_left or can_feed_right):
                continue
            fed_ka = False
            for cid, j in matches[kb]:
                seq = seqs[cid]
                length = len(seq)
                if tb is not None:
                    if (
                        can_feed_left
                        and j + 1 < length
                        and seq[j + 1] == sa
                        and (cid, j + 1) not in mset_a
                    ):
                        occ_i = occ_at[(cid, j + 1)]
                        new_occ = Occurrence(
                            target=None,
                            left=tb,
                            right=occ_i.right,
                            word_initial=occ_i.word_initial,
                            word_final=occ_i.word_final,
                        )
                        if new_occ.matches(ea):
                            deps[kb].add(ka)
                            fed_ka = True
                            break
                    if (
                        can_feed_right
                        and j > 0
                        and seq[j - 1] == sa
                        and (cid, j - 1) not in mset_a
                    ):
                        occ_i = occ_at[(cid, j - 1)]
                        new_occ = Occurrence(
                            target=None,
                            left=occ_i.left,
                            right=tb,
                            word_initial=occ_i.word_initial,
                            word_final=occ_i.word_final,
                        )
                        if new_occ.matches(ea):
                            deps[kb].add(ka)
                            fed_ka = True
                            break
                else:
                    if can_feed_left:
                        # Walk right from j across contiguous deletable tokens to
                        # any unmatched `sa`, and check left contexts exposed by
                        # deleting j (and any contiguous deletable tokens left of j).
                        exposed_left = _possible_left_contexts(cid, j)
                        r = j + 1
                        while r < length:
                            if seq[r] == sa and (cid, r) not in mset_a:
                                occ_r = occ_at[(cid, r)]
                                if any(
                                    Occurrence(
                                        target=None,
                                        left=tok,
                                        right=occ_r.right,
                                        word_initial=wi,
                                        word_final=occ_r.word_final,
                                    ).matches(ea)
                                    for tok, wi in exposed_left
                                ):
                                    deps[kb].add(ka)
                                    fed_ka = True
                                    break
                            if (cid, r) not in deletable_at:
                                break
                            r += 1
                        if fed_ka:
                            break
                    if can_feed_right:
                        # Symmetric: walk left from j across contiguous deletable
                        # tokens to any unmatched `sa`, and check right contexts
                        # exposed by deleting j (and contiguous deletable right of j).
                        exposed_right = _possible_right_contexts(cid, j)
                        l = j - 1
                        while l >= 0:
                            if seq[l] == sa and (cid, l) not in mset_a:
                                occ_l = occ_at[(cid, l)]
                                if any(
                                    Occurrence(
                                        target=None,
                                        left=occ_l.left,
                                        right=tok,
                                        word_initial=occ_l.word_initial,
                                        word_final=wf,
                                    ).matches(ea)
                                    for tok, wf in exposed_right
                                ):
                                    deps[kb].add(ka)
                                    fed_ka = True
                                    break
                            if (cid, l) not in deletable_at:
                                break
                            l -= 1
                        if fed_ka:
                            break

    rule_support = {item[0]: item[5] for item in candidate_items}
    ordered_keys, dropped_keys = _order_sources_with_dropped(
        deps,
        cycle_breaking=cycle_breaking,
        source_support=rule_support,
    )
    rules: list[ReconstructionRule] = []
    active_conditioned_envs_list: dict[str, list[Environment]] = {}
    has_active_default: dict[str, bool] = {}
    for key in ordered_keys:
        _, source, _, environment, rule, _ = by_key[key]
        rules.append(rule)
        if environment is not None:
            active_conditioned_envs_list.setdefault(source, []).append(environment)
        else:
            has_active_default[source] = True
    active_conditioned_envs = {
        source: tuple(envs)
        for source, envs in active_conditioned_envs_list.items()
    }
    dropped = tuple(sorted({by_key[key][1] for key in dropped_keys}))
    dropped_default_sources = {
        by_key[key][1] for key in dropped_keys if by_key[key][3] is None
    }
    dropped_cond_envs_list: dict[str, list[Environment]] = {}
    for key in dropped_keys:
        _, source, _, environment, _, _ = by_key[key]
        if environment is not None:
            dropped_cond_envs_list.setdefault(source, []).append(environment)
    dropped_conditioned_envs = {
        source: tuple(envs) for source, envs in dropped_cond_envs_list.items()
    }
    seen_sources = {source for source in observations if source not in BOUNDARIES}
    return (
        rules,
        dropped,
        seen_sources,
        filtered_sources,
        rejected_envs_by_source,
        active_conditioned_envs,
        has_active_default,
        dropped_default_sources,
        dropped_conditioned_envs,
    )


def _build_contextual_rules_with_meta(
    child_id: str,
    forms: dict[str, tuple[str, ...]],
    gold: dict[str, tuple[str, ...]],
    *,
    cycle_breaking: Literal["drop", "greedy"] = CYCLE_BREAKING_DROP,
    cv_rule_filter: Literal["none", "majority_min3", "ge2hit"] = "none",
    etymon_ids: Mapping[str, str] | None = None,
) -> tuple[
    list[ReconstructionRule],
    tuple[str, ...],
    set[str],
    set[str],
    dict[str, tuple[Environment, ...]],
    dict[str, tuple[Environment, ...]],
    dict[str, bool],
]:
    (
        rules,
        dropped,
        seen_sources,
        filtered_sources,
        rejected_envs_by_source,
        active_conditioned_envs,
        has_active_default,
        _,
        _,
    ) = _build_contextual_rules_full(
        child_id,
        forms,
        gold,
        cycle_breaking=cycle_breaking,
        cv_rule_filter=cv_rule_filter,
        etymon_ids=etymon_ids,
    )
    return (
        rules,
        dropped,
        seen_sources,
        filtered_sources,
        rejected_envs_by_source,
        active_conditioned_envs,
        has_active_default,
    )


def build_contextual_rules(
    child_id: str,
    forms: dict[str, tuple[str, ...]],
    gold: dict[str, tuple[str, ...]],
    *,
    cycle_breaking: Literal["drop", "greedy"] = CYCLE_BREAKING_DROP,
    cv_rule_filter: Literal["none", "majority_min3", "ge2hit"] = "none",
    etymon_ids: Mapping[str, str] | None = None,
) -> list[ReconstructionRule]:
    """A cascade using the DSL's environments, ordered by the same feeding rule."""
    rules, _, _, _, _, _, _ = _build_contextual_rules_with_meta(
        child_id,
        forms,
        gold,
        cycle_breaking=cycle_breaking,
        cv_rule_filter=cv_rule_filter,
        etymon_ids=etymon_ids,
    )
    return rules


def _apply(rules: list[ReconstructionRule], forms: dict[str, tuple[str, ...]]):
    lexical = [
        LexicalForm(
            form_id=f"probe:{concept_id}",
            variety_id="probe",
            concept_id=concept_id,
            segments=segments,
        )
        for concept_id, segments in sorted(forms.items())
    ]
    produced, _ = RuleEngine().apply_rules(
        [rule.rule for rule in rules], lexical
    )
    return {form.concept_id: form.segments for form in produced}


def _exact(
    produced: dict[str, tuple[str, ...]],
    gold_alternatives: dict[str, tuple[tuple[str, ...], ...]],
) -> int:
    return sum(
        1
        for concept_id, segments in produced.items()
        if segments in gold_alternatives.get(concept_id, ())
    )


def _branch_rules_full(
    child_id: str,
    forms: dict[str, tuple[str, ...]],
    gold: dict[str, tuple[str, ...]],
    gold_alternatives: dict[str, tuple[tuple[str, ...], ...]],
    oracle: str,
    *,
    cycle_breaking: Literal["drop", "greedy"] = CYCLE_BREAKING_DROP,
    cv_rule_filter: Literal["none", "majority_min3", "ge2hit"] = "none",
    etymon_ids: Mapping[str, str] | None = None,
) -> tuple[
    list[ReconstructionRule],
    bool,
    tuple[str, ...],
    set[str],
    set[str],
    dict[str, tuple[Environment, ...]],
    dict[str, tuple[Environment, ...]],
    dict[str, bool],
    set[str],
    dict[str, tuple[Environment, ...]],
]:
    if oracle == ASSEMBLY:
        raise SystemExit(
            "the assembly oracle commits one value per correspondence set at a "
            "node and writes no per-branch cascade; ask it of a node, not of a "
            f"branch. Per-branch oracles: {BRANCH_ORACLES}"
        )
    if cycle_breaking not in CYCLE_BREAKING_MODES:
        raise ValueError(
            f"unknown cycle_breaking {cycle_breaking!r}; choose from {CYCLE_BREAKING_MODES}"
        )
    if cv_rule_filter not in CV_RULE_FILTERS:
        raise ValueError(
            f"unknown cv_rule_filter {cv_rule_filter!r}; choose from {CV_RULE_FILTERS}"
        )

    observations = (
        observe(forms, gold, etymon_ids=etymon_ids)
        if (cycle_breaking == CYCLE_BREAKING_GREEDY or cv_rule_filter != "none")
        else None
    )
    source_support = (
        {
            source: sum(1 for occ in occs if occ.target != source)
            for source, occs in observations.items()
        }
        if observations is not None
        else None
    )
    seen_sources = (
        {source for source in observations if source not in BOUNDARIES}
        if observations is not None
        else {
            token
            for concept_id, segments in forms.items()
            if concept_id in gold
            for token in segments
            if token not in BOUNDARIES
        }
    )
    context_free, cf_dropped, cf_filtered = _build_context_free_rules_with_meta(
        child_id,
        oracle_map(forms, gold),
        cycle_breaking=cycle_breaking,
        source_support=source_support,
        observations=observations,
        cv_rule_filter=cv_rule_filter,
    )
    cf_has_default = {
        rule.rule.target.tokens[0]: True
        for rule in context_free
        if rule.rule.target.tokens
    }
    if oracle == CONTEXT_FREE:
        return (
            context_free,
            False,
            cf_dropped,
            seen_sources,
            cf_filtered,
            {},
            {},
            cf_has_default,
            set(cf_dropped),
            {},
        )
    # For concepts with multiple gold alternatives, align each branch form
    # against its nearest canonical gold alternative (matching assembly's
    # column_evidence) so the contextual oracle does not rewrite an already-
    # exact alternative into an unrelated etymon.
    ctx_gold = {
        concept_id: (
            compare_to_nearest(
                forms[concept_id], gold_alternatives[concept_id]
            ).nearest_target
            if concept_id in forms
            and len(gold_alternatives.get(concept_id, ())) > 1
            else segments
        )
        for concept_id, segments in gold.items()
    }
    (
        contextual,
        ctx_dropped,
        ctx_seen,
        ctx_filtered,
        ctx_rejected_envs,
        ctx_active_envs,
        ctx_has_default,
        ctx_dropped_defaults,
        ctx_dropped_envs,
    ) = _build_contextual_rules_full(
        child_id,
        forms,
        ctx_gold,
        cycle_breaking=cycle_breaking,
        cv_rule_filter=cv_rule_filter,
        etymon_ids=etymon_ids,
    )
    if _exact(_apply(contextual, forms), gold_alternatives) < _exact(
        _apply(context_free, forms), gold_alternatives
    ):
        # Preserve contextual cycle-drop telemetry when falling back so
        # callers still observe why the contextual cascade degraded.
        preserved_dropped = tuple(sorted(set(cf_dropped) | set(ctx_dropped)))
        return (
            context_free,
            True,
            preserved_dropped,
            seen_sources,
            cf_filtered,
            {},
            {},
            cf_has_default,
            set(cf_dropped),
            {},
        )
    return (
        contextual,
        False,
        ctx_dropped,
        ctx_seen,
        ctx_filtered,
        ctx_rejected_envs,
        ctx_active_envs,
        ctx_has_default,
        ctx_dropped_defaults,
        ctx_dropped_envs,
    )


def _branch_rules_with_meta(
    child_id: str,
    forms: dict[str, tuple[str, ...]],
    gold: dict[str, tuple[str, ...]],
    gold_alternatives: dict[str, tuple[tuple[str, ...], ...]],
    oracle: str,
    *,
    cycle_breaking: Literal["drop", "greedy"] = CYCLE_BREAKING_DROP,
    cv_rule_filter: Literal["none", "majority_min3", "ge2hit"] = "none",
    etymon_ids: Mapping[str, str] | None = None,
) -> tuple[
    list[ReconstructionRule],
    bool,
    tuple[str, ...],
    set[str],
    set[str],
    dict[str, tuple[Environment, ...]],
    dict[str, tuple[Environment, ...]],
    dict[str, bool],
]:
    (
        rules,
        fell_back,
        dropped,
        seen_sources,
        filtered_sources,
        rejected_envs,
        active_envs,
        has_default,
        _,
        _,
    ) = _branch_rules_full(
        child_id,
        forms,
        gold,
        gold_alternatives,
        oracle,
        cycle_breaking=cycle_breaking,
        cv_rule_filter=cv_rule_filter,
        etymon_ids=etymon_ids,
    )
    return (
        rules,
        fell_back,
        dropped,
        seen_sources,
        filtered_sources,
        rejected_envs,
        active_envs,
        has_default,
    )


def branch_rules(
    child_id: str,
    forms: dict[str, tuple[str, ...]],
    gold: dict[str, tuple[str, ...]],
    gold_alternatives: dict[str, tuple[tuple[str, ...], ...]],
    oracle: str,
    *,
    cycle_breaking: Literal["drop", "greedy"] = CYCLE_BREAKING_DROP,
    cv_rule_filter: Literal["none", "majority_min3", "ge2hit"] = "none",
    etymon_ids: Mapping[str, str] | None = None,
) -> tuple[list[ReconstructionRule], bool]:
    """This branch's cascade, and whether the contextual builder fell back.

    The contextual oracle is >= the context-free one per branch *by
    construction* and not by argument: where its extra rules would score fewer
    exact forms on this branch, the context-free cascade is used instead. A
    measure that claimed to be a superset and was not would be worse than no
    measure.
    """
    rules, fell_back, _, _, _, _, _, _ = _branch_rules_with_meta(
        child_id,
        forms,
        gold,
        gold_alternatives,
        oracle,
        cycle_breaking=cycle_breaking,
        cv_rule_filter=cv_rule_filter,
        etymon_ids=etymon_ids,
    )
    return rules, fell_back


# --- the assembly oracle -------------------------------------------------
#
# The same question the two above ask -- "what would a flawless hypothesis
# manager score?" -- put to the architecture `docs/proto_inventory_design.md`
# proposes. There the committed object is not a per-branch cascade but one
# proto-phoneme per correspondence set at a node, and the parent form is
# assembled from the children's aligned columns rather than selected from a
# beam of whole strings. So the oracle changes shape and the question does not,
# which is exactly what §9.3 asks for.
#
# **Two things the oracle is deliberately not given**, because both are
# per-concept claims and an inventory is a general one:
#
#   restorations       -- a gold segment no column produced. Polynesian `1028`
#                         YAWN wants a `w` no daughter shows anywhere, and a
#                         `restorations` entry could hand it over. Granting them
#                         would measure the gold strings, not the inventory, and
#                         §7.4 records `1028` and `778` as concepts the ceiling
#                         cannot promise. They stay unpromised.
#   residue dispositions -- the same objection, one column at a time.
#
# What it *is* given is the two general claims the schema carries: one value per
# set, and a residue policy. The policy is chosen per node the way
# `branch_rules` chooses per branch -- by running both and keeping whichever
# scores more exact forms -- because "what happens to material my inventory does
# not explain" is a claim about the node, not about a concept.

def column_targets(
    options: Sequence[frozenset[str]], gold: tuple[str, ...]
) -> tuple[int, tuple[str | None, ...]]:
    """Which gold segment each column should emit, and what the choice cost.

    A column emits one proto-phoneme or nothing, left to right, and the
    concatenation is the parent form -- so reaching a gold form is an assignment
    problem over the columns rather than a search over strings. This returns the
    cheapest assignment, under the same cost model
    `tools/assembly_ceiling.py::assemble` uses, because the two instruments
    should disagree about the architecture and not about arithmetic:

        0  a column emitting a segment its own reflexes attest, and a column
           emitting nothing. Both are what a correspondence ordinarily does.
        1  a column emitting a segment none of its reflexes attests. Legal --
           `*w` in Polynesian `1028` YAWN is why `proto_segment` is not
           restricted to `reflexes` -- and priced so the oracle reaches for it
           only where nothing attested will do.
        1  a gold segment no column covers. Only a `restorations` entry produces
           one and the oracle commits none, so this records a miss rather than
           taking a transition.

    **Pricing the unattested emission at 1 rather than at "cheaper than a miss"
    is the whole of it.** Charged less, the DP will scatter a short gold form
    across whichever columns come first -- on Polynesian `1237` WHERE it put
    `f e a` into the three columns of Tongan's `ʔ i +` prefix, at three
    unattested emissions, rather than leave one gold segment uncovered. Every
    column then votes for a phoneme it has no relation to, and the inventory
    built from those votes is noise wearing the shape of a measurement.

    Ties go first to the assignment that emits more -- a node that cannot reach
    gold still hands its material to the node above, and discarded material
    cannot be recovered there -- and then to the one whose emitting columns are
    furthest left, which is arbitrary and is the last resort for that reason.
    """
    width, length = len(options), len(gold)
    ceiling = (length + 1, 0, 0)
    best = [[ceiling] * (length + 1) for _ in range(width + 1)]
    back: list[list[tuple[int, int, str | None] | None]] = [
        [None] * (length + 1) for _ in range(width + 1)
    ]
    best[0][0] = (0, 0, 0)

    def offer(row, column, score, origin):
        if score < best[row][column]:
            best[row][column] = score
            back[row][column] = origin

    for index in range(width + 1):
        for consumed in range(length + 1):
            cost, emitted, tie = best[index][consumed]
            if (cost, emitted, tie) >= ceiling:
                continue
            if index < width:
                # Emit nothing from this column.
                offer(
                    index + 1, consumed, (cost, emitted, tie), (index, consumed, None)
                )
                if consumed < length:
                    wanted = gold[consumed]
                    if wanted not in BOUNDARIES or wanted in options[index]:
                        penalty = 0 if wanted in options[index] else 1
                        offer(
                            index + 1,
                            consumed + 1,
                            (cost + penalty, emitted - 1, tie + index),
                            (index, consumed, wanted),
                        )
            if consumed < length:
                # A gold segment no column produced.
                offer(
                    index,
                    consumed + 1,
                    (cost + 1, emitted, tie),
                    (index, consumed, ""),
                )

    assignment: list[str | None] = [None] * width
    position = (width, length)
    while position != (0, 0):
        origin = back[position[0]][position[1]]
        if origin is None:
            break
        previous_index, previous_consumed, token = origin
        if token and previous_index < position[0]:
            assignment[previous_index] = token
        position = (previous_index, previous_consumed)
    return best[width][length][0], tuple(assignment)


def _live_columns(
    rows: Sequence[Sequence[str | None]],
) -> list[tuple[int, tuple[str | None, ...]]]:
    """The columns assembly will resolve, each with its index in the alignment.

    An all-gap column is skipped, because `assembler.resolve_columns` skips it
    and no correspondence set can name it -- but its *index* still matters,
    because `alignment/environments.py` walks the alignment by absolute index.
    Building the inventory over a different set of columns from the one assembly
    resolves is the defect §12.3 and §12.5 each found once; it is not worth
    finding a third time.
    """
    width = max((len(row) for row in rows), default=0)
    live = []
    for index in range(width):
        reflexes = tuple(
            row[index] if index < len(row) else None for row in rows
        )
        if any(segment is not None for segment in reflexes):
            live.append((index, reflexes))
    return live


@dataclass(frozen=True)
class ColumnEvidence:
    """One concept's alignment at a node, and what gold wants in each column."""

    rows: tuple[tuple[str | None, ...], ...]
    live: tuple[tuple[int, tuple[str | None, ...]], ...]
    wanted: tuple[str | None, ...]
    scored: bool
    """Whether this concept carries gold. An unscored concept still shows its
    columns -- they count toward support -- and votes for nothing."""


def column_evidence(
    child_node_ids: Sequence[str],
    forms_by_child: dict[str, dict[str, tuple[str, ...]]],
    gold_alternatives: dict[str, tuple[tuple[str, ...], ...]],
    assembler: ProtoInventoryAssembler,
) -> tuple[ColumnEvidence, ...]:
    """Align this node's children once, and price every column against gold.

    The alignment comes from `assembler.align_candidate_tuple`, not from a
    second aligner written here, so the columns voted on are the columns
    assembly resolves.
    """
    plan = build_plan(child_node_ids, (), residue_policy=ResiduePolicy.DROP)
    cache: dict[tuple, tuple[tuple[str | None, ...], ...]] = {}
    concept_ids = sorted(
        {
            concept_id
            for child_id in child_node_ids
            for concept_id in forms_by_child.get(child_id, {})
        }
    )
    evidence: list[ColumnEvidence] = []
    for concept_id in concept_ids:
        segments_by_child = {
            child_id: forms_by_child[child_id][concept_id]
            for child_id in child_node_ids
            if concept_id in forms_by_child.get(child_id, {})
        }
        if not segments_by_child:
            continue
        rows = assembler.align_candidate_tuple(
            concept_id, segments_by_child, plan, cache
        )
        live = tuple(_live_columns(rows))
        targets = gold_alternatives.get(concept_id)
        if targets is None:
            evidence.append(
                ColumnEvidence(
                    rows=tuple(rows),
                    live=live,
                    wanted=(None,) * len(live),
                    scored=False,
                )
            )
            continue
        options = [
            frozenset(segment for segment in reflexes if segment is not None)
            for _, reflexes in live
        ]
        _, assignment = min(
            (column_targets(options, target) for target in targets),
            key=lambda item: item[0],
        )
        evidence.append(
            ColumnEvidence(
                rows=tuple(rows), live=live, wanted=assignment, scored=True
            )
        )
    return tuple(evidence)


def _pick(tally: collections.Counter) -> str | None:
    """The set's value: most columns first, then a segment over a deletion.

    A deletion is the stronger claim and a tie is no evidence for it. Ties after
    that go lexicographic, which is arbitrary and is the last resort for that
    reason.
    """
    return sorted(
        tally.items(), key=lambda item: (-item[1], item[0] is None, item[0] or "")
    )[0][0]


def unconditioned_values(
    evidence: Sequence[ColumnEvidence],
) -> tuple[dict[tuple[str | None, ...], str | None], collections.Counter]:
    """One proto-phoneme per correspondence set, and how many columns show it.

    The per-set analogue of `oracle_map`, and single-valued for the same reason:
    a commitment carries one value per (set, conditioning) pair, so the best an
    unconditioned inventory can do is the value that reaches gold in the most
    columns showing that set.
    """
    votes: dict[tuple[str | None, ...], collections.Counter] = (
        collections.defaultdict(collections.Counter)
    )
    support: collections.Counter = collections.Counter()
    for item in evidence:
        for _, reflexes in item.live:
            support[reflexes] += 1
        if not item.scored:
            continue
        for (_, reflexes), value in zip(item.live, item.wanted, strict=True):
            votes[reflexes][value] += 1
    return {
        reflexes: _pick(tally) for reflexes, tally in votes.items()
    }, support


def _readings_under(
    item: ColumnEvidence, values: dict[tuple[str | None, ...], str | None]
) -> tuple:
    """This concept's alignment read in proto terms, under an unconditioned map.

    The assembler's pass 1, computed by the assembler's own code: a column reads
    as the single segment its set contributes, or as nothing where the set
    contributes nothing. It is deliberately *optimistic* about columns that end
    up conditioned -- the assembler reads those as undecided in pass 2, so an
    environment this oracle selects on the strength of a conditioned neighbour
    may not fire. That costs the oracle accuracy and cannot cost it correctness,
    which is the right way round for a bound.
    """
    decided: dict[int, object] = {
        index: frozenset() for index in range(len(item.rows[0]) if item.rows else 0)
    }
    width = max((len(row) for row in item.rows), default=0)
    decided = {index: frozenset() for index in range(width)}
    for index, reflexes in item.live:
        value = values.get(reflexes)
        decided[index] = frozenset() if value is None else frozenset({value})
    return readings_from(item.rows, decided)


def _environment_parts(environment: RuleEnvironment) -> int:
    return sum(
        (
            environment.left is not None,
            environment.right is not None,
            environment.word_initial,
            environment.word_final,
        )
    )


def _candidate_environments(
    observations: Sequence[tuple[tuple, int, str | None]],
) -> list[RuleEnvironment]:
    """The bounded space this oracle searches: what a `conditioning` can spell.

    The same shape `candidate_environments` searches for rules -- word edges, a
    single left token, a single right token, and the four two-part combinations
    -- read in *proto* terms through `alignment/environments.py`, because that
    is what the assembler evaluates a conditioning against.
    """
    lefts: set[str] = set()
    rights: set[str] = set()
    for readings, index, _ in observations:
        left, right = context_tokens(readings, index)
        lefts |= {token for token in left if token != WORD_EDGE_TOKEN}
        rights |= {token for token in right if token != WORD_EDGE_TOKEN}
    def expression(token: str) -> SegmentExpression:
        return SegmentExpression(tokens=(token,))
    return [
        RuleEnvironment(word_initial=True),
        RuleEnvironment(word_final=True),
        *(RuleEnvironment(left=expression(token)) for token in sorted(lefts)),
        *(RuleEnvironment(right=expression(token)) for token in sorted(rights)),
        RuleEnvironment(word_initial=True, word_final=True),
        *(
            RuleEnvironment(word_initial=True, right=expression(token))
            for token in sorted(rights)
        ),
        *(
            RuleEnvironment(left=expression(token), word_final=True)
            for token in sorted(lefts)
        ),
        *(
            RuleEnvironment(left=expression(left), right=expression(right))
            for left in sorted(lefts)
            for right in sorted(rights)
        ),
    ]


def conditioned_values(
    evidence: Sequence[ColumnEvidence],
    values: dict[tuple[str | None, ...], str | None],
) -> dict[tuple[str | None, ...], list[tuple[str | None, RuleEnvironment]]]:
    """Conditioned splits of the sets whose columns do not all want one value.

    The per-set analogue of `conditioned_rules`, and pure in the same sense: an
    environment is usable only when every column it matches wants the same
    value. A mixed environment would be a commitment that is wrong somewhere it
    fires, and the point of an oracle is to be right wherever it can be.
    """
    observations: dict[
        tuple[str | None, ...], list[tuple[tuple, int, str | None]]
    ] = collections.defaultdict(list)
    for item in evidence:
        if not item.scored:
            continue
        readings = _readings_under(item, values)
        for (index, reflexes), value in zip(item.live, item.wanted, strict=True):
            observations[reflexes].append((readings, index, value))

    splits: dict[
        tuple[str | None, ...], list[tuple[str | None, RuleEnvironment]]
    ] = {}
    for reflexes, seen in observations.items():
        default = values.get(reflexes)
        exceptions = [item for item in seen if item[2] != default]
        if not exceptions:
            continue
        usable: list[tuple[int, int, str, str | None, RuleEnvironment]] = []
        for environment in _candidate_environments(seen):
            matched = [
                item
                for item in seen
                if environment_matches(environment, item[0], item[1]) is True
            ]
            if not matched:
                continue
            wanted = {item[2] for item in matched}
            if len(wanted) != 1:
                continue
            target = wanted.pop()
            if target == default:
                continue
            usable.append(
                (
                    -len(matched),
                    -_environment_parts(environment),
                    environment.model_dump_json(),
                    target,
                    environment,
                )
            )
        selected: list[tuple[str | None, RuleEnvironment]] = []
        covered: set[int] = set()
        outstanding = {id(item) for item in exceptions}
        for _, _, _, target, environment in sorted(usable, key=lambda x: x[:3]):
            matched = {
                id(item)
                for item in exceptions
                if environment_matches(environment, item[0], item[1]) is True
            }
            if not matched - covered:
                continue
            selected.append((target, environment))
            covered |= matched
            if covered >= outstanding:
                break
        if selected:
            splits[reflexes] = selected
    return splits


def build_commitments(
    child_node_ids: Sequence[str],
    values: dict[tuple[str | None, ...], str | None],
    support: collections.Counter,
    splits: dict[tuple[str | None, ...], list[tuple[str | None, RuleEnvironment]]],
) -> tuple[CorrespondenceCommitment, ...]:
    """Turn a voted map, and optionally its splits, into a committed inventory.

    A set with splits commits them *and* its unconditioned value: the assembler
    defers such a column to pass 2, resolves it against the conditioned
    commitments, and falls back to the unconditioned one where none is
    satisfied. That is the elsewhere-condition, and it is why the two are
    committed together rather than the default being dropped.
    """
    commitments = []
    for reflexes in sorted(
        support, key=lambda item: tuple("" if x is None else x for x in item)
    ):
        if reflexes not in values:
            # A set seen only in concepts this node carries no gold for. Nothing
            # checked it, so nothing commits it, and residue policy decides it.
            continue
        set_id = derive_set_id(
            reflexes,
            child_node_ids,
            segmentation_overlay_id=None,
            alignment_overlay_id=None,
        )
        for target, environment in splits.get(reflexes, ()):
            if target in BOUNDARIES:
                continue
            commitments.append(
                CorrespondenceCommitment(
                    set_id=set_id,
                    reflexes=reflexes,
                    proto_segment=target,
                    conditioning=environment,
                    support=support[reflexes],
                    confidence=1.0,
                    rationale="oracle: a pure environment over this node's gold",
                    directionality_rationale=(
                        "oracle: computed from withheld gold, not a linguistic "
                        "claim"
                    ),
                )
            )
        default_value = values[reflexes]
        if default_value in BOUNDARIES:
            continue
        commitments.append(
            CorrespondenceCommitment(
                set_id=set_id,
                reflexes=reflexes,
                proto_segment=default_value,
                support=support[reflexes],
                confidence=1.0,
                rationale=(
                    "oracle: the value reaching gold in the most columns "
                    "showing this set"
                ),
                directionality_rationale=(
                    "oracle: computed from withheld gold, not a linguistic claim"
                ),
            )
        )
    return tuple(commitments)


def _oracle_inventory(
    node_id: str,
    child_node_ids: Sequence[str],
    commitments: tuple[CorrespondenceCommitment, ...],
    residue_policy: ResiduePolicy,
    residue_witness_child_id: str | None,
    *,
    column_bindings: tuple[ColumnBinding, ...] = (),
    evidence_revision: str | None = None,
    evidence_contract_version: Literal["legacy", "units-v2"] = "legacy",
) -> CommittedProtoInventory:
    return CommittedProtoInventory(
        request=CommitProtoInventoryArgs(
            node_id=node_id,
            child_node_ids=tuple(child_node_ids),
            commitments=commitments,
            residue_policy=residue_policy,
            residue_witness_child_id=residue_witness_child_id,
            summary=(
                "oracle inventory: one value per correspondence set, voted "
                "against the withheld gold"
            ),
        ),
        column_bindings=column_bindings,
        evidence_revision=evidence_revision,
        evidence_contract_version=evidence_contract_version,
    )


def _column_bindings_from_alignment_map(
    alignment_map,
    child_node_ids: Sequence[str],
) -> tuple[ColumnBinding, ...]:
    """Derive ``ColumnBinding`` entries matching ``inventory_evidence.column_bindings``."""
    index_by_child = {child_id: idx for idx, child_id in enumerate(child_node_ids)}
    width = len(child_node_ids)
    col_tuple = tuple(child_node_ids)
    id_map = (
        unit_set_id_map(alignment_map, col_tuple)
        if alignment_map.evidence_revision is not None
        else {}
    )
    bindings: dict[str, ColumnBinding] = {}
    for alignment in alignment_map.alignments:
        col_count = max(
            (len(m.aligned_segments) for m in alignment.members), default=0
        )
        rows = [(None,) * col_count for _ in range(width)]
        for member in alignment.members:
            if not member.is_anchor and member.variety_id in index_by_child:
                rows[index_by_child[member.variety_id]] = member.aligned_segments
        for col_idx, col in enumerate(alignment.evidence_columns):
            reflexes = tuple(
                row[col_idx] if col_idx < len(row) else None for row in rows
            )
            sid = id_map.get((reflexes, col.scope_id))
            if sid is None:
                sid = unit_set_id(
                    reflexes,
                    col.scope_id,
                    col_tuple,
                    alignment_map.evidence_revision,
                )
            bindings[col.column_id] = ColumnBinding(
                column_id=col.column_id,
                set_id=sid,
                reflexes=reflexes,
            )
    return tuple(bindings.values())


@dataclass(frozen=True)
class _UnitsColumnEvidence:
    """One units-v2 alignment reading at a node, keyed by column `set_id`."""

    rows: tuple[tuple[str | None, ...], ...]
    live: tuple[tuple[int, str, tuple[str | None, ...]], ...]
    wanted: tuple[str | None, ...]
    scored: bool


def _pick_gold_free_witness_child(
    child_node_ids: Sequence[str],
    child_beams: tuple,
) -> str:
    """Choose a deterministic residue witness strictly from child beam coverage (zero gold)."""
    counts = {beam.node_id: len(beam.distributions) for beam in child_beams}
    return max(
        child_node_ids,
        key=lambda cid: (counts.get(cid, 0), -list(child_node_ids).index(cid)),
    )


def _units_v2_column_evidence(
    child_node_ids: Sequence[str],
    child_beams: tuple,
    alignment_map,
    bindings_by_col_id: Mapping[str, ColumnBinding],
    gold_alternatives: dict[str, tuple[tuple[str, ...], ...]],
) -> tuple[_UnitsColumnEvidence, ...]:
    """Align and price units-v2 columns per component against `gold_alternatives`."""
    index_by_child = {child_id: idx for idx, child_id in enumerate(child_node_ids)}
    width = len(child_node_ids)
    top1_ids_by_child: dict[str, dict[str, str]] = {
        beam.node_id: {
            dist.concept_id: dist.candidates[0].candidate_id
            for dist in beam.distributions
            if dist.candidates
        }
        for beam in child_beams
    }

    # Prefer top-1 candidate alignments per concept while ensuring every
    # concept/component in alignment_map has at least one reading.
    by_concept: dict[str, list[Any]] = collections.defaultdict(list)
    for aln in alignment_map.alignments:
        by_concept[aln.concept_id].append(aln)

    selected_alignments: list[Any] = []
    for concept_id in sorted(by_concept):
        alns = by_concept[concept_id]
        top1_alns = [
            aln
            for aln in alns
            if all(
                member.is_anchor
                or member.form_id
                == top1_ids_by_child.get(member.variety_id, {}).get(concept_id)
                for member in aln.members
            )
        ]
        selected_alignments.extend(top1_alns if top1_alns else alns)

    evidence: list[_UnitsColumnEvidence] = []
    for aln in selected_alignments:
        col_count = max(
            (len(m.aligned_segments) for m in aln.members), default=0
        )
        rows_list = [(None,) * col_count for _ in range(width)]
        for member in aln.members:
            if not member.is_anchor and member.variety_id in index_by_child:
                rows_list[index_by_child[member.variety_id]] = member.aligned_segments
        rows = tuple(rows_list)
        live_entries: list[tuple[int, str, tuple[str | None, ...]]] = []
        for col_idx, ecol in enumerate(aln.evidence_columns):
            reflexes = tuple(
                row[col_idx] if col_idx < len(row) else None for row in rows
            )
            if not any(seg is not None for seg in reflexes):
                continue
            binding = bindings_by_col_id.get(ecol.column_id)
            if binding is None:
                continue
            live_entries.append((col_idx, binding.set_id, reflexes))
        live = tuple(live_entries)
        targets = gold_alternatives.get(aln.concept_id)
        if targets is None:
            evidence.append(
                _UnitsColumnEvidence(
                    rows=rows, live=live, wanted=(None,) * len(live), scored=False
                )
            )
            continue
        options = [
            frozenset(seg for seg in reflexes if seg is not None)
            for _, _, reflexes in live
        ]
        _, assignment = min(
            (column_targets(options, target) for target in targets),
            key=lambda item: item[0],
        )
        evidence.append(
            _UnitsColumnEvidence(
                rows=rows, live=live, wanted=assignment, scored=True
            )
        )
    return tuple(evidence)


def _units_v2_unconditioned_values(
    evidence: Sequence[_UnitsColumnEvidence],
) -> tuple[
    dict[str, str | None],
    collections.Counter,
    dict[str, tuple[str | None, ...]],
]:
    votes: dict[str, collections.Counter] = collections.defaultdict(
        collections.Counter
    )
    support: collections.Counter = collections.Counter()
    reflexes_by_set: dict[str, tuple[str | None, ...]] = {}
    for item in evidence:
        for _, set_id, reflexes in item.live:
            support[set_id] += 1
            reflexes_by_set.setdefault(set_id, reflexes)
        if not item.scored:
            continue
        for (_, set_id, _), value in zip(item.live, item.wanted, strict=True):
            votes[set_id][value] += 1
    return (
        {set_id: _pick(tally) for set_id, tally in votes.items()},
        support,
        reflexes_by_set,
    )


def _units_v2_conditioned_values(
    evidence: Sequence[_UnitsColumnEvidence],
    values: dict[str, str | None],
) -> dict[str, list[tuple[str | None, RuleEnvironment]]]:
    observations: dict[
        str, list[tuple[tuple, int, str | None]]
    ] = collections.defaultdict(list)
    for item in evidence:
        if not item.scored:
            continue
        width = max((len(row) for row in item.rows), default=0)
        decided: dict[int, object] = {idx: frozenset() for idx in range(width)}
        for col_idx, set_id, _ in item.live:
            val = values.get(set_id)
            decided[col_idx] = frozenset() if val is None else frozenset({val})
        readings = readings_from(item.rows, decided)
        for (col_idx, set_id, _), value in zip(item.live, item.wanted, strict=True):
            observations[set_id].append((readings, col_idx, value))

    splits: dict[str, list[tuple[str | None, RuleEnvironment]]] = {}
    for set_id, seen in observations.items():
        default = values.get(set_id)
        exceptions = [item for item in seen if item[2] != default]
        if not exceptions:
            continue
        usable: list[tuple[int, int, str, str | None, RuleEnvironment]] = []
        for environment in _candidate_environments(seen):
            matched = [
                item
                for item in seen
                if environment_matches(environment, item[0], item[1]) is True
            ]
            if not matched:
                continue
            wanted = {item[2] for item in matched}
            if len(wanted) != 1:
                continue
            target = wanted.pop()
            if target == default:
                continue
            usable.append(
                (
                    -len(matched),
                    -_environment_parts(environment),
                    environment.model_dump_json(),
                    target,
                    environment,
                )
            )
        selected: list[tuple[str | None, RuleEnvironment]] = []
        covered: set[int] = set()
        outstanding = {id(item) for item in exceptions}
        for _, _, _, target, environment in sorted(usable, key=lambda x: x[:3]):
            matched = {
                id(item)
                for item in exceptions
                if environment_matches(environment, item[0], item[1]) is True
            }
            if not matched - covered:
                continue
            selected.append((target, environment))
            covered |= matched
            if covered >= outstanding:
                break
        if selected:
            splits[set_id] = selected
    return splits


def _build_units_v2_commitments(
    values: dict[str, str | None],
    support: collections.Counter,
    reflexes_by_set: Mapping[str, tuple[str | None, ...]],
    splits: Mapping[str, list[tuple[str | None, RuleEnvironment]]],
    *,
    gold_free: bool = False,
) -> tuple[CorrespondenceCommitment, ...]:
    commitments: list[CorrespondenceCommitment] = []
    for set_id in sorted(support):
        if set_id not in values:
            continue
        reflexes = reflexes_by_set[set_id]
        for target, environment in splits.get(set_id, ()):
            if target in BOUNDARIES:
                continue
            commitments.append(
                CorrespondenceCommitment(
                    set_id=set_id,
                    reflexes=reflexes,
                    proto_segment=target,
                    conditioning=environment,
                    support=support[set_id],
                    confidence=1.0,
                    rationale="oracle (units-v2): a pure environment over this node's gold",
                    directionality_rationale=(
                        "oracle: computed from withheld gold, not a linguistic claim"
                    ),
                )
            )
        default_value = values[set_id]
        if default_value in BOUNDARIES:
            continue
        commitments.append(
            CorrespondenceCommitment(
                set_id=set_id,
                reflexes=reflexes,
                proto_segment=default_value,
                support=support[set_id],
                confidence=1.0,
                rationale=(
                    "strict-internal gold-free unanimous consensus across daughters"
                    if gold_free
                    else "oracle (units-v2): the value reaching gold in the most columns showing this set"
                ),
                directionality_rationale=(
                    "strict-internal gold-free consensus (unanimous daughter retention)"
                    if gold_free
                    else "oracle: computed from withheld gold, not a linguistic claim"
                ),
            )
        )
    return tuple(commitments)


def assembly_step_units_v2(
    parent_node_id: str,
    child_node_ids: Sequence[str],
    child_beams: tuple,
    gold_alternatives: dict[str, tuple[tuple[str, ...], ...]] | None,
    assembler: ProtoInventoryAssembler,
):
    """Assemble one node via ``units-v2`` partial-cognacy alignments.

    When ``gold_alternatives`` is ``None`` (``--strict-internal`` on an
    unattested internal node), builds a strictly gold-free unanimous consensus
    inventory + deterministic witness retention so no root gold leaks downward.
    """
    child_lexicons = tuple(beam_to_lexicon(beam) for beam in child_beams)
    alignment_map, _work = evidence_map(child_lexicons, assembler.aligner)
    bindings = _column_bindings_from_alignment_map(alignment_map, child_node_ids)
    bindings_by_col_id = {b.column_id: b for b in bindings}

    if gold_alternatives is None:
        evidence = _units_v2_column_evidence(
            child_node_ids, child_beams, alignment_map, bindings_by_col_id, {}
        )
        support: collections.Counter = collections.Counter()
        reflexes_by_set: dict[str, tuple[str | None, ...]] = {}
        unanimous_values: dict[str, str | None] = {}
        for item in evidence:
            for _, set_id, reflexes in item.live:
                support[set_id] += 1
                reflexes_by_set.setdefault(set_id, reflexes)
        for set_id, reflexes in reflexes_by_set.items():
            non_null = [r for r in reflexes if r is not None and r not in BOUNDARIES]
            if len(non_null) >= 2 and len(set(non_null)) == 1:
                unanimous_values[set_id] = non_null[0]
        commitments = _build_units_v2_commitments(
            unanimous_values, support, reflexes_by_set, {}, gold_free=True
        )
        witness = _pick_gold_free_witness_child(child_node_ids, child_beams)
        inventory = _oracle_inventory(
            parent_node_id,
            child_node_ids,
            commitments,
            ResiduePolicy.RETAIN_FROM_WITNESS,
            witness,
            column_bindings=bindings,
            evidence_revision=alignment_map.evidence_revision,
            evidence_contract_version="units-v2",
        )
        step = assembler.reconstruct(
            parent_node_id, child_beams, inventory=inventory
        )
        return step, inventory, f"gold_free_consensus/retain_from_witness[{witness}]"

    evidence = _units_v2_column_evidence(
        child_node_ids,
        child_beams,
        alignment_map,
        bindings_by_col_id,
        gold_alternatives,
    )
    values, support, reflexes_by_set = _units_v2_unconditioned_values(evidence)
    splits = _units_v2_conditioned_values(evidence, values)
    shapes = [
        (
            "unconditioned",
            _build_units_v2_commitments(values, support, reflexes_by_set, {}),
        ),
    ]
    if splits:
        shapes.append(
            (
                "conditioned",
                _build_units_v2_commitments(
                    values, support, reflexes_by_set, splits
                ),
            )
        )
    residues: list[tuple[ResiduePolicy, str | None]] = [
        (ResiduePolicy.RETAIN_FROM_WITNESS, child_id) for child_id in child_node_ids
    ] + [(ResiduePolicy.DROP, None)]

    best = None
    for shape, commitments in shapes:
        for policy, witness in residues:
            inventory = _oracle_inventory(
                parent_node_id,
                child_node_ids,
                commitments,
                policy,
                witness,
                column_bindings=bindings,
                evidence_revision=alignment_map.evidence_revision,
                evidence_contract_version="units-v2",
            )
            step = assembler.reconstruct(
                parent_node_id, child_beams, inventory=inventory
            )
            scored = _score_against_gold(step, gold_alternatives)
            if best is None or scored > best[0]:
                label = policy.value + (
                    f"[{witness}]" if witness is not None else ""
                )
                best = (scored, step, inventory, f"{shape}/{label}")
    _, step, inventory, label = best
    return step, inventory, label


def assembly_step_gold_free_legacy(
    parent_node_id: str,
    child_node_ids: Sequence[str],
    child_beams: tuple,
    forms_by_child: dict[str, dict[str, tuple[str, ...]]],
    assembler: ProtoInventoryAssembler,
):
    """Legacy whole-string gold-free assembly for unattested internal nodes under ``--strict-internal``."""
    evidence = column_evidence(child_node_ids, forms_by_child, {}, assembler)
    support: collections.Counter = collections.Counter()
    unanimous_values: dict[tuple[str | None, ...], str | None] = {}
    for item in evidence:
        for _, reflexes in item.live:
            support[reflexes] += 1
    for reflexes in support:
        non_null = [r for r in reflexes if r is not None and r not in BOUNDARIES]
        if len(non_null) >= 2 and len(set(non_null)) == 1:
            unanimous_values[reflexes] = non_null[0]
    commitments = build_commitments(child_node_ids, unanimous_values, support, {})
    witness = _pick_gold_free_witness_child(child_node_ids, child_beams)
    inventory = _oracle_inventory(
        parent_node_id,
        child_node_ids,
        commitments,
        ResiduePolicy.RETAIN_FROM_WITNESS,
        witness,
    )
    step = assembler.reconstruct(parent_node_id, child_beams, inventory=inventory)
    return step, inventory, f"gold_free_consensus/retain_from_witness[{witness}]"


def _score_against_gold(
    step, gold_alternatives: dict[str, tuple[tuple[str, ...], ...]]
) -> tuple[int, float]:
    """How close this node's reported forms are to the gold it is aimed at.

    Exact hits first, then negative total edit distance. The graded half is not
    decoration: at an internal node the oracle is aimed at the *root's* gold,
    which almost nothing there matches exactly, so an exact-only criterion is
    nearly flat and picks among the general claims by accident. The distance
    still separates them, and separating them is the whole point of choosing.
    """
    exact = 0
    distance = 0.0
    for distribution in step.output_beam.distributions:
        targets = gold_alternatives.get(distribution.concept_id)
        if not targets:
            continue
        segments = distribution.candidates[0].segments
        if segments in targets:
            exact += 1
        distance += compare_to_nearest(segments, targets).normalized_edit_distance
    return exact, -distance


def assembly_step(
    parent_node_id: str,
    child_node_ids: Sequence[str],
    child_beams: tuple,
    forms_by_child: dict[str, dict[str, tuple[str, ...]]],
    gold_alternatives: dict[str, tuple[tuple[str, ...], ...]],
    assembler: ProtoInventoryAssembler,
):
    """Assemble one node under its best oracle inventory.

    Returns the step, the inventory that produced it, and a label naming the two
    choices that were searched rather than derived.

    **Both choices are settled by running them, not by arguing them**, which is
    what `branch_rules` does per branch and for the same reason: a measure that
    claimed to bound the architecture while leaving one of its general claims
    unset would bound something else.

      conditioning   an inventory whose sets carry pure `conditioning`
                     environments is the analogue of `--oracle contextual`, and
                     like it is >= the unconditioned one by *measurement*. It
                     can lose: the assembler reads a conditioned column as
                     undecided in pass 2, so a split selected against an
                     optimistic neighbour may simply not fire, and where the
                     splits cost more than they buy the unconditioned inventory
                     is used.
      residue policy what happens to a column no committed set explains. A
                     policy is a claim about the node, so the oracle is entitled
                     to it; a `residue_disposition` is a claim about one column
                     of one concept, so it is not. See `column_evidence`.
    """
    evidence = column_evidence(
        child_node_ids, forms_by_child, gold_alternatives, assembler
    )
    values, support = unconditioned_values(evidence)
    splits = conditioned_values(evidence, values)
    shapes = [
        ("unconditioned", build_commitments(child_node_ids, values, support, {})),
    ]
    if splits:
        shapes.append(
            ("conditioned", build_commitments(child_node_ids, values, support, splits))
        )
    residues: list[tuple[ResiduePolicy, str | None]] = [
        (ResiduePolicy.RETAIN_FROM_WITNESS, child_id) for child_id in child_node_ids
    ] + [(ResiduePolicy.DROP, None)]

    best = None
    for shape, commitments in shapes:
        for policy, witness in residues:
            inventory = _oracle_inventory(
                parent_node_id, child_node_ids, commitments, policy, witness
            )
            step = assembler.reconstruct(
                parent_node_id, child_beams, inventory=inventory
            )
            scored = _score_against_gold(step, gold_alternatives)
            if best is None or scored > best[0]:
                label = policy.value + (
                    f"[{witness}]" if witness is not None else ""
                )
                best = (scored, step, inventory, f"{shape}/{label}")
    _, step, inventory, label = best
    return step, inventory, label



@dataclass(frozen=True)
class OracleMeasurement:
    """What a flawless hypothesis manager would score under this architecture.

    Exact counts and graded distances side by side. The graded numbers matter
    for the same reason they matter for a live run: a top-1 miss that is one
    segment away and a top-1 miss that is unrelated are different failures, and
    the exact counters cannot tell them apart.
    """

    root_node_id: str
    gold_node_id: str
    oracle: str
    beam_width: int
    evaluated: int
    top_exact: int
    beam_exact: int
    mean_top_normalized_edit_distance: float
    mean_beam_best_normalized_edit_distance: float
    mean_top_bcubed_f1: float
    rules_written: int = 0
    branches: int = 0
    fallback_branches: int = 0
    # Assembly-only, and None under the two branch-cascade oracles rather than
    # zero: an inventory counter of 0 and an inventory counter that does not
    # apply are different readings, and a JSON consumer must be able to tell
    # them apart.
    commitments_written: int | None = None
    residue_policy_choices: tuple[str, ...] = ()
    mean_unaccounted_column_rate: float | None = None
    mean_cross_branch_assembly_rate: float | None = None
    nodes_with_cross_branch_assembly: int | None = None
    misses: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = field(
        default=()
    )
    # The concepts the top-1 form got exactly right. `top_exact` is their count;
    # the identities are what `selection_reachable` has to be intersected with,
    # because an oracle can match the selection bar's count while getting a
    # different set of concepts right.
    top_exact_concept_ids: tuple[str, ...] = ()
    cycle_breaking: str = CYCLE_BREAKING_DROP
    oracle_ceiling_version: str = ORACLE_CEILING_VERSION_V1
    dropped_cycle_sources_count: int = 0
    dropped_cycle_sources_by_branch: tuple[tuple[str, tuple[str, ...]], ...] = ()
    units_v2: bool = False
    strict_internal: bool = False
    strict_internal_unattested_nodes: tuple[str, ...] = ()

    @property
    def evidence_contract(self) -> str:
        return "units-v2" if self.units_v2 else "legacy_whole_string"

    @property
    def top_exact_rate(self) -> float:
        return self.top_exact / self.evaluated if self.evaluated else 0.0

    @property
    def beam_exact_rate(self) -> float:
        return self.beam_exact / self.evaluated if self.evaluated else 0.0

    @property
    def selection_gap(self) -> float:
        """Beam-exact minus top-1: answers computed and then not reported."""
        return self.beam_exact_rate - self.top_exact_rate

    @property
    def normalized_edit_distance_selection_gap(self) -> float:
        return (
            self.mean_top_normalized_edit_distance
            - self.mean_beam_best_normalized_edit_distance
        )

    def as_dict(self) -> dict:
        return {
            "root_node_id": self.root_node_id,
            # Which node's gold produced this number. `measuring:` already stops
            # a figure being quoted from the wrong checkout; nothing used to stop
            # one being quoted from the wrong node, and on a multi-gold family
            # that is exactly what happened.
            "gold_node_id": self.gold_node_id,
            "oracle": self.oracle,
            "oracle_ceiling_version": self.oracle_ceiling_version,
            "cycle_breaking": self.cycle_breaking,
            "beam_width": self.beam_width,
            "evaluated_concepts": self.evaluated,
            "top_exact": self.top_exact,
            "beam_exact": self.beam_exact,
            "top_exact_rate": self.top_exact_rate,
            "beam_exact_rate": self.beam_exact_rate,
            "selection_gap": self.selection_gap,
            "mean_top_normalized_edit_distance": (
                self.mean_top_normalized_edit_distance
            ),
            "mean_beam_best_normalized_edit_distance": (
                self.mean_beam_best_normalized_edit_distance
            ),
            "normalized_edit_distance_selection_gap": (
                self.normalized_edit_distance_selection_gap
            ),
            "mean_top_bcubed_f1": self.mean_top_bcubed_f1,
            "rules_written": self.rules_written,
            "branches": self.branches,
            "fallback_branches": self.fallback_branches,
            "dropped_cycle_sources": {
                "total": self.dropped_cycle_sources_count,
                "by_branch": {
                    branch: list(sources)
                    for branch, sources in self.dropped_cycle_sources_by_branch
                },
            },
            "commitments_written": self.commitments_written,
            "residue_policy_choices": list(self.residue_policy_choices),
            "mean_unaccounted_column_rate": self.mean_unaccounted_column_rate,
            "mean_cross_branch_assembly_rate": (
                self.mean_cross_branch_assembly_rate
            ),
            "nodes_with_cross_branch_assembly": (
                self.nodes_with_cross_branch_assembly
            ),
            "evidence_contract": self.evidence_contract,
            "units_v2": self.units_v2,
            "strict_internal": self.strict_internal,
            "strict_internal_unattested_nodes": list(
                self.strict_internal_unattested_nodes
            ),
        }


def selection_reachable(payload: WorkbenchPayload, binding) -> set[str]:
    """Concepts some daughter already attests exactly, in the gold's own reading.

    This is the **selection bar** of `docs/proto_inventory_design.md` §7.20,
    recomputed here rather than imported: the `tools/` scripts are independent
    implementations, so the bar an oracle is checked against must not come from
    the script that publishes the bar.

    A concept is reachable when any attested daughter form equals any gold
    alternative -- the same any/any reading `HistoricalTargetEvaluation` uses,
    so a hit here and a hit in a live score mean the same thing.

    The point of the set, rather than its size: an oracle can match the bar's
    *count* while getting a different set of concepts right, and only the
    intersection says whether the architecture reached anything selection
    could not.
    """
    gold: dict[str, set[tuple[str, ...]]] = {}
    for form in binding.forms:
        gold.setdefault(form.concept_id, set()).add(tuple(form.segments))
    reachable = set()
    for lexicon in payload.lexicons:
        for form in lexicon.forms:
            targets = gold.get(form.concept_id)
            if targets and tuple(form.segments) in targets:
                reachable.add(form.concept_id)
    return reachable


def select_binding(payload: WorkbenchPayload, root_id: str, requested: str | None):
    """The gold binding to score against, defaulting to the tree root's own.

    `bindings[0]` used to be taken unconditionally. On a family carrying gold at
    several nodes that is whichever binding was written first -- `east` on
    `synthetic_hard`, not `proto` -- so the root beam was scored against a
    non-root gold and published under the root's name. Defaulting to the root's
    binding, and refusing to guess where the root has none, is the whole fix.
    """
    bindings = [
        binding
        for binding in payload.historical_form_bindings
        if binding.role.value == "target"
    ]
    if not bindings:
        raise SystemExit("input has no historical target binding to score against")
    by_node = {binding.node_id: binding for binding in bindings}
    if requested is not None:
        if requested not in by_node:
            raise SystemExit(
                f"no target binding at {requested!r}; this input has gold at "
                f"{', '.join(sorted(by_node))}"
            )
        return by_node[requested]
    if root_id in by_node:
        return by_node[root_id]
    raise SystemExit(
        f"the root {root_id!r} carries no gold binding, and scoring a beam "
        f"against another node's gold is a measurement with the wrong label. "
        f"Pass --gold-node from: {', '.join(sorted(by_node))}"
    )


def _extract_binding_gold(
    binding,
) -> tuple[dict[str, tuple[str, ...]], dict[str, tuple[tuple[str, ...], ...]]]:
    """Return deterministic `(gold, gold_alternatives)` maps from a target binding."""
    sorted_gold_forms = sorted(
        binding.forms,
        key=lambda form: (form.concept_id, form.segments, form.form_id),
    )
    gold: dict[str, tuple[str, ...]] = {}
    alternatives: dict[str, list[tuple[str, ...]]] = collections.defaultdict(list)
    for form in sorted_gold_forms:
        gold.setdefault(form.concept_id, form.segments)
        alternatives[form.concept_id].append(form.segments)
    gold_alternatives = {
        concept_id: tuple(dict.fromkeys(forms))
        for concept_id, forms in sorted(alternatives.items())
    }
    return gold, gold_alternatives


def measure(
    payload: WorkbenchPayload,
    beam_width: int = 5,
    *,
    oracle: str = CONTEXT_FREE,
    gold_node_id: str | None = None,
    cycle_breaking: Literal["drop", "greedy"] = CYCLE_BREAKING_DROP,
    units_v2: bool = False,
    strict_internal: bool = False,
) -> OracleMeasurement:
    """Run the real reconstructor with a perfect rule set on every branch.

    Optional additive modes:
    - ``units_v2=True``: enable ``carry_analysis=True`` on leaf beams and
      align/assemble via ``units-v2`` partial-cognacy evidence contracts.
    - ``strict_internal=True``: forbid root gold leakage to internal nodes;
      internal nodes carrying their own target binding fit against their own
      attested intermediate gold, while unattested internal nodes run strictly
      gold-free.
    """
    if oracle not in ORACLES:
        raise SystemExit(f"unknown oracle {oracle!r}; choose from {ORACLES}")
    if cycle_breaking not in CYCLE_BREAKING_MODES:
        raise ValueError(
            f"unknown cycle_breaking {cycle_breaking!r}; choose from {CYCLE_BREAKING_MODES}"
        )
    if oracle == ASSEMBLY and cycle_breaking != CYCLE_BREAKING_DROP:
        raise ValueError(
            f"cycle_breaking={cycle_breaking!r} is only supported for branch oracles {BRANCH_ORACLES}"
        )
    root = parse_newick(payload.newick)
    node_ids = assign_node_ids(root)
    root_id = node_ids[id(root)]
    binding = select_binding(payload, root_id, gold_node_id)
    target_bindings_by_node = {
        b.node_id: b
        for b in payload.historical_form_bindings
        if b.role.value == "target"
    }

    # Two views of the same gold, and the split is deliberate. Rule construction
    # needs one aligned target per concept and a segment map is single-valued,
    # so it keeps the original last-one-wins reading. *Evaluation* honours every
    # alternative, exactly as `HistoricalTargetEvaluation` does through
    # `compare_to_nearest`: on Polynesian `1443` WALK carries four gold forms and
    # scoring against only the last of them is a defect of this script, not a
    # property of the harness.
    gold, gold_alternatives = _extract_binding_gold(binding)
    gold_by_node = {
        nid: _extract_binding_gold(b)
        for nid, b in target_bindings_by_node.items()
    }

    lexicons = {lexicon.variety_id: lexicon for lexicon in payload.lexicons}
    beams = {}
    forms_by_node: dict[str, dict[str, tuple[str, ...]]] = {}
    for leaf in root.get_leaves():
        # Preserve the banked probe's whole-string reading by default; opt into
        # `units-v2` partial cognacy with `units_v2=True` (`--units-v2`).
        beams[id(leaf)] = make_leaf_beam(
            lexicons[leaf.label], beam_width=beam_width, carry_analysis=units_v2
        )
        forms_by_node[leaf.label] = {
            form.concept_id: form.segments for form in lexicons[leaf.label].forms
        }
    if oracle == ASSEMBLY:
        # The assembly oracle's inventory has to be voted over the columns the
        # assembler will actually resolve, and the assembler resolves the beam's
        # candidates. Where a leaf attests a concept twice, the beam's top
        # candidate is decided by `TIE_BREAK_POLICY` and the last form written
        # down is decided by the file; those disagree, and only the first is a
        # column assembly will see. The rule oracles keep the last-one-wins
        # reading they were measured with -- `oracle_map` builds a segment map,
        # not a column, so nothing there depends on which of the two it is.
        for leaf in root.get_leaves():
            forms_by_node[leaf.label] = {
                distribution.concept_id: distribution.candidates[0].segments
                for distribution in beams[id(leaf)].distributions
            }

    reconstructor = RuleBasedReconstructor(beam_width=beam_width)
    assembler = (
        ProtoInventoryAssembler(beam_width=beam_width)
        if oracle == ASSEMBLY
        else None
    )
    scored_node = None
    rules_written = branches = fallbacks = 0
    commitments_written = 0
    residue_choices: list[str] = []
    unaccounted_rates: list[float] = []
    cross_branch_rates: list[float] = []
    dropped_by_branch: list[tuple[str, tuple[str, ...]]] = []
    dropped_total = 0
    strict_unattested_nodes: list[str] = []
    for children, parent in postorder_groups(root):
        parent_id = node_ids[id(parent)]
        child_ids = [node_ids[id(child)] for child in children]
        child_beams = tuple(beams[id(child)] for child in children)
        if strict_internal:
            if parent_id in gold_by_node:
                node_gold, node_gold_alternatives = gold_by_node[parent_id]
                node_has_gold = True
            else:
                node_gold, node_gold_alternatives = {}, {}
                node_has_gold = False
                strict_unattested_nodes.append(parent_id)
        else:
            node_gold, node_gold_alternatives = gold, gold_alternatives
            node_has_gold = True

        if oracle == ASSEMBLY:
            if units_v2:
                step, inventory, residue_label = assembly_step_units_v2(
                    parent_id,
                    child_ids,
                    child_beams,
                    node_gold_alternatives if node_has_gold else None,
                    assembler,
                )
            elif not node_has_gold:
                step, inventory, residue_label = assembly_step_gold_free_legacy(
                    parent_id,
                    child_ids,
                    child_beams,
                    forms_by_node,
                    assembler,
                )
            else:
                step, inventory, residue_label = assembly_step(
                    parent_id,
                    child_ids,
                    child_beams,
                    forms_by_node,
                    node_gold_alternatives,
                    assembler,
                )
            commitments_written += len(inventory.request.commitments)
            branches += len(child_ids)
            residue_choices.append(f"{parent_id}={residue_label}")
            unaccounted_rates.append(
                step.diagnostics.unaccounted_column_rate or 0.0
            )
            cross_branch_rates.append(
                step.diagnostics.cross_branch_assembly_rate or 0.0
            )
        else:
            rules: list[ReconstructionRule] = []
            if node_has_gold:
                for child_id in child_ids:
                    built, fell_back, dropped_sources, _, _, _, _, _ = _branch_rules_with_meta(
                        child_id,
                        forms_by_node[child_id],
                        node_gold,
                        node_gold_alternatives,
                        oracle,
                        cycle_breaking=cycle_breaking,
                    )
                    rules.extend(built)
                    rules_written += len(built)
                    branches += 1
                    fallbacks += fell_back
                    if dropped_sources:
                        dropped_by_branch.append((child_id, dropped_sources))
                        dropped_total += len(dropped_sources)
            else:
                branches += len(child_ids)
            step = reconstructor.reconstruct(parent_id, child_beams, rules=rules)
        beams[id(parent)] = step.output_beam
        forms_by_node[parent_id] = {
            distribution.concept_id: distribution.candidates[0].segments
            for distribution in step.output_beam.distributions
        }
        if parent_id == binding.node_id:
            scored_node = beams[id(parent)]
    if scored_node is None:
        raise SystemExit(
            f"gold node {binding.node_id!r} is not an internal node of this tree"
        )

    top_hits = beam_hits = evaluated = 0
    misses = []
    top_neds: list[float] = []
    beam_neds: list[float] = []
    bcubed_scores: list[float] = []
    hit_ids: list[str] = []
    for distribution in scored_node.distributions:
        targets = gold_alternatives.get(distribution.concept_id)
        if targets is None:
            continue
        evaluated += 1
        candidates = [candidate.segments for candidate in distribution.candidates]
        top = compare_to_nearest(candidates[0], targets)
        if candidates[0] in targets:
            top_hits += 1
            hit_ids.append(distribution.concept_id)
        else:
            # The alternative the score was computed against, not the last one
            # written down: printing a different gold from the one that graded
            # the form is how the multi-gold defect stayed invisible.
            misses.append(
                (distribution.concept_id, candidates[0], top.nearest_target)
            )
        if any(target in candidates for target in targets):
            beam_hits += 1
        top_neds.append(top.normalized_edit_distance)
        bcubed_scores.append(top.bcubed_f1)
        beam_neds.append(
            min(
                compare_to_nearest(segments, targets).normalized_edit_distance
                for segments in candidates
            )
        )
    return OracleMeasurement(
        root_node_id=root_id,
        gold_node_id=binding.node_id,
        oracle=oracle,
        beam_width=beam_width,
        evaluated=evaluated,
        top_exact=top_hits,
        beam_exact=beam_hits,
        mean_top_normalized_edit_distance=(
            sum(top_neds) / len(top_neds) if top_neds else 0.0
        ),
        mean_beam_best_normalized_edit_distance=(
            sum(beam_neds) / len(beam_neds) if beam_neds else 0.0
        ),
        mean_top_bcubed_f1=(
            sum(bcubed_scores) / len(bcubed_scores) if bcubed_scores else 0.0
        ),
        rules_written=rules_written,
        branches=branches,
        fallback_branches=fallbacks,
        commitments_written=(
            commitments_written if oracle == ASSEMBLY else None
        ),
        residue_policy_choices=tuple(residue_choices),
        mean_unaccounted_column_rate=(
            sum(unaccounted_rates) / len(unaccounted_rates)
            if unaccounted_rates
            else None
        ),
        mean_cross_branch_assembly_rate=(
            sum(cross_branch_rates) / len(cross_branch_rates)
            if cross_branch_rates
            else None
        ),
        nodes_with_cross_branch_assembly=(
            sum(1 for rate in cross_branch_rates if rate > 0.0)
            if oracle == ASSEMBLY
            else None
        ),
        misses=tuple(misses),
        top_exact_concept_ids=tuple(hit_ids),
        cycle_breaking=cycle_breaking,
        oracle_ceiling_version=_oracle_ceiling_version(cycle_breaking),
        dropped_cycle_sources_count=dropped_total,
        dropped_cycle_sources_by_branch=tuple(dropped_by_branch),
        units_v2=units_v2,
        strict_internal=strict_internal,
        strict_internal_unattested_nodes=tuple(strict_unattested_nodes),
    )


def _form_cognate_unit_ids(form: LexicalForm) -> set[str]:
    """Return all `cog:*` cluster identifiers carried by `form`."""
    units = {f"cog:{cog_id}" for cog_id in form.cognate_set_ids}
    if form.analysis is not None:
        for piece in form.analysis.pieces:
            if piece.cognate_set_id is not None:
                units.add(f"cog:{piece.cognate_set_id}")
            elif piece.unit_id.startswith("cog:"):
                units.add(piece.unit_id)
    return units


def build_etymon_clusters(
    payload: WorkbenchPayload,
    concept_ids: Sequence[str],
    *,
    allowed_shared_affix_units: Collection[str] = (),
) -> tuple[tuple[str, ...], ...]:
    """Group `concept_ids` into etymon-disjoint clusters via union-find over `cog:*`."""
    allowed = {
        unit if unit.startswith("cog:") else f"cog:{unit}"
        for unit in allowed_shared_affix_units
    }
    target_set = set(concept_ids)
    all_concepts = target_set | {
        form.concept_id for lexicon in payload.lexicons for form in lexicon.forms
    }
    parent = {cid: cid for cid in all_concepts}

    def find(node: str) -> str:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(left: str, right: str) -> None:
        root_l, root_r = find(left), find(right)
        if root_l != root_r:
            if root_l < root_r:
                parent[root_r] = root_l
            else:
                parent[root_l] = root_r

    cog_to_concepts: dict[str, set[str]] = collections.defaultdict(set)
    for lexicon in payload.lexicons:
        for form in lexicon.forms:
            for unit_id in _form_cognate_unit_ids(form):
                if unit_id in allowed:
                    continue
                cog_to_concepts[unit_id].add(form.concept_id)

    for linked in cog_to_concepts.values():
        ordered = sorted(linked)
        if len(ordered) >= 2:
            head = ordered[0]
            for other in ordered[1:]:
                union(head, other)

    grouped: dict[str, list[str]] = collections.defaultdict(list)
    for cid in sorted(target_set):
        grouped[find(cid)].append(cid)
    return tuple(sorted(tuple(sorted(group)) for group in grouped.values()))


def assign_etymon_folds(
    clusters: Sequence[tuple[str, ...]],
    *,
    cv_folds: int,
    seed: str = "cv-v1",
) -> tuple[tuple[str, ...], ...]:
    """Deterministically assign etymon clusters to balanced folds via SHA-256."""
    if cv_folds < 2:
        raise ValueError(f"cv_folds must be >= 2, got {cv_folds}")
    if cv_folds > len(clusters):
        raise ValueError(
            f"cv_folds ({cv_folds}) cannot exceed etymon cluster count ({len(clusters)})"
        )

    canonical_clusters = [tuple(sorted(cluster)) for cluster in clusters if cluster]
    if cv_folds > len(canonical_clusters):
        raise ValueError(
            f"cv_folds ({cv_folds}) cannot exceed non-empty etymon cluster count ({len(canonical_clusters)})"
        )

    def _shuffle_key(cluster: tuple[str, ...]) -> tuple[str, str]:
        cluster_key = "|".join(cluster)
        digest = hashlib.sha256(f"{seed}:{cluster_key}".encode("utf-8")).hexdigest()
        return digest, cluster_key

    shuffled = sorted(canonical_clusters, key=_shuffle_key)
    folds: list[list[str]] = [[] for _ in range(cv_folds)]
    fold_sizes = [0] * cv_folds
    for cluster in shuffled:
        target_fold = min(range(cv_folds), key=lambda idx: (fold_sizes[idx], idx))
        folds[target_fold].extend(cluster)
        fold_sizes[target_fold] += len(cluster)
    return tuple(tuple(sorted(fold)) for fold in folds)


def count_identity_fallbacks(
    test_forms: Mapping[str, Sequence[str]],
    *,
    seen_train_sources: set[str],
    filtered_sources: set[str],
    active_rule_sources: set[str],
    rejected_conditioned_envs: Mapping[str, Sequence[Environment]] | None = None,
    active_conditioned_envs: Mapping[str, Sequence[Environment]] | None = None,
    has_active_default: Mapping[str, bool] | None = None,
) -> int:
    """Count non-boundary test tokens falling back to identity because unseen or filtered."""
    rejected_map = rejected_conditioned_envs or {}
    active_cond_map = active_conditioned_envs or {}
    default_map = has_active_default
    count = 0
    for segments in test_forms.values():
        seq = tuple(segments)
        length = len(seq)
        for index, token in enumerate(seq):
            if token in BOUNDARIES:
                continue
            if token not in seen_train_sources:
                count += 1
                continue
            occ = Occurrence(
                target=None,
                left=seq[index - 1] if index > 0 else None,
                right=seq[index + 1] if index + 1 < length else None,
                word_initial=index == 0,
                word_final=index + 1 == length,
            )
            if any(occ.matches(env) for env in active_cond_map.get(token, ())):
                continue
            has_default = (
                default_map.get(token, False)
                if default_map is not None
                else token in active_rule_sources
            )
            if has_default:
                continue
            if token in filtered_sources or any(
                occ.matches(env) for env in rejected_map.get(token, ())
            ):
                count += 1
    return count


def count_cycle_dropped_fallbacks(
    test_forms: Mapping[str, Sequence[str]],
    *,
    seen_train_sources: set[str],
    active_conditioned_envs: Mapping[str, Sequence[Environment]] | None = None,
    has_active_default: Mapping[str, bool] | None = None,
    dropped_default_sources: Collection[str] = (),
    dropped_conditioned_envs: Mapping[str, Sequence[Environment]] | None = None,
) -> int:
    """Count non-boundary test tokens falling back to identity due to cycle-dropped rules."""
    active_cond_map = active_conditioned_envs or {}
    default_map = has_active_default or {}
    dropped_defaults = set(dropped_default_sources)
    dropped_cond_map = dropped_conditioned_envs or {}
    if not dropped_defaults and not dropped_cond_map:
        return 0
    count = 0
    for segments in test_forms.values():
        seq = tuple(segments)
        length = len(seq)
        for index, token in enumerate(seq):
            if token in BOUNDARIES or token not in seen_train_sources:
                continue
            occ = Occurrence(
                target=None,
                left=seq[index - 1] if index > 0 else None,
                right=seq[index + 1] if index + 1 < length else None,
                word_initial=index == 0,
                word_final=index + 1 == length,
            )
            if any(occ.matches(env) for env in active_cond_map.get(token, ())):
                continue
            if default_map.get(token, False):
                continue
            if token in dropped_defaults or any(
                occ.matches(env) for env in dropped_cond_map.get(token, ())
            ):
                count += 1
    return count


def _find_tree_node(root, node_ids: dict[int, str], target_node_id: str):
    stack = [root]
    while stack:
        node = stack.pop()
        if node_ids[id(node)] == target_node_id:
            return node
        stack.extend(node.children)
    return None


def measure_cv(
    payload: WorkbenchPayload,
    *,
    beam_width: int = 5,
    oracle: str = CONTEXT_FREE,
    gold_node_id: str | None = None,
    cv_folds: int = 5,
    cycle_breaking: Literal["drop", "greedy"] = CYCLE_BREAKING_GREEDY,
    cv_rule_filter: Literal["none", "majority_min3", "ge2hit"] = "none",
    seed: str = "cv-v1",
    allowed_shared_affix_units: Collection[str] = (),
    units_v2: bool = False,
    strict_internal: bool = False,
) -> dict[str, Any]:
    """Etymon-cluster-disjoint K-fold cross-validation for branch-cascade oracles."""
    if oracle == ASSEMBLY or oracle not in BRANCH_ORACLES:
        raise ValueError(
            f"--cv-folds is only supported for branch oracles {BRANCH_ORACLES}, got {oracle!r}"
        )
    if cycle_breaking not in CYCLE_BREAKING_MODES:
        raise ValueError(
            f"unknown cycle_breaking {cycle_breaking!r}; choose from {CYCLE_BREAKING_MODES}"
        )
    if cv_rule_filter not in CV_RULE_FILTERS:
        raise ValueError(
            f"unknown cv_rule_filter {cv_rule_filter!r}; choose from {CV_RULE_FILTERS}"
        )

    root = parse_newick(payload.newick)
    node_ids = assign_node_ids(root)
    root_id = node_ids[id(root)]
    binding = select_binding(payload, root_id, gold_node_id)
    target_node = _find_tree_node(root, node_ids, binding.node_id)
    if target_node is None or not target_node.children:
        raise SystemExit(
            f"gold node {binding.node_id!r} is not an internal node of this tree"
        )

    gold, gold_alternatives = _extract_binding_gold(binding)
    gold_by_node = {
        b.node_id: _extract_binding_gold(b)
        for b in payload.historical_form_bindings
        if b.role.value == "target"
    }

    lexicons = {lexicon.variety_id: lexicon for lexicon in payload.lexicons}
    target_leaves = tuple(target_node.get_leaves())
    attested_under_target = {
        form.concept_id
        for leaf in target_leaves
        for form in lexicons[leaf.label].forms
    }
    evaluatable_concepts = sorted(set(gold_alternatives) & attested_under_target)
    if not evaluatable_concepts:
        raise ValueError("no evaluatable gold concepts found under target node")

    clusters = build_etymon_clusters(
        payload,
        evaluatable_concepts,
        allowed_shared_affix_units=allowed_shared_affix_units,
    )
    folds = assign_etymon_folds(clusters, cv_folds=cv_folds, seed=seed)
    concept_to_etymon = {
        cid: f"etymon_cluster:{idx}"
        for idx, cluster in enumerate(clusters)
        for cid in cluster
    }
    raw_allowed_affixes = tuple(
        unit[4:] if unit.startswith("cog:") else unit
        for unit in allowed_shared_affix_units
    )

    reconstructor = RuleBasedReconstructor(beam_width=beam_width)
    per_concept_by_id: dict[str, dict[str, Any]] = {}
    total_rules_written = 0
    total_branches = 0
    total_fallbacks = 0
    total_dropped_sources = 0
    total_identity_fallbacks = 0
    total_cycle_dropped_fallbacks = 0
    strict_unattested_nodes: list[str] = []

    for fold_index, test_tuple in enumerate(folds):
        test_cids = set(test_tuple)
        train_cids = set(evaluatable_concepts) - test_cids
        assert not (train_cids & test_cids), "train and test concepts must be disjoint"
        assert train_cids and test_cids, "each CV fold must have non-empty train and test sets"

        # Verify etymon-cluster and cognate-unit disjointness against evaluation.forward.
        held_out_etymons = sorted({concept_to_etymon[cid] for cid in test_cids})
        split_check = build_etymon_cluster_split(
            concept_to_etymon,
            held_out_etymons,
            payload=payload,
            allowed_shared_affix_units=raw_allowed_affixes,
        )
        assert not split_check.shared_cognate_units_across_split

        train_gold = {cid: segs for cid, segs in gold.items() if cid in train_cids}
        train_gold_alt = {
            cid: alts for cid, alts in gold_alternatives.items() if cid in train_cids
        }
        assert not (set(train_gold) & test_cids)
        assert not (set(train_gold_alt) & test_cids)

        beams = {}
        forms_by_node: dict[str, dict[str, tuple[str, ...]]] = {}
        for leaf in target_leaves:
            leaf_beam = make_leaf_beam(
                lexicons[leaf.label], beam_width=beam_width, carry_analysis=units_v2
            )
            beams[id(leaf)] = leaf_beam.model_copy(
                update={
                    "distributions": tuple(
                        dist
                        for dist in leaf_beam.distributions
                        if dist.concept_id in (train_cids | test_cids)
                    )
                }
            )
            forms_by_node[leaf.label] = {
                form.concept_id: form.segments
                for form in lexicons[leaf.label].forms
                if form.concept_id in (train_cids | test_cids)
            }

        scored_node = None
        for children, parent in postorder_groups(target_node):
            parent_id = node_ids[id(parent)]
            child_ids = [node_ids[id(child)] for child in children]
            child_beams = tuple(beams[id(child)] for child in children)
            if strict_internal:
                if parent_id in gold_by_node:
                    raw_ng, raw_nga = gold_by_node[parent_id]
                    node_train_gold = {
                        cid: segs for cid, segs in raw_ng.items() if cid in train_cids
                    }
                    node_train_gold_alt = {
                        cid: alts for cid, alts in raw_nga.items() if cid in train_cids
                    }
                    node_has_gold = True
                else:
                    node_train_gold = {}
                    node_train_gold_alt = {}
                    node_has_gold = False
                    if fold_index == 0:
                        strict_unattested_nodes.append(parent_id)
            else:
                node_train_gold = train_gold
                node_train_gold_alt = train_gold_alt
                node_has_gold = True

            rules: list[ReconstructionRule] = []
            if node_has_gold:
                for child_id in child_ids:
                    train_child_forms = {
                        cid: segs
                        for cid, segs in forms_by_node[child_id].items()
                        if cid in train_cids
                    }
                    assert not (set(train_child_forms) & test_cids), (
                        "test-concept forms must never enter train branch rule fitting"
                    )
                    (
                        built,
                        fell_back,
                        dropped_sources,
                        seen_sources,
                        filtered_sources,
                        rejected_cond_envs,
                        active_cond_envs,
                        has_active_default,
                        dropped_default_sources,
                        dropped_cond_envs,
                    ) = _branch_rules_full(
                        child_id,
                        train_child_forms,
                        node_train_gold,
                        node_train_gold_alt,
                        oracle,
                        cycle_breaking=cycle_breaking,
                        cv_rule_filter=cv_rule_filter,
                        etymon_ids=concept_to_etymon,
                    )
                    rules.extend(built)
                    total_rules_written += len(built)
                    total_branches += 1
                    total_fallbacks += int(fell_back)
                    total_dropped_sources += len(dropped_sources)

                    test_child_forms = {
                        cid: segs
                        for cid, segs in forms_by_node[child_id].items()
                        if cid in test_cids
                    }
                    active_rule_sources = {
                        token for rule in built for token in rule.rule.target.tokens
                    }
                    total_identity_fallbacks += count_identity_fallbacks(
                        test_child_forms,
                        seen_train_sources=seen_sources,
                        filtered_sources=filtered_sources,
                        active_rule_sources=active_rule_sources,
                        rejected_conditioned_envs=rejected_cond_envs,
                        active_conditioned_envs=active_cond_envs,
                        has_active_default=has_active_default,
                    )
                    total_cycle_dropped_fallbacks += count_cycle_dropped_fallbacks(
                        test_child_forms,
                        seen_train_sources=seen_sources,
                        active_conditioned_envs=active_cond_envs,
                        has_active_default=has_active_default,
                        dropped_default_sources=dropped_default_sources,
                        dropped_conditioned_envs=dropped_cond_envs,
                    )
            else:
                total_branches += len(child_ids)

            step = reconstructor.reconstruct(parent_id, child_beams, rules=rules)
            beams[id(parent)] = step.output_beam
            forms_by_node[parent_id] = {
                distribution.concept_id: distribution.candidates[0].segments
                for distribution in step.output_beam.distributions
            }
            if parent_id == binding.node_id:
                scored_node = beams[id(parent)]

        assert scored_node is not None
        for distribution in scored_node.distributions:
            if distribution.concept_id not in test_cids:
                continue
            targets = gold_alternatives[distribution.concept_id]
            candidates = [candidate.segments for candidate in distribution.candidates]
            top = compare_to_nearest(candidates[0], targets)
            beam_ned = min(
                compare_to_nearest(segments, targets).normalized_edit_distance
                for segments in candidates
            )
            per_concept_by_id[distribution.concept_id] = {
                "concept_id": distribution.concept_id,
                "fold_index": fold_index,
                "top_exact": candidates[0] in targets,
                "beam_exact": any(target in candidates for target in targets),
                "top_ned": top.normalized_edit_distance,
                "beam_ned": beam_ned,
            }

    per_concept = [per_concept_by_id[cid] for cid in sorted(per_concept_by_id)]
    evaluated_concepts = len(per_concept)
    top_exact = sum(1 for item in per_concept if item["top_exact"])
    beam_exact = sum(1 for item in per_concept if item["beam_exact"])
    mean_top_ned = (
        sum(item["top_ned"] for item in per_concept) / evaluated_concepts
        if evaluated_concepts
        else 0.0
    )
    mean_beam_ned = (
        sum(item["beam_ned"] for item in per_concept) / evaluated_concepts
        if evaluated_concepts
        else 0.0
    )

    return {
        "root_node_id": root_id,
        "gold_node_id": binding.node_id,
        "oracle": oracle,
        "oracle_ceiling_version": _oracle_ceiling_version(cycle_breaking),
        "evidence_contract": "units-v2" if units_v2 else "legacy_whole_string",
        "units_v2": units_v2,
        "strict_internal": strict_internal,
        "strict_internal_unattested_nodes": strict_unattested_nodes,
        "beam_width": beam_width,
        "cv_folds": cv_folds,
        "cluster_count": len(clusters),
        "seed": seed,
        "cycle_breaking": cycle_breaking,
        "cv_rule_filter": cv_rule_filter,
        "evaluated_concepts": evaluated_concepts,
        "top_exact": top_exact,
        "beam_exact": beam_exact,
        "top_exact_rate": top_exact / evaluated_concepts if evaluated_concepts else 0.0,
        "beam_exact_rate": beam_exact / evaluated_concepts if evaluated_concepts else 0.0,
        "mean_top_ned": mean_top_ned,
        "mean_beam_ned": mean_beam_ned,
        "identity_fallback_count": total_identity_fallbacks,
        "cycle_dropped_fallback_count": total_cycle_dropped_fallbacks,
        "total_fallback_count": total_identity_fallbacks + total_cycle_dropped_fallbacks,
        "rules_written": total_rules_written,
        "branches": total_branches,
        "fallback_branches": total_fallbacks,
        "dropped_cycle_sources_total": total_dropped_sources,
        "per_concept": per_concept,
    }


def run(
    payload_path: Path,
    beam_width: int,
    *,
    as_json: bool = False,
    oracle: str = CONTEXT_FREE,
    gold_node_id: str | None = None,
    selection_overlap: bool = False,
    cycle_breaking: Literal["drop", "greedy"] | None = None,
    cv_folds: int | None = None,
    cv_rule_filter: Literal["none", "majority_min3", "ge2hit"] = "none",
    units_v2: bool = False,
    strict_internal: bool = False,
) -> int:
    resolved_cycle_breaking: Literal["drop", "greedy"] = (
        (CYCLE_BREAKING_GREEDY if cv_folds is not None else CYCLE_BREAKING_DROP)
        if cycle_breaking is None
        else cycle_breaking
    )
    if cv_folds is not None and selection_overlap:
        raise SystemExit("--selection-overlap cannot be used with --cv-folds")
    payload = WorkbenchPayload.model_validate_json(
        payload_path.read_text(encoding="utf-8")
    )
    evidence_contract = "units-v2" if units_v2 else "legacy_whole_string"
    if cv_folds is not None:
        try:
            cv_result = measure_cv(
                payload,
                beam_width=beam_width,
                oracle=oracle,
                gold_node_id=gold_node_id,
                cv_folds=cv_folds,
                cycle_breaking=resolved_cycle_breaking,
                cv_rule_filter=cv_rule_filter,
                units_v2=units_v2,
                strict_internal=strict_internal,
            )
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        if as_json:
            _bootstrap.emit_json(
                {
                    **_bootstrap.measurement_envelope(payload_path),
                    "measurement": "oracle_ceiling_cv",
                    "evidence_contract": evidence_contract,
                    **cv_result,
                }
            )
            return 0
        print(f"benchmark: {payload_path}")
        print(f"measuring: {_bootstrap.loaded_package_path()}")
        print(
            f"root node: {cv_result['root_node_id']}   gold node: {cv_result['gold_node_id']}   "
            f"oracle: {cv_result['oracle']}   cycle_breaking: {cv_result['cycle_breaking']}   "
            f"version: {cv_result['oracle_ceiling_version']}   "
            f"contract: {evidence_contract}   strict_internal: {strict_internal}"
        )
        print(
            f"cv_folds: {cv_result['cv_folds']}   clusters: {cv_result['cluster_count']}   "
            f"rule_filter: {cv_result['cv_rule_filter']}   "
            f"identity_fallbacks: {cv_result['identity_fallback_count']}   "
            f"cycle_dropped_fallbacks: {cv_result['cycle_dropped_fallback_count']}   "
            f"total_fallbacks: {cv_result['total_fallback_count']}"
        )
        print(
            f"  top  exact  {cv_result['top_exact']:>3}/{cv_result['evaluated_concepts']}  "
            f"{cv_result['top_exact_rate']:6.1%}"
        )
        print(
            f"  beam exact  {cv_result['beam_exact']:>3}/{cv_result['evaluated_concepts']}  "
            f"{cv_result['beam_exact_rate']:6.1%}"
        )
        print(f"  top  NED    {cv_result['mean_top_ned']:6.3f}")
        print(f"  beam NED    {cv_result['mean_beam_ned']:6.3f}")
        return 0

    try:
        result = measure(
            payload,
            beam_width,
            oracle=oracle,
            gold_node_id=gold_node_id,
            cycle_breaking=resolved_cycle_breaking,
            units_v2=units_v2,
            strict_internal=strict_internal,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    overlap = None
    if selection_overlap:
        binding = select_binding(
            payload, result.root_node_id, gold_node_id or result.gold_node_id
        )
        reachable = selection_reachable(payload, binding)
        hits = set(result.top_exact_concept_ids)
        overlap = {
            "measurement": "gold_assisted_daughter_selection_oracle",
            "gold_assisted": True,
            "eligible_concepts": result.evaluated,
            "selection_reachable_concept_ids": sorted(reachable),
            "selection_bar": len(reachable),
            "selection_bar_rate": (
                len(reachable) / result.evaluated if result.evaluated else 0.0
            ),
            "top_exact_inside_bar": len(hits & reachable),
            "top_exact_outside_bar": sorted(hits - reachable),
            "top_exact_outside_bar_count": len(hits - reachable),
        }
    if as_json:
        _bootstrap.emit_json(
            {
                **_bootstrap.measurement_envelope(payload_path),
                "measurement": "oracle_ceiling",
                "evidence_contract": evidence_contract,
                **result.as_dict(),
                **({"selection_overlap": overlap} if overlap else {}),
            }
        )
        return 0
    print(f"benchmark: {payload_path}")
    if units_v2:
        print("evidence contract: units-v2 partial-cognacy oracle")
    else:
        print("evidence contract: legacy whole-string oracle; units-v1 source-unit controls are a separate probe")
    # State which source produced the number. A figure quoted from this tool is
    # meaningless without it: the script and the package it measures can come
    # from different checkouts. See tools/_bootstrap.py.
    print(f"measuring: {_bootstrap.loaded_package_path()}")
    print(
        f"root node: {result.root_node_id}   gold node: {result.gold_node_id}   "
        f"oracle: {result.oracle}   cycle_breaking: {result.cycle_breaking}   "
        f"version: {result.oracle_ceiling_version}"
        + ("   strict_internal: True" if strict_internal else "")
    )
    if result.oracle == ASSEMBLY:
        print(
            f"beam width: {beam_width}   concepts: {result.evaluated}   "
            f"sets: {result.commitments_written} over {result.branches} branches"
        )
    else:
        print(
            f"beam width: {beam_width}   concepts: {result.evaluated}   "
            f"rules: {result.rules_written} over {result.branches} branches"
            + (
                f"   ({result.fallback_branches} fell back to context-free)"
                if result.fallback_branches
                else ""
            )
            + (
                f"   (dropped_cycle_sources: {result.dropped_cycle_sources_count})"
                if result.dropped_cycle_sources_count
                else ""
            )
        )
    print()
    print(
        f"  top  exact  {result.top_exact:>3}/{result.evaluated}  "
        f"{result.top_exact_rate:6.1%}   what the beam reports"
    )
    print(
        f"  beam exact  {result.beam_exact:>3}/{result.evaluated}  "
        f"{result.beam_exact_rate:6.1%}   correct form present anywhere in the beam"
    )
    print(
        f"  selection gap                {result.selection_gap:6.1%}   "
        "computed but not chosen"
    )
    print()
    print("  graded, against the same gold (lower is better for NED):")
    print(
        f"    top  NED   {result.mean_top_normalized_edit_distance:6.3f}   "
        "mean normalized edit distance of the reported form"
    )
    print(
        f"    beam NED   {result.mean_beam_best_normalized_edit_distance:6.3f}   "
        "best any retained candidate reached"
    )
    print(
        f"    NED gap    {result.normalized_edit_distance_selection_gap:6.3f}   "
        "distance recoverable by choosing better"
    )
    print(
        f"    B-Cubed F1 {result.mean_top_bcubed_f1:6.3f}   "
        "structural agreement, higher is better"
    )
    if result.oracle == ASSEMBLY:
        print()
        print("  assembly, per node (reports; nothing here is a gate):")
        print(
            f"    unaccounted columns  {result.mean_unaccounted_column_rate:6.3f}   "
            "mean rate; read it against the family's floor, not against 0"
        )
        print(
            f"    cross-branch         "
            f"{result.mean_cross_branch_assembly_rate:6.3f}   "
            f"mean rate, non-zero at {result.nodes_with_cross_branch_assembly} "
            f"of {len(result.residue_policy_choices)} nodes"
        )
        print(
            "    residue policy       "
            + ", ".join(result.residue_policy_choices)
        )
    if overlap is not None:
        outside = overlap["top_exact_outside_bar"]
        print()
        print("  against the selection bar (§7.20; nothing here is a gate):")
        print(
            f"    selection bar  {overlap['selection_bar']:>3}/{result.evaluated}  "
            f"{overlap['selection_bar_rate']:6.1%}   "
            "concepts some daughter already attests exactly"
        )
        print(
            f"    inside it      {overlap['top_exact_inside_bar']:>3}"
            f"/{result.top_exact}          "
            "of this oracle's hits, a daughter had the form already"
        )
        print(
            f"    outside it     {len(outside):>3}"
            f"/{result.top_exact}          "
            "reached with no daughter attesting it: "
            + (", ".join(outside) if outside else "none")
        )
    print()
    print("first 12 misses (reported | gold):")
    for concept_id, got, want in result.misses[:12]:
        print(f"  {concept_id:<10} {' '.join(got):<22} | {' '.join(want)}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input",
        help="A prepared benchmark payload, or the name of a defined benchmark.",
    )
    parser.add_argument("--beam-width", type=int, default=5)
    parser.add_argument(
        "--oracle",
        choices=ORACLES,
        default=CONTEXT_FREE,
        help=(
            "context_free is the measure every recorded baseline used and is "
            "the default for that reason; contextual searches the DSL's own "
            "environments and lands beside it, never in place of it; assembly "
            "commits one proto-phoneme per correspondence set at each node and "
            "runs the real assembler, which is the same question put to the "
            "other architecture."
        ),
    )
    parser.add_argument(
        "--gold-node",
        default=None,
        help=(
            "Which node's gold binding to score against. Defaults to the tree "
            "root's; required where the root carries none."
        ),
    )
    parser.add_argument(
        "--selection-overlap",
        action="store_true",
        help=(
            "Also report how many of this oracle's hits are concepts some "
            "daughter already attests exactly. An oracle can match the "
            "selection bar's count on a different set of concepts, so the "
            "intersection is the part that says whether the architecture "
            "reached anything selection could not."
        ),
    )
    parser.add_argument(
        "--cycle-breaking",
        choices=CYCLE_BREAKING_MODES,
        default=None,
        help=(
            "How to handle ordering cycles: 'drop' (legacy ceiling-v1, default for "
            "in-sample) drops all remaining unorderable rules; 'greedy' (default "
            "for --cv-folds, ceiling-v2-greedy) iteratively drops the min-support "
            "source in each Tarjan SCC until acyclic."
        ),
    )
    parser.add_argument(
        "--cv-folds",
        type=int,
        default=None,
        help=(
            "Run K-fold etymon-cluster-disjoint cross-validation for branch "
            "oracles (context_free or contextual; rejected for assembly)."
        ),
    )
    parser.add_argument(
        "--cv-rule-filter",
        choices=CV_RULE_FILTERS,
        default="none",
        help=(
            "Etymon-support filter applied during CV training: 'none' (default), "
            "'majority_min3' (n >= 3 and x/n > 0.5), or 'ge2hit' (x >= 2 and x/n > 0.5)."
        ),
    )
    parser.add_argument(
        "--units-v2",
        action="store_true",
        help=(
            "Align and assemble via units-v2 partial cognacy (carry_analysis=True) "
            "instead of legacy whole-string mode."
        ),
    )
    parser.add_argument(
        "--strict-internal",
        action="store_true",
        help=(
            "Forbid root gold leakage to internal nodes: internal nodes without "
            "their own attested intermediate target binding run strictly gold-free."
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit one machine-readable object, including the measured source.",
    )
    args = parser.parse_args()
    if args.cv_folds is not None and args.oracle == ASSEMBLY:
        parser.error("--cv-folds cannot be used with --oracle assembly")
    if args.cv_folds is None and args.cv_rule_filter != "none":
        parser.error("--cv-rule-filter requires --cv-folds")
    if args.cv_folds is not None and args.selection_overlap:
        parser.error("--selection-overlap cannot be used with --cv-folds")
    cycle_breaking = (
        (CYCLE_BREAKING_GREEDY if args.cv_folds is not None else CYCLE_BREAKING_DROP)
        if args.cycle_breaking is None
        else args.cycle_breaking
    )
    if args.oracle == ASSEMBLY and cycle_breaking != CYCLE_BREAKING_DROP:
        parser.error("--cycle-breaking greedy cannot be used with --oracle assembly")
    return run(
        _bootstrap.resolve_benchmark(args.input),
        args.beam_width,
        as_json=args.json,
        oracle=args.oracle,
        gold_node_id=args.gold_node,
        selection_overlap=args.selection_overlap,
        cycle_breaking=cycle_breaking,
        cv_folds=args.cv_folds,
        cv_rule_filter=args.cv_rule_filter,
        units_v2=args.units_v2,
        strict_internal=args.strict_internal,
    )


if __name__ == "__main__":
    raise SystemExit(main())
