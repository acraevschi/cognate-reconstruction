"""One bounded, provenance-aware reading for survey and execution.

No reference forms or inferred cognacy enter this module. Every position is
either in a supplied membership or explicitly unknown/structural.
"""

from __future__ import annotations

import heapq
import math
from collections import defaultdict, deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from importlib.metadata import version
from itertools import product
from typing import Any

from pydantic import PrivateAttr

from cognate_reconstruction.alignment.short_ids import (
    format_alignment_id,
    format_analysis_id,
    format_column_id,
    format_revision_tag,
)
from cognate_reconstruction.schemas.common import MORPHOLOGICAL_BOUNDARY_TOKENS
from cognate_reconstruction.schemas.evidence import (
    AssemblyWork, EvidenceColumn, EvidencePiece, FormAnalysis, PieceSource,
    UnitOrderClaim, digest, EVIDENCE_CONTRACT_VERSION,
)
from cognate_reconstruction.schemas.alignment import (
    AlignmentMember, AlignmentResult, CorrespondenceDetail, MultipleAlignmentMap,
)
from cognate_reconstruction.schemas.lexicon import LanguageLexicon, LexicalForm

MAX_UNIT_TUPLES = 4096
MAX_NODE_TUPLES = 65536
MAX_PROJECTED_COLUMNS = 250000


class _EvidenceAssemblyWork(AssemblyWork):
    """`AssemblyWork` carrying tuple-truncation diagnostics without widening wire schema."""

    _retained_tuple_mass: float = PrivateAttr(default=1.0)
    _truncated_tuple_concepts: tuple[str, ...] = PrivateAttr(default=())
    _retained_tuple_mass_by_concept: dict[str, float] = PrivateAttr(default_factory=dict)

    @property
    def retained_tuple_mass(self) -> float:
        return self._retained_tuple_mass

    @property
    def truncated_tuple_concepts(self) -> tuple[str, ...]:
        return self._truncated_tuple_concepts

    @property
    def retained_tuple_mass_by_concept(self) -> dict[str, float]:
        return dict(self._retained_tuple_mass_by_concept)


@dataclass(frozen=True)
class TupleEnumerationResult:
    """Deterministic best-first tuple enumeration result with retained probability mass."""

    tuples: tuple[tuple[LexicalForm, ...], ...]
    total_tuples: int
    retained_tuple_mass: float
    truncated: bool


def _normalized_choice_log_probs(forms: Sequence[LexicalForm]) -> tuple[float, ...]:
    """Return normalized log-probabilities summing to 1.0 in probability space over `forms`."""
    count = len(forms)
    if count == 0:
        return ()
    if count == 1:
        return (0.0,)
    if all(
        form.prior_probability is not None
        and math.isfinite(form.prior_probability)
        and form.prior_probability > 0.0
        for form in forms
    ):
        raw_probs = [float(form.prior_probability) for form in forms]  # type: ignore[arg-type]
        total = math.fsum(raw_probs)
        if total > 0.0 and math.isfinite(total):
            return tuple(math.log(prob / total) for prob in raw_probs)
    if all(
        form.beam_log_score is not None and math.isfinite(form.beam_log_score)
        for form in forms
    ):
        scores = [float(form.beam_log_score) for form in forms]  # type: ignore[arg-type]
        max_score = max(scores)
        shifted = [math.exp(score - max_score) for score in scores]
        log_z = max_score + math.log(math.fsum(shifted))
        return tuple(score - log_z for score in scores)
    uniform = -math.log(count)
    return (uniform,) * count


def _form_tie_key(form: LexicalForm) -> tuple[bool, int, str, tuple[str, ...]]:
    return (
        form.beam_rank is None,
        form.beam_rank if form.beam_rank is not None else 0,
        form.form_id,
        form.segments,
    )


def best_first_product_tuples(
    choices: Sequence[Sequence[LexicalForm]],
    *,
    max_tuples: int,
) -> TupleEnumerationResult:
    """Enumerate up to `max_tuples` highest-probability tuples from the Cartesian product.

    When `∏ |choices[i]| <= max_tuples`, enumerates 100% of tuples identically to
    `itertools.product(*choices)` with `retained_tuple_mass=1.0` and `truncated=False`.
    When exceeded, uses a deterministic best-first min-heap ordered by descending
    `sum(log p_i)` with deterministic tie-breaking by `(beam_rank, form_id, segments)`.
    """
    if max_tuples < 1:
        raise ValueError("max_tuples must be a positive integer")
    groups = tuple(tuple(group) for group in choices)
    if not groups or any(len(group) == 0 for group in groups):
        return TupleEnumerationResult(
            tuples=(), total_tuples=0, retained_tuple_mass=1.0, truncated=False
        )
    total = math.prod(len(group) for group in groups)
    if total <= max_tuples:
        return TupleEnumerationResult(
            tuples=tuple(product(*groups)),
            total_tuples=total,
            retained_tuple_mass=1.0,
            truncated=False,
        )

    # Sort each child's forms by descending log-probability, then deterministic tie-break.
    ordered_groups: list[tuple[LexicalForm, ...]] = []
    ordered_log_ps: list[tuple[float, ...]] = []
    ordered_ties: list[tuple[tuple[bool, int, str, tuple[str, ...]], ...]] = []
    for group in groups:
        raw_log_ps = _normalized_choice_log_probs(group)
        ranked = sorted(
            zip(group, raw_log_ps, strict=True),
            key=lambda item: (-item[1], _form_tie_key(item[0])),
        )
        ordered_groups.append(tuple(form for form, _ in ranked))
        ordered_log_ps.append(tuple(lp for _, lp in ranked))
        ordered_ties.append(tuple(_form_tie_key(form) for form, _ in ranked))

    active_dims = tuple(dim for dim, grp in enumerate(ordered_groups) if len(grp) > 1)
    dim_limits = tuple(len(ordered_groups[dim]) for dim in active_dims)
    base_forms = [grp[0] for grp in ordered_groups]

    def _active_log_p(active_idx: tuple[int, ...]) -> float:
        return math.fsum(
            ordered_log_ps[dim][pos]
            for dim, pos in zip(active_dims, active_idx, strict=True)
        )

    def _active_tie(active_idx: tuple[int, ...]) -> tuple[tuple[bool, int, str, tuple[str, ...]], ...]:
        return tuple(
            ordered_ties[dim][pos]
            for dim, pos in zip(active_dims, active_idx, strict=True)
        )

    start = (0,) * len(active_dims)
    start_lp = _active_log_p(start)
    heap: list[tuple[float, tuple[tuple[bool, int, str, tuple[str, ...]], ...], tuple[int, ...]]] = [
        (-start_lp, _active_tie(start), start)
    ]
    visited: set[tuple[int, ...]] = {start}
    selected: list[tuple[LexicalForm, ...]] = []
    selected_log_ps: list[float] = []

    while heap and len(selected) < max_tuples:
        neg_lp, _tie, active_idx = heapq.heappop(heap)
        selected_log_ps.append(-neg_lp)
        forms_list = list(base_forms)
        for dim, pos in zip(active_dims, active_idx, strict=True):
            forms_list[dim] = ordered_groups[dim][pos]
        selected.append(tuple(forms_list))
        if len(selected) >= max_tuples:
            break
        for slot, (pos, limit) in enumerate(zip(active_idx, dim_limits, strict=True)):
            next_pos = pos + 1
            if next_pos >= limit:
                continue
            nxt = active_idx[:slot] + (next_pos,) + active_idx[slot + 1 :]
            if nxt in visited:
                continue
            visited.add(nxt)
            nxt_lp = _active_log_p(nxt)
            heapq.heappush(heap, (-nxt_lp, _active_tie(nxt), nxt))

    # Exact retained mass fraction in (0, 1] via numerically stable logsumexp.
    max_lp = max(selected_log_ps)
    log_retained = max_lp + math.log(
        math.fsum(math.exp(lp - max_lp) for lp in selected_log_ps)
    )
    retained_mass = min(1.0, max(math.exp(log_retained), 0.0))
    return TupleEnumerationResult(
        tuples=tuple(selected),
        total_tuples=total,
        retained_tuple_mass=retained_mass,
        truncated=True,
    )


def _allocate_budgets(
    raw_counts: Sequence[int],
    cols_per_tuple: Sequence[int],
    *,
    max_total: int,
    max_projected: int,
) -> list[int]:
    """Allocate per-group tuple budgets within `max_total` and `max_projected`."""
    budgets = list(raw_counts)
    total = sum(budgets)
    projected = sum(b * c for b, c in zip(budgets, cols_per_tuple, strict=True))
    if total <= max_total and projected <= max_projected:
        return budgets

    scale_total = (max_total / total) if total > max_total else 1.0
    scale_proj = (max_projected / projected) if projected > max_projected else 1.0
    scale = min(scale_total, scale_proj)
    budgets = [max(1, min(raw, int(math.floor(raw * scale)))) for raw in raw_counts]

    # Top up remaining headroom deterministically if flooring left unused budget.
    def _totals(curr: list[int]) -> tuple[int, int]:
        return sum(curr), sum(b * c for b, c in zip(curr, cols_per_tuple, strict=True))

    cur_total, cur_proj = _totals(budgets)
    # If floor=1 pushed us slightly over a limit, trim largest budgets > 1.
    while (cur_total > max_total or cur_proj > max_projected) and any(b > 1 for b in budgets):
        over_total = max(0, cur_total - max_total)
        over_proj = max(0, cur_proj - max_projected)
        # Pick index with largest (budget * cols_per_tuple, budget) among budget > 1.
        idx = max(
            (i for i, b in enumerate(budgets) if b > 1),
            key=lambda i: (budgets[i] * cols_per_tuple[i], budgets[i], -i),
        )
        col_w = max(1, cols_per_tuple[idx])
        trim_for_proj = math.ceil(over_proj / col_w) if over_proj > 0 else 0
        trim = max(1, min(budgets[idx] - 1, max(over_total, trim_for_proj)))
        budgets[idx] -= trim
        cur_total, cur_proj = _totals(budgets)

    return budgets


@lru_cache(maxsize=1)
def lingpy_version():
    return version("lingpy")


def alignment_identity(aligner):
    return [EVIDENCE_CONTRACT_VERSION, type(aligner).__module__, type(aligner).__qualname__,
            getattr(aligner, "method", "sca"), getattr(aligner, "mode", "global"), lingpy_version()]


def unresolved_source(form, reason):
    """Keep ambiguous annotations as provenance on a usable unknown whole unit."""
    return (FormAnalysis(claim="source", notes=(reason,), pieces=(EvidencePiece(
        unit_id="whole:unknown", kind="whole", segment_indices=tuple(range(len(form.segments))),
        sources=tuple(PieceSource(form_id=form.form_id, membership_id=m.membership_id,
            cognate_set_id=m.cognate_set_id, segment_indices=m.segment_indices or tuple(range(len(form.segments))))
                      for m in form.cognate_memberships),
    ),)),)


def source_analyses(form: LexicalForm) -> tuple[FormAnalysis, ...]:
    if form.analysis is not None:
        return (form.analysis,)
    memberships = form.cognate_memberships
    whole = [item for item in memberships if not item.segment_indices]
    if whole:
        if len(whole) != len(memberships):
            return unresolved_source(form, "mixed whole/slice source annotations; whole-form fallback, cognacy unresolved")
        return tuple(FormAnalysis(pieces=(EvidencePiece(
            unit_id="cog:" + item.cognate_set_id, cognate_set_id=item.cognate_set_id,
            kind="whole", segment_indices=tuple(range(len(form.segments))),
            sources=(PieceSource(form_id=form.form_id, membership_id=item.membership_id,
                                 cognate_set_id=item.cognate_set_id,
                                 segment_indices=tuple(range(len(form.segments)))),),
        ),), claim="source") for item in whole)
    # A single full-span slice has the same geometry as a whole membership,
    # including when it spans an internal `+`/`-` boundary token.
    # Retain its original membership/source identity; do not infer cognacy.
    if len(memberships) == 1 and memberships[0].segment_indices == tuple(range(len(form.segments))):
        item = memberships[0]
        return (FormAnalysis(claim="source", pieces=(EvidencePiece(
            unit_id="cog:" + item.cognate_set_id, cognate_set_id=item.cognate_set_id,
            kind="whole", segment_indices=item.segment_indices,
            sources=(PieceSource(form_id=form.form_id, membership_id=item.membership_id,
                cognate_set_id=item.cognate_set_id, segment_indices=item.segment_indices),),
        ),)),)
    if not memberships:
        return (FormAnalysis(pieces=(EvidencePiece(
            unit_id="cog:" + form.cognate_set_id if form.cognate_set_id else "whole:unknown",
            cognate_set_id=form.cognate_set_id, kind="whole",
            segment_indices=tuple(range(len(form.segments))),
            sources=(PieceSource(form_id=form.form_id, cognate_set_id=form.cognate_set_id,
                                 segment_indices=tuple(range(len(form.segments)))),),
        ),), claim="source"),)
    # Map each segment position to `(membership_idx, membership)` without
    # stripping boundary tokens that explicitly fall inside a SEGMENT_SLICE.
    labels: dict[int, tuple[int, Any]] = {}
    for m_idx, item in enumerate(memberships):
        for index in item.segment_indices:
            if index in labels:
                return unresolved_source(form, "overlapping source memberships; whole-form fallback, cognacy unresolved")
            labels[index] = (m_idx, item)
    # If a single SEGMENT_SLICE membership spans across an unlabeled internal
    # `+`/`-` boundary token (e.g., morpheme-unit slice `1:2` yielding indices
    # `(0, 1, 3, 4)` around `+` at index 2), absorb that internal boundary into
    # the same membership rather than splitting it into duplicate pieces.
    seg_len = len(form.segments)
    pos = 0
    while pos < seg_len:
        if pos not in labels and form.segments[pos] in MORPHOLOGICAL_BOUNDARY_TOKENS:
            run_end = pos + 1
            while (
                run_end < seg_len
                and run_end not in labels
                and form.segments[run_end] in MORPHOLOGICAL_BOUNDARY_TOKENS
            ):
                run_end += 1
            left_entry = labels.get(pos - 1)
            right_entry = labels.get(run_end)
            if (
                left_entry is not None
                and right_entry is not None
                and left_entry[0] == right_entry[0]
            ):
                for b_idx in range(pos, run_end):
                    labels[b_idx] = left_entry
            pos = run_end
        else:
            pos += 1

    # Pass 1: partition segments into contiguous runs and assign occurrence-
    # indexed unit_ids (`cog:<id>`, `cog:<id>#2`, ...) for repeated cognates.
    raw_runs: list[tuple[str, str, str | None, str | None, tuple[int, ...]]] = []
    cog_occurrences: dict[str, int] = defaultdict(int)
    index = 0
    while index < seg_len:
        entry = labels.get(index)
        end = index + 1
        if entry is not None:
            m_idx, item = entry
            while end < seg_len:
                next_entry = labels.get(end)
                if next_entry is None or next_entry[0] != m_idx:
                    break
                end += 1
            cog_id = item.cognate_set_id
            cog_occurrences[cog_id] += 1
            occ = cog_occurrences[cog_id]
            unit_id = f"cog:{cog_id}" if occ == 1 else f"cog:{cog_id}#{occ}"
            raw_runs.append((unit_id, "cognate", cog_id, item.membership_id, tuple(range(index, end))))
        else:
            kind = "boundary" if form.segments[index] in MORPHOLOGICAL_BOUNDARY_TOKENS else "unknown"
            # Unknown material cannot acquire cognacy from its spelling.
            unit_id = f"{kind}:{form.form_id}:{index}"
            raw_runs.append((unit_id, kind, None, None, (index,)))
        index = end

    # Pass 2: canonicalize inter-cognate boundary unit_ids using the adjacent
    # cognate pieces' unit_ids (dropping the surface `+` vs `-` distinction).
    pieces = []
    for run_idx, (unit_id, kind, cognate, membership_id, positions) in enumerate(raw_runs):
        if kind == "boundary" and 0 < run_idx < len(raw_runs) - 1:
            left_run = raw_runs[run_idx - 1]
            right_run = raw_runs[run_idx + 1]
            if left_run[1] == "cognate" and right_run[1] == "cognate":
                unit_id = f"boundary:{left_run[0]}:{right_run[0]}"
        pieces.append(EvidencePiece(unit_id=unit_id, kind=kind, cognate_set_id=cognate,
            segment_indices=positions, sources=(PieceSource(
                form_id=form.form_id, membership_id=membership_id,
                cognate_set_id=cognate, segment_indices=positions),)))
    ids = [piece.unit_id for piece in pieces]
    if len(set(ids)) != len(ids):
        return unresolved_source(form, "discontinuous/repeated source unit; whole-form fallback, supply explicit occurrence analysis")
    return (FormAnalysis(pieces=tuple(pieces), claim="source"),)


def effective_cognate_set_ids(form: LexicalForm) -> tuple[str, ...]:
    """Return active cognate set IDs on a form, preferring `form.analysis` over raw fields.

    `beam_to_lexicon` carries cognate provenance solely on `form.analysis.pieces`,
    and `segment_morphemes(analysis_claim=...)` updates `form.analysis` without
    mutating raw `cognate_memberships`. Reading `form.analysis.pieces` first
    reflects active child beams and segmentation overlays accurately, falling back
    to `form.cognate_set_ids` when `form.analysis` is absent.
    """
    if form.analysis is not None:
        return tuple(
            dict.fromkeys(
                piece.cognate_set_id
                for piece in form.analysis.pieces
                if piece.cognate_set_id
            )
        )
    return form.cognate_set_ids


def matches_cognate_set_filter(
    form: LexicalForm,
    selected_cognates: frozenset[str] | set[str],
) -> bool:
    """Return True when `form` belongs to any requested cognate ID (bare `<id>` or `cog:<id>`)."""
    if not selected_cognates:
        return True
    eff = effective_cognate_set_ids(form)
    return any(
        cid in selected_cognates or f"cog:{cid}" in selected_cognates
        for cid in eff
    )


@dataclass(frozen=True)
class UnitComponent:
    """One connected component of co-occurring morphological/cognate units in a concept."""

    unit_ids: frozenset[str]
    ordered_unit_ids: tuple[str, ...]
    forms_by_child: Mapping[str, tuple[Any, ...]]
    attesting_child_ids: tuple[str, ...]


@dataclass(frozen=True)
class SplitConceptComponentInfo:
    """Pure descriptive summary of one disjoint unit component within a concept."""

    unit_ids: tuple[str, ...]
    cognate_set_ids: tuple[str, ...]
    node_ids: tuple[str, ...]
    form_count: int


@dataclass(frozen=True)
class SplitConceptInfo:
    """Pure descriptive summary of a concept whose forms partition into >= 2 disjoint components."""

    concept_id: str
    component_count: int
    components: tuple[SplitConceptComponentInfo, ...]


def concept_unit_components(
    by_child: Mapping[str, Sequence[Any]],
    child_ids: Sequence[str],
    *,
    get_analysis: Callable[[Any], FormAnalysis],
) -> tuple[UnitComponent, ...]:
    """Partition a concept's child items into exact disjoint unit co-occurrence components.

    Undirected edges connect sequential `piece.unit_id`s within each item's
    `FormAnalysis`, so every item's pieces lie wholly inside one connected
    component (exact disjoint partition with zero form splitting or duplication).

    Strict epistemic separation of `whole:unknown` vs `cog:*`:
    - All forms `whole:unknown`: `|V| == 1` -> 1 component.
    - `whole:unknown` NEVER auto-merges with `cog:*`; it remains its own
      competing component (requiring explicit `segment_morphemes` unification
      if cognate).
    - Single-piece `kind == "cognate"` and `kind == "whole"` are treated
      symmetrically with no `kind`-based cliffs.
    """
    items: list[tuple[str, Any, FormAnalysis]] = []
    for child in child_ids:
        child_items = by_child.get(child)
        if not child_items:
            continue
        for item in child_items:
            items.append((child, item, get_analysis(item)))
    if not items:
        return ()

    adj: dict[str, set[str]] = {}
    first_seen: dict[str, int] = {}
    for _child, _item, analysis in items:
        uids = [piece.unit_id for piece in analysis.pieces]
        for uid in uids:
            if uid not in first_seen:
                first_seen[uid] = len(first_seen)
                adj[uid] = set()
        for left, right in zip(uids, uids[1:]):
            if left != right:
                adj[left].add(right)
                adj[right].add(left)

    visited: set[str] = set()
    unit_to_comp_idx: dict[str, int] = {}
    comp_meta: list[tuple[frozenset[str], tuple[str, ...]]] = []
    for seed in first_seen:
        if seed in visited:
            continue
        queue: deque[str] = deque([seed])
        visited.add(seed)
        comp_nodes: list[str] = []
        while queue:
            current = queue.popleft()
            comp_nodes.append(current)
            for nxt in sorted(adj[current], key=first_seen.__getitem__):
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)
        ordered = tuple(sorted(comp_nodes, key=first_seen.__getitem__))
        comp_set = frozenset(ordered)
        comp_idx = len(comp_meta)
        for uid in ordered:
            unit_to_comp_idx[uid] = comp_idx
        comp_meta.append((comp_set, ordered))

    forms_by_comp: list[dict[str, list[Any]]] = [defaultdict(list) for _ in comp_meta]
    for child, item, analysis in items:
        comp_idx = unit_to_comp_idx[analysis.pieces[0].unit_id]
        forms_by_comp[comp_idx][child].append(item)

    components: list[UnitComponent] = []
    for (unit_ids, ordered_unit_ids), by_ch in zip(comp_meta, forms_by_comp, strict=True):
        attesting = tuple(ch for ch in child_ids if ch in by_ch)
        forms_map = {ch: tuple(by_ch[ch]) for ch in attesting}
        components.append(
            UnitComponent(
                unit_ids=unit_ids,
                ordered_unit_ids=ordered_unit_ids,
                forms_by_child=forms_map,
                attesting_child_ids=attesting,
            )
        )
    return tuple(components)


def filter_lexicon_by_beam_top_k(
    lexicon: LanguageLexicon,
    top_k: int | None,
) -> LanguageLexicon:
    """Retain observed leaf forms and reconstructed beam candidates with rank <= top_k."""
    if top_k is None:
        return lexicon
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("survey_child_beam_top_k must be a positive integer or None")
    filtered = tuple(
        form
        for form in lexicon.forms
        if form.beam_rank is None or form.beam_rank <= top_k
    )
    if len(filtered) == len(lexicon.forms):
        return lexicon
    return lexicon.model_copy(update={"forms": filtered})


def describe_split_cognate_concepts(
    lexicons: Sequence[LanguageLexicon],
    child_ids: Sequence[str],
    *,
    concept_ids: Sequence[str] | set[str] | frozenset[str] | None = None,
    max_concepts: int = 25,
    survey_child_beam_top_k: int | None = None,
) -> tuple[tuple[SplitConceptInfo, ...], int]:
    """Describe concepts whose forms partition into >= 2 disjoint unit co-occurrence components."""
    from cognate_reconstruction.traversal.beam import beam_to_lexicon, make_leaf_beam

    filtered_lexicons = tuple(
        filter_lexicon_by_beam_top_k(lexicon, survey_child_beam_top_k)
        for lexicon in lexicons
    )
    canonical = tuple(
        beam_to_lexicon(
            make_leaf_beam(
                lexicon,
                beam_width=max(
                    1, sum(len(source_analyses(form)) for form in lexicon.forms)
                ),
            )
        )
        for lexicon in filtered_lexicons
    )
    canonical = expanded_lexicons(canonical)
    ordered_children = tuple(child_ids)
    selected = set(concept_ids) if concept_ids else None
    by_concept: dict[str, dict[str, list[LexicalForm]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for lexicon in canonical:
        for form in lexicon.forms:
            if selected is not None and form.concept_id not in selected:
                continue
            by_concept[form.concept_id][lexicon.variety_id].append(form)

    splits: list[SplitConceptInfo] = []
    for concept, children in sorted(by_concept.items()):
        if len(children) < 2:
            continue
        components = concept_unit_components(
            children, ordered_children, get_analysis=lambda f: f.analysis
        )
        if len(components) < 2:
            continue
        comp_infos: list[SplitConceptComponentInfo] = []
        for comp in components:
            unit_ids = tuple(sorted(comp.unit_ids))
            cog_ids = tuple(
                sorted(
                    {
                        cid
                        for forms in comp.forms_by_child.values()
                        for form in forms
                        for cid in effective_cognate_set_ids(form)
                    }
                )
            )
            form_count = sum(len(forms) for forms in comp.forms_by_child.values())
            comp_infos.append(
                SplitConceptComponentInfo(
                    unit_ids=unit_ids,
                    cognate_set_ids=cog_ids,
                    node_ids=comp.attesting_child_ids,
                    form_count=form_count,
                )
            )
        comp_infos.sort(key=lambda item: (-len(item.node_ids), item.unit_ids))
        splits.append(
            SplitConceptInfo(
                concept_id=concept,
                component_count=len(comp_infos),
                components=tuple(comp_infos),
            )
        )
    return tuple(splits[:max_concepts]), len(splits)


def semantic_form(form: LexicalForm) -> object:
    return [form.segments, form.analysis.model_dump(mode="json") if form.analysis else None]


def expanded_lexicons(lexicons):
    return tuple(lexicon.model_copy(update={"forms": tuple(
        form.model_copy(update={"analysis": analysis})
        for form in lexicon.forms for analysis in source_analyses(form)
    )}) for lexicon in lexicons)


def _unit_order(forms, explicit: UnitOrderClaim | None):
    units = {piece.unit_id for form in forms for piece in form.analysis.pieces}
    if explicit:
        if not units <= set(explicit.unit_ids):
            raise ValueError(f"unit order for {explicit.concept_id} must include {sorted(units)}")
        # One claim may order the union of alternative analyses. Projection
        # retains every unit present in this tuple, without selecting an analysis.
        return tuple(unit for unit in explicit.unit_ids if unit in units)
    edges = {unit: set() for unit in units}
    first_seen = {}
    for form in forms:
        ids = [piece.unit_id for piece in form.analysis.pieces]
        for unit in ids:
            first_seen.setdefault(unit, len(first_seen))
        for left, right in zip(ids, ids[1:]):
            edges[right].add(left)
    order = []
    while edges:
        ready = [unit for unit, predecessors in edges.items() if not predecessors]
        if not ready:
            raise ValueError(f"conflicting unit orders in concept {forms[0].concept_id}; "
                             f"supply unit_orders with these unit_ids and rationale: {sorted(units)}")
        # Disconnected material is kept in child/source order; this is an
        # unresolved serialization order, never evidence of ancestral order.
        unit = min(ready, key=first_seen.get)
        order.append(unit)
        del edges[unit]
        for predecessors in edges.values():
            predecessors.discard(unit)
    return tuple(order)


def align_tuple(forms, child_ids, aligner, *, unit_order=None, overrides=(),
                overlay_ids=(None, None), cache=None, counters=None):
    """All columns of a tuple, preserving each unit and each source position."""
    cache = {} if cache is None else cache
    rank_by_child = {form.variety_id: form.beam_rank for form in forms}
    key = digest([alignment_identity(aligner), forms[0].concept_id, child_ids, [semantic_form(form) for form in forms],
                  unit_order.model_dump(mode="json") if unit_order else None,
                  [item.model_dump(mode="json") for item in overrides], overlay_ids])
    if key in cache:
        if counters is not None: counters["cache_hits"] += 1
        cached = cache[key]
        if any(
            member.beam_rank != rank_by_child.get(member.variety_id)
            for member in cached.members
        ):
            return cached.model_copy(
                update={
                    "members": tuple(
                        member.model_copy(
                            update={"beam_rank": rank_by_child.get(member.variety_id)}
                        )
                        for member in cached.members
                    )
                }
            )
        return cached
    entries = defaultdict(dict)
    for form in forms:
        for piece in form.analysis.pieces:
            entries[piece.unit_id][form.variety_id] = (form, piece)
    order = _unit_order(forms, unit_order)
    flat = {child: [] for child in child_ids}
    columns = []
    for unit in order:
        present = entries[unit]
        if len({piece.cognate_set_id for _, piece in present.values()}) > 1 and unit != "whole:unknown":
            raise ValueError(f"unit {unit!r} carries conflicting cognate claims in concept {forms[0].concept_id}; "
                             "supply a consistent explicit analysis_claim or keep separate unknown units")
        scope = unit  # Occurrence/cognacy scope never stands for phonological recurrence.
        tokens = {
            child: tuple(form.segments[i] for i in piece.segment_indices)
            for child, (form, piece) in present.items()
        }
        selected_override = next(
            (
                item
                for item in overrides
                if item.concept_id == forms[0].concept_id
                and len(item.rows) == len(child_ids)
                and (item.unit_id == unit or (item.unit_id is None and len(order) == 1))
                and (
                    not item.analysis_ids
                    or (
                        len(item.analysis_ids) == len(child_ids)
                        and all(
                            (
                                item.analysis_ids[idx]
                                in (
                                    format_analysis_id(
                                        digest(present[child][0].analysis.model_dump(mode="json"))
                                    ),
                                    digest(present[child][0].analysis.model_dump(mode="json")),
                                )
                            )
                            if child in present
                            else item.analysis_ids[idx] is None
                            for idx, child in enumerate(child_ids)
                        )
                    )
                )
                and all(
                    tuple(t for t in item.rows[idx] if t is not None)
                    == tokens.get(child, ())
                    for idx, child in enumerate(child_ids)
                )
            ),
            None,
        )
        if selected_override:
            rows = dict(zip(child_ids, selected_override.rows, strict=True))
            if any(tuple(t for t in rows[child] if t is not None) != tokens.get(child, ()) for child in child_ids):
                raise ValueError("realignment no longer matches this candidate analysis; realign the exact unit again")
        elif len(present) == 1:
            rows = tokens
        else:
            lexicons = tuple(LanguageLexicon(variety_id=child, name=child, forms=(LexicalForm(
                form_id=form.form_id, variety_id=child, concept_id=form.concept_id, segments=tokens[child],
            ),)) for child, (form, _) in present.items())
            result = aligner.align_multiple(lexicons, (), respect_cognate_sets=False,
                                           correspondence_detail=CorrespondenceDetail.SUMMARY)
            if counters is not None: counters["alignment_calls"] += 1
            rows = {member.variety_id: member.aligned_segments for alignment in result.alignments
                    for member in alignment.members if not member.is_anchor}
        width = max(map(len, rows.values()), default=0)
        indices = {child: iter(piece.segment_indices) for child, (_, piece) in present.items()}
        for column in range(width):
            sources = []
            for child in child_ids:
                token = rows.get(child, (None,) * width)[column]
                flat[child].append(token)
                if token is not None:
                    form, piece = present[child]
                    position = next(indices[child])
                    matched_source = next(
                        (
                            source
                            for source in piece.sources
                            if source.form_id == form.form_id
                            and (not source.segment_indices or position in source.segment_indices)
                        ),
                        None,
                    ) or next(
                        (source for source in piece.sources if source.form_id == form.form_id),
                        None,
                    )
                    if (
                        matched_source is None
                        and form.beam_rank is None
                        and form.analysis is not None
                        and form.analysis.claim == "source"
                        and piece.sources
                    ):
                        pos_sources = [
                            source
                            for source in piece.sources
                            if not source.segment_indices or position in source.segment_indices
                        ]
                        cand_sources = pos_sources or list(piece.sources)
                        if len({(s.form_id, s.membership_id) for s in cand_sources}) == 1:
                            matched_source = cand_sources[0]
                    sources.append(PieceSource(form_id=matched_source.form_id if matched_source is not None else form.form_id,
                                               cognate_set_id=piece.cognate_set_id,
                                               membership_id=matched_source.membership_id if matched_source is not None else None,
                                               segment_indices=(position,)))
            columns.append(EvidenceColumn(column_id=format_column_id(key, len(columns)),
                                          unit_id=unit, scope_id=scope,
                                          etymon_id=next((p.cognate_set_id for _, p in present.values()), None),
                                          kind=next(iter(present.values()))[1].kind, sources=tuple(sources)))
    # A whole-word override on several units cannot silently erase their labels.
    if any(item.unit_id is None for item in overrides) and len(order) > 1:
        raise ValueError("partial evidence requires realign.unit_id; survey/preview names each unit")
    result = AlignmentResult(alignment_id=format_alignment_id(key), concept_id=forms[0].concept_id,
        members=tuple(AlignmentMember(form_id=next((f.form_id for f in forms if f.variety_id == child),
                                                   "missing:" + child), variety_id=child,
                     concept_id=forms[0].concept_id, analysis_id=next((format_analysis_id(digest(f.analysis.model_dump(mode="json"))) for f in forms if f.variety_id == child), None),
                     aligned_segments=tuple(flat[child]),
                     beam_rank=rank_by_child.get(child)) for child in child_ids),
        evidence_columns=tuple(columns), method=getattr(aligner, "method", "sca"), mode=getattr(aligner, "mode", "global"))
    cache[key] = result
    return result


def evidence_map(lexicons, aligner, *, unit_orders=(), overrides=(), overlay_ids=(None, None),
                 max_tuples=MAX_UNIT_TUPLES, cache=None, survey_child_beam_top_k: int | None = None,
                 diagnostics: dict[str, Any] | None = None,
                 canonical_child_ids: Sequence[str] | None = None,
                 evidence_contract_version: str = EVIDENCE_CONTRACT_VERSION):
    # Source histories with the same unit claims merge in beams. Apply that
    # same canonicalization before surveying, retaining their merged sources,
    # original leaf/beam form_id provenance, and child-beam rank/prior ordering.
    from cognate_reconstruction.traversal.beam import make_leaf_beam, beam_to_lexicon
    filtered_lexicons = tuple(
        filter_lexicon_by_beam_top_k(lexicon, survey_child_beam_top_k)
        for lexicon in lexicons
    )
    form_meta_by_lexicon: list[
        dict[
            tuple[str, tuple[str, ...], str],
            tuple[str, int | None, float | None, float | None, int],
        ]
    ] = []
    for lexicon in filtered_lexicons:
        meta: dict[
            tuple[str, tuple[str, ...], str],
            tuple[str, int | None, float | None, float | None, int],
        ] = {}
        for input_idx, form in enumerate(lexicon.forms):
            for analysis in source_analyses(form):
                meta_key = (form.concept_id, form.segments, analysis.compatibility_key())
                prev = meta.get(meta_key)
                if prev is None or (
                    form.beam_rank is not None
                    and (prev[1] is None or form.beam_rank < prev[1])
                ):
                    meta[meta_key] = (
                        form.form_id,
                        form.beam_rank,
                        form.beam_log_score,
                        form.prior_probability,
                        prev[4] if prev is not None else input_idx,
                    )
        form_meta_by_lexicon.append(meta)
    lexicons = tuple(beam_to_lexicon(make_leaf_beam(lexicon,
        beam_width=max(1, sum(len(source_analyses(form)) for form in lexicon.forms)))) for lexicon in filtered_lexicons)
    lexicons = expanded_lexicons(lexicons)
    reattached: list[LanguageLexicon] = []
    for lexicon, meta in zip(lexicons, form_meta_by_lexicon, strict=True):
        forms_with_order: list[tuple[tuple[Any, ...], LexicalForm]] = []
        for fallback_idx, form in enumerate(lexicon.forms):
            meta_key = (
                form.concept_id,
                form.segments,
                form.analysis.compatibility_key() if form.analysis is not None else "",
            )
            entry = meta.get(meta_key)
            if entry is not None:
                orig_form_id, beam_rank, beam_log_score, prior_prob, input_idx = entry
                restored = form.model_copy(
                    update={
                        "form_id": orig_form_id,
                        "beam_rank": beam_rank,
                        "beam_log_score": beam_log_score,
                        "prior_probability": prior_prob,
                    }
                )
                sort_key = (
                    restored.concept_id,
                    beam_rank is None,
                    beam_rank if beam_rank is not None else 0,
                    input_idx,
                    restored.segments,
                    restored.form_id,
                )
            else:
                restored = form
                sort_key = (
                    restored.concept_id,
                    True,
                    0,
                    len(meta) + fallback_idx,
                    restored.segments,
                    restored.form_id,
                )
            forms_with_order.append((sort_key, restored))
        forms_with_order.sort(key=lambda item: item[0])
        reattached.append(
            lexicon.model_copy(
                update={"forms": tuple(form for _, form in forms_with_order)}
            )
        )
    lexicons = tuple(reattached)
    child_ids = tuple(lexicon.variety_id for lexicon in lexicons)
    by_concept = defaultdict(lambda: defaultdict(list))
    for lexicon in lexicons:
        for form in lexicon.forms:
            by_concept[form.concept_id][lexicon.variety_id].append(form)

    if len({claim.concept_id for claim in unit_orders}) != len(unit_orders):
        raise ValueError("unit_orders may name each concept only once")
    orders = {claim.concept_id: claim for claim in unit_orders}
    # Every claim enters the evidence revision, so one naming no concept here
    # would change every set identifier without changing any column. A claim
    # for a present concept must already list all its units (_unit_order).
    if unknown := sorted({claim.concept_id for claim in unit_orders} - set(by_concept)):
        raise ValueError(f"unit_orders names {unknown}, which have no form here; concept_ids are "
                         f"{sorted(by_concept)}. Omit unit_orders unless a concept's units conflict in order")

    components_by_concept: dict[str, tuple[UnitComponent, ...]] = {}
    # Collect per-group enumeration tasks so concept-level `max_tuples` and
    # node-level `MAX_NODE_TUPLES` / `MAX_PROJECTED_COLUMNS` are handled via
    # deterministic best-first allocation instead of crashing polytomies.
    enum_groups: list[dict[str, Any]] = []
    for concept, children in sorted(by_concept.items()):
        if len(children) < 2:
            continue
        components = concept_unit_components(
            children, child_ids, get_analysis=lambda f: f.analysis
        )
        components_by_concept[concept] = components
        explicit = orders.get(concept)
        if len(components) == 1:
            choices = [tuple(children[child]) for child in child_ids if child in children]
            raw_count = math.prod(len(c) for c in choices)
            cols_per_tuple = sum(max(len(f.segments) for f in c) for c in choices)
            concept_budget = min(raw_count, max_tuples)
            enum_groups.append(
                {
                    "concept": concept,
                    "choices": choices,
                    "raw_count": raw_count,
                    "concept_budget": concept_budget,
                    "cols_per_tuple": cols_per_tuple,
                    "unit_order": explicit,
                }
            )
        else:
            aligned_components = [
                comp for comp in components if len(comp.attesting_child_ids) >= 2
            ]
            if explicit is not None:
                explicit_units = set(explicit.unit_ids)
                if not any(comp.unit_ids & explicit_units for comp in aligned_components):
                    raise ValueError(
                        f"unit order for {explicit.concept_id} does not match any multi-child "
                        f"aligned component; available aligned component units are "
                        f"{[sorted(comp.unit_ids) for comp in aligned_components]}"
                    )
            if not aligned_components:
                continue
            comp_raws = [
                math.prod(len(comp.forms_by_child[ch]) for ch in comp.attesting_child_ids)
                for comp in aligned_components
            ]
            comp_cols = [
                sum(
                    max(len(form.segments) for form in comp.forms_by_child[ch])
                    for ch in comp.attesting_child_ids
                )
                for comp in aligned_components
            ]
            comp_budgets = _allocate_budgets(
                comp_raws,
                comp_cols,
                max_total=max_tuples,
                max_projected=max_tuples * max(1, max(comp_cols)),
            )
            for comp, raw_count, cols_per_tuple, comp_budget in zip(
                aligned_components, comp_raws, comp_cols, comp_budgets, strict=True
            ):
                comp_order = (
                    explicit
                    if (explicit is not None and (comp.unit_ids & set(explicit.unit_ids)))
                    else None
                )
                choices = [
                    tuple(comp.forms_by_child[child])
                    for child in comp.attesting_child_ids
                ]
                enum_groups.append(
                    {
                        "concept": concept,
                        "choices": choices,
                        "raw_count": raw_count,
                        "concept_budget": comp_budget,
                        "cols_per_tuple": cols_per_tuple,
                        "unit_order": comp_order,
                    }
                )

    final_budgets = _allocate_budgets(
        [g["concept_budget"] for g in enum_groups],
        [g["cols_per_tuple"] for g in enum_groups],
        max_total=MAX_NODE_TUPLES,
        max_projected=MAX_PROJECTED_COLUMNS,
    )
    projected = sum(
        budget * g["cols_per_tuple"]
        for budget, g in zip(final_budgets, enum_groups, strict=True)
    )

    counters = {"projected_columns": projected, "candidate_tuples": 0, "alignment_calls": 0, "cache_hits": 0}
    alignments = []
    cache = {} if cache is None else cache
    truncated_concepts: set[str] = set()
    concept_mass_lists: dict[str, list[float]] = defaultdict(list)
    concept_retained_counts: dict[str, int] = defaultdict(int)
    all_group_masses: list[float] = []

    for group, budget in zip(enum_groups, final_budgets, strict=True):
        concept = group["concept"]
        concept_overrides = tuple(item for item in overrides if item.concept_id == concept)
        enum_result = best_first_product_tuples(group["choices"], max_tuples=budget)
        if enum_result.truncated:
            truncated_concepts.add(concept)
        concept_mass_lists[concept].append(enum_result.retained_tuple_mass)
        all_group_masses.append(enum_result.retained_tuple_mass)
        concept_retained_counts[concept] += len(enum_result.tuples)
        for forms in enum_result.tuples:
            counters["candidate_tuples"] += 1
            alignments.append(
                align_tuple(
                    forms,
                    child_ids,
                    aligner,
                    unit_order=group["unit_order"],
                    overrides=concept_overrides,
                    overlay_ids=overlay_ids,
                    cache=cache,
                    counters=counters,
                )
            )

    retained_tuple_mass = (
        min(1.0, math.fsum(all_group_masses) / len(all_group_masses))
        if all_group_masses
        else 1.0
    )
    retained_mass_by_concept = {
        concept: min(1.0, math.fsum(masses) / len(masses))
        for concept, masses in sorted(concept_mass_lists.items())
    }
    truncated_tuple_concepts = tuple(sorted(truncated_concepts))

    if diagnostics is not None:
        diagnostics["retained_tuple_mass"] = retained_tuple_mass
        diagnostics["truncated_tuple_concepts"] = truncated_tuple_concepts
        diagnostics["retained_tuple_mass_by_concept"] = retained_mass_by_concept

    concept_revisions: dict[str, str] = {}
    if evidence_contract_version == "units-v3":
        align_id = alignment_identity(aligner)
        orders_by_concept = {
            c.concept_id: c.model_dump(mode="json") for c in unit_orders
        }
        overrides_by_concept: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for ov in overrides:
            overrides_by_concept[ov.concept_id].append(ov.model_dump(mode="json"))
        all_concepts = sorted(
            {f.concept_id for l in lexicons for f in l.forms}
            | set(orders_by_concept)
            | set(overrides_by_concept)
        )
        for concept in all_concepts:
            c_forms = [
                (
                    l.variety_id,
                    sorted(
                        [semantic_form(f) for f in l.forms if f.concept_id == concept],
                        key=digest,
                    ),
                )
                for l in lexicons
            ]
            c_comps = components_by_concept.get(concept, ())
            c_payload: list[Any] = [
                "units-v3",
                align_id,
                child_ids,
                concept,
                c_forms,
                orders_by_concept.get(concept),
                sorted(overrides_by_concept.get(concept, ()), key=digest),
            ]
            if len(c_comps) > 1:
                c_payload.append([sorted(comp.unit_ids) for comp in c_comps])
            if concept in truncated_concepts:
                c_payload.append(["truncated", concept_retained_counts[concept]])
            concept_revisions[concept] = digest(c_payload)
        revision = digest(
            ["units-v3-merkle", child_ids, sorted(concept_revisions.items())]
        )
        base_rev_tag = ""
        rev_tag = ""
    else:
        revision_payload: list[Any] = [
            alignment_identity(aligner),
            child_ids,
            [(l.variety_id, sorted([(f.concept_id, semantic_form(f)) for f in l.forms], key=digest)) for l in lexicons],
            overlay_ids,
            [c.model_dump(mode="json") for c in unit_orders],
            [o.model_dump(mode="json") for o in overrides],
        ]
        multi_component_partitions = [
            (concept, [sorted(comp.unit_ids) for comp in comps])
            for concept, comps in sorted(components_by_concept.items())
            if len(comps) > 1
        ]
        if multi_component_partitions:
            revision_payload.append(["p0_components_v1", multi_component_partitions])
        if truncated_tuple_concepts:
            revision_payload.append(
                [
                    "best_first_truncation_v1",
                    [(c, concept_retained_counts[c]) for c in truncated_tuple_concepts],
                ]
            )
        revision = digest(revision_payload)
        base_rev_tag = format_revision_tag(
            segmentation_overlay_id=overlay_ids[0],
            alignment_overlay_id=overlay_ids[1],
            unit_orders=unit_orders,
            has_raw_overrides=bool(overrides),
            evidence_revision=revision,
        )
        rev_tag = format_revision_tag(
            segmentation_overlay_id=overlay_ids[0],
            alignment_overlay_id=overlay_ids[1],
            unit_orders=unit_orders,
            has_raw_overrides=bool(overrides),
            evidence_revision=revision,
            scope_columns=child_ids,
            canonical_columns=canonical_child_ids,
        )
    work = _EvidenceAssemblyWork(**counters)
    work._retained_tuple_mass = retained_tuple_mass
    work._truncated_tuple_concepts = truncated_tuple_concepts
    work._retained_tuple_mass_by_concept = retained_mass_by_concept
    result_map = MultipleAlignmentMap(
        variety_ids=child_ids,
        alignments=tuple(alignments),
        pairwise_correspondences=(),
        detail=CorrespondenceDetail.SUMMARY,
        evidence_revision=revision,
    )
    object.__setattr__(result_map, "_id_revision_tag", rev_tag)
    object.__setattr__(result_map, "_id_base_revision_tag", base_rev_tag)
    object.__setattr__(result_map, "_concept_revisions", concept_revisions)
    object.__setattr__(result_map, "_contract_version", evidence_contract_version)
    return result_map, work
