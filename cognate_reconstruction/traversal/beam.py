"""Numerically stable beam construction, merging, and pruning."""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from cognate_reconstruction.schemas.beam import (
    CandidateDerivation,
    ConceptCandidateDistribution,
    NodeBeamState,
    ReconstructionCandidate,
)
from cognate_reconstruction.schemas.lexicon import LanguageLexicon, LexicalForm
from cognate_reconstruction.alignment.units import source_analyses
from cognate_reconstruction.schemas.evidence import digest, merge_compatible_analyses

RawCandidate = tuple[tuple[str, ...], float, CandidateDerivation]

DEFAULT_SURVEY_CHILD_BEAM_TOP_K = 3
"""Default child-beam rank cap for reconstructed internal children during survey/assembly."""


@dataclass(frozen=True)
class BeamPolicy:
    """Opt-in column scoring and tie/residue expansion policy for proto-assembly.

    All options default to off/None so existing assembly trajectories and
    configuration digests stay bit-for-bit identical unless opted in.
    """

    normalize_column_outcomes: bool = False
    soft_unequal_alternatives: bool = False
    expand_single_unit_residue_ties: bool = False
    tied_confidence_threshold: float | None = None
    survey_child_beam_top_k: int | None = None
    max_group_deviations: int | None = None
    peripheral_residue_policy: Literal["witness_default", "cladistic_tie"] = (
        "witness_default"
    )

    def __post_init__(self) -> None:
        for flag_name in (
            "normalize_column_outcomes",
            "soft_unequal_alternatives",
            "expand_single_unit_residue_ties",
        ):
            if not isinstance(getattr(self, flag_name), bool):
                raise ValueError(f"{flag_name} must be a bool")
        threshold = self.tied_confidence_threshold
        if threshold is not None:
            if (
                isinstance(threshold, bool)
                or not isinstance(threshold, (int, float))
                or not math.isfinite(threshold)
                or not (0.0 <= threshold <= 1.0)
            ):
                raise ValueError(
                    "tied_confidence_threshold must be finite and in (0, 1] (or 0.0/None)"
                )
            if threshold == 0.0:
                object.__setattr__(self, "tied_confidence_threshold", None)
            else:
                object.__setattr__(self, "tied_confidence_threshold", float(threshold))
        top_k = self.survey_child_beam_top_k
        if top_k is not None:
            if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
                raise ValueError(
                    "survey_child_beam_top_k must be a positive integer or None"
                )
        max_dev = self.max_group_deviations
        if max_dev is not None:
            if isinstance(max_dev, bool) or not isinstance(max_dev, int) or max_dev < 0:
                raise ValueError(
                    "max_group_deviations must be a non-negative integer or None"
                )
        if self.peripheral_residue_policy not in ("witness_default", "cladistic_tie"):
            raise ValueError(
                "peripheral_residue_policy must be 'witness_default' or 'cladistic_tie'"
            )

    @property
    def is_default(self) -> bool:
        return (
            not self.normalize_column_outcomes
            and not self.soft_unequal_alternatives
            and not self.expand_single_unit_residue_ties
            and self.tied_confidence_threshold is None
            and self.survey_child_beam_top_k is None
            and self.max_group_deviations is None
            and self.peripheral_residue_policy == "witness_default"
        )

    def settings_dict(self) -> dict[str, Any]:
        """Return only non-default entries for configuration hashing and metadata."""
        settings: dict[str, Any] = {}
        if self.normalize_column_outcomes:
            settings["normalize_column_outcomes"] = True
        if self.soft_unequal_alternatives:
            settings["soft_unequal_alternatives"] = True
        if self.expand_single_unit_residue_ties:
            settings["expand_single_unit_residue_ties"] = True
        if self.tied_confidence_threshold is not None:
            settings["tied_confidence_threshold"] = self.tied_confidence_threshold
        if self.survey_child_beam_top_k is not None:
            settings["survey_child_beam_top_k"] = self.survey_child_beam_top_k
        if self.max_group_deviations is not None:
            settings["max_group_deviations"] = self.max_group_deviations
        if self.peripheral_residue_policy != "witness_default":
            settings["peripheral_residue_policy"] = self.peripheral_residue_policy
        return settings

    def assembler_kwargs(self) -> dict[str, Any]:
        """Return keyword arguments matching `ProtoInventoryAssembler.__init__`."""
        return {
            "normalize_column_outcomes": self.normalize_column_outcomes,
            "soft_unequal_alternatives": self.soft_unequal_alternatives,
            "expand_single_unit_residue_ties": self.expand_single_unit_residue_ties,
            "tied_confidence_threshold": self.tied_confidence_threshold,
            "survey_child_beam_top_k": self.survey_child_beam_top_k,
            "max_group_deviations": self.max_group_deviations,
            "peripheral_residue_policy": self.peripheral_residue_policy,
        }

TIE_BREAK_POLICY = "segment-lexicographic"
FEATURE_NATURALNESS_TIE_BREAK_POLICY = "feature-naturalness-v1"
SUPPORTED_TIE_BREAK_POLICIES = (
    TIE_BREAK_POLICY,
    FEATURE_NATURALNESS_TIE_BREAK_POLICY,
)
"""How equal-mass candidates are ordered, chosen rather than inherited.

Candidates that score exactly the same still have to come out of the sort in
some order, and whichever comes first wins the node. That order used to be a
side effect of putting `segments` in the sort key for determinism; naming it
makes it a decision someone can disagree with.

The policy is: **ascending lexicographic order of the segment tuple, by Unicode
code point.** It is arbitrary. It is not parsimony, not markedness, not
directionality, and it carries no linguistic claim whatsoever — under it `a W a`
beats `a k a` because `W` sorts before `k`, which is a fact about Unicode and
about nothing else.

It is kept because reproducibility is worth more here than a guess: the same
inputs must produce the same beam on every machine and every run, and an
arbitrary rule stated out loud is safer than a plausible-sounding rule that
would quietly encode a theory of sound change into the scorer. Choosing among
equally supported reconstructions on linguistic grounds is a real problem and a
separate one — it belongs with directionality, not in a sort key.

Ties reaching this policy are now rarer than they were: branch support weighting
in `traversal/reconstructor.py` separates candidates the flat branch penalty used
to leave exactly equal. What remains genuinely tied — two branches, one each —
is decided here, blindly and on purpose.
"""


def _logsumexp(values: Iterable[float]) -> float:
    materialized = sorted(values)
    maximum = materialized[-1]
    return maximum + math.log(sum(math.exp(value - maximum) for value in materialized))


def _candidate_id(node_id: str, concept_id: str, segments: tuple[str, ...]) -> str:
    digest = hashlib.sha256("\u241f".join(segments).encode()).hexdigest()[:12]
    return f"{node_id}:{concept_id}:{digest}"


TIE_BREAK_EPSILON = 1e-9
"""Log-mass difference below which two candidates count as tied.

Exact ties come out bit-identical when the arithmetic is symmetric, but log-sum-
exp over differently ordered inputs need not be, so equality is not tested with
`==`. The tolerance is far below any score difference the scorer produces on
purpose and far above float noise.
"""


def _tie_break_key(segments: tuple[str, ...]) -> tuple[str, ...]:
    """The `TIE_BREAK_POLICY` sort key: the segment tuple itself."""
    return segments


def decided_by_tie_break(distribution: ConceptCandidateDistribution) -> bool:
    """Was this concept's reported form chosen by `TIE_BREAK_POLICY`?

    True when the top two candidates carry the same mass, so the winner was
    picked by segment order and nothing else. Counting these is the only way a
    reader can tell an evidenced reconstruction from an arbitrary one — the beam
    prints two probabilities of 0.50 either way, and on the Polynesian benchmark
    this fires on 22 of 46 concepts at one leaf-adjacent binary node.

    A report, never a score: nothing consumes it, and a tie is not a defect. It
    is the honest output when the evidence genuinely does not separate two
    reconstructions.
    """
    candidates = distribution.candidates
    if len(candidates) < 2:
        return False
    return abs(candidates[0].log_score - candidates[1].log_score) < TIE_BREAK_EPSILON


def _is_simplex_stem(segments: Sequence[str]) -> bool:
    """Heuristic distinguishing unaffixed/non-reduplicated simplex stems from affixed/reduplicated forms."""
    if not segments:
        return False
    if any(tok in {"+", "-"} for tok in segments):
        return False
    # Check exact full reduplication (e.g. ('ʔ','o','n','e','ʔ','o','n','e')).
    n = len(segments)
    if n >= 4 and n % 2 == 0 and tuple(segments[: n // 2]) == tuple(segments[n // 2 :]):
        return False
    return True


@dataclass(frozen=True)
class AdaptiveBeamRetentionPolicy:
    """Retains cumulative mass >= ``target_cumulative_mass`` in ``[min_candidates, max_candidates]``
    plus a reserved simplex-stem diversity slot preventing truncation of simplex stems."""

    target_cumulative_mass: float = 0.98
    min_candidates: int = 3
    max_candidates: int = 12
    reserve_simplex_stem_slot: bool = True

    def __post_init__(self) -> None:
        if not (0.0 < self.target_cumulative_mass <= 1.0):
            raise ValueError("target_cumulative_mass must be in (0.0, 1.0]")
        if self.min_candidates < 1 or self.max_candidates < self.min_candidates:
            raise ValueError("require 1 <= min_candidates <= max_candidates")

    def select(
        self,
        bucketed: Sequence[tuple[tuple[tuple[str, ...], str], float]],
    ) -> list[tuple[tuple[tuple[str, ...], str], float]]:
        """Select retained entries from sorted ``(key, log_score)`` pairs."""
        if not bucketed:
            return []
        if len(bucketed) <= self.min_candidates:
            return list(bucketed)

        total_lse = _logsumexp(score for _, score in bucketed)
        selected: list[tuple[tuple[tuple[str, ...], str], float]] = []
        cum_mass = 0.0
        for idx, entry in enumerate(bucketed):
            if idx >= self.max_candidates:
                break
            selected.append(entry)
            cum_mass += math.exp(min(0.0, entry[1] - total_lse))
            if len(selected) >= self.min_candidates and cum_mass >= self.target_cumulative_mass:
                break

        if self.reserve_simplex_stem_slot and len(bucketed) > len(selected):
            has_simplex = any(_is_simplex_stem(entry[0][0]) for entry in selected)
            if not has_simplex:
                # Find the highest-scoring simplex stem remaining outside the cutoff.
                best_simplex = next(
                    (entry for entry in bucketed[len(selected) :] if _is_simplex_stem(entry[0][0])),
                    None,
                )
                if best_simplex is not None:
                    if len(selected) < self.max_candidates:
                        selected.append(best_simplex)
                    else:
                        selected[-1] = best_simplex
        return selected


def normalize_and_prune(
    node_id: str,
    concept_id: str,
    raw_candidates: Iterable[RawCandidate],
    *,
    beam_width: int,
    tie_break_policy: str = TIE_BREAK_POLICY,
    naturalness_scorer: Callable[[tuple[str, ...]], float] | None = None,
    daughter_forms: Sequence[Sequence[str]] = (),
    adaptive_retention: AdaptiveBeamRetentionPolicy | None = None,
) -> ConceptCandidateDistribution:
    """Merge identical strings, retain top N (or adaptive mass) by log mass, and normalize.

    Ordering is by descending log mass. Equal masses within ``TIE_BREAK_EPSILON``
    are broken by ``tie_break_policy``:
    - ``"segment-lexicographic"`` (default, bit-identical legacy fixed-tree policy), or
    - ``"feature-naturalness-v1"`` (28-feature directional naturalness prior,
      falling back to lexicographic order only on exact naturalness ties).
    """
    if tie_break_policy not in SUPPORTED_TIE_BREAK_POLICIES:
        raise ValueError(
            f"Unsupported tie_break_policy {tie_break_policy!r}; expected one of {SUPPORTED_TIE_BREAK_POLICIES}"
        )
    grouped_scores: dict[tuple, list[float]] = defaultdict(list)
    grouped_derivations: dict[tuple, list[CandidateDerivation]] = defaultdict(list)
    analyses = {}
    for segments, log_score, derivation in raw_candidates:
        if not segments or not math.isfinite(log_score):
            continue
        key = (segments, derivation.analysis.compatibility_key() if derivation.analysis else "")
        analyses.setdefault(key, []).append(derivation.analysis)
        grouped_scores[key].append(log_score)
        grouped_derivations[key].append(derivation)
    if not grouped_scores:
        raise ValueError(f"no viable candidates for concept {concept_id!r}")
    scored = sorted(
        ((key, _logsumexp(scores)) for key, scores in grouped_scores.items()),
        key=lambda item: -item[1],
    )

    scorer = naturalness_scorer
    if tie_break_policy == FEATURE_NATURALNESS_TIE_BREAK_POLICY and scorer is None and daughter_forms:
        from cognate_reconstruction.phonology.naturalness import candidate_naturalness_score

        scorer = lambda segs: candidate_naturalness_score(segs, daughter_forms)

    def _flush_bucket(entries: list[tuple[tuple, float]]) -> list[tuple[tuple, float]]:
        if tie_break_policy == FEATURE_NATURALNESS_TIE_BREAK_POLICY and scorer is not None:
            entries.sort(
                key=lambda entry: (
                    -round(float(scorer(entry[0][0])), 9),
                    _tie_break_key(entry[0][0]),
                    entry[0][1],
                )
            )
        else:
            entries.sort(key=lambda entry: (_tie_break_key(entry[0][0]), entry[0][1]))
        if len(entries) <= 1:
            return entries
        # Snap tied candidates within TIE_BREAK_EPSILON to the bucket's exact
        # mean log-score so ConceptCandidateDistribution's descending-probability
        # invariant holds cleanly after tie-breaking.
        snapped = math.fsum(score for _, score in entries) / len(entries)
        return [(key, snapped) for key, _ in entries]

    bucketed: list[tuple[tuple, float]] = []
    bucket: list[tuple[tuple, float]] = []
    anchor_score: float | None = None
    for item in scored:
        if anchor_score is None or (anchor_score - item[1]) < TIE_BREAK_EPSILON:
            if anchor_score is None:
                anchor_score = item[1]
            bucket.append(item)
        else:
            bucketed.extend(_flush_bucket(bucket))
            bucket = [item]
            anchor_score = item[1]
    if bucket:
        bucketed.extend(_flush_bucket(bucket))
    if adaptive_retention is not None:
        merged = adaptive_retention.select(bucketed)
    else:
        merged = bucketed[:beam_width]
    normalizer = _logsumexp(score for _, score in merged)
    candidates = tuple(
        ReconstructionCandidate(
            candidate_id=(_candidate_id(node_id, concept_id, key[0])
                          + (":" + digest(key[1]) if key[1] else "")),
            segments=key[0],
            analysis=merge_compatible_analyses(analyses[key]),
            probability=math.exp(min(0.0, score - normalizer)),
            log_score=min(0.0, score - normalizer),
            derivations=tuple(grouped_derivations[key]),
        )
        for key, score in merged
    )
    retained_count = len(merged)
    return ConceptCandidateDistribution(concept_id=concept_id, candidates=candidates,
        pre_prune_candidate_count=len(grouped_scores) if any(a[0] is not None for a in analyses.values()) else None,
        pruned_candidate_count=max(0, len(grouped_scores) - retained_count) if any(a[0] is not None for a in analyses.values()) else None)


def make_leaf_beam(lexicon: LanguageLexicon, *, beam_width: int, carry_analysis: bool = True) -> NodeBeamState:
    """Represent observed forms as an initial per-concept distribution."""
    by_concept = defaultdict(list)
    for form in lexicon.forms:
        for analysis in source_analyses(form) if carry_analysis else (None,):
            by_concept[form.concept_id].append((form, analysis))
    distributions = []
    for concept_id, readings in sorted(by_concept.items()):
        log_prior = -math.log(len(readings))
        raw = ((form.segments, log_prior, CandidateDerivation(
            derivation_id=f"observed:{lexicon.variety_id}:{concept_id}:{index}",
            child_candidate_ids=(), analysis=analysis, note="observed leaf form",
        )) for index, (form, analysis) in enumerate(readings))
        distributions.append(normalize_and_prune(lexicon.variety_id, concept_id, raw,
                                                beam_width=beam_width))
    return NodeBeamState(
        node_id=lexicon.variety_id,
        distributions=tuple(distributions),
        beam_width=beam_width,
    )


def beam_to_lexicon(beam: NodeBeamState) -> LanguageLexicon:
    """Expose every retained candidate as a read-only node lexicon."""
    is_reconstructed = beam.source_child_ids is not None
    return LanguageLexicon(
        variety_id=beam.node_id,
        name=beam.node_id,
        forms=tuple(
            LexicalForm(
                form_id=candidate.candidate_id,
                variety_id=beam.node_id,
                concept_id=distribution.concept_id,
                segments=candidate.segments,
                analysis=candidate.analysis,
                beam_rank=rank if is_reconstructed else None,
                beam_log_score=candidate.log_score if is_reconstructed else None,
                prior_probability=candidate.probability if is_reconstructed else None,
            )
            for distribution in beam.distributions
            for rank, candidate in enumerate(distribution.candidates, start=1)
        ),
    )
