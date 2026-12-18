"""Pure-Python 28-feature BIPA + LexStat-PMI cold-start cognate clustering.

Strictly pure Python (zero ``scipy``, zero ``lingpy`` private ``_get_distances`` calls,
zero gold cognacy leakage). Operates exclusively on input-visible phonetic segments and
produces deterministic, high-precision cold-start ``CognateClusterState`` entries
(``cg1, cg2, ...``) at default threshold ``tau_seed = 0.62``.
"""

from __future__ import annotations

import math
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from cognate_reconstruction.alignment.short_ids import WorkspaceIdAllocator
from cognate_reconstruction.phonology.features import (
    feature_distance,
    sequence_feature_ned,
)
from cognate_reconstruction.schemas.common import MORPHOLOGICAL_BOUNDARY_TOKENS
from cognate_reconstruction.schemas.wordlist_input import WordlistInput
from cognate_reconstruction.schemas.workspace import CognateClusterState

DEFAULT_TAU_SEED: float = 0.62
DEFAULT_BORDERLINE_MIN: float = 0.25

_PHON_DIST_SCALE: float = 0.14
_MAJOR_CLASS_DIST_THRESHOLD: float = 0.45
_GAP_PENALTY: float = -0.35
_SIGMOID_SLOPE: float = 5.0
_SIGMOID_CENTER: float = 0.22
_PMI_SMOOTHING_ALPHA: float = 0.5
_PMI_RAMP_CONCEPTS: float = 12.0


@dataclass(frozen=True)
class CognacyFormRecord:
    """Normalized phonetic form record consumed by ``LexStatPmiScorer``."""

    form_id: str
    taxon_id: str
    concept_id: str
    segments: tuple[str, ...]


def _normalize_phonetic_segments(segments: Sequence[str]) -> tuple[str, ...]:
    return tuple(
        unicodedata.normalize("NFC", tok)
        for tok in segments
        if tok not in MORPHOLOGICAL_BOUNDARY_TOKENS
    )


def _phonetic_segment_score(seg_a: str, seg_b: str) -> float:
    """Calibrated 28-feature BIPA segment-pair score in ``[-1.5, +1.0]``."""
    if seg_a == seg_b:
        return 1.0
    dist = feature_distance(seg_a, seg_b)
    if dist >= _MAJOR_CLASS_DIST_THRESHOLD:
        return -1.5
    return max(-1.5, min(1.0, 1.0 - (dist / _PHON_DIST_SCALE)))


def _nw_align(
    seq_a: Sequence[str],
    seq_b: Sequence[str],
    pair_score_fn: object,
    *,
    gap_penalty: float = _GAP_PENALTY,
) -> tuple[float, list[tuple[str, str]]]:
    """Deterministic global Needleman-Wunsch alignment returning ``(score, matched_pairs)``."""
    n = len(seq_a)
    m = len(seq_b)
    if n == 0 and m == 0:
        return 0.0, []
    if n == 0 or m == 0:
        return gap_penalty * float(max(n, m)), []

    # Dynamic programming table + backpointers (0=diag, 1=up, 2=left)
    dp: list[list[float]] = [[0.0] * (m + 1) for _ in range(n + 1)]
    bt: list[list[int]] = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i * gap_penalty
        bt[i][0] = 1
    for j in range(1, m + 1):
        dp[0][j] = j * gap_penalty
        bt[0][j] = 2

    score_call = pair_score_fn  # type: ignore[assignment]
    for i in range(1, n + 1):
        a_i = seq_a[i - 1]
        row_dp = dp[i]
        prev_dp = dp[i - 1]
        row_bt = bt[i]
        for j in range(1, m + 1):
            diag = prev_dp[j - 1] + score_call(a_i, seq_b[j - 1])
            up = prev_dp[j] + gap_penalty
            left = row_dp[j - 1] + gap_penalty
            if diag >= up and diag >= left:
                row_dp[j] = diag
                row_bt[j] = 0
            elif up >= left:
                row_dp[j] = up
                row_bt[j] = 1
            else:
                row_dp[j] = left
                row_bt[j] = 2

    pairs: list[tuple[str, str]] = []
    i, j = n, m
    while i > 0 or j > 0:
        move = bt[i][j]
        if move == 0 and i > 0 and j > 0:
            pairs.append((seq_a[i - 1], seq_b[j - 1]))
            i -= 1
            j -= 1
        elif move == 1 and i > 0:
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    return dp[n][m], pairs


class LexStatPmiScorer:
    """Two-pass pure-Python 28-feature BIPA + corpus LexStat-PMI cognacy scorer."""

    def __init__(self, records: Sequence[CognacyFormRecord]) -> None:
        self._records: tuple[CognacyFormRecord, ...] = tuple(records)
        self._records_by_id: dict[str, CognacyFormRecord] = {
            r.form_id: r for r in self._records
        }
        self._bg_prob: dict[str, dict[str, float]] = {}
        self._pmi_tables: dict[tuple[str, str], dict[tuple[str, str], float]] = {}
        self._pair_confidence: dict[tuple[str, str], float] = {}
        self._pair_cache: dict[tuple[str, str], float] = {}
        self._fit()

    def _fit(self) -> None:
        # 1. Background unigram segment distributions per taxon across the entire corpus.
        seg_counts_by_taxon: dict[str, Counter[str]] = defaultdict(Counter)
        by_concept_taxon: dict[str, dict[str, list[CognacyFormRecord]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for rec in self._records:
            if not rec.segments:
                continue
            seg_counts_by_taxon[rec.taxon_id].update(rec.segments)
            by_concept_taxon[rec.concept_id][rec.taxon_id].append(rec)

        for tid, counts in seg_counts_by_taxon.items():
            total = float(sum(counts.values()))
            if total > 0.0:
                self._bg_prob[tid] = {seg: c / total for seg, c in counts.items()}
            else:
                self._bg_prob[tid] = {}

        # 2. Pass 1: Phonetic pre-alignment across all same-concept pairs per taxon pair (t1 < t2).
        obs_counts: dict[tuple[str, str], dict[tuple[str, str], float]] = defaultdict(
            lambda: defaultdict(float)
        )
        total_weight: dict[tuple[str, str], float] = defaultdict(float)
        shared_concepts: dict[tuple[str, str], int] = defaultdict(int)

        for _cid, taxon_map in sorted(by_concept_taxon.items()):
            taxa = sorted(taxon_map.keys())
            for i in range(len(taxa)):
                t1 = taxa[i]
                forms1 = taxon_map[t1]
                for j in range(i + 1, len(taxa)):
                    t2 = taxa[j]
                    forms2 = taxon_map[t2]
                    pair_key = (t1, t2)
                    shared_concepts[pair_key] += 1
                    # Best phonetic pair for this concept informs correspondence PMI cleanly.
                    best_weight = 0.0
                    best_pairs: list[tuple[str, str]] = []
                    for f1 in forms1:
                        for f2 in forms2:
                            raw_score, aligned = _nw_align(
                                f1.segments, f2.segments, _phonetic_segment_score
                            )
                            denom = float(max(1, max(len(f1.segments), len(f2.segments))))
                            norm = raw_score / denom
                            # Only pairs with plausible phonetic correspondence weight the PMI matrix.
                            weight = max(0.0, min(1.0, (norm + 0.15) / 1.15))
                            if weight > best_weight:
                                best_weight = weight
                                best_pairs = aligned
                    if best_weight > 0.0 and best_pairs:
                        bucket = obs_counts[pair_key]
                        for seg_a, seg_b in best_pairs:
                            bucket[(seg_a, seg_b)] += best_weight
                            total_weight[pair_key] += best_weight

        # 3. Compile smoothed PMI log-odds tables per canonical taxon pair (t1 < t2).
        for pair_key, bucket in obs_counts.items():
            t1, t2 = pair_key
            tot_w = total_weight[pair_key]
            if tot_w <= 0.0:
                continue
            bg1 = self._bg_prob.get(t1, {})
            bg2 = self._bg_prob.get(t2, {})
            table: dict[tuple[str, str], float] = {}
            for (seg_a, seg_b), obs in bucket.items():
                p1 = bg1.get(seg_a, 1e-4)
                p2 = bg2.get(seg_b, 1e-4)
                expected = tot_w * p1 * p2
                pmi = math.log2(
                    (obs + _PMI_SMOOTHING_ALPHA) / (expected + _PMI_SMOOTHING_ALPHA)
                )
                table[(seg_a, seg_b)] = pmi
            self._pmi_tables[pair_key] = table
            self._pair_confidence[pair_key] = min(
                1.0, shared_concepts[pair_key] / _PMI_RAMP_CONCEPTS
            )

    def _combined_segment_score(
        self,
        taxon_a: str,
        seg_a: str,
        taxon_b: str,
        seg_b: str,
    ) -> float:
        base = _phonetic_segment_score(seg_a, seg_b)
        if seg_a != seg_b and feature_distance(seg_a, seg_b) >= _MAJOR_CLASS_DIST_THRESHOLD:
            return base
        if taxon_a == taxon_b:
            return base
        if taxon_a < taxon_b:
            pair_key = (taxon_a, taxon_b)
            seg_key = (seg_a, seg_b)
        else:
            pair_key = (taxon_b, taxon_a)
            seg_key = (seg_b, seg_a)
        table = self._pmi_tables.get(pair_key)
        if not table:
            return base
        pmi = table.get(seg_key)
        if pmi is None:
            return base
        conf = self._pair_confidence.get(pair_key, 0.0)
        boost = conf * max(-0.35, min(1.25, 0.35 * pmi))
        return min(1.25, max(-1.5, base + boost))

    def score_segments(
        self,
        taxon_a: str,
        segs_a: Sequence[str],
        taxon_b: str,
        segs_b: Sequence[str],
    ) -> float:
        """Return calibrated LexStat-PMI cognacy probability in ``[0.0, 1.0]``."""
        norm_a = _normalize_phonetic_segments(segs_a)
        norm_b = _normalize_phonetic_segments(segs_b)
        if not norm_a or not norm_b:
            return 0.0
        if norm_a == norm_b:
            return 1.0

        def _seg_fn(sa: str, sb: str) -> float:
            return self._combined_segment_score(taxon_a, sa, taxon_b, sb)

        nw_score, _ = _nw_align(norm_a, norm_b, _seg_fn, gap_penalty=_GAP_PENALTY)
        denom = float(max(len(norm_a), len(norm_b)))
        norm_score = nw_score / denom
        logit = _SIGMOID_SLOPE * (norm_score - _SIGMOID_CENTER)
        if logit >= 30.0:
            prob = 1.0
        elif logit <= -30.0:
            prob = 0.0
        else:
            prob = 1.0 / (1.0 + math.exp(-logit))
        return round(min(1.0, max(0.0, prob)), 6)

    def score_forms(self, form_a_id: str, form_b_id: str) -> float:
        """Return cached calibrated LexStat-PMI cognacy probability for two form IDs."""
        if form_a_id == form_b_id:
            return 1.0
        key = (form_a_id, form_b_id) if form_a_id < form_b_id else (form_b_id, form_a_id)
        cached = self._pair_cache.get(key)
        if cached is not None:
            return cached
        rec_a = self._records_by_id.get(form_a_id)
        rec_b = self._records_by_id.get(form_b_id)
        if rec_a is None or rec_b is None:
            return 0.0
        val = self.score_segments(
            rec_a.taxon_id, rec_a.segments, rec_b.taxon_id, rec_b.segments
        )
        self._pair_cache[key] = val
        return val

    def feature_ned(self, form_a_id: str, form_b_id: str) -> float:
        rec_a = self._records_by_id.get(form_a_id)
        rec_b = self._records_by_id.get(form_b_id)
        if rec_a is None or rec_b is None:
            return 1.0
        return round(sequence_feature_ned(rec_a.segments, rec_b.segments), 6)


def _agglomerative_average_linkage_cluster(
    form_ids: Sequence[str],
    scorer: LexStatPmiScorer,
    *,
    tau_seed: float = DEFAULT_TAU_SEED,
) -> list[tuple[str, ...]]:
    """Pure-Python deterministic average-linkage (UPGMA) clustering at threshold ``tau_seed``."""
    ordered = sorted(form_ids)
    if not ordered:
        return []
    clusters: list[list[str]] = [[fid] for fid in ordered]
    if len(clusters) <= 1:
        return [tuple(clusters[0])]

    while len(clusters) > 1:
        best_sim = -1.0
        best_pair: tuple[int, int] | None = None
        for i in range(len(clusters)):
            ci = clusters[i]
            for j in range(i + 1, len(clusters)):
                cj = clusters[j]
                total = 0.0
                count = 0
                for fa in ci:
                    for fb in cj:
                        total += scorer.score_forms(fa, fb)
                        count += 1
                mean_sim = total / float(count) if count else 0.0
                if mean_sim > best_sim + 1e-12 or (
                    abs(mean_sim - best_sim) <= 1e-12
                    and best_pair is not None
                    and (ci[0], cj[0]) < (clusters[best_pair[0]][0], clusters[best_pair[1]][0])
                ):
                    best_sim = mean_sim
                    best_pair = (i, j)
        if best_pair is None or best_sim < tau_seed:
            break
        i, j = best_pair
        merged = sorted(clusters[i] + clusters[j])
        clusters[i] = merged
        clusters.pop(j)

    clusters.sort(key=lambda grp: grp[0])
    return [tuple(grp) for grp in clusters]


def bootstrap_cognate_clusters(
    wordlist_input: WordlistInput,
    *,
    id_allocator: WorkspaceIdAllocator,
    excluded_form_ids: frozenset[str] = frozenset(),
    tau_seed: float = DEFAULT_TAU_SEED,
    segment_overrides: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, CognateClusterState]:
    """Deterministically seed cold-start cognate clusters (``cg1..``) at ``tau_seed = 0.62``.

    Excludes ``relic_archaism`` witness duplicates and any ``excluded_form_ids`` (e.g.,
    pre-tagged loans from ``PartialStructuredPriors.known_loan_form_ids``).
    """
    records: list[CognacyFormRecord] = []
    by_concept: dict[str, list[str]] = defaultdict(list)

    for form in wordlist_input.forms:
        if form.form_id in excluded_form_ids:
            continue
        if form.witness_role == "relic_archaism":
            continue
        raw_segs = (
            segment_overrides[form.form_id]
            if segment_overrides and form.form_id in segment_overrides
            else form.segments
        )
        phon = _normalize_phonetic_segments(raw_segs)
        if not phon:
            continue
        records.append(
            CognacyFormRecord(
                form_id=form.form_id,
                taxon_id=form.taxon_id,
                concept_id=form.concept_id,
                segments=phon,
            )
        )
        by_concept[form.concept_id].append(form.form_id)

    scorer = LexStatPmiScorer(records)
    clusters: dict[str, CognateClusterState] = {}

    for concept_id in sorted(by_concept.keys()):
        grouped = _agglomerative_average_linkage_cluster(
            by_concept[concept_id], scorer, tau_seed=tau_seed
        )
        for member_fids in grouped:
            cg_id = id_allocator.next_cognate_cluster_id()
            clusters[cg_id] = CognateClusterState(
                cluster_id=cg_id,
                concept_id=concept_id,
                form_ids=member_fids,
                origin="bootstrap",
                rationale=(
                    f"Cold-start 28-feature BIPA + LexStat-PMI cluster "
                    f"(tau_seed={tau_seed:.2f}, n={len(member_fids)})."
                ),
                updated_at_rev=0,
            )

    return clusters


__all__ = [
    "CognacyFormRecord",
    "DEFAULT_BORDERLINE_MIN",
    "DEFAULT_TAU_SEED",
    "LexStatPmiScorer",
    "bootstrap_cognate_clusters",
]
