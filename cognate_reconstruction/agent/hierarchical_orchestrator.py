"""3-Stage Composable ``HierarchicalFamilyOrchestrator`` for Macro-Family Scaling (> 15 Taxa).

Implements §9.1–§9.4 of the v3.2 architecture:
- Automatic threshold policy (``hierarchical_threshold: int = 15``):
  * ``len(wordlist_input.taxa) <= hierarchical_threshold``: delegates cleanly to a
    single continuous ``FamilySessionOrchestrator`` (zero hierarchical overhead).
  * ``len(wordlist_input.taxa) > hierarchical_threshold``: runs the 3-Stage protocol:
    1. **Stage 1 (Macro-Triage Session):** Computes 28-feature BIPA + LexStat-PMI
       similarity matrix and shared-innovation support across all M taxa; obtains a
       rationale-first ``MacroTriagePartition`` (via bounded Stage-1 LLM session with
       ``commit_macro_triage`` or deterministic isolate-preserving UPGMA triage);
       keeps divergent/uncertain isolates flat as ``origin="attested"``; persists
       ``<run_dir>/triage_manifest.json``.
    2. **Stage 2 (Isolated Clade Sub-Sessions):** Executes each Fat Clade in its own
       fresh 0-token ``FamilySessionOrchestrator`` (``rev=0``), saves
       ``<run_dir>/subsessions/<subsession_id>/checkpoint.json`` (``FamilyCheckpoint`` v4.0)
       and ``dossier.json`` (``PromotedCladeDossier`` with top-K, ``ambiguous_slots``,
       stripped intra-clade loans, and conservative ``relic_archaism`` witnesses).
    3. **Stage 3 (Deep-Time Root Session & Stitching):** Composes Stage-3
       ``WordlistInput`` (recursively decomposing if Stage 3 itself exceeds
       ``hierarchical_threshold``), runs deep-time ``FamilySessionOrchestrator`` with
       ``inspect_clade_witnesses`` & ``revise_promoted_proto_form`` auto-registered,
       runs ``stitch_hierarchical_workspace(...)``, verifies whole-family derivation
       and ``R07 real_run_substance_v2``, and writes ``<run_dir>/checkpoint.json``,
       ``<run_dir>/hierarchical_manifest.json``, ``<run_dir>/synthphylo_submission.json``,
       and ``<run_dir>/substance_v2_audit.json``.
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
import time
import uuid
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from cognate_reconstruction.agent.compaction import (
    DEFAULT_CLOUD_COMPACTION_WATERMARK_TOKENS,
)
from cognate_reconstruction.agent.family_orchestrator import (
    DEFAULT_FAMILY_SYSTEM_INSTRUCTIONS,
    FamilySessionOrchestrator,
    FamilySessionResult,
)
from cognate_reconstruction.agent.orchestrator import (
    AgentLoopLimitError,
    RunBudgetExceeded,
    RunCancelled,
    validate_unknown_cost_reserve_usd,
)
from cognate_reconstruction.agent.providers.errors import (
    ProviderError,
    normalized_provider_error,
)
from cognate_reconstruction.agent.providers.protocol import LLMProvider
from cognate_reconstruction.agent.schemas import (
    LLMMessage,
    MessageRole,
    SessionUsageTotals,
)
from cognate_reconstruction.agent.tools.ask_linguist import (
    DEFAULT_MAX_ASK_LINGUIST_CALLS,
    DEFAULT_MIN_TURNS_BETWEEN_ASKS,
)
from cognate_reconstruction.agent.tools.promotion_tools import (
    MacroTriageContext,
    macro_triage_tool_registry,
)
from cognate_reconstruction.cognacy.bootstrap import (
    DEFAULT_TAU_SEED,
    CognacyFormRecord,
    LexStatPmiScorer,
)
from cognate_reconstruction.evaluation.substance_critic import (
    RealRunSubstanceV2Report,
    evaluate_real_run_substance_v2,
)
from cognate_reconstruction.evaluation.synthphylo_eval import (
    workspace_to_synthphylo_submission,
)
from cognate_reconstruction.forward.verifier import verify_family_derivation
from cognate_reconstruction.hitl.events import WorkspaceEventBus
from cognate_reconstruction.hitl.intervention import (
    AskLinguistResponder,
    InterventionQueue,
    RoutedInterventionDispatcher,
)
from cognate_reconstruction.hitl.ui_trace import UITraceWriter
from cognate_reconstruction.schemas.workspace import WorkspaceEvent
from cognate_reconstruction.schemas.common import NonEmptyStr, WorkbenchModel
from cognate_reconstruction.schemas.forward import VerifyFamilyDerivationResult
from cognate_reconstruction.schemas.promotion import (
    HierarchicalRunManifest,
    HierarchicalSubsessionRecord,
    MacroTriageCladeSpec,
    MacroTriagePartition,
    PromotedCladeDossier,
)
from cognate_reconstruction.schemas.wordlist_input import WordlistInput
from cognate_reconstruction.schemas.workspace import (
    NodeProtoLexiconState,
    WorkingBoard,
)
from cognate_reconstruction.traversal.checkpoint import (
    CHECKPOINT_SCHEMA_VERSION_V4,
    CheckpointStore,
    FamilyCheckpoint,
)
from cognate_reconstruction.workspace.promotion import (
    compile_promoted_clade_dossier,
    compose_stage3_wordlist_input,
    slice_wordlist_input_for_taxa,
    stitch_hierarchical_workspace,
)
from cognate_reconstruction.workspace.state import EventListener, FamilyWorkspace

DEFAULT_HIERARCHICAL_THRESHOLD = 15

SubsessionProviderFactory = Callable[
    [Literal["stage1", "stage2", "stage3"], str, str, WordlistInput],
    LLMProvider,
]


# ---------------------------------------------------------------------------
# Stage-1 Macro-Triage Diagnostics & Pure-Python Isolate-Preserving Triage
# ---------------------------------------------------------------------------


class TaxonNeighborSummary(WorkbenchModel):
    """Compact per-taxon macro-triage neighborhood summary for Stage-1 partitioning."""

    taxon_id: NonEmptyStr
    max_neighbor_similarity: float = Field(ge=0.0, le=1.0)
    nearest_neighbors: tuple[tuple[NonEmptyStr, float], ...] = ()
    shared_innovation_degree: float = Field(default=0.0, ge=0.0)
    isolate_candidate: bool = False


class MacroTriageDiagnostics(WorkbenchModel):
    """Pure-Python 28-feature BIPA + LexStat-PMI + shared-innovation triage matrix."""

    dataset_id: NonEmptyStr
    taxon_ids: tuple[NonEmptyStr, ...]
    concept_count: int = Field(ge=1)
    pairwise_similarity: dict[str, dict[str, float]]
    lexstat_pmi_similarity: dict[str, dict[str, float]]
    shared_innovation_counts: dict[str, dict[str, int]]
    taxon_summaries: tuple[TaxonNeighborSummary, ...]
    suggested_merge_threshold: float = Field(ge=0.0, le=1.0)


def compute_macro_triage_diagnostics(
    wordlist_input: WordlistInput,
) -> MacroTriageDiagnostics:
    """Compute 28-feature BIPA + LexStat-PMI + shared-innovation similarity matrix across all M taxa."""
    taxa = list(wordlist_input.taxon_ids)
    records: list[CognacyFormRecord] = []
    forms_by_concept_taxon: dict[str, dict[str, list[CognacyFormRecord]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for form in wordlist_input.forms:
        if form.witness_role == "relic_archaism":
            continue
        phon = form.phonetic_segments
        if not phon:
            continue
        rec = CognacyFormRecord(
            form_id=form.form_id,
            taxon_id=form.taxon_id,
            concept_id=form.concept_id,
            segments=phon,
        )
        records.append(rec)
        forms_by_concept_taxon[form.concept_id][form.taxon_id].append(rec)

    scorer = LexStatPmiScorer(records)

    lex_sum: dict[tuple[str, str], float] = defaultdict(float)
    bipa_sum: dict[tuple[str, str], float] = defaultdict(float)
    pair_n: dict[tuple[str, str], int] = defaultdict(int)
    innov_counts: dict[tuple[str, str], int] = defaultdict(int)
    innov_opportunities: dict[tuple[str, str], int] = defaultdict(int)

    n_taxa = len(taxa)
    max_innov_group = max(2, int(math.floor(0.48 * n_taxa)))

    for _cid, by_taxon in sorted(forms_by_concept_taxon.items()):
        present = sorted(by_taxon.keys())
        if len(present) < 2:
            continue

        # 1. Pairwise LexStat-PMI + surface 28-feature BIPA similarity
        for i in range(len(present)):
            t1 = present[i]
            f1_list = by_taxon[t1]
            for j in range(i + 1, len(present)):
                t2 = present[j]
                f2_list = by_taxon[t2]
                best_lex = 0.0
                best_bipa = 0.0
                for f1 in f1_list:
                    for f2 in f2_list:
                        ls = scorer.score_forms(f1.form_id, f2.form_id)
                        bs = max(0.0, 1.0 - scorer.feature_ned(f1.form_id, f2.form_id))
                        if ls > best_lex:
                            best_lex = ls
                        if bs > best_bipa:
                            best_bipa = bs
                pk = (t1, t2)
                lex_sum[pk] += best_lex
                bipa_sum[pk] += best_bipa
                pair_n[pk] += 1

        # 2. Macro-level shared phonological innovation signals (derived non-majority
        # onset/medial/final segment states shared by 2..48% of attested taxa)
        # Position signatures: onset (0), first vowel / slot 1, and coda (-1)
        pos_maps: list[dict[str, set[str]]] = [defaultdict(set), defaultdict(set), defaultdict(set)]
        for tid in present:
            segs = by_taxon[tid][0].segments
            if segs:
                pos_maps[0][segs[0]].add(tid)
                if len(segs) >= 2:
                    pos_maps[1][segs[1]].add(tid)
                pos_maps[2][segs[-1]].add(tid)

        for pmap in pos_maps:
            if len(pmap) < 2:
                continue
            # Count shared non-majority segment groups (size 2..max_innov_group)
            for _seg, group_taxa in pmap.items():
                if 2 <= len(group_taxa) <= max_innov_group:
                    gt = sorted(group_taxa)
                    for i in range(len(gt)):
                        for j in range(i + 1, len(gt)):
                            innov_counts[(gt[i], gt[j])] += 1
            for i in range(len(present)):
                for j in range(i + 1, len(present)):
                    innov_opportunities[(present[i], present[j])] += 1

    pairwise_sim: dict[str, dict[str, float]] = {t: {t: 1.0} for t in taxa}
    lexstat_sim: dict[str, dict[str, float]] = {t: {t: 1.0} for t in taxa}
    shared_innov: dict[str, dict[str, int]] = {t: {t: 0} for t in taxa}
    all_off_diag: list[float] = []

    for i in range(len(taxa)):
        t1 = taxa[i]
        for j in range(i + 1, len(taxa)):
            t2 = taxa[j]
            pk = (t1, t2) if t1 < t2 else (t2, t1)
            cnt = pair_n.get(pk, 0)
            l_sim = lex_sum[pk] / cnt if cnt else 0.0
            b_sim = bipa_sum[pk] / cnt if cnt else 0.0
            opp = max(1, innov_opportunities.get(pk, 0))
            in_c = innov_counts.get(pk, 0)
            # Saturating shared-innovation ratio (scaled smoothly into [0, 1])
            in_ratio = min(1.0, (2.2 * in_c) / opp)
            combined = round(
                max(0.0, min(1.0, 0.45 * l_sim + 0.35 * b_sim + 0.20 * in_ratio)),
                4,
            )
            l_round = round(max(0.0, min(1.0, l_sim)), 4)
            pairwise_sim[t1][t2] = combined
            pairwise_sim[t2][t1] = combined
            lexstat_sim[t1][t2] = l_round
            lexstat_sim[t2][t1] = l_round
            shared_innov[t1][t2] = in_c
            shared_innov[t2][t1] = in_c
            all_off_diag.append(combined)

    # Compute adaptive merge threshold from distribution of pairwise & nearest-neighbor sims
    nn_by_taxon: dict[str, float] = {}
    for t in taxa:
        others = [pairwise_sim[t][u] for u in taxa if u != t]
        nn_by_taxon[t] = max(others) if others else 0.0

    nn_vals = sorted(nn_by_taxon.values())
    med_nn = statistics.median(nn_vals) if nn_vals else 0.65
    sorted_pairs = sorted(all_off_diag)
    med_pair = statistics.median(sorted_pairs) if sorted_pairs else 0.45
    p75_pair = (
        sorted_pairs[int(0.75 * (len(sorted_pairs) - 1))] if sorted_pairs else 0.60
    )
    suggested_threshold = round(
        max(0.55, min(0.84, 0.45 * med_pair + 0.55 * max(p75_pair, med_nn))),
        4,
    )

    summaries: list[TaxonNeighborSummary] = []
    for t in taxa:
        nbrs = sorted(
            ((u, pairwise_sim[t][u]) for u in taxa if u != t),
            key=lambda kv: (-kv[1], kv[0]),
        )
        max_sim = nbrs[0][1] if nbrs else 0.0
        innov_deg = (
            sum(shared_innov[t][u] for u in taxa if u != t) / max(1, len(taxa) - 1)
        )
        is_iso = bool(
            max_sim < suggested_threshold
            or (max_sim < med_nn - 0.10 and max_sim < 0.78)
        )
        summaries.append(
            TaxonNeighborSummary(
                taxon_id=t,
                max_neighbor_similarity=max_sim,
                nearest_neighbors=tuple(nbrs[:4]),
                shared_innovation_degree=round(innov_deg, 3),
                isolate_candidate=is_iso,
            )
        )

    return MacroTriageDiagnostics(
        dataset_id=wordlist_input.dataset_id,
        taxon_ids=tuple(taxa),
        concept_count=len(wordlist_input.concept_ids),
        pairwise_similarity=pairwise_sim,
        lexstat_pmi_similarity=lexstat_sim,
        shared_innovation_counts=shared_innov,
        taxon_summaries=tuple(summaries),
        suggested_merge_threshold=suggested_threshold,
    )


def _cluster_mean_cross_sim(
    members_a: Sequence[str],
    members_b: Sequence[str],
    sim: Mapping[str, Mapping[str, float]],
) -> float:
    total = 0.0
    count = 0
    for a in members_a:
        for b in members_b:
            total += sim[a][b]
            count += 1
    return total / max(1, count)


def _cluster_internal_cohesion(
    members: Sequence[str],
    sim: Mapping[str, Mapping[str, float]],
) -> float:
    if len(members) < 2:
        return 1.0
    total = 0.0
    count = 0
    for i in range(len(members)):
        for j in range(i + 1, len(members)):
            total += sim[members[i]][members[j]]
            count += 1
    return total / max(1, count)


def _split_oversized_member_group(
    members: Sequence[str],
    sim: Mapping[str, Mapping[str, float]],
    *,
    hierarchical_threshold: int,
) -> list[tuple[str, ...]]:
    """Deterministically split any group exceeding ``hierarchical_threshold`` via capped UPGMA."""
    ordered = sorted(members)
    if len(ordered) <= hierarchical_threshold:
        return [tuple(ordered)]
    clusters: list[list[str]] = [[t] for t in ordered]
    while True:
        best_score = -1.0
        best_pair: tuple[int, int] | None = None
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                if len(clusters[i]) + len(clusters[j]) > hierarchical_threshold:
                    continue
                sc = _cluster_mean_cross_sim(clusters[i], clusters[j], sim)
                if sc > best_score:
                    best_score = sc
                    best_pair = (i, j)
        if best_pair is None:
            break
        i, j = best_pair
        clusters[i] = sorted(clusters[i] + clusters[j])
        del clusters[j]
    return [tuple(c) for c in sorted(clusters, key=lambda c: (-len(c), c[0]))]


def propose_deterministic_macro_triage_partition(
    wordlist_input: WordlistInput,
    *,
    hierarchical_threshold: int = DEFAULT_HIERARCHICAL_THRESHOLD,
    diagnostics: MacroTriageDiagnostics | None = None,
    min_clade_similarity: float | None = None,
    subsession_prefix: str = "s",
    clade_prefix: str = "Proto_Clade",
) -> MacroTriagePartition:
    """Pure-Python isolate-preserving agglomerative Stage-1 Macro-Triage partitioner."""
    diag = diagnostics or compute_macro_triage_diagnostics(wordlist_input)
    sim = diag.pairwise_similarity
    taxa = list(wordlist_input.taxon_ids)
    threshold = (
        float(min_clade_similarity)
        if min_clade_similarity is not None
        else diag.suggested_merge_threshold
    )

    clusters: list[list[str]] = [[t] for t in taxa]
    while len(clusters) > 1:
        best_score = -1.0
        best_pair: tuple[int, int] | None = None
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                c_a = clusters[i]
                c_b = clusters[j]
                if len(c_a) + len(c_b) > hierarchical_threshold:
                    continue
                cross = _cluster_mean_cross_sim(c_a, c_b, sim)
                if cross < threshold:
                    continue
                # Isolate & inter-clade cohesion guard: never pull a divergent outlier or
                # distant clade into an already cohesive subgroup!
                if len(c_a) >= 2:
                    coh_a = _cluster_internal_cohesion(c_a, sim)
                    if cross < max(threshold, coh_a - 0.14):
                        continue
                if len(c_b) >= 2:
                    coh_b = _cluster_internal_cohesion(c_b, sim)
                    if cross < max(threshold, coh_b - 0.14):
                        continue
                if cross > best_score:
                    best_score = cross
                    best_pair = (i, j)
        if best_pair is None:
            break
        i, j = best_pair
        clusters[i] = sorted(clusters[i] + clusters[j])
        del clusters[j]

    # Progress guarantee when len(taxa) > hierarchical_threshold: if zero clades formed
    # (extreme divergence), conservatively merge only the tightest cohesive pairs above
    # iso_floor, relaxing iso_floor if needed so len(clusters) strictly shrinks!
    if all(len(c) == 1 for c in clusters) and len(taxa) > hierarchical_threshold:
        nn_map = {s.taxon_id: s.max_neighbor_similarity for s in diag.taxon_summaries}
        nn_vals = sorted(nn_map.values())
        iso_floor = nn_vals[0] + 0.08 if len(nn_vals) >= 3 else 0.0
        while len(clusters) > hierarchical_threshold:
            best_score = -1.0
            best_pair = None
            for enforce_floor in (True, False):
                for i in range(len(clusters)):
                    for j in range(i + 1, len(clusters)):
                        if len(clusters[i]) + len(clusters[j]) > hierarchical_threshold:
                            continue
                        sc = _cluster_mean_cross_sim(clusters[i], clusters[j], sim)
                        if enforce_floor and sc <= iso_floor and len(clusters) > 2:
                            continue
                        if sc > best_score:
                            best_score = sc
                            best_pair = (i, j)
                if best_pair is not None:
                    break
            if best_pair is None:
                break
            i, j = best_pair
            clusters[i] = sorted(clusters[i] + clusters[j])
            del clusters[j]

    # Separate Fat Clades (size >= 2) from untouched isolates (size == 1)
    multi = sorted(
        (tuple(sorted(c)) for c in clusters if len(c) >= 2),
        key=lambda grp: (-len(grp), grp[0]),
    )
    isolates = tuple(sorted(c[0] for c in clusters if len(c) == 1))

    existing_taxa = set(taxa)
    clade_specs: list[MacroTriageCladeSpec] = []
    for idx, members in enumerate(multi, start=1):
        coh = round(_cluster_internal_cohesion(members, sim), 4)
        clade_id = f"{clade_prefix}_{idx}"
        while clade_id in existing_taxa:
            clade_id = f"{clade_id}_grp"
        sub_id = f"{subsession_prefix}{idx}"
        # Count total shared innovations within this Fat Clade
        tot_innov = sum(
            diag.shared_innovation_counts[members[a]][members[b]]
            for a in range(len(members))
            for b in range(a + 1, len(members))
        )
        mean_innov = round(tot_innov / max(1, len(members) * (len(members) - 1) // 2), 2)
        clade_specs.append(
            MacroTriageCladeSpec(
                rationale=(
                    f"High-cohesion subgroup of {len(members)} taxa (mean BIPA+LexStat-PMI "
                    f"similarity={coh:.3f} >= {threshold:.3f}, mean shared-innovation count={mean_innov})."
                ),
                clade_id=clade_id,
                subsession_id=sub_id,
                member_taxon_ids=members,
                mean_similarity=coh,
                supporting_innovations=(
                    f"bipa_lexstat_cohesion={coh:.3f}",
                    f"mean_shared_innovations={mean_innov}",
                ),
            )
        )

    iso_note = (
        f"kept {len(isolates)} divergent/low-cohesion isolate(s) untouched as origin='attested' ({', '.join(isolates)})"
        if isolates
        else "all taxa grouped into cohesive high-support Fat Clades"
    )
    return MacroTriagePartition(
        rationale=(
            f"Stage-1 28-feature BIPA + LexStat-PMI + shared-innovation macro-triage over "
            f"{len(taxa)} taxa (threshold={hierarchical_threshold}, merge_cutoff={threshold:.3f}): "
            f"identified {len(clade_specs)} disjoint Fat Clade(s) and {iso_note}."
        ),
        dataset_id=wordlist_input.dataset_id,
        hierarchical_threshold=hierarchical_threshold,
        fat_clades=tuple(clade_specs),
        untouched_isolates=isolates,
    )


def _build_stage1_triage_messages(
    wordlist_input: WordlistInput,
    diagnostics: MacroTriageDiagnostics,
    *,
    hierarchical_threshold: int,
) -> list[LLMMessage]:
    """Build compact Stage-1 Macro-Triage prompt messages (bounded tokens, zero raw wordlists)."""
    system_text = (
        "You are performing Stage-1 Macro-Triage for hierarchical comparative reconstruction. "
        "Your ONLY job is to partition the M attested taxa into disjoint, high-confidence "
        f"'Fat Clades' (each 2..{hierarchical_threshold} taxa) while leaving any divergent, "
        "archaic, or low-confidence isolate taxa completely untouched in untouched_isolates "
        "(so they pass directly to Stage 3 as origin='attested' anchors). "
        "Call commit_macro_triage with rationale strictly first."
    )
    compact_summaries = [
        {
            "taxon_id": s.taxon_id,
            "max_sim": s.max_neighbor_similarity,
            "top_neighbors": [[n, sc] for n, sc in s.nearest_neighbors],
            "shared_innov_deg": s.shared_innovation_degree,
            "isolate_candidate": s.isolate_candidate,
        }
        for s in diagnostics.taxon_summaries
    ]
    user_payload = {
        "dataset_id": wordlist_input.dataset_id,
        "taxon_count": len(wordlist_input.taxa),
        "concept_count": len(wordlist_input.concept_ids),
        "hierarchical_threshold": hierarchical_threshold,
        "suggested_merge_threshold": diagnostics.suggested_merge_threshold,
        "taxon_neighborhoods": compact_summaries,
        "prompt_priors": (
            wordlist_input.prompt_priors.free_text
            if wordlist_input.prompt_priors is not None
            else None
        ),
    }
    user_text = (
        "Partition these taxa into disjoint high-confidence Fat Clades and untouched isolates "
        "by calling `commit_macro_triage`:\n\n```json\n"
        + json.dumps(user_payload, ensure_ascii=False, indent=2)
        + "\n```"
    )
    return [
        LLMMessage(role=MessageRole.SYSTEM, content=system_text),
        LLMMessage(role=MessageRole.USER, content=user_text),
    ]


# ---------------------------------------------------------------------------
# Hierarchical Session Result & 3-Stage Orchestrator
# ---------------------------------------------------------------------------


class HierarchicalSessionResult(WorkbenchModel):
    """Structured result returned by ``HierarchicalFamilyOrchestrator.run()``."""

    run_id: NonEmptyStr
    dataset_id: NonEmptyStr
    used_hierarchy: bool
    hierarchical_threshold: int = Field(ge=3)
    recursion_depth: int = Field(default=0, ge=0)
    final_rev: int = Field(ge=0)
    finalized: bool
    triage_partition: MacroTriagePartition | None = None
    promoted_dossiers: tuple[PromotedCladeDossier, ...] = ()
    subsession_records: tuple[HierarchicalSubsessionRecord, ...] = ()
    stitched_working_board: WorkingBoard
    substance_v2_report: RealRunSubstanceV2Report | None = None
    family_verification: VerifyFamilyDerivationResult | None = None
    single_session_result: FamilySessionResult | None = None
    total_turn_count: int = Field(default=0, ge=0)
    total_tool_call_count: int = Field(default=0, ge=0)
    total_cost_usd: float = Field(default=0.0, ge=0.0)
    responses_without_cost: int = Field(default=0, ge=0)
    elapsed_seconds: float = Field(default=0.0, ge=0.0)
    usage_totals: SessionUsageTotals = Field(default_factory=SessionUsageTotals)
    manifest_path: str | None = None
    triage_manifest_path: str | None = None
    checkpoint_path: str | None = None
    submission_path: str | None = None
    audit_report_path: str | None = None


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _save_workspace_v4_checkpoint(
    path: Path,
    workspace: FamilyWorkspace,
    *,
    run_id: str,
    finalized: bool,
    orchestrator: FamilySessionOrchestrator | None = None,
    input_sha256: str | None = None,
    configuration_sha256: str | None = None,
    configuration_components: Mapping[str, str] | None = None,
    operational_settings: Mapping[str, Any] | None = None,
    cumulative_cost_usd: float = 0.0,
    cumulative_elapsed_seconds: float = 0.0,
    responses_without_cost: int = 0,
    usage_totals: SessionUsageTotals | None = None,
) -> FamilyCheckpoint:
    """Persist a v4.0 ``FamilyCheckpoint`` for either an orchestrated session or stitched workspace."""
    if orchestrator is not None:
        ws_session = orchestrator.export_workspace_checkpoint_state()
    else:
        latest_snap, deltas, id_counters = workspace.export_checkpoint_state()
        stored_hyps, units_maps = workspace.export_runtime_state()
        from cognate_reconstruction.agent.compaction import (
            ActiveRuntimeHandles,
            CompactionTelemetry,
            ToolBptState,
        )
        from cognate_reconstruction.traversal.checkpoint import (
            WorkspaceSessionCheckpoint,
        )

        ws_session = WorkspaceSessionCheckpoint(
            dataset_id=workspace.dataset_id,
            wordlist_input=workspace.wordlist_input,
            latest_snapshot=latest_snap,
            delta_journal=deltas,
            id_counters=id_counters,
            active_focus_node_ids=latest_snap.active_focus_node_ids,
            prompt_messages=(),
            audit_messages=(),
            human_interventions_log=(),
            compaction_notebooks=(),
            tool_bpt_state=ToolBptState(),
            compaction_telemetry=CompactionTelemetry(),
            active_runtime_handles=ActiveRuntimeHandles(),
            turn_count=0,
            tool_call_count=0,
            compaction_watermark_tokens=DEFAULT_CLOUD_COMPACTION_WATERMARK_TOKENS,
            human_reply_shield_active=False,
            finalized=finalized,
            last_event_id=workspace.last_event_id,
            stored_node_hypotheses=stored_hyps,
            units_v3_id_maps=units_maps,
            cumulative_cost_usd=round(max(0.0, float(cumulative_cost_usd or 0.0)), 6),
            cumulative_elapsed_seconds=round(
                max(0.0, float(cumulative_elapsed_seconds or 0.0)), 4
            ),
            responses_without_cost=max(0, int(responses_without_cost or 0)),
            usage_totals=(
                usage_totals if usage_totals is not None else SessionUsageTotals()
            ),
        )

    resolved_input_sha = (
        input_sha256
        if input_sha256 is not None
        else _hash_text(workspace.wordlist_input.model_dump_json())
    )
    cp = FamilyCheckpoint(
        schema_version=CHECKPOINT_SCHEMA_VERSION_V4,
        compatibility_policy="operational-retry-v1",
        run_id=run_id,
        input_sha256=resolved_input_sha,
        configuration_sha256=configuration_sha256 or _hash_text("hierarchical-blind-workspace-v1"),
        normalized_tree_sha256=_hash_text("blind-polytomy-v1"),
        configuration_components=dict(configuration_components or {}),
        operational_settings=dict(operational_settings or {}),
        workspace_session=ws_session,
    )
    CheckpointStore(path).save(cp)
    return cp


def _ensure_stage2_draft_root_lexicon(workspace: FamilyWorkspace) -> bool:
    """Materialize a deterministic draft fallback ``Root`` proto-lexicon if Stage 2 stopped early.

    Returns True iff a fallback draft lexicon was synthesized (False if ``Root`` already had forms).
    """
    snap = workspace.current_snapshot
    existing = snap.node_proto_lexicons.get("Root")
    if existing is not None and bool(existing.proto_forms_by_concept):
        return False

    # 1. Prefer the latest stored Root h* hypothesis if the agent drafted one before stopping
    best_hyp: dict[str, Any] | None = None
    best_hyp_num = -1
    for hid, rec in workspace._node_hypotheses.items():
        if rec.get("node_id") != "Root":
            continue
        protos = rec.get("proto_forms_by_concept") or {}
        if not protos:
            continue
        digits = "".join(ch for ch in str(hid) if ch.isdigit())
        hnum = int(digits) if digits else 0
        if hnum >= best_hyp_num:
            best_hyp_num = hnum
            best_hyp = rec

    if best_hyp is not None:
        draft_protos = {
            str(cid): tuple(segs)
            for cid, segs in sorted(best_hyp["proto_forms_by_concept"].items())
            if segs
        }
        raw_beam = best_hyp.get("beam_by_concept") or {}
        draft_beam = {
            str(cid): tuple((tuple(s), float(p)) for s, p in cands)
            for cid, cands in sorted(raw_beam.items())
            if cands
        }
        hyp_id = str(best_hyp.get("hypothesis_id") or "") or None
        unacc = float(best_hyp.get("unaccounted_column_rate", 0.0))
    else:
        # 2. Deterministic conservative/majority daughter fallback strictly excluding borrowed forms
        from cognate_reconstruction.forward.synthesizer import resolve_leaf_active_forms
        from cognate_reconstruction.phonology.conservatism import (
            compute_child_conservatism_reports,
        )

        segs_by_taxon: dict[str, list[tuple[str, ...]]] = {}
        forms_by_concept: dict[str, list[tuple[str, tuple[str, ...]]]] = defaultdict(list)
        for tid in workspace.wordlist_input.taxon_ids:
            t_map, _ = resolve_leaf_active_forms(
                workspace, tid, exclude_borrowed=True, apply_morpheme_patterns=True
            )
            t_segs: list[tuple[str, ...]] = []
            for cid, flist in sorted(t_map.items()):
                for rf in flist:
                    if rf.phonetic_segments:
                        t_segs.append(rf.phonetic_segments)
                        forms_by_concept[cid].append((tid, rf.segments))
            segs_by_taxon[tid] = t_segs

        cons_reports = compute_child_conservatism_reports(
            segs_by_taxon, taxon_order=workspace.wordlist_input.taxon_ids
        )
        cons_score = {r.taxon_id: r.conservatism_score for r in cons_reports}

        draft_protos = {}
        draft_beam = {}
        for cid in workspace.wordlist_input.concept_ids:
            entries = forms_by_concept.get(cid, [])
            if not entries:
                continue
            counts: Counter[tuple[str, ...]] = Counter(segs for _tid, segs in entries)
            best_cons: dict[tuple[str, ...], float] = {}
            for tid, segs in entries:
                sc = cons_score.get(tid, 0.0)
                if segs not in best_cons or sc > best_cons[segs]:
                    best_cons[segs] = sc
            ranked = sorted(
                counts.items(),
                key=lambda kv: (-kv[1], -best_cons.get(kv[0], 0.0), kv[0]),
            )
            total_n = max(1, sum(counts.values()))
            draft_protos[cid] = ranked[0][0]
            draft_beam[cid] = tuple(
                (segs, max(0.05, min(0.95, round(cnt / total_n, 4))))
                for segs, cnt in ranked[:5]
            )
        hyp_id = None
        unacc = 0.0

    if not draft_protos:
        return False

    def _apply_draft(cur_snap: Any, _alloc: Any) -> dict[str, Any]:
        updated_lex = dict(cur_snap.node_proto_lexicons)
        updated_lex["Root"] = NodeProtoLexiconState(
            node_id="Root",
            hypothesis_id=hyp_id,
            committed_at_rev=cur_snap.rev + 1,
            proto_forms_by_concept=draft_protos,
            beam_candidates_by_concept=draft_beam,
            reconstructed_concept_count=len(draft_protos),
            total_target_concepts=len(workspace.wordlist_input.concept_ids),
            unaccounted_column_rate=max(0.0, min(1.0, unacc)),
            status="draft",
        )
        diags = list(cur_snap.open_diagnostics)
        note = "Stage-2 sub-session stopped before finalizing Root; materialized deterministic draft fallback."
        if note not in diags:
            diags.append(note)
        return {
            "node_proto_lexicons": updated_lex,
            "open_diagnostics": tuple(diags),
        }

    workspace.commit_mutation(
        "commit_node_proto_lexicon",
        "Materialized deterministic draft fallback Root proto-lexicon after Stage-2 budget stop.",
        _apply_draft,
    )
    return True


class HierarchicalFamilyOrchestrator:
    """3-Stage Composable Orchestrator scaling ``FamilyWorkspace`` beyond 15 taxa."""

    def __init__(
        self,
        provider: LLMProvider,
        wordlist_input: WordlistInput,
        *,
        hierarchical_threshold: int = DEFAULT_HIERARCHICAL_THRESHOLD,
        triage_mode: Literal["auto", "llm", "deterministic"] = "auto",
        provider_factory: SubsessionProviderFactory | None = None,
        max_parallel_subsessions: int = 1,
        instructions: str = DEFAULT_FAMILY_SYSTEM_INSTRUCTIONS,
        compaction_watermark_tokens: int = DEFAULT_CLOUD_COMPACTION_WATERMARK_TOKENS,
        max_turns: int | str | None = None,
        max_turns_explicit: bool = False,
        max_tool_calls: int | str | None = None,
        max_tool_calls_explicit: bool = False,
        max_total_cost_usd: float | None = None,
        unknown_cost_reserve_usd: float | None = None,
        max_run_seconds: float | None = None,
        max_retries: int = 6,
        retry_backoff_seconds: float = 10.0,
        max_retry_seconds: float | None = None,
        retry_max_delay_seconds: float = 60.0,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
        jitter_fn: Callable[[float], float] = lambda _: 0.0,
        require_explicit_finalize: bool = True,
        max_no_tool_turns: int = 3,
        intervention_queue: InterventionQueue | None = None,
        event_listener: EventListener | None = None,
        event_bus: WorkspaceEventBus | None = None,
        ui_trace_writer: UITraceWriter | None = None,
        enable_ask_linguist: bool = False,
        ask_linguist_responder: AskLinguistResponder | None = None,
        max_ask_linguist_calls: int = DEFAULT_MAX_ASK_LINGUIST_CALLS,
        min_turns_between_asks: int = DEFAULT_MIN_TURNS_BETWEEN_ASKS,
        run_dir: str | Path | None = None,
        run_id: str | None = None,
        input_sha256: str | None = None,
        configuration_sha256: str | None = None,
        configuration_components: Mapping[str, str] | None = None,
        operational_settings: Mapping[str, Any] | None = None,
        recursion_depth: int = 0,
        _intervention_dispatcher: RoutedInterventionDispatcher | None = None,
    ) -> None:
        if hierarchical_threshold < 3:
            raise ValueError(
                f"hierarchical_threshold must be >= 3, got {hierarchical_threshold}"
            )
        if max_parallel_subsessions < 1:
            raise ValueError(
                f"max_parallel_subsessions must be >= 1, got {max_parallel_subsessions}"
            )
        if (
            isinstance(max_retries, bool)
            or max_retries < 0
            or isinstance(retry_backoff_seconds, bool)
            or not math.isfinite(retry_backoff_seconds)
            or retry_backoff_seconds < 0
        ):
            raise ValueError("retry controls must be finite and non-negative")
        if max_retry_seconds is None:
            raw_kwargs = getattr(provider, "completion_kwargs", None)
            raw_timeout = raw_kwargs.get("timeout") if isinstance(raw_kwargs, Mapping) else None
            try:
                provider_timeout = (
                    float(raw_timeout)
                    if raw_timeout is not None and not isinstance(raw_timeout, bool)
                    else 0.0
                )
            except (TypeError, ValueError):
                provider_timeout = 0.0
            if not math.isfinite(provider_timeout) or provider_timeout < 0.0:
                provider_timeout = 0.0
            max_retry_seconds = max(300.0, provider_timeout)
        if any(
            isinstance(v, bool) or not math.isfinite(v) or v <= 0
            for v in (max_retry_seconds, retry_max_delay_seconds)
        ):
            raise ValueError("retry time bounds must be finite and positive")
        self.provider = provider
        self.wordlist_input = wordlist_input
        self.hierarchical_threshold = int(hierarchical_threshold)
        self.triage_mode = triage_mode
        self.provider_factory = provider_factory
        self.max_parallel_subsessions = int(max_parallel_subsessions)
        self.instructions = instructions
        self.compaction_watermark_tokens = compaction_watermark_tokens
        self.max_turns = max_turns
        self.max_turns_explicit = max_turns_explicit
        self.max_tool_calls = max_tool_calls
        self.max_tool_calls_explicit = max_tool_calls_explicit
        self.max_total_cost_usd = max_total_cost_usd
        self.unknown_cost_reserve_usd = validate_unknown_cost_reserve_usd(
            unknown_cost_reserve_usd
        )
        self._responses_without_cost: int = 0
        self.max_run_seconds = max_run_seconds
        self.max_retries = int(max_retries)
        self.retry_backoff_seconds = float(retry_backoff_seconds)
        self.max_retry_seconds = float(max_retry_seconds)
        self.retry_max_delay_seconds = float(retry_max_delay_seconds)
        self.sleep_fn = sleep_fn
        self.clock_fn = clock_fn
        self.jitter_fn = jitter_fn
        self.require_explicit_finalize = bool(require_explicit_finalize)
        self.max_no_tool_turns = max(1, int(max_no_tool_turns))
        self.intervention_queue = intervention_queue
        self.intervention_dispatcher: RoutedInterventionDispatcher | None = (
            _intervention_dispatcher
            if _intervention_dispatcher is not None
            else (
                RoutedInterventionDispatcher(intervention_queue)
                if intervention_queue is not None
                else None
            )
        )
        self.event_listener = event_listener
        self.event_bus = event_bus
        self.ui_trace_writer = ui_trace_writer
        self.enable_ask_linguist = bool(enable_ask_linguist)
        self.ask_linguist_responder = ask_linguist_responder
        self.max_ask_linguist_calls = max_ask_linguist_calls
        self.min_turns_between_asks = min_turns_between_asks
        self.run_dir: Path | None = (
            Path(run_dir).expanduser() if run_dir is not None else None
        )
        self.run_id = run_id or f"hier-{uuid.uuid4()}"
        self.input_sha256 = input_sha256
        self.configuration_sha256 = configuration_sha256
        self.configuration_components = dict(configuration_components or {})
        self.operational_settings = dict(operational_settings or {})
        self.recursion_depth = int(recursion_depth)

        # Populated during run()
        self.triage_partition: MacroTriagePartition | None = None
        self.subsession_workspaces: dict[str, FamilyWorkspace] = {}
        self.promoted_dossiers: dict[str, PromotedCladeDossier] = {}
        self.stage3_workspace: FamilyWorkspace | None = None
        self.stitched_workspace: FamilyWorkspace | None = None

    def _make_scoped_event_listener(
        self,
        *,
        stage: Literal["stage1", "stage2", "stage3"],
        subsession_id: str | None,
    ) -> EventListener | None:
        """Build a thread-safe event listener stamping ``stage`` & ``subsession_id`` into ``payload_excerpt``."""
        if self.event_bus is not None:
            return self.event_bus.scoped_listener(
                stage=stage,
                subsession_id=subsession_id,
                extra_listener=self.event_listener,
            )
        if self.event_listener is not None:
            parent_listener = self.event_listener

            def _stamp_only(event: WorkspaceEvent) -> None:
                excerpt = dict(event.payload_excerpt)
                excerpt["stage"] = stage
                excerpt["subsession_id"] = subsession_id
                parent_listener(event.model_copy(update={"payload_excerpt": excerpt}))

            return _stamp_only
        return None

    def _emit_stage1_event(
        self,
        kind: Literal[
            "session_started",
            "turn_started",
            "tool_called",
            "session_finalized",
            "provider_retry",
        ],
        *,
        summary: str,
        tool_name: str | None = None,
        payload_excerpt: Mapping[str, Any] | None = None,
    ) -> None:
        if self.event_bus is None and self.event_listener is None:
            return
        from datetime import datetime, timezone

        ts = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        excerpt = dict(payload_excerpt or {})
        excerpt["stage"] = "stage1"
        excerpt["subsession_id"] = "stage1"
        ev = WorkspaceEvent(
            event_id=1,
            timestamp_utc=ts,
            rev=0,
            kind=kind,
            tool_name=tool_name,
            summary=summary,
            board=None,
            payload_excerpt=excerpt,
        )
        if self.event_bus is not None:
            stamped = self.event_bus.publish_scoped(
                ev, stage="stage1", subsession_id="stage1"
            )
            if self.event_listener is not None:
                self.event_listener(stamped)
        elif self.event_listener is not None:
            self.event_listener(ev)

    @property
    def responses_without_cost(self) -> int:
        return self._responses_without_cost

    def _check_cost_budget(self, spent_cost_usd: float) -> None:
        if self.max_total_cost_usd is None:
            return
        if self._responses_without_cost > 0:
            if self.unknown_cost_reserve_usd is None:
                raise RunBudgetExceeded(
                    "Hierarchical session cannot enforce max_total_cost_usd "
                    f"(${self.max_total_cost_usd:.4f}): {self._responses_without_cost} "
                    "provider request(s) have unavailable cost. Supply --price-table "
                    "for this model or pass --unknown-cost-reserve-usd with a worst-case "
                    "per-request reserve."
                )
            reserved_cost = (
                self._responses_without_cost * self.unknown_cost_reserve_usd
            )
            if spent_cost_usd + reserved_cost >= self.max_total_cost_usd:
                raise RunBudgetExceeded(
                    "Hierarchical session exceeded max_total_cost_usd including unknown-cost reserve "
                    f"(${spent_cost_usd:.4f} reported + "
                    f"{self._responses_without_cost} * ${self.unknown_cost_reserve_usd:.4f} reserve "
                    f">= ${self.max_total_cost_usd:.4f})"
                )
        if spent_cost_usd >= self.max_total_cost_usd:
            raise RunBudgetExceeded(
                f"Hierarchical session exceeded max_total_cost_usd (${spent_cost_usd:.4f} >= ${self.max_total_cost_usd:.4f})"
            )

    def _resolve_provider(
        self,
        stage: Literal["stage1", "stage2", "stage3"],
        subsession_id: str,
        clade_id: str,
        sub_input: WordlistInput,
    ) -> LLMProvider:
        if self.provider_factory is not None:
            return self.provider_factory(stage, subsession_id, clade_id, sub_input)
        return self.provider

    def _complete_stage1_with_retry(
        self,
        triage_provider: LLMProvider,
        messages: list[LLMMessage],
        definitions: tuple[Any, ...],
        *,
        run_started: float,
        spent_cost_usd: float = 0.0,
    ) -> Any:
        def _check_budget(pending_error: ProviderError | None = None) -> None:
            try:
                if (
                    self.intervention_queue is not None
                    and self.intervention_queue.stop_requested
                ):
                    raise RunCancelled(
                        "Hierarchical Stage-1 triage stopped during provider retry backoff"
                    )
                if self.max_run_seconds is not None:
                    elapsed_run = max(0.0, self.clock_fn() - run_started)
                    if elapsed_run >= self.max_run_seconds:
                        raise RunBudgetExceeded(
                            f"Hierarchical session exceeded max_run_seconds ({elapsed_run:.1f}s >= {self.max_run_seconds}s)"
                        )
                self._check_cost_budget(spent_cost_usd)
            except (RunBudgetExceeded, RunCancelled):
                if (
                    pending_error is not None
                    and pending_error.metadata.response_state == "unknown"
                    and pending_error.metadata.retryable
                ):
                    self._responses_without_cost += 1
                raise

        request_started = self.clock_fn()
        last_error: ProviderError | None = None
        for retry_index in range(self.max_retries + 1):
            _check_budget(last_error)
            if (
                last_error is not None
                and self.clock_fn() - request_started >= self.max_retry_seconds
            ):
                last_error.stop_reason = "retry_elapsed_limit"
                if (
                    last_error.metadata.response_state == "unknown"
                    and last_error.metadata.retryable
                ):
                    self._responses_without_cost += 1
                raise last_error
            try:
                try:
                    request_options: dict[str, Any] = {"tool_choice": "auto"}
                    if getattr(triage_provider, "supports_timeout_override", False):
                        remaining_timeout = self.max_retry_seconds - (
                            self.clock_fn() - request_started
                        )
                        if self.max_run_seconds is not None:
                            remaining_timeout = min(
                                remaining_timeout,
                                self.max_run_seconds
                                - max(0.0, self.clock_fn() - run_started),
                            )
                        request_options["timeout_override"] = max(
                            0.001, remaining_timeout
                        )
                    return triage_provider.complete(
                        messages, definitions, **request_options
                    )
                except (TimeoutError, ConnectionError) as error:
                    raise normalized_provider_error(error) from error
                except ProviderError:
                    raise
                except (Exception, KeyboardInterrupt):
                    self._responses_without_cost += 1
                    raise
            except ProviderError as error:
                last_error = error
                metadata = error.metadata
                if metadata.response_state == "unknown" and not metadata.retryable:
                    self._responses_without_cost += 1
                elapsed = max(0.0, self.clock_fn() - request_started)
                remaining = self.max_retry_seconds - elapsed
                if self.max_run_seconds is not None:
                    remaining = min(
                        remaining,
                        self.max_run_seconds - max(0.0, self.clock_fn() - run_started),
                    )
                base = min(
                    self.retry_max_delay_seconds,
                    self.retry_backoff_seconds * (2 ** min(retry_index, 32)),
                )
                jitter = self.jitter_fn(base)
                if (
                    isinstance(jitter, bool)
                    or not math.isfinite(jitter)
                    or jitter < 0
                ):
                    raise ValueError("retry jitter must be finite and non-negative")
                delay = max(
                    min(self.retry_max_delay_seconds, base + jitter),
                    metadata.retry_after_seconds or 0.0,
                )
                reason = (
                    "not_retryable"
                    if not metadata.retryable
                    else "attempt_limit"
                    if retry_index >= self.max_retries
                    else "retry_elapsed_limit"
                    if remaining <= 0
                    else (
                        "retry_after_exceeds_budget"
                        if metadata.retry_after_seconds is not None
                        else "backoff_exceeds_budget"
                    )
                    if delay >= remaining
                    else None
                )
                if reason is not None:
                    error.stop_reason = reason
                    if metadata.response_state == "unknown" and metadata.retryable:
                        self._responses_without_cost += 1
                    raise
                deadline = request_started + self.max_retry_seconds
                rem_sleep = delay
                while rem_sleep > 0:
                    _check_budget(error)
                    if self.clock_fn() >= deadline:
                        error.stop_reason = "retry_elapsed_limit"
                        if metadata.response_state == "unknown" and metadata.retryable:
                            self._responses_without_cost += 1
                        raise error
                    interval = min(rem_sleep, 0.25)
                    self.sleep_fn(interval)
                    rem_sleep -= interval
                _check_budget(error)
        raise AssertionError("unreachable stage1 provider retry loop")

    def _run_stage1_macro_triage(
        self,
        diagnostics: MacroTriageDiagnostics,
        *,
        run_started: float | None = None,
    ) -> tuple[MacroTriagePartition, int, int, float, SessionUsageTotals, int]:
        """Run Stage-1 Macro-Triage (bounded fresh LLM session or deterministic UPGMA)."""
        sub_prefix = "s" if self.recursion_depth == 0 else f"d{self.recursion_depth + 1}_s"
        clade_prefix = (
            "Proto_Clade"
            if self.recursion_depth == 0
            else f"Proto_Macro_D{self.recursion_depth + 1}"
        )
        stage1_trace = (
            self.ui_trace_writer.scoped(stage="stage1", subsession_id="stage1")
            if self.ui_trace_writer is not None
            else None
        )
        self._emit_stage1_event(
            "session_started",
            summary=(
                f"Started Stage-1 Macro-Triage for {self.wordlist_input.dataset_id} "
                f"({len(self.wordlist_input.taxa)} taxa, mode={self.triage_mode})"
            ),
            payload_excerpt={
                "dataset_id": self.wordlist_input.dataset_id,
                "taxon_count": len(self.wordlist_input.taxa),
                "triage_mode": self.triage_mode,
            },
        )
        if self.triage_mode == "deterministic":
            part = propose_deterministic_macro_triage_partition(
                self.wordlist_input,
                hierarchical_threshold=self.hierarchical_threshold,
                diagnostics=diagnostics,
                subsession_prefix=sub_prefix,
                clade_prefix=clade_prefix,
            )
            self._emit_stage1_event(
                "session_finalized",
                tool_name="commit_macro_triage",
                summary=(
                    f"Deterministic Stage-1 Macro-Triage partitioned {len(self.wordlist_input.taxa)} taxa "
                    f"into {len(part.fat_clades)} clades and {len(part.untouched_isolates)} isolates"
                ),
                payload_excerpt={
                    "clade_count": len(part.fat_clades),
                    "isolate_count": len(part.untouched_isolates),
                },
            )
            return part, 0, 0, 0.0, SessionUsageTotals(), 0

        triage_provider = self._resolve_provider(
            "stage1", "stage1", "Root", self.wordlist_input
        )
        registry = macro_triage_tool_registry()
        definitions = registry.definitions()
        ctx = MacroTriageContext(
            self.wordlist_input,
            hierarchical_threshold=self.hierarchical_threshold,
        )
        messages = _build_stage1_triage_messages(
            self.wordlist_input,
            diagnostics,
            hierarchical_threshold=self.hierarchical_threshold,
        )

        turns = 0
        tool_calls = 0
        cost = 0.0
        stage1_usage = SessionUsageTotals()
        stage1_unknown_cost = 0
        max_stage1_turns = 4

        effective_run_started = (
            self.clock_fn() if run_started is None else run_started
        )
        for _ in range(max_stage1_turns):
            turns += 1
            self._emit_stage1_event(
                "turn_started",
                summary=f"Stage-1 Macro-Triage turn {turns} started",
                payload_excerpt={"turn_count": turns},
            )
            turn_t0 = self.clock_fn()
            response = self._complete_stage1_with_retry(
                triage_provider,
                messages,
                definitions,
                run_started=effective_run_started,
                spent_cost_usd=cost,
            )
            turn_dur = max(0.0, self.clock_fn() - turn_t0)
            usage = getattr(getattr(response, "metadata", None), "usage", None)
            stage1_usage = stage1_usage.record_turn(usage)
            if usage is not None and getattr(usage, "cost_usd", None) is not None:
                cost += float(usage.cost_usd)
            else:
                stage1_unknown_cost += 1
                self._responses_without_cost += 1
            self._check_cost_budget(cost)
            reply = response.message
            if stage1_trace is not None:
                meta = getattr(response, "metadata", None)
                t_state = getattr(meta, "thinking_state", "none")
                if t_state not in ("visible", "opaque", "none"):
                    t_state = (
                        "opaque"
                        if (usage is not None and (getattr(usage, "reasoning_output_tokens", None) or 0) > 0)
                        else "none"
                    )
                stage1_trace.write_model_turn(
                    turn=turns,
                    rev=0,
                    model_id=getattr(meta, "model_id", None),
                    provider_id=getattr(meta, "provider_id", None),
                    finish_reason=getattr(meta, "finish_reason", None),
                    duration_seconds=turn_dur,
                    assistant_text=reply.content,
                    thinking_state=t_state,
                    thinking_text=getattr(meta, "thinking_text", None),
                    thinking_tokens=getattr(meta, "thinking_tokens", None),
                    tool_calls=[
                        {"call_id": c.call_id, "name": c.name, "arguments": dict(c.arguments)}
                        for c in reply.tool_calls
                    ],
                    usage=(usage.model_dump(mode="json") if usage is not None else None),
                )
            messages.append(reply)
            if not reply.tool_calls:
                break
            for call in reply.tool_calls:
                tool_calls += 1
                tc_t0 = self.clock_fn()
                outcome = registry.execute(call, ctx)
                tc_dur = max(0.0, self.clock_fn() - tc_t0)
                self._emit_stage1_event(
                    "tool_called",
                    tool_name=call.name,
                    summary=f"{call.name}({call.call_id}) -> {'ok' if outcome.ok else 'error'}",
                    payload_excerpt={
                        "call_id": call.call_id,
                        "ok": outcome.ok,
                    },
                )
                if stage1_trace is not None:
                    stage1_trace.write_tool_detail(
                        turn=turns,
                        rev=0,
                        call_id=call.call_id,
                        tool_name=call.name,
                        ok=outcome.ok,
                        arguments=call.arguments,
                        result=outcome.result,
                        error=(
                            outcome.error.model_dump(mode="json")
                            if outcome.error is not None
                            else None
                        ),
                        duration_seconds=tc_dur,
                    )
                messages.append(
                    LLMMessage(
                        role=MessageRole.TOOL,
                        content=outcome.model_dump_json(),
                        tool_call_id=call.call_id,
                        name=call.name,
                    )
                )
            if ctx.committed_partition is not None:
                self._emit_stage1_event(
                    "session_finalized",
                    tool_name="commit_macro_triage",
                    summary=(
                        f"Committed macro-triage ({len(ctx.committed_partition.fat_clades)} clades, "
                        f"{len(ctx.committed_partition.untouched_isolates)} isolates)"
                    ),
                    payload_excerpt={
                        "clade_count": len(ctx.committed_partition.fat_clades),
                        "isolate_count": len(ctx.committed_partition.untouched_isolates),
                    },
                )
                return (
                    ctx.committed_partition,
                    turns,
                    tool_calls,
                    cost,
                    stage1_usage,
                    stage1_unknown_cost,
                )

        if self.triage_mode == "llm":
            raise RuntimeError(
                "Stage-1 LLM Macro-Triage session failed to commit a valid MacroTriagePartition "
                f"within {max_stage1_turns} turns."
            )

        # triage_mode == "auto": clean deterministic fallback
        part = propose_deterministic_macro_triage_partition(
            self.wordlist_input,
            hierarchical_threshold=self.hierarchical_threshold,
            diagnostics=diagnostics,
            subsession_prefix=sub_prefix,
            clade_prefix=clade_prefix,
        )
        return part, turns, tool_calls, cost, stage1_usage, stage1_unknown_cost

    def _run_stage2_clade_subsession(
        self,
        clade: MacroTriageCladeSpec,
        *,
        out_dir: Path | None,
    ) -> tuple[
        FamilyWorkspace,
        PromotedCladeDossier,
        HierarchicalSubsessionRecord,
        int,
        int,
        float,
        SessionUsageTotals,
        int,
    ]:
        """Execute one isolated Stage-2 Fat Clade Sub-Session (fresh 0-token context, rev=0)."""
        sub_input = slice_wordlist_input_for_taxa(
            self.wordlist_input,
            clade.member_taxon_ids,
            dataset_id=f"{self.wordlist_input.dataset_id}__{clade.subsession_id}",
        )
        sub_dir: Path | None = None
        if out_dir is not None:
            sub_dir = out_dir / "subsessions" / clade.subsession_id
            sub_dir.mkdir(parents=True, exist_ok=True)

        sub_provider = self._resolve_provider(
            "stage2", clade.subsession_id, clade.clade_id, sub_input
        )
        sub_workspace = FamilyWorkspace(sub_input)
        sub_event_listener = self._make_scoped_event_listener(
            stage="stage2", subsession_id=clade.subsession_id
        )
        sub_trace_writer = (
            self.ui_trace_writer.scoped(stage="stage2", subsession_id=clade.subsession_id)
            if self.ui_trace_writer is not None
            else None
        )
        sub_intervention_queue = (
            self.intervention_dispatcher.child_queue(clade.subsession_id)
            if self.intervention_dispatcher is not None
            else None
        )

        def _save_sub_cp(active_sub: FamilySessionOrchestrator) -> None:
            if sub_dir is not None:
                _save_workspace_v4_checkpoint(
                    sub_dir / "checkpoint.json",
                    active_sub.workspace,
                    run_id=active_sub.run_id,
                    finalized=active_sub.session_context.finalized,
                    orchestrator=active_sub,
                    configuration_sha256=self.configuration_sha256,
                )

        sub_orch = FamilySessionOrchestrator(
            sub_provider,
            sub_workspace,
            instructions=self.instructions,
            compaction_watermark_tokens=self.compaction_watermark_tokens,
            max_turns=self.max_turns,
            max_turns_explicit=self.max_turns_explicit,
            max_tool_calls=self.max_tool_calls,
            max_tool_calls_explicit=self.max_tool_calls_explicit,
            max_total_cost_usd=self.max_total_cost_usd,
            unknown_cost_reserve_usd=self.unknown_cost_reserve_usd,
            max_run_seconds=self.max_run_seconds,
            max_retries=self.max_retries,
            retry_backoff_seconds=self.retry_backoff_seconds,
            max_retry_seconds=self.max_retry_seconds,
            retry_max_delay_seconds=self.retry_max_delay_seconds,
            sleep_fn=self.sleep_fn,
            clock_fn=self.clock_fn,
            jitter_fn=self.jitter_fn,
            require_explicit_finalize=self.require_explicit_finalize,
            max_no_tool_turns=self.max_no_tool_turns,
            intervention_queue=sub_intervention_queue,
            event_listener=sub_event_listener,
            ui_trace_writer=sub_trace_writer,
            checkpoint_callback=(_save_sub_cp if sub_dir is not None else None),
            enable_ask_linguist=self.enable_ask_linguist,
            ask_linguist_responder=self.ask_linguist_responder,
            max_ask_linguist_calls=self.max_ask_linguist_calls,
            min_turns_between_asks=self.min_turns_between_asks,
            run_dir=sub_dir,
            run_id=f"{self.run_id}__{clade.subsession_id}",
        )
        try:
            sub_result = sub_orch.run()
            sub_finalized = sub_result.finalized
            sub_turns = sub_result.turn_count
            sub_calls = sub_result.tool_call_count
            sub_cost = float(sub_result.total_cost_usd or 0.0)
            sub_usage = sub_result.usage_totals
            sub_unknown_cost = sub_result.responses_without_cost
        except (AgentLoopLimitError, RunBudgetExceeded):
            sub_finalized = False
            sub_turns = sub_orch._turn_count
            sub_calls = sub_orch._tool_call_count
            sub_cost = float(sub_orch._total_cost_usd or 0.0)
            sub_usage = sub_orch.usage_totals
            sub_unknown_cost = sub_orch.responses_without_cost

        # Budget-stop resilience: materialize deterministic draft Root fallback if uncommitted
        if _ensure_stage2_draft_root_lexicon(sub_orch.workspace):
            sub_finalized = False

        cp_path_str: str | None = None
        if sub_dir is not None:
            cp_path = sub_dir / "checkpoint.json"
            _save_workspace_v4_checkpoint(
                cp_path,
                sub_orch.workspace,
                run_id=sub_orch.run_id,
                finalized=sub_finalized,
                orchestrator=sub_orch,
                configuration_sha256=self.configuration_sha256,
            )
            cp_path_str = str(cp_path)

        dossier = compile_promoted_clade_dossier(
            sub_orch.workspace,
            subsession_id=clade.subsession_id,
            promoted_taxon_id=clade.clade_id,
            checkpoint_ref=cp_path_str,
        )

        dossier_path_str: str | None = None
        if sub_dir is not None:
            dossier_path = sub_dir / "dossier.json"
            dossier_path.write_text(
                dossier.model_dump_json(indent=2) + "\n", encoding="utf-8"
            )
            dossier_path_str = str(dossier_path)

        record = HierarchicalSubsessionRecord(
            subsession_id=clade.subsession_id,
            clade_id=clade.clade_id,
            member_leaf_ids=dossier.taxon_spec.member_leaf_ids,
            final_rev=sub_orch.workspace.rev,
            finalized=sub_finalized,
            turn_count=sub_turns,
            tool_call_count=sub_calls,
            primary_form_count=len(dossier.primary_forms),
            runner_up_candidate_count=len(dossier.runner_up_candidates),
            relic_archaism_count=len(dossier.relic_archaism_forms),
            stripped_intra_clade_loan_count=dossier.stripped_intra_clade_loan_count,
            final_r07_tier1_defects=dossier.final_r07_tier1_defects,
            checkpoint_path=cp_path_str,
            dossier_path=dossier_path_str,
        )
        return (
            sub_orch.workspace,
            dossier,
            record,
            sub_turns,
            sub_calls,
            sub_cost,
            sub_usage,
            sub_unknown_cost,
        )

    def run(self) -> HierarchicalSessionResult:
        """Execute single-session reconstruction (<= threshold) or 3-Stage hierarchical scaling (> threshold)."""
        started = self.clock_fn()

        # --- Fast Path: <= hierarchical_threshold delegates straight to FamilySessionOrchestrator ---
        if len(self.wordlist_input.taxa) <= self.hierarchical_threshold:
            ws = FamilyWorkspace(self.wordlist_input)
            orch = FamilySessionOrchestrator(
                self.provider,
                ws,
                instructions=self.instructions,
                compaction_watermark_tokens=self.compaction_watermark_tokens,
                max_turns=self.max_turns,
                max_turns_explicit=self.max_turns_explicit,
                max_tool_calls=self.max_tool_calls,
                max_tool_calls_explicit=self.max_tool_calls_explicit,
                max_total_cost_usd=self.max_total_cost_usd,
                unknown_cost_reserve_usd=self.unknown_cost_reserve_usd,
                max_run_seconds=self.max_run_seconds,
                max_retries=self.max_retries,
                retry_backoff_seconds=self.retry_backoff_seconds,
                max_retry_seconds=self.max_retry_seconds,
                retry_max_delay_seconds=self.retry_max_delay_seconds,
                sleep_fn=self.sleep_fn,
                clock_fn=self.clock_fn,
                jitter_fn=self.jitter_fn,
                require_explicit_finalize=self.require_explicit_finalize,
                max_no_tool_turns=self.max_no_tool_turns,
                intervention_queue=self.intervention_queue,
                event_listener=self.event_listener,
                event_bus=self.event_bus,
                ui_trace_writer=self.ui_trace_writer,
                enable_ask_linguist=self.enable_ask_linguist,
                ask_linguist_responder=self.ask_linguist_responder,
                max_ask_linguist_calls=self.max_ask_linguist_calls,
                min_turns_between_asks=self.min_turns_between_asks,
                run_dir=self.run_dir,
                run_id=self.run_id,
            )
            try:
                single_res = orch.run()
            finally:
                self._responses_without_cost = orch.responses_without_cost
            self.stitched_workspace = orch.workspace
            self.stage3_workspace = orch.workspace
            sub_path_str: str | None = None
            audit_path_str: str | None = None
            cp_path_str: str | None = None
            if self.run_dir is not None:
                self.run_dir.mkdir(parents=True, exist_ok=True)
                cp_path = self.run_dir / "checkpoint.json"
                _save_workspace_v4_checkpoint(
                    cp_path,
                    orch.workspace,
                    run_id=self.run_id,
                    finalized=single_res.finalized,
                    orchestrator=orch,
                    input_sha256=self.input_sha256,
                    configuration_sha256=self.configuration_sha256,
                    configuration_components=self.configuration_components,
                    operational_settings=self.operational_settings,
                )
                cp_path_str = str(cp_path)
                if (self.run_dir / "synthphylo_submission.json").exists():
                    sub_path_str = str(self.run_dir / "synthphylo_submission.json")
                if (self.run_dir / "substance_v2_audit.json").exists():
                    audit_path_str = str(self.run_dir / "substance_v2_audit.json")
            return HierarchicalSessionResult(
                run_id=self.run_id,
                dataset_id=self.wordlist_input.dataset_id,
                used_hierarchy=False,
                hierarchical_threshold=self.hierarchical_threshold,
                recursion_depth=self.recursion_depth,
                final_rev=single_res.final_rev,
                finalized=single_res.finalized,
                triage_partition=None,
                promoted_dossiers=(),
                subsession_records=(),
                stitched_working_board=single_res.working_board,
                substance_v2_report=None,
                family_verification=None,
                single_session_result=single_res,
                total_turn_count=single_res.turn_count,
                total_tool_call_count=single_res.tool_call_count,
                total_cost_usd=single_res.total_cost_usd,
                responses_without_cost=single_res.responses_without_cost,
                elapsed_seconds=round(max(0.0, self.clock_fn() - started), 4),
                usage_totals=single_res.usage_totals,
                checkpoint_path=cp_path_str,
                submission_path=sub_path_str,
                audit_report_path=audit_path_str,
            )

        # --- Hierarchical 3-Stage Path (> hierarchical_threshold taxa) ---
        out_dir = self.run_dir
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)

        total_turns = 0
        total_tool_calls = 0
        total_cost = 0.0
        total_usage = SessionUsageTotals()
        total_responses_without_cost = 0

        # Stage 1: Macro-Triage
        diagnostics = compute_macro_triage_diagnostics(self.wordlist_input)
        (
            partition,
            s1_turns,
            s1_calls,
            s1_cost,
            s1_usage,
            s1_unknown_cost,
        ) = self._run_stage1_macro_triage(diagnostics, run_started=started)
        partition.validate_covers_taxa(self.wordlist_input.taxon_ids)
        self.triage_partition = partition
        total_turns += s1_turns
        total_tool_calls += s1_calls
        total_cost += float(s1_cost or 0.0)
        total_usage = total_usage.merge(s1_usage)
        total_responses_without_cost += int(s1_unknown_cost or 0)

        triage_path_str: str | None = None
        if out_dir is not None:
            triage_path = out_dir / "triage_manifest.json"
            triage_path.write_text(
                partition.model_dump_json(indent=2) + "\n", encoding="utf-8"
            )
            triage_path_str = str(triage_path)

        # Stage 2: Isolated Clade Sub-Sessions (fresh 0-token context each; parallelizable)
        dossiers_ordered: list[PromotedCladeDossier] = []
        sub_records: list[HierarchicalSubsessionRecord] = []
        sub_workspaces: dict[str, FamilyWorkspace] = {}
        dossiers_by_id: dict[str, PromotedCladeDossier] = {}

        if self.max_parallel_subsessions > 1 and len(partition.fat_clades) > 1:
            with ThreadPoolExecutor(
                max_workers=min(self.max_parallel_subsessions, len(partition.fat_clades))
            ) as pool:
                futures = [
                    (
                        clade,
                        pool.submit(
                            self._run_stage2_clade_subsession, clade, out_dir=out_dir
                        ),
                    )
                    for clade in partition.fat_clades
                ]
                for clade, fut in futures:
                    s_ws, dos, rec, t_cnt, c_cnt, c_usd, sub_usage, sub_unknown = fut.result()
                    sub_workspaces[clade.clade_id] = s_ws
                    dossiers_by_id[clade.clade_id] = dos
                    dossiers_ordered.append(dos)
                    sub_records.append(rec)
                    total_turns += t_cnt
                    total_tool_calls += c_cnt
                    total_cost += float(c_usd or 0.0)
                    total_usage = total_usage.merge(sub_usage)
                    total_responses_without_cost += int(sub_unknown or 0)
        else:
            for clade in partition.fat_clades:
                s_ws, dos, rec, t_cnt, c_cnt, c_usd, sub_usage, sub_unknown = (
                    self._run_stage2_clade_subsession(clade, out_dir=out_dir)
                )
                sub_workspaces[clade.clade_id] = s_ws
                dossiers_by_id[clade.clade_id] = dos
                dossiers_ordered.append(dos)
                sub_records.append(rec)
                total_turns += t_cnt
                total_tool_calls += c_cnt
                total_cost += float(c_usd or 0.0)
                total_usage = total_usage.merge(sub_usage)
                total_responses_without_cost += int(sub_unknown or 0)

        self.subsession_workspaces = dict(sub_workspaces)
        self.promoted_dossiers = dict(dossiers_by_id)

        # Stage 3: Compose Stage-3 WordlistInput & Run Deep-Time Root Session (recursive if > threshold)
        stage3_input = compose_stage3_wordlist_input(
            self.wordlist_input,
            partition,
            dossiers_ordered,
            dataset_id=f"{self.wordlist_input.dataset_id}__stage3",
        )
        stage3_dir: Path | None = (out_dir / "stage3") if out_dir is not None else None
        if stage3_dir is not None:
            stage3_dir.mkdir(parents=True, exist_ok=True)

        stage3_finalized = False
        if len(stage3_input.taxa) > self.hierarchical_threshold:
            if len(stage3_input.taxa) >= len(self.wordlist_input.taxa):
                raise RuntimeError(
                    "Hierarchical Stage-3 recursion failed to reduce taxon count "
                    f"({len(stage3_input.taxa)} >= {len(self.wordlist_input.taxa)})."
                )
            recursive_orch = HierarchicalFamilyOrchestrator(
                self.provider,
                stage3_input,
                hierarchical_threshold=self.hierarchical_threshold,
                triage_mode=self.triage_mode,
                provider_factory=self.provider_factory,
                max_parallel_subsessions=self.max_parallel_subsessions,
                instructions=self.instructions,
                compaction_watermark_tokens=self.compaction_watermark_tokens,
                max_turns=self.max_turns,
                max_turns_explicit=self.max_turns_explicit,
                max_tool_calls=self.max_tool_calls,
                max_tool_calls_explicit=self.max_tool_calls_explicit,
                max_total_cost_usd=self.max_total_cost_usd,
                unknown_cost_reserve_usd=self.unknown_cost_reserve_usd,
                max_run_seconds=self.max_run_seconds,
                max_retries=self.max_retries,
                retry_backoff_seconds=self.retry_backoff_seconds,
                max_retry_seconds=self.max_retry_seconds,
                retry_max_delay_seconds=self.retry_max_delay_seconds,
                sleep_fn=self.sleep_fn,
                clock_fn=self.clock_fn,
                jitter_fn=self.jitter_fn,
                intervention_queue=self.intervention_queue,
                event_listener=self.event_listener,
                event_bus=self.event_bus,
                ui_trace_writer=self.ui_trace_writer,
                enable_ask_linguist=self.enable_ask_linguist,
                ask_linguist_responder=self.ask_linguist_responder,
                max_ask_linguist_calls=self.max_ask_linguist_calls,
                min_turns_between_asks=self.min_turns_between_asks,
                run_dir=stage3_dir,
                run_id=f"{self.run_id}__d{self.recursion_depth + 1}",
                configuration_sha256=self.configuration_sha256,
                recursion_depth=self.recursion_depth + 1,
                _intervention_dispatcher=self.intervention_dispatcher,
            )
            rec_res = recursive_orch.run()
            assert recursive_orch.stitched_workspace is not None
            stage3_ws = recursive_orch.stitched_workspace
            stage3_finalized = rec_res.finalized
            total_turns += rec_res.total_turn_count
            total_tool_calls += rec_res.total_tool_call_count
            total_cost += float(rec_res.total_cost_usd or 0.0)
            total_usage = total_usage.merge(rec_res.usage_totals)
            total_responses_without_cost += int(rec_res.responses_without_cost or 0)
        else:
            stage3_ws = FamilyWorkspace(stage3_input)
            stage3_ws.attach_promoted_clade_dossiers(dossiers_ordered)
            stage3_provider = self._resolve_provider(
                "stage3", "stage3", "Root", stage3_input
            )
            stage3_sub_id = (
                "stage3"
                if self.recursion_depth == 0
                else f"d{self.recursion_depth}_stage3"
            )
            stage3_event_listener = self._make_scoped_event_listener(
                stage="stage3", subsession_id=stage3_sub_id
            )
            stage3_trace_writer = (
                self.ui_trace_writer.scoped(stage="stage3", subsession_id=stage3_sub_id)
                if self.ui_trace_writer is not None
                else None
            )
            if self.intervention_dispatcher is not None:
                self.intervention_dispatcher.set_default_subsession(stage3_sub_id)
                stage3_intervention_queue: InterventionQueue | None = (
                    self.intervention_dispatcher.child_queue(stage3_sub_id)
                )
            else:
                stage3_intervention_queue = self.intervention_queue

            def _save_stage3_cp(active_s3: FamilySessionOrchestrator) -> None:
                if stage3_dir is not None:
                    _save_workspace_v4_checkpoint(
                        stage3_dir / "checkpoint.json",
                        active_s3.workspace,
                        run_id=active_s3.run_id,
                        finalized=active_s3.session_context.finalized,
                        orchestrator=active_s3,
                        configuration_sha256=self.configuration_sha256,
                    )

            stage3_orch = FamilySessionOrchestrator(
                stage3_provider,
                stage3_ws,
                instructions=self.instructions,
                compaction_watermark_tokens=self.compaction_watermark_tokens,
                max_turns=self.max_turns,
                max_turns_explicit=self.max_turns_explicit,
                max_tool_calls=self.max_tool_calls,
                max_tool_calls_explicit=self.max_tool_calls_explicit,
                max_total_cost_usd=self.max_total_cost_usd,
                unknown_cost_reserve_usd=self.unknown_cost_reserve_usd,
                max_run_seconds=self.max_run_seconds,
                max_retries=self.max_retries,
                retry_backoff_seconds=self.retry_backoff_seconds,
                max_retry_seconds=self.max_retry_seconds,
                retry_max_delay_seconds=self.retry_max_delay_seconds,
                sleep_fn=self.sleep_fn,
                clock_fn=self.clock_fn,
                jitter_fn=self.jitter_fn,
                require_explicit_finalize=self.require_explicit_finalize,
                max_no_tool_turns=self.max_no_tool_turns,
                intervention_queue=stage3_intervention_queue,
                event_listener=stage3_event_listener,
                ui_trace_writer=stage3_trace_writer,
                checkpoint_callback=(_save_stage3_cp if stage3_dir is not None else None),
                enable_ask_linguist=self.enable_ask_linguist,
                ask_linguist_responder=self.ask_linguist_responder,
                max_ask_linguist_calls=self.max_ask_linguist_calls,
                min_turns_between_asks=self.min_turns_between_asks,
                run_dir=stage3_dir,
                run_id=f"{self.run_id}__stage3",
            )
            try:
                s3_res = stage3_orch.run()
                stage3_finalized = s3_res.finalized
                total_turns += s3_res.turn_count
                total_tool_calls += s3_res.tool_call_count
                total_cost += float(s3_res.total_cost_usd or 0.0)
                total_usage = total_usage.merge(s3_res.usage_totals)
                total_responses_without_cost += int(s3_res.responses_without_cost or 0)
            except (AgentLoopLimitError, RunBudgetExceeded):
                stage3_finalized = False
                total_turns += stage3_orch._turn_count
                total_tool_calls += stage3_orch._tool_call_count
                total_cost += float(stage3_orch._total_cost_usd or 0.0)
                total_usage = total_usage.merge(stage3_orch.usage_totals)
                total_responses_without_cost += int(stage3_orch.responses_without_cost or 0)
            stage3_ws = stage3_orch.workspace
            if stage3_dir is not None:
                _save_workspace_v4_checkpoint(
                    stage3_dir / "checkpoint.json",
                    stage3_ws,
                    run_id=stage3_orch.run_id,
                    finalized=stage3_finalized,
                    orchestrator=stage3_orch,
                    configuration_sha256=self.configuration_sha256,
                )

        self._responses_without_cost = total_responses_without_cost
        self.stage3_workspace = stage3_ws

        # Final Stitching + Whole-Family Derivation Verification + R07 real_run_substance_v2 Audit
        stitched_ws = stitch_hierarchical_workspace(
            self.wordlist_input,
            stage3_ws,
            sub_workspaces,
            dossiers=dossiers_by_id,
        )
        self.stitched_workspace = stitched_ws
        stitched_root_lex = stitched_ws.current_snapshot.node_proto_lexicons.get("Root")
        fam_verification = (
            verify_family_derivation(stitched_ws, failures_only=True)
            if stitched_root_lex is not None and bool(stitched_root_lex.proto_forms_by_concept)
            else None
        )
        substance_report = evaluate_real_run_substance_v2(
            stitched_ws,
            precomputed_family_verification=fam_verification,
        )
        stitched_board = stitched_ws.render_working_board()
        overall_finalized = bool(
            stage3_finalized and all(r.finalized for r in sub_records)
        )

        checkpoint_path_str: str | None = None
        submission_path_str: str | None = None
        audit_path_str: str | None = None
        manifest_path_str: str | None = None

        elapsed_total = round(max(0.0, self.clock_fn() - started), 4)
        if out_dir is not None:
            cp_path = out_dir / "checkpoint.json"
            _save_workspace_v4_checkpoint(
                cp_path,
                stitched_ws,
                run_id=self.run_id,
                finalized=overall_finalized,
                input_sha256=self.input_sha256,
                configuration_sha256=self.configuration_sha256,
                configuration_components=self.configuration_components,
                operational_settings=self.operational_settings,
                cumulative_cost_usd=total_cost,
                cumulative_elapsed_seconds=elapsed_total,
                responses_without_cost=total_responses_without_cost,
                usage_totals=total_usage,
            )
            checkpoint_path_str = str(cp_path)

            submission = workspace_to_synthphylo_submission(stitched_ws)
            sub_path = out_dir / "synthphylo_submission.json"
            sub_path.write_text(
                submission.model_dump_json(indent=2) + "\n", encoding="utf-8"
            )
            submission_path_str = str(sub_path)

            audit_path = out_dir / "substance_v2_audit.json"
            audit_path.write_text(
                substance_report.model_dump_json(indent=2) + "\n", encoding="utf-8"
            )
            audit_path_str = str(audit_path)

            manifest = HierarchicalRunManifest(
                run_id=self.run_id,
                dataset_id=self.wordlist_input.dataset_id,
                hierarchical_threshold=self.hierarchical_threshold,
                recursion_depth=self.recursion_depth,
                input_taxon_count=len(self.wordlist_input.taxa),
                stage3_taxon_ids=stage3_input.taxon_ids,
                untouched_isolate_ids=partition.untouched_isolates,
                subsessions=tuple(sub_records),
                promoted_proto_revision_count=len(
                    stitched_ws.current_snapshot.promoted_proto_revisions
                ),
                stitched_final_rev=stitched_ws.rev,
                final_r07_passed=substance_report.passed,
                final_r07_blocking_count=substance_report.blocking_count,
                triage_manifest_path=triage_path_str,
                stitched_checkpoint_path=checkpoint_path_str,
                submission_path=submission_path_str,
                substance_v2_audit_path=audit_path_str,
            )
            manifest_path = out_dir / "hierarchical_manifest.json"
            manifest_path.write_text(
                manifest.model_dump_json(indent=2) + "\n", encoding="utf-8"
            )
            manifest_path_str = str(manifest_path)

        return HierarchicalSessionResult(
            run_id=self.run_id,
            dataset_id=self.wordlist_input.dataset_id,
            used_hierarchy=True,
            hierarchical_threshold=self.hierarchical_threshold,
            recursion_depth=self.recursion_depth,
            final_rev=stitched_ws.rev,
            finalized=overall_finalized,
            triage_partition=partition,
            promoted_dossiers=tuple(dossiers_ordered),
            subsession_records=tuple(sub_records),
            stitched_working_board=stitched_board,
            substance_v2_report=substance_report,
            family_verification=fam_verification,
            single_session_result=None,
            total_turn_count=total_turns,
            total_tool_call_count=total_tool_calls,
            total_cost_usd=round(total_cost, 6),
            responses_without_cost=total_responses_without_cost,
            elapsed_seconds=elapsed_total,
            usage_totals=total_usage,
            manifest_path=manifest_path_str,
            triage_manifest_path=triage_path_str,
            checkpoint_path=checkpoint_path_str,
            submission_path=submission_path_str,
            audit_report_path=audit_path_str,
        )


__all__ = [
    "DEFAULT_HIERARCHICAL_THRESHOLD",
    "HierarchicalFamilyOrchestrator",
    "HierarchicalSessionResult",
    "MacroTriageDiagnostics",
    "SubsessionProviderFactory",
    "TaxonNeighborSummary",
    "compute_macro_triage_diagnostics",
    "propose_deterministic_macro_triage_partition",
]
