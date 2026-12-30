"""Deterministic Promotion Compiler, Stage-3 WordlistInput Composer & Full-Family Stitcher.

Implements §9.2–§9.3 of the v3.2 Hierarchical "Fat Clade" Macro-Family Scaling protocol:
- ``slice_wordlist_input_for_taxa``: zero-leakage Stage-2 sub-session slicing.
- ``compile_promoted_clade_dossier``: enforces all 4 Mandatory Promotion Invariants
  (top-K candidate preservation, rule-derived ``ambiguous_slots`` merger tagging,
  pre-quarantined intra-clade loan stripping, and conservative ``relic_archaism`` promotion).
- ``compose_stage3_wordlist_input``: composes promoted Stage-2 dossiers and untouched
  ``[ATTESTED]`` Stage-1 isolates into a valid ``WordlistInput``.
- ``load_subsession_workspace_and_dossier``: lazy, read-only RAM-cached loader reading
  ``TaxonSpec.subsession_checkpoint_ref`` at 0 standing prompt cost.
- ``stitch_hierarchical_workspace``: splices Stage-2 subtrees into the Stage-3 Root
  workspace, reconciles Stage-3 ``PromotedProtoRevision``s (``pr*``) cleanly downward,
  merges all ledgers collision-free, and returns one unified full-family ``FamilyWorkspace``.
"""

from __future__ import annotations

import math
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cognate_reconstruction.alignment.short_ids import (
    WorkspaceIdAllocator,
    is_branch_rule_id,
)
from cognate_reconstruction.forward.synthesizer import (
    ResolvedNodeForm,
    resolve_leaf_active_forms,
)
from cognate_reconstruction.phonology.conservatism import (
    compute_child_conservatism_reports,
    compute_marginal_segment_profiles,
)
from cognate_reconstruction.phonology.features import STRESS_MARKS, strip_stress_marks
from cognate_reconstruction.rules.forward_engine import ForwardRuleEngine, ParsedForwardRule
from cognate_reconstruction.schemas.common import MORPHOLOGICAL_BOUNDARY_TOKENS
from cognate_reconstruction.schemas.phoneme_classes import (
    PhonemeClassDefinition,
    PhonemeClassFileSpec,
    PhonemeEntrySpec,
)
from cognate_reconstruction.schemas.promotion import (
    MacroTriagePartition,
    PromotedCladeDossier,
)
from cognate_reconstruction.schemas.wordlist_input import (
    InputForm,
    PartialStructuredPriors,
    TaxonSpec,
    WordlistInput,
)
from cognate_reconstruction.schemas.workspace import (
    ArchivedCladeRecord,
    BorrowingAnnotation,
    CognateClusterState,
    MorphemePatternRule,
    NodeProtoLexiconState,
    OrderedSoundRule,
    OrthographyEmendation,
    PromotedProtoRevision,
    SemanticShiftLink,
    TreeNodeState,
    WorkspaceSnapshot,
)
if TYPE_CHECKING:
    from cognate_reconstruction.traversal.checkpoint import (
        CheckpointStore,
        FamilyCheckpoint,
        WorkspaceSessionCheckpoint,
    )
from cognate_reconstruction.workspace.snapshots import WorkspaceSnapshotStore
from cognate_reconstruction.workspace.state import FamilyWorkspace


def _norm_tok(token: str) -> str:
    return unicodedata.normalize("NFC", token)


def _phonetic_segments(
    segments: Sequence[str],
    boundaries: frozenset[str] = MORPHOLOGICAL_BOUNDARY_TOKENS,
) -> tuple[str, ...]:
    return tuple(_norm_tok(s) for s in segments if s not in boundaries)


def _filter_leaf_phoneme_classes(
    spec: PhonemeClassFileSpec | None,
    *,
    visible_tokens: set[str],
    valid_taxon_ids: set[str],
) -> PhonemeClassFileSpec | None:
    """Restrict ``PhonemeClassFileSpec`` strictly to visible tokens & valid taxa (zero leakage)."""
    if spec is None:
        return None
    filtered_classes: list[PhonemeClassDefinition] = []
    seen_class_keys: set[tuple[str, tuple[str, ...]]] = set()
    for cls in spec.classes:
        if cls.scope_node_ids:
            scope = tuple(sorted(nid for nid in cls.scope_node_ids if nid in valid_taxon_ids))
            if not scope:
                continue
        else:
            scope = ()
        members = tuple(m for m in cls.members if _norm_tok(m) in visible_tokens)
        if not members:
            continue
        key = (cls.class_id, scope)
        if key in seen_class_keys:
            continue
        seen_class_keys.add(key)
        filtered_classes.append(
            cls.model_copy(update={"members": members, "scope_node_ids": scope})
        )
    filtered_phonemes: list[PhonemeEntrySpec] = []
    for entry in spec.phonemes:
        if _norm_tok(entry.token) not in visible_tokens:
            continue
        if entry.scope_node_ids:
            scope = tuple(sorted(nid for nid in entry.scope_node_ids if nid in valid_taxon_ids))
            if not scope:
                continue
        else:
            scope = ()
        filtered_phonemes.append(entry.model_copy(update={"scope_node_ids": scope}))
    if not filtered_classes and not filtered_phonemes:
        return None
    return spec.model_copy(
        update={
            "classes": tuple(filtered_classes),
            "phonemes": tuple(filtered_phonemes),
        }
    )


def slice_wordlist_input_for_taxa(
    raw_input: WordlistInput,
    member_taxon_ids: Sequence[str],
    *,
    dataset_id: str | None = None,
) -> WordlistInput:
    """Slice ``raw_input`` strictly to ``member_taxon_ids`` for an isolated Stage-2 Sub-Session."""
    ordered_ids = tuple(dict.fromkeys(member_taxon_ids))
    if len(ordered_ids) < 2:
        raise ValueError(
            f"Stage-2 clade slice requires >= 2 member taxa, got {len(ordered_ids)}"
        )
    taxa_by_id = raw_input.taxa_by_id
    unknown = [tid for tid in ordered_ids if tid not in taxa_by_id]
    if unknown:
        raise ValueError(f"slice_wordlist_input_for_taxa: unknown taxon IDs {unknown}")

    taxon_set = set(ordered_ids)
    sliced_taxa = tuple(taxa_by_id[tid] for tid in ordered_ids)
    sliced_forms = tuple(f for f in raw_input.forms if f.taxon_id in taxon_set)
    if len(sliced_forms) < 2:
        raise ValueError(
            f"Stage-2 clade slice for {ordered_ids} has fewer than 2 forms"
        )
    sliced_form_ids = {f.form_id for f in sliced_forms}

    sliced_paradigms = (
        tuple(p for p in raw_input.paradigms if p.variety_id in taxon_set)
        if raw_input.include_paradigms
        else ()
    )
    include_paradigms = bool(raw_input.include_paradigms and sliced_paradigms)

    visible_tokens: set[str] = set()
    for t in sliced_taxa:
        visible_tokens.update(_norm_tok(tok) for tok in t.promoted_inventory)
    for f in sliced_forms:
        visible_tokens.update(_norm_tok(tok) for tok in f.segments)
        for opts in f.ambiguous_slots.values():
            visible_tokens.update(_norm_tok(tok) for tok in opts)
    for p in sliced_paradigms:
        for cell in p.cells:
            visible_tokens.update(_norm_tok(tok) for tok in cell.segments)

    filtered_classes = _filter_leaf_phoneme_classes(
        raw_input.leaf_phoneme_classes,
        visible_tokens=visible_tokens,
        valid_taxon_ids=taxon_set,
    )

    sliced_priors: PartialStructuredPriors | None = None
    if raw_input.partial_priors is not None:
        pp = raw_input.partial_priors
        kept_clusters = {
            cid: tuple(fid for fid in fids if fid in sliced_form_ids)
            for cid, fids in pp.cognate_clusters.items()
        }
        kept_clusters = {cid: fids for cid, fids in kept_clusters.items() if fids}
        kept_loans = frozenset(fid for fid in pp.known_loan_form_ids if fid in sliced_form_ids)
        if kept_clusters or kept_loans:
            sliced_priors = PartialStructuredPriors(
                cognate_clusters=kept_clusters,
                initial_tree_newick=None,
                known_loan_form_ids=kept_loans,
            )

    return WordlistInput(
        dataset_id=dataset_id or raw_input.dataset_id,
        taxa=sliced_taxa,
        concept_ids=raw_input.concept_ids,
        forms=sliced_forms,
        leaf_phoneme_classes=filtered_classes,
        include_paradigms=include_paradigms,
        paradigms=sliced_paradigms,
        partial_priors=sliced_priors,
        prompt_priors=None,
    )


# ---------------------------------------------------------------------------
# Lazy read-only Stage-2 checkpoint & dossier loader (0 standing prompt cost)
# ---------------------------------------------------------------------------


def load_subsession_workspace_and_dossier(
    workspace: FamilyWorkspace,
    taxon_id: str,
) -> tuple[FamilyWorkspace | None, PromotedCladeDossier | None, bool]:
    """Lazily load and RAM-cache a promoted clade's Stage-2 workspace & dossier.

    Returns ``(subsession_workspace, dossier, loaded_from_cache)``.
    Zero disk reads happen until the first call for ``taxon_id``.
    """
    cache: dict[str, tuple[FamilyWorkspace | None, PromotedCladeDossier | None]] = (
        workspace._subsession_checkpoint_cache
    )
    if taxon_id in cache:
        sub_ws, cached_dossier = cache[taxon_id]
        if cached_dossier is None:
            cached_dossier = workspace.get_promoted_clade_dossier(taxon_id)
            if cached_dossier is not None:
                cache[taxon_id] = (sub_ws, cached_dossier)
        return sub_ws, cached_dossier, True

    taxon = workspace.taxa_by_id.get(taxon_id)
    dossier: PromotedCladeDossier | None = workspace.get_promoted_clade_dossier(taxon_id)
    sub_ws: FamilyWorkspace | None = None

    cp_ref = taxon.subsession_checkpoint_ref if taxon is not None else None
    if cp_ref:
        cp_path = Path(cp_ref).expanduser()
        if cp_path.exists():
            from cognate_reconstruction.traversal.checkpoint import (
                CheckpointStore,
                FamilyCheckpoint,
                WorkspaceSessionCheckpoint,
            )

            raw_text = cp_path.read_text(encoding="utf-8")
            session_state: WorkspaceSessionCheckpoint | None = None
            try:
                cp = CheckpointStore(cp_path).load()
                session_state = cp.workspace_session
            except Exception:
                try:
                    cp_alt = FamilyCheckpoint.model_validate_json(raw_text)
                    session_state = cp_alt.workspace_session
                except Exception:
                    session_state = WorkspaceSessionCheckpoint.model_validate_json(raw_text)
            if session_state is not None:
                sub_ws = FamilyWorkspace.from_checkpoint_state(
                    session_state.wordlist_input,
                    latest_snapshot=session_state.latest_snapshot,
                    delta_journal=session_state.delta_journal,
                    id_counters=session_state.id_counters,
                    stored_node_hypotheses=session_state.stored_node_hypotheses,
                    units_v3_id_maps=session_state.units_v3_id_maps,
                    last_event_id=session_state.last_event_id,
                )
            if dossier is None:
                sibling_dossier = cp_path.parent / "dossier.json"
                if sibling_dossier.exists():
                    try:
                        dossier = PromotedCladeDossier.model_validate_json(
                            sibling_dossier.read_text(encoding="utf-8")
                        )
                    except Exception:
                        dossier = None

    cache[taxon_id] = (sub_ws, dossier)
    return sub_ws, dossier, False


# ---------------------------------------------------------------------------
# Invariant 2 helper: rule-derived & Root-beam ambiguous_slots merger tagging
# ---------------------------------------------------------------------------


def _extract_substitution_merger_rules(
    workspace: FamilyWorkspace,
    root_inventory: set[str],
) -> list[tuple[str, str, ParsedForwardRule, frozenset[str], str]]:
    """Extract many-to-one substitution mergers ``(src, tgt, parsed, affected_leaves, edge_key)``."""
    snap = workspace.current_snapshot
    engine = ForwardRuleEngine()
    mergers: list[tuple[str, str, ParsedForwardRule, frozenset[str], str]] = []

    for edge_key, rules in sorted(snap.branch_rules.items()):
        if "->" not in edge_key:
            continue
        _parent_id, child_id = edge_key.split("->", 1)
        affected_leaves = workspace.descendant_leaves(child_id)
        if not affected_leaves:
            continue
        for rule in rules:
            if rule.operation != "substitute":
                continue
            try:
                parsed = engine.parse(
                    rule.dsl,
                    operation=rule.operation,
                    rule_id=rule.rule_id,
                    tier=rule.tier,
                    notes=rule.notes,
                )
            except Exception:
                continue
            if len(parsed.replacements) != 1 or len(parsed.targets) != 1:
                continue
            repl_atom = parsed.replacements[0]
            if repl_atom.kind != "literal" or not repl_atom.literal:
                continue
            tgt = _norm_tok(repl_atom.literal)
            if not tgt or tgt in ("Ø", "0") or tgt in MORPHOLOGICAL_BOUNDARY_TOKENS:
                continue
            matcher = parsed.targets[0]
            candidate_srcs: list[str] = []
            if matcher.kind in ("literal", "disjunction") and matcher.literals:
                for lit in matcher.literals:
                    src = _norm_tok(lit)
                    if src and src != tgt and src not in MORPHOLOGICAL_BOUNDARY_TOKENS:
                        candidate_srcs.append(src)
            else:
                for tok in sorted(root_inventory):
                    if tok == tgt or tok in MORPHOLOGICAL_BOUNDARY_TOKENS:
                        continue
                    try:
                        probe = engine.apply_rule(parsed, (tok,))
                    except Exception:
                        continue
                    if probe.applied and probe.output_segments == (tgt,):
                        candidate_srcs.append(tok)
            for src in candidate_srcs:
                # Many-to-one merger: target already exists in the clade proto/daughter inventory
                if tgt in root_inventory:
                    mergers.append((src, tgt, parsed, affected_leaves, edge_key))
    return mergers


def _rule_env_matches_at(
    engine: ForwardRuleEngine,
    parsed_rule: ParsedForwardRule,
    segments: tuple[str, ...],
    slot_idx: int,
    hypothetical_src: str,
) -> bool:
    """Return True if ``parsed_rule`` would rewrite ``hypothetical_src`` at ``slot_idx`` into ``segments[slot_idx]``."""
    test_segs = list(segments)
    test_segs[slot_idx] = hypothetical_src
    try:
        out = engine.apply_rule(parsed_rule, tuple(test_segs))
    except Exception:
        return False
    return out.applied and out.output_segments == segments


def _expand_attested_member_leaves(workspace: FamilyWorkspace) -> tuple[str, ...]:
    """Expand descendant leaves of ``Root``, unwrapping nested ``llm_reconstructed`` taxa if recursive."""
    ordered: list[str] = []
    seen: set[str] = set()
    for tid in workspace.wordlist_input.taxon_ids:
        taxon = workspace.taxa_by_id[tid]
        if taxon.origin == "llm_reconstructed" and taxon.member_leaf_ids:
            for leaf in taxon.member_leaf_ids:
                if leaf not in seen:
                    seen.add(leaf)
                    ordered.append(leaf)
        else:
            if tid not in seen:
                seen.add(tid)
                ordered.append(tid)
    return tuple(ordered)


# ---------------------------------------------------------------------------
# Promotion Compiler (§9.3 all 4 Mandatory Promotion Invariants)
# ---------------------------------------------------------------------------


def compile_promoted_clade_dossier(
    workspace: FamilyWorkspace,
    *,
    subsession_id: str,
    promoted_taxon_id: str,
    checkpoint_ref: str | None = None,
    top_k: int = 5,
    r07_tier1_defects: int | None = None,
) -> PromotedCladeDossier:
    """Compile a deterministic Stage-2 -> Stage-3 ``PromotedCladeDossier``.

    Enforces all 4 Mandatory Promotion Invariants (§9.3):
    1. Top-K candidate preservation (rank 1 primary + rank 2..K beam runner-ups, K <= 5).
    2. Rule-derived & Root-polarization ``ambiguous_slots`` merger tagging.
    3. Pre-quarantined intra-clade loan stripping (excluded before promotion; retained in checkpoint).
    4. Conservative ``relic_archaism`` witness promotion via ``ChildConservatismReport`` +
       ``MarginalSegmentProfile``.
    """
    if top_k < 1 or top_k > 5:
        raise ValueError(f"top_k must be in [1, 5], got {top_k}")

    snap = workspace.current_snapshot
    root_lex = snap.node_proto_lexicons.get("Root")
    if root_lex is None or not root_lex.proto_forms_by_concept:
        raise ValueError(
            f"Cannot compile PromotedCladeDossier for {promoted_taxon_id!r}: "
            "Stage-2 workspace has no committed 'Root' proto-lexicon."
        )

    member_leaf_ids = _expand_attested_member_leaves(workspace)
    if len(member_leaf_ids) < 2:
        raise ValueError(
            f"Promoted clade {promoted_taxon_id!r} must aggregate >= 2 member leaves, "
            f"got {len(member_leaf_ids)}"
        )

    subsession_taxa = set(workspace.wordlist_input.taxon_ids)
    subsession_nodes = set(snap.nodes.keys()) - {"Root"}

    # --- Invariant 3: Pre-quarantined intra-clade loan identification & exclusion ---
    borrowed_form_ids: set[str] = set()
    stripped_intra_clade_loan_count = 0
    for fid, b_ann in snap.borrowings.items():
        if b_ann.status != "borrowed":
            continue
        borrowed_form_ids.add(fid)
        if b_ann.taxon_id in subsession_taxa and (
            b_ann.donor == "?"
            or b_ann.donor in subsession_taxa
            or b_ann.donor in subsession_nodes
            or b_ann.donor in set(member_leaf_ids)
        ):
            stripped_intra_clade_loan_count += 1

    # Active non-borrowed daughter forms per leaf taxon
    active_by_taxon: dict[str, dict[str, list[ResolvedNodeForm]]] = {}
    forms_by_taxon_for_conservatism: dict[str, list[tuple[str, tuple[str, ...]]]] = {}
    non_borrowed_by_concept: dict[str, list[ResolvedNodeForm]] = defaultdict(list)

    for tid in workspace.wordlist_input.taxon_ids:
        t_map, _ = resolve_leaf_active_forms(
            workspace,
            tid,
            exclude_borrowed=True,
            apply_morpheme_patterns=True,
            include_relic_archaisms=False,
        )
        active_by_taxon[tid] = t_map
        cons_list: list[tuple[str, tuple[str, ...]]] = []
        for cid, flist in sorted(t_map.items()):
            for rf in flist:
                non_borrowed_by_concept[cid].append(rf)
                cons_list.append((cid, rf.phonetic_segments))
        forms_by_taxon_for_conservatism[tid] = cons_list

    # Identify majority cognate cluster per concept (strictly non-borrowed!)
    majority_cluster_by_concept: dict[str, set[str]] = {}
    majority_taxa_by_concept: dict[str, set[str]] = {}
    clusters_by_concept: dict[str, list[CognateClusterState]] = defaultdict(list)
    for cg in snap.cognate_clusters.values():
        clusters_by_concept[cg.concept_id].append(cg)

    for cid in workspace.wordlist_input.concept_ids:
        non_borrowed_fids = {rf.form_id for rf in non_borrowed_by_concept.get(cid, ())}
        if not non_borrowed_fids:
            continue
        best_fids: set[str] = set()
        best_taxa: set[str] = set()
        best_key: tuple[int, str] = (-1, "")
        for cg in clusters_by_concept.get(cid, ()):
            clean_fids = [fid for fid in cg.form_ids if fid in non_borrowed_fids]
            if not clean_fids:
                continue
            cg_taxa = {
                workspace.forms_by_id[fid].taxon_id
                for fid in clean_fids
                if fid in workspace.forms_by_id
            }
            if len(cg_taxa) > best_key[0] or (
                len(cg_taxa) == best_key[0]
                and (not best_key[1] or cg.cluster_id < best_key[1])
            ):
                best_key = (len(cg_taxa), cg.cluster_id)
                best_fids = set(clean_fids)
                best_taxa = cg_taxa
        if best_fids:
            majority_cluster_by_concept[cid] = best_fids
            majority_taxa_by_concept[cid] = best_taxa
        else:
            majority_cluster_by_concept[cid] = non_borrowed_fids
            majority_taxa_by_concept[cid] = {
                rf.taxon_id for rf in non_borrowed_by_concept.get(cid, ())
            }

    # Build proto + daughter inventory for rule-derived merger detection
    proto_and_daughter_inventory: set[str] = set()
    for segs in root_lex.proto_forms_by_concept.values():
        proto_and_daughter_inventory.update(_phonetic_segments(segs))
    for flist in non_borrowed_by_concept.values():
        for rf in flist:
            proto_and_daughter_inventory.update(rf.phonetic_segments)

    # --- Invariant 2: Rule-derived many-to-one mergers ---
    merger_rules = _extract_substitution_merger_rules(workspace, proto_and_daughter_inventory)
    merged_leaves_by_pair: dict[tuple[str, str], set[str]] = defaultdict(set)
    rules_by_pair: dict[tuple[str, str], list[ParsedForwardRule]] = defaultdict(list)
    for src, tgt, parsed_rule, aff_leaves, _ek in merger_rules:
        merged_leaves_by_pair[(src, tgt)].update(aff_leaves)
        rules_by_pair[(src, tgt)].append(parsed_rule)
    engine = ForwardRuleEngine()

    # --- Invariant 4: ChildConservatismReport + MarginalSegmentProfile ---
    segs_only_by_taxon = {
        tid: [segs for _cid, segs in entries]
        for tid, entries in forms_by_taxon_for_conservatism.items()
    }
    conservatism_reports = compute_child_conservatism_reports(
        segs_only_by_taxon,
        taxon_order=workspace.wordlist_input.taxon_ids,
    )
    marginal_profiles = compute_marginal_segment_profiles(
        forms_by_taxon_for_conservatism,
        conservatism_reports=conservatism_reports,
    )
    report_by_taxon = {r.taxon_id: r for r in conservatism_reports}
    conservative_taxa = {
        r.taxon_id
        for r in conservatism_reports
        if r.recommended_witness or not r.erosion_flags
    }
    recommended_witness_taxa = {
        r.taxon_id for r in conservatism_reports if r.recommended_witness
    }
    has_eroding_sister = any(
        bool(r.erosion_flags) for r in conservatism_reports
    )
    relic_candidate_segments = {
        _norm_tok(mp.segment)
        for mp in marginal_profiles
        if mp.classification == "relic_archaism_candidate"
    }

    # Compute default confidence heuristic if beam probabilities are absent
    base_conf = 0.85
    eff_root_fwd_rate = root_lex.forward_exact_match_rate
    if eff_root_fwd_rate is None and hasattr(workspace, "_live_forward_fit_by_node"):
        eff_root_fwd_rate = workspace._live_forward_fit_by_node(workspace.rev).get("Root")
    if eff_root_fwd_rate is not None:
        base_conf = max(0.25, min(0.98, round(0.5 * eff_root_fwd_rate + 0.45 * (1.0 - root_lex.unaccounted_column_rate), 4)))
    else:
        base_conf = max(0.25, min(0.95, round(0.90 * (1.0 - root_lex.unaccounted_column_rate), 4)))

    primary_forms: list[InputForm] = []
    runner_up_candidates: list[InputForm] = []
    relic_archaism_forms: list[InputForm] = []
    merger_summary_entries: dict[tuple[str, tuple[str, ...]], set[int]] = defaultdict(set)

    # Process concepts in deterministic WordlistInput.concept_ids order
    ordered_concepts = list(workspace.wordlist_input.concept_ids)
    for cid in sorted(root_lex.proto_forms_by_concept):
        if cid not in ordered_concepts:
            ordered_concepts.append(cid)

    for cid in ordered_concepts:
        raw_proto = root_lex.proto_forms_by_concept.get(cid)
        non_borrowed_forms = non_borrowed_by_concept.get(cid, ())

        # Invariant 3: if every attested form in this concept was quarantined as a loan, do NOT promote it!
        raw_concept_forms = [f for f in workspace.wordlist_input.forms if f.concept_id == cid]
        if raw_concept_forms and not non_borrowed_forms:
            continue

        primary_segs: tuple[str, ...] | None = (
            tuple(_norm_tok(s) for s in raw_proto) if raw_proto else None
        )
        beam_entries = root_lex.beam_candidates_by_concept.get(cid, ())

        # Determine witness support count strictly from non-borrowed forms
        maj_taxa = majority_taxa_by_concept.get(cid, set())
        support_count = max(1, len(maj_taxa) if maj_taxa else len({rf.taxon_id for rf in non_borrowed_forms}))

        # Compute ambiguous_slots for primary_segs
        concept_ambig: dict[int, list[str]] = defaultdict(list)
        if primary_segs is not None:
            # Source A: Rule-derived many-to-one mergers where attested majority cluster
            # lies strictly inside merged_leaves(src, tgt) (no unmerged witness disambiguated!)
            for (src, tgt), m_leaves in sorted(merged_leaves_by_pair.items()):
                if not maj_taxa or not (maj_taxa <= m_leaves):
                    continue
                for slot_idx, seg in enumerate(primary_segs):
                    if seg != tgt:
                        continue
                    if any(
                        _rule_env_matches_at(engine, prule, primary_segs, slot_idx, src)
                        for prule in rules_by_pair[(src, tgt)]
                    ):
                        if tgt not in concept_ambig[slot_idx]:
                            concept_ambig[slot_idx].append(tgt)
                        if src not in concept_ambig[slot_idx]:
                            concept_ambig[slot_idx].append(src)

            # Source B: Unpolarized Root beam candidates of equal length with meaningful mass
            if beam_entries:
                top_prob = max(1e-6, float(beam_entries[0][1]))
                for cand_segs_raw, cand_prob in beam_entries[1:top_k]:
                    cand_segs = tuple(_norm_tok(s) for s in cand_segs_raw)
                    if len(cand_segs) != len(primary_segs) or cand_segs == primary_segs:
                        continue
                    if float(cand_prob) < 0.15 * top_prob and float(cand_prob) < 0.12:
                        continue
                    diffs = [
                        i
                        for i, (a, b) in enumerate(zip(primary_segs, cand_segs))
                        if a != b
                        and a not in MORPHOLOGICAL_BOUNDARY_TOKENS
                        and b not in MORPHOLOGICAL_BOUNDARY_TOKENS
                    ]
                    if 1 <= len(diffs) <= 2:
                        for idx in diffs:
                            if primary_segs[idx] not in concept_ambig[idx]:
                                concept_ambig[idx].append(primary_segs[idx])
                            if cand_segs[idx] not in concept_ambig[idx]:
                                concept_ambig[idx].append(cand_segs[idx])

            ambiguous_slots: dict[int, tuple[str, ...]] = {}
            for slot_idx, opts in sorted(concept_ambig.items()):
                uniq = tuple(dict.fromkeys(opts))
                if len(uniq) >= 2:
                    ambiguous_slots[slot_idx] = uniq
                    merger_summary_entries[(primary_segs[slot_idx], uniq)].add(slot_idx)

            # Primary confidence from rank-1 beam probability if available
            primary_conf = base_conf
            if beam_entries:
                for b_segs, b_prob in beam_entries:
                    if tuple(_norm_tok(s) for s in b_segs) == primary_segs:
                        primary_conf = max(0.05, min(1.0, round(float(b_prob), 4)))
                        break

            primary_forms.append(
                InputForm(
                    form_id=f"{promoted_taxon_id}:{cid}:k1",
                    taxon_id=promoted_taxon_id,
                    concept_id=cid,
                    segments=primary_segs,
                    origin="llm_reconstructed",
                    candidate_rank=1,
                    confidence=primary_conf,
                    ambiguous_slots=ambiguous_slots,
                    witness_role="primary_proto",
                    witness_support_count=support_count,
                )
            )

        # --- Invariant 1: Top-K runner-up candidates (rank 2..K, K <= top_k) ---
        concept_runner_count = 0
        seen_cand_seqs: set[tuple[str, ...]] = set()
        if primary_segs is not None:
            seen_cand_seqs.add(primary_segs)
        next_rank = 2
        for b_segs_raw, b_prob in beam_entries:
            if concept_runner_count >= top_k - 1:
                break
            b_segs = tuple(_norm_tok(s) for s in b_segs_raw)
            if not b_segs or b_segs in seen_cand_seqs:
                continue
            seen_cand_seqs.add(b_segs)
            c_prob = max(0.01, min(1.0, round(float(b_prob), 4)))
            runner_up_candidates.append(
                InputForm(
                    form_id=f"{promoted_taxon_id}:{cid}:k{next_rank}",
                    taxon_id=promoted_taxon_id,
                    concept_id=cid,
                    segments=b_segs,
                    origin="llm_reconstructed",
                    candidate_rank=next_rank,
                    confidence=c_prob,
                    ambiguous_slots={},
                    witness_role="primary_proto",
                    witness_support_count=support_count,
                )
            )
            concept_runner_count += 1
            next_rank += 1

        # --- Invariant 4: Conservative relic_archaism witness promotion ---
        maj_fids = majority_cluster_by_concept.get(cid, set())
        relic_candidates: list[tuple[tuple[float, int, str], ResolvedNodeForm]] = []
        primary_phon = _phonetic_segments(primary_segs) if primary_segs is not None else ()
        for rf in non_borrowed_forms:
            if rf.taxon_id not in conservative_taxa:
                continue
            rf_phon = rf.phonetic_segments
            if not rf_phon or (primary_segs is not None and rf_phon == primary_phon):
                continue
            excluded_from_majority = bool(maj_fids) and (rf.form_id not in maj_fids)
            has_relic_seg = any(
                (cleaned := strip_stress_marks(seg))
                and cleaned in relic_candidate_segments
                for seg in rf_phon
            )
            preserves_eroded_material = (
                rf.taxon_id in recommended_witness_taxa
                and has_eroding_sister
                and bool(primary_phon)
                and len(rf_phon) > len(primary_phon)
                and rf_phon[: len(primary_phon)] == primary_phon
            )
            if excluded_from_majority or has_relic_seg or preserves_eroded_material:
                rep = report_by_taxon.get(rf.taxon_id)
                score = rep.conservatism_score if rep is not None else 0.0
                priority = (
                    score,
                    (2 if excluded_from_majority else 0) + (2 if has_relic_seg else 0) + (1 if preserves_eroded_material else 0),
                    rf.taxon_id,
                )
                relic_candidates.append((priority, rf))

        relic_candidates.sort(key=lambda item: (-item[0][0], -item[0][1], item[0][2], item[1].form_id))
        seen_relic_seqs: set[tuple[str, ...]] = set()
        if primary_segs is not None:
            seen_relic_seqs.add(primary_phon)
        relic_added = 0
        for _prio, rf in relic_candidates:
            if relic_added >= 2:
                break
            rf_phon = rf.phonetic_segments
            if rf_phon in seen_relic_seqs:
                continue
            seen_relic_seqs.add(rf_phon)
            relic_conf = max(0.05, min(0.45, round(1.0 / max(2, len(member_leaf_ids)), 4)))
            relic_archaism_forms.append(
                InputForm(
                    form_id=f"{promoted_taxon_id}:{cid}:relic:{rf.taxon_id}",
                    taxon_id=promoted_taxon_id,
                    concept_id=cid,
                    segments=rf.segments,
                    pos=rf.pos,
                    origin="llm_reconstructed",
                    candidate_rank=next_rank,
                    confidence=relic_conf,
                    ambiguous_slots={},
                    witness_role="relic_archaism",
                    witness_support_count=1,
                )
            )
            next_rank += 1
            relic_added += 1

    if not primary_forms:
        raise ValueError(
            f"PromotedCladeDossier for {promoted_taxon_id!r} produced 0 primary forms "
            "(all concepts empty or quarantined as loans)."
        )

    # Build human-readable clade_internal_merger_summary matching §9.3 format
    clade_internal_merger_summary: list[str] = []
    for (tgt, opts), indices in sorted(merger_summary_entries.items()):
        lhs = ", ".join(f"*{o}" for o in opts)
        idx_str = (
            str(next(iter(indices)))
            if len(indices) == 1
            else str(sorted(indices))
        )
        clade_internal_merger_summary.append(
            f"{lhs} > {tgt} -> ambiguous_slots={{{idx_str}: {opts!r}}}"
        )

    # Collect promoted_inventory across all promoted forms + ambiguous_slots
    inv_tokens: set[str] = set()
    for form in (*primary_forms, *runner_up_candidates, *relic_archaism_forms):
        inv_tokens.update(_phonetic_segments(form.segments, form.morphological_boundary_tokens))
        for opts in form.ambiguous_slots.values():
            inv_tokens.update(_norm_tok(o) for o in opts)

    # Compute final R07 v2 Tier-1 blocking defect count if not supplied
    tier1_defects = r07_tier1_defects
    if tier1_defects is None:
        from cognate_reconstruction.evaluation.substance_critic import (
            evaluate_real_run_substance_v2,
        )

        tier1_defects = evaluate_real_run_substance_v2(workspace).blocking_count

    taxon_spec = TaxonSpec(
        taxon_id=promoted_taxon_id,
        origin="llm_reconstructed",
        subsession_id=subsession_id,
        member_leaf_ids=member_leaf_ids,
        subsession_checkpoint_ref=checkpoint_ref,
        promoted_inventory=tuple(sorted(inv_tokens)),
    )
    return PromotedCladeDossier(
        subsession_id=subsession_id,
        taxon_spec=taxon_spec,
        primary_forms=tuple(primary_forms),
        runner_up_candidates=tuple(runner_up_candidates),
        relic_archaism_forms=tuple(relic_archaism_forms),
        stripped_intra_clade_loan_count=stripped_intra_clade_loan_count,
        clade_internal_merger_summary=tuple(clade_internal_merger_summary),
        final_r07_tier1_defects=tier1_defects,
    )


# ---------------------------------------------------------------------------
# Stage-3 WordlistInput Composer (§9.2)
# ---------------------------------------------------------------------------


def compose_stage3_wordlist_input(
    raw_input: WordlistInput,
    partition: MacroTriagePartition,
    dossiers: Sequence[PromotedCladeDossier],
    *,
    dataset_id: str | None = None,
) -> WordlistInput:
    """Compose Stage-2 ``PromotedCladeDossier``s + Stage-1 untouched ``[ATTESTED]`` isolates into a ``WordlistInput``."""
    partition.validate_covers_taxa(raw_input.taxon_ids)

    dossiers_by_sub: dict[str, PromotedCladeDossier] = {}
    for d in dossiers:
        if d.subsession_id in dossiers_by_sub:
            raise ValueError(f"Duplicate PromotedCladeDossier for subsession_id {d.subsession_id!r}")
        dossiers_by_sub[d.subsession_id] = d

    expected_subs = {c.subsession_id for c in partition.fat_clades}
    if set(dossiers_by_sub) != expected_subs:
        raise ValueError(
            f"Dossier subsession_ids {sorted(dossiers_by_sub)} do not match "
            f"MacroTriagePartition fat_clades {sorted(expected_subs)}"
        )

    stage3_taxa: list[TaxonSpec] = []
    stage3_forms: list[InputForm] = []
    isolate_set = set(partition.untouched_isolates)

    for clade in partition.fat_clades:
        dossier = dossiers_by_sub[clade.subsession_id]
        if dossier.taxon_spec.taxon_id != clade.clade_id:
            raise ValueError(
                f"Dossier taxon_id {dossier.taxon_spec.taxon_id!r} != clade_id {clade.clade_id!r}"
            )
        stage3_taxa.append(dossier.taxon_spec)
        stage3_forms.extend(dossier.primary_forms)
        stage3_forms.extend(dossier.relic_archaism_forms)

    raw_taxa_by_id = raw_input.taxa_by_id
    for iso_id in partition.untouched_isolates:
        stage3_taxa.append(raw_taxa_by_id[iso_id])
    for form in raw_input.forms:
        if form.taxon_id in isolate_set:
            stage3_forms.append(form)

    stage3_taxon_ids = {t.taxon_id for t in stage3_taxa}
    stage3_paradigms = (
        tuple(p for p in raw_input.paradigms if p.variety_id in stage3_taxon_ids)
        if raw_input.include_paradigms
        else ()
    )
    include_paradigms = bool(raw_input.include_paradigms and stage3_paradigms)

    visible_tokens: set[str] = set()
    for t in stage3_taxa:
        visible_tokens.update(_norm_tok(tok) for tok in t.promoted_inventory)
    for f in stage3_forms:
        visible_tokens.update(_norm_tok(tok) for tok in f.segments)
        for opts in f.ambiguous_slots.values():
            visible_tokens.update(_norm_tok(tok) for tok in opts)
    for p in stage3_paradigms:
        for cell in p.cells:
            visible_tokens.update(_norm_tok(tok) for tok in cell.segments)

    filtered_classes = _filter_leaf_phoneme_classes(
        raw_input.leaf_phoneme_classes,
        visible_tokens=visible_tokens,
        valid_taxon_ids=stage3_taxon_ids,
    )

    return WordlistInput(
        dataset_id=dataset_id or f"{raw_input.dataset_id}__stage3",
        taxa=tuple(stage3_taxa),
        concept_ids=raw_input.concept_ids,
        forms=tuple(stage3_forms),
        leaf_phoneme_classes=filtered_classes,
        include_paradigms=include_paradigms,
        paradigms=stage3_paradigms,
        partial_priors=None,
        prompt_priors=raw_input.prompt_priors,
    )


# ---------------------------------------------------------------------------
# Full-Family Workspace Stitcher (§9.2 + §11.2)
# ---------------------------------------------------------------------------


def _next_unique_rule_id(existing_ids: set[str], prefix: str = "PR") -> str:
    idx = 1
    while True:
        cand = f"{prefix}{idx}"
        if cand not in existing_ids and is_branch_rule_id(cand):
            existing_ids.add(cand)
            return cand
        idx += 1


def _remap_rule_ref(
    ref: str | None,
    *,
    nmap: Mapping[str, str],
    bare_rule_map: Mapping[str, str],
    edge_rule_map: Mapping[tuple[str, str], str],
) -> str | None:
    """Remap a bare ``r1`` or edge-qualified ``Parent->Child:r1`` rule reference after stitching."""
    if ref is None:
        return None
    if ":" in ref and "->" in ref:
        edge_part, rid_part = ref.rsplit(":", 1)
        ep, ec = edge_part.split("->", 1)
        mapped_edge = f"{nmap.get(ep, ep)}->{nmap.get(ec, ec)}"
        mapped_rid = edge_rule_map.get(
            (edge_part, rid_part), bare_rule_map.get(rid_part, rid_part)
        )
        return f"{mapped_edge}:{mapped_rid}"
    return bare_rule_map.get(ref, ref)


def _reconcile_promoted_revision_on_outgoing_edges(
    *,
    clade_id: str,
    revised_concepts: Mapping[str, PromotedProtoRevision],
    clade_proto_forms: Mapping[str, tuple[str, ...]],
    children: tuple[str, ...],
    stitched_branch_rules: dict[str, tuple[OrderedSoundRule, ...]],
    child_target_forms: Mapping[str, Mapping[str, tuple[tuple[str, ...], ...]]],
    rev_num: int,
    global_used_rule_ids: set[str],
    allocator: WorkspaceIdAllocator,
) -> list[str]:
    """Safely reconcile regular segment shifts introduced by Stage-3 ``pr*`` revisions onto ``clade_id -> child``.

    Adds a reconciling substitution rule ONLY if it strictly increases exact matches on the
    revised concept(s) AND causes ZERO regressions on all already-matched concepts on that edge!
    """
    engine = ForwardRuleEngine()
    notes: list[str] = []

    for child_id in children:
        edge_key = f"{clade_id}->{child_id}"
        existing_rules = list(stitched_branch_rules.get(edge_key, ()))
        targets = child_target_forms.get(child_id, {})
        if not targets:
            continue

        compiled_base: list[ParsedForwardRule] = []
        for r in existing_rules:
            try:
                compiled_base.append(
                    engine.parse(
                        r.dsl,
                        operation=r.operation,
                        rule_id=r.rule_id,
                        tier=r.tier,
                        notes=r.notes,
                    )
                )
            except Exception:
                continue

        def _matched_concepts(parsed_seq: Sequence[ParsedForwardRule]) -> set[str]:
            matched: set[str] = set()
            for cid, p_segs in clade_proto_forms.items():
                t_alts = targets.get(cid)
                if not t_alts or not p_segs:
                    continue
                pred = (
                    engine.apply_cascade(parsed_seq, p_segs, concept_id=cid).predicted_segments
                    if parsed_seq
                    else p_segs
                )
                pred_phon = _phonetic_segments(pred)
                if any(pred_phon == _phonetic_segments(alt) for alt in t_alts):
                    matched.add(cid)
            return matched

        base_matched = _matched_concepts(compiled_base)
        # Collect candidate single-segment substitutions (rev_seg -> orig_seg) needed by revised concepts
        candidate_pairs: list[tuple[str, str]] = []
        for cid, pr in sorted(revised_concepts.items()):
            if cid in base_matched:
                continue
            if cid not in targets:
                continue
            orig_phon = _phonetic_segments(pr.original_segments)
            rev_phon = _phonetic_segments(pr.revised_segments)
            if len(orig_phon) == len(rev_phon):
                for r_tok, o_tok in zip(rev_phon, orig_phon):
                    if r_tok != o_tok and (r_tok, o_tok) not in candidate_pairs:
                        candidate_pairs.append((r_tok, o_tok))

        if not candidate_pairs:
            continue

        added_rules: list[OrderedSoundRule] = []
        cur_compiled = list(compiled_base)
        cur_matched = set(base_matched)

        # Try adding reconciling substitutions greedily (either individually or in combination)
        # ONLY committing additions that strictly improve revised-concept match with ZERO regressions!
        trial_parsed: list[tuple[tuple[str, str], ParsedForwardRule]] = []
        for r_tok, o_tok in candidate_pairs:
            dsl = f"{r_tok} > {o_tok} / _"
            try:
                p_rule = engine.parse(dsl, operation="substitute", rule_id="TMP")
                trial_parsed.append(((r_tok, o_tok), p_rule))
            except Exception:
                continue

        # Test individual rules first, then combined subset if multi-segment shift (e.g. *qolu -> kalu needs q>k and o>a)
        selected_pairs: list[tuple[str, str]] = []
        for pair, p_rule in trial_parsed:
            cand_matched = _matched_concepts([*cur_compiled, p_rule])
            regressed = cur_matched - cand_matched
            if not regressed and len(cand_matched) > len(cur_matched):
                cur_compiled.append(p_rule)
                cur_matched = cand_matched
                selected_pairs.append(pair)

        remaining = [(pair, prule) for pair, prule in trial_parsed if pair not in selected_pairs]
        if remaining and any(cid not in cur_matched and cid in targets for cid in revised_concepts):
            # Try adding all remaining non-regressing pairs together (handles simultaneous *q>k & *o>a!)
            safe_combo: list[tuple[tuple[str, str], ParsedForwardRule]] = []
            for pair, p_rule in remaining:
                cand_matched_single = _matched_concepts([*cur_compiled, p_rule])
                if not (cur_matched - cand_matched_single):
                    safe_combo.append((pair, p_rule))
            if safe_combo:
                combo_matched = _matched_concepts([*cur_compiled, *(pr for _, pr in safe_combo)])
                if not (cur_matched - combo_matched) and len(combo_matched) > len(cur_matched):
                    for pair, p_rule in safe_combo:
                        cur_compiled.append(p_rule)
                        selected_pairs.append(pair)
                    cur_matched = combo_matched

        for r_tok, o_tok in selected_pairs:
            rid = _next_unique_rule_id(global_used_rule_ids, prefix="PR")
            allocator.observe("branch_rule", rid)
            added_rules.append(
                OrderedSoundRule(
                    rule_id=rid,
                    operation="substitute",
                    dsl=f"{r_tok} > {o_tok} / _",
                    tier="segmental",
                    rationale=(
                        f"Reconciled downward shift {r_tok} > {o_tok} on {edge_key} "
                        f"after Stage-3 promoted proto-form revision on {clade_id}."
                    ),
                    created_at_rev=rev_num,
                )
            )
            notes.append(f"Reconciled {rid} ({r_tok} > {o_tok} / _) on {edge_key}")

        if added_rules:
            stitched_branch_rules[edge_key] = tuple([*existing_rules, *added_rules])

    return notes


def stitch_hierarchical_workspace(
    raw_input: WordlistInput,
    stage3_workspace: FamilyWorkspace,
    subsession_workspaces: Mapping[str, FamilyWorkspace] | None = None,
    *,
    dossiers: Mapping[str, PromotedCladeDossier] | None = None,
) -> FamilyWorkspace:
    """Splice Stage-2 subtrees into the Stage-3 Deep-Time Root workspace over all M attested leaves.

    Preserves all polytomies (zero branch lengths), avoids node/rule/ledger ID collisions,
    reconciles Stage-3 ``PromotedProtoRevision``s (``pr*``) onto clade proto-lexicons and
    outgoing cascades while preserving pre-revision baselines for Axis 6 evaluation, and
    returns one unified full-family ``FamilyWorkspace`` over ``raw_input``.
    """
    stage3_snap = stage3_workspace.current_snapshot
    provided_subs = dict(subsession_workspaces or {})
    resolved_subs: dict[str, FamilyWorkspace] = {}

    for taxon in stage3_workspace.wordlist_input.taxa:
        if taxon.origin != "llm_reconstructed":
            continue
        sub_ws = provided_subs.get(taxon.taxon_id)
        if sub_ws is None:
            loaded_ws, _, _ = load_subsession_workspace_and_dossier(
                stage3_workspace, taxon.taxon_id
            )
            sub_ws = loaded_ws
        if sub_ws is None:
            raise ValueError(
                f"stitch_hierarchical_workspace missing Stage-2 workspace for promoted clade "
                f"{taxon.taxon_id!r} (not provided and subsession_checkpoint_ref unavailable)."
            )
        resolved_subs[taxon.taxon_id] = sub_ws

    # Verify exact disjoint leaf cover against raw_input.taxon_ids
    covered_leaves: list[str] = []
    for taxon in stage3_workspace.wordlist_input.taxa:
        if taxon.origin == "llm_reconstructed":
            sub_ws = resolved_subs[taxon.taxon_id]
            covered_leaves.extend(sub_ws.wordlist_input.taxon_ids)
        else:
            covered_leaves.append(taxon.taxon_id)
    if len(set(covered_leaves)) != len(covered_leaves) or set(covered_leaves) != set(raw_input.taxon_ids):
        raise ValueError(
            "Stitched leaf taxa do not form an exact disjoint cover of raw_input.taxon_ids "
            f"(covered={sorted(set(covered_leaves))}, expected={sorted(raw_input.taxon_ids)})"
        )

    # 1. Collision-free node ID mapping for Stage-2 internal nodes
    reserved_node_ids: set[str] = set(stage3_snap.nodes.keys()) | set(raw_input.taxon_ids)
    sub_node_maps: dict[str, dict[str, str]] = {}
    for clade_id, sub_ws in sorted(resolved_subs.items()):
        sub_snap = sub_ws.current_snapshot
        nmap: dict[str, str] = {"Root": clade_id}
        for sub_nid, sub_node in sorted(sub_snap.nodes.items()):
            if sub_nid == "Root":
                continue
            if sub_node.is_leaf:
                nmap[sub_nid] = sub_nid
            else:
                if sub_nid not in reserved_node_ids:
                    mapped = sub_nid
                else:
                    candidate = f"{clade_id}__{sub_nid}"
                    suffix = 2
                    while candidate in reserved_node_ids:
                        candidate = f"{clade_id}__{sub_nid}_{suffix}"
                        suffix += 1
                    mapped = candidate
                reserved_node_ids.add(mapped)
                nmap[sub_nid] = mapped
        sub_node_maps[clade_id] = nmap

    # 2. Splice tree nodes & branch rules with GLOBAL rule-ID deduplication
    allocator = WorkspaceIdAllocator()
    global_used_rule_ids: set[str] = set()
    stitched_nodes: dict[str, TreeNodeState] = {}
    stitched_branch_rules: dict[str, tuple[OrderedSoundRule, ...]] = {}
    # Track provenance of each stitched non-Root node so defining_rule_ids stay 100% synced
    node_rule_origin: dict[str, tuple[str | None, str]] = {}

    for nid, s3_node in stage3_snap.nodes.items():
        if nid in resolved_subs:
            # Replace promoted leaf node with spliced Stage-2 Root internal node
            sub_snap = resolved_subs[nid].current_snapshot
            nmap = sub_node_maps[nid]
            sub_root = sub_snap.nodes["Root"]
            stitched_nodes[nid] = TreeNodeState(
                node_id=nid,
                rationale=s3_node.rationale or sub_root.rationale or f"Stitched Stage-2 clade {nid}.",
                parent_id=s3_node.parent_id,
                children=tuple(nmap[ch] for ch in sub_root.children),
                is_leaf=False,
                defining_rule_ids=s3_node.defining_rule_ids,
                created_at_rev=s3_node.created_at_rev,
                origin=s3_node.origin,
            )
            if s3_node.parent_id is not None:
                node_rule_origin[nid] = (None, f"{s3_node.parent_id}->{nid}")
            for sub_nid, sub_node in sub_snap.nodes.items():
                if sub_nid == "Root":
                    continue
                mapped_id = nmap[sub_nid]
                mapped_parent = nmap[sub_node.parent_id] if sub_node.parent_id is not None else nid
                stitched_nodes[mapped_id] = TreeNodeState(
                    node_id=mapped_id,
                    rationale=sub_node.rationale,
                    parent_id=mapped_parent,
                    children=tuple(nmap[ch] for ch in sub_node.children),
                    is_leaf=sub_node.is_leaf,
                    defining_rule_ids=sub_node.defining_rule_ids,
                    created_at_rev=sub_node.created_at_rev,
                    origin=sub_node.origin,
                )
                if sub_node.parent_id is not None:
                    node_rule_origin[mapped_id] = (nid, f"{sub_node.parent_id}->{sub_nid}")
        else:
            stitched_nodes[nid] = s3_node
            if s3_node.parent_id is not None:
                node_rule_origin[nid] = (None, f"{s3_node.parent_id}->{nid}")

    # Initialize all valid edges cleanly
    for nid, node in stitched_nodes.items():
        if not node.is_leaf:
            for ch in node.children:
                stitched_branch_rules[f"{nid}->{ch}"] = ()

    # Observe all Stage-3 rule IDs first so Stage-3 keeps its primary IDs untouched
    stage3_bare_rule_map: dict[str, str] = {}
    stage3_edge_rule_map: dict[tuple[str, str], str] = {}
    for edge_key, rules in sorted(stage3_snap.branch_rules.items()):
        if edge_key not in stitched_branch_rules:
            continue
        remapped_s3: list[OrderedSoundRule] = []
        for rule in rules:
            if rule.rule_id not in global_used_rule_ids:
                new_rid = rule.rule_id
            else:
                new_rid = allocator.next_branch_rule_id()
                while new_rid in global_used_rule_ids:
                    new_rid = allocator.next_branch_rule_id()
            global_used_rule_ids.add(new_rid)
            allocator.observe("branch_rule", new_rid)
            stage3_bare_rule_map.setdefault(rule.rule_id, new_rid)
            stage3_edge_rule_map[(edge_key, rule.rule_id)] = new_rid
            remapped_s3.append(
                rule if new_rid == rule.rule_id else rule.model_copy(update={"rule_id": new_rid})
            )
        stitched_branch_rules[edge_key] = tuple(remapped_s3)

    # Populate Stage-2 branch rules on mapped edges, globally deduplicating any colliding rule_ids
    sub_rule_maps: dict[str, tuple[dict[str, str], dict[tuple[str, str], str]]] = {}
    for clade_id, sub_ws in sorted(resolved_subs.items()):
        sub_snap = sub_ws.current_snapshot
        nmap = sub_node_maps[clade_id]
        bare_map: dict[str, str] = {}
        edge_map: dict[tuple[str, str], str] = {}
        for edge_key, rules in sorted(sub_snap.branch_rules.items()):
            if "->" not in edge_key:
                continue
            p_id, c_id = edge_key.split("->", 1)
            mapped_edge = f"{nmap[p_id]}->{nmap[c_id]}"
            if mapped_edge not in stitched_branch_rules:
                continue
            remapped_sub: list[OrderedSoundRule] = []
            for rule in rules:
                if rule.rule_id not in global_used_rule_ids:
                    new_rid = rule.rule_id
                else:
                    new_rid = allocator.next_branch_rule_id()
                    while new_rid in global_used_rule_ids:
                        new_rid = allocator.next_branch_rule_id()
                global_used_rule_ids.add(new_rid)
                allocator.observe("branch_rule", new_rid)
                bare_map.setdefault(rule.rule_id, new_rid)
                edge_map[(edge_key, rule.rule_id)] = new_rid
                remapped_sub.append(
                    rule if new_rid == rule.rule_id else rule.model_copy(update={"rule_id": new_rid})
                )
            stitched_branch_rules[mapped_edge] = tuple(remapped_sub)
        sub_rule_maps[clade_id] = (bare_map, edge_map)

    # 3. Merge node_proto_lexicons (Stage-3 internals + Stage-2 clade roots & sub-clades)
    stitched_proto_lexicons: dict[str, NodeProtoLexiconState] = {}
    for nid, lex in stage3_snap.node_proto_lexicons.items():
        stitched_proto_lexicons[nid] = lex

    for clade_id, sub_ws in sorted(resolved_subs.items()):
        sub_snap = sub_ws.current_snapshot
        nmap = sub_node_maps[clade_id]
        for sub_nid, lex in sub_snap.node_proto_lexicons.items():
            mapped_nid = nmap[sub_nid]
            stitched_proto_lexicons[mapped_nid] = lex.model_copy(
                update={"node_id": mapped_nid}
            )

    # 4. Reconcile Stage-3 PromotedProtoRevisions onto clade proto-lexicons & outgoing cascades
    #    (also carry over any deeper promoted_proto_revisions from recursive Stage-2 subsessions!)
    stitched_promoted_revisions: dict[str, PromotedProtoRevision] = dict(
        stage3_snap.promoted_proto_revisions
    )
    used_pr_ids: set[str] = {pr.revision_id for pr in stitched_promoted_revisions.values()}
    next_pr_num = 1
    for clade_id, sub_ws in sorted(resolved_subs.items()):
        nmap = sub_node_maps[clade_id]
        for _sub_key, sub_pr in sorted(
            sub_ws.current_snapshot.promoted_proto_revisions.items()
        ):
            mapped_tid = nmap.get(sub_pr.taxon_id, sub_pr.taxon_id)
            mapped_key = f"{mapped_tid}:{sub_pr.concept_id}"
            if mapped_key in stitched_promoted_revisions:
                continue
            rev_id = sub_pr.revision_id
            while rev_id in used_pr_ids:
                rev_id = f"pr{next_pr_num}"
                next_pr_num += 1
            used_pr_ids.add(rev_id)
            stitched_promoted_revisions[mapped_key] = sub_pr.model_copy(
                update={"revision_id": rev_id, "taxon_id": mapped_tid}
            )
    revs_by_clade: dict[str, dict[str, PromotedProtoRevision]] = defaultdict(dict)
    for pr in stage3_snap.promoted_proto_revisions.values():
        revs_by_clade[pr.taxon_id][pr.concept_id] = pr

    reconciliation_notes: list[str] = []
    for clade_id, concept_revs in sorted(revs_by_clade.items()):
        clade_lex = stitched_proto_lexicons.get(clade_id)
        if clade_lex is not None:
            updated_protos = dict(clade_lex.proto_forms_by_concept)
            updated_beams = {
                cid: list(cands)
                for cid, cands in clade_lex.beam_candidates_by_concept.items()
            }
            for cid, pr in sorted(concept_revs.items()):
                new_segs = tuple(pr.revised_segments)
                old_segs = tuple(pr.original_segments)
                updated_protos[cid] = new_segs
                existing_beam = [
                    (tuple(s), float(p))
                    for s, p in updated_beams.get(cid, [])
                    if tuple(s) != new_segs
                ]
                if not any(s == old_segs for s, _ in existing_beam):
                    existing_beam.append((old_segs, 0.25))
                updated_beams[cid] = [(new_segs, 0.90), *existing_beam[:4]]
            stitched_proto_lexicons[clade_id] = clade_lex.model_copy(
                update={
                    "proto_forms_by_concept": updated_protos,
                    "beam_candidates_by_concept": {
                        cid: tuple(cands) for cid, cands in updated_beams.items()
                    },
                    "reconstructed_concept_count": len(updated_protos),
                }
            )
        else:
            # Synthesize NodeProtoLexiconState if Stage-2 lexicon wasn't committed yet
            synth_protos = {
                cid: tuple(pr.revised_segments)
                for cid, pr in sorted(concept_revs.items())
            }
            stitched_proto_lexicons[clade_id] = NodeProtoLexiconState(
                node_id=clade_id,
                committed_at_rev=stage3_snap.rev,
                proto_forms_by_concept=synth_protos,
                reconstructed_concept_count=len(synth_protos),
                total_target_concepts=len(raw_input.concept_ids),
                unaccounted_column_rate=0.0,
                status="draft",
            )

        # Build child target forms for safe zero-regression downward rule reconciliation
        sub_ws = resolved_subs.get(clade_id)
        if sub_ws is not None and clade_id in stitched_nodes:
            clade_children = stitched_nodes[clade_id].children
            child_target_forms: dict[str, dict[str, tuple[tuple[str, ...], ...]]] = {}
            for ch_id in clade_children:
                if ch_id in stitched_proto_lexicons:
                    child_target_forms[ch_id] = {
                        cid: (segs,)
                        for cid, segs in stitched_proto_lexicons[ch_id].proto_forms_by_concept.items()
                    }
                elif ch_id in sub_ws.taxa_by_id:
                    t_map, _ = resolve_leaf_active_forms(
                        sub_ws,
                        ch_id,
                        exclude_borrowed=True,
                        apply_morpheme_patterns=True,
                    )
                    child_target_forms[ch_id] = {
                        cid: tuple(rf.segments for rf in flist)
                        for cid, flist in t_map.items()
                        if flist
                    }
            rec_notes = _reconcile_promoted_revision_on_outgoing_edges(
                clade_id=clade_id,
                revised_concepts=concept_revs,
                clade_proto_forms=stitched_proto_lexicons[clade_id].proto_forms_by_concept,
                children=clade_children,
                stitched_branch_rules=stitched_branch_rules,
                child_target_forms=child_target_forms,
                rev_num=stage3_snap.rev,
                global_used_rule_ids=global_used_rule_ids,
                allocator=allocator,
            )
            reconciliation_notes.extend(rec_notes)

    # Sync TreeNodeState.defining_rule_ids to each node's globally deduplicated stitched parent edge rules
    for nid, node in list(stitched_nodes.items()):
        if node.parent_id is None or not node.defining_rule_ids:
            continue
        origin_clade, old_edge_key = node_rule_origin.get(
            nid, (None, f"{node.parent_id}->{nid}")
        )
        if origin_clade is None:
            bare_m, edge_m = stage3_bare_rule_map, stage3_edge_rule_map
        else:
            bare_m, edge_m = sub_rule_maps.get(origin_clade, ({}, {}))
        remapped_defs = tuple(
            dict.fromkeys(
                edge_m.get((old_edge_key, rid), bare_m.get(rid, rid))
                for rid in node.defining_rule_ids
            )
        )
        if remapped_defs != node.defining_rule_ids:
            stitched_nodes[nid] = node.model_copy(
                update={"defining_rule_ids": remapped_defs}
            )

    # 5. Merge remaining ledgers collision-free using the shared monotonic WorkspaceIdAllocator
    for pr in stitched_promoted_revisions.values():
        allocator.observe("promoted_revision", pr.revision_id)

    raw_forms_by_id = {f.form_id: f for f in raw_input.forms}

    # Helper to expand a Stage-3 form_id (promoted primary/relic or isolate) to attested leaf form_ids
    def _expand_stage3_form_id_to_leaves(stage3_fid: str) -> list[str]:
        if stage3_fid in raw_forms_by_id:
            return [stage3_fid]
        s3_form = stage3_workspace.forms_by_id.get(stage3_fid)
        if s3_form is None or s3_form.taxon_id not in resolved_subs:
            return []
        sub_ws = resolved_subs[s3_form.taxon_id]
        sub_snap = sub_ws.current_snapshot
        # Relic form_id format: "<clade>:<cid>:relic:<leaf_id>"
        if s3_form.witness_role == "relic_archaism" and ":relic:" in stage3_fid:
            leaf_id = stage3_fid.rsplit(":relic:", 1)[-1]
            return [
                f.form_id
                for f in sub_ws.wordlist_input.forms
                if f.taxon_id == leaf_id
                and f.concept_id == s3_form.concept_id
                and f.form_id in raw_forms_by_id
                and not (
                    f.form_id in sub_snap.borrowings
                    and sub_snap.borrowings[f.form_id].status == "borrowed"
                )
            ]
        # Primary form: pick majority non-borrowed cognate cluster in Stage-2 clade for this concept
        non_borrowed_fids = [
            f.form_id
            for f in sub_ws.wordlist_input.forms
            if f.concept_id == s3_form.concept_id
            and f.form_id in raw_forms_by_id
            and not (
                f.form_id in sub_snap.borrowings
                and sub_snap.borrowings[f.form_id].status == "borrowed"
            )
        ]
        non_borrowed_set = set(non_borrowed_fids)
        best_fids: list[str] = []
        for cg in sorted(sub_snap.cognate_clusters.values(), key=lambda c: c.cluster_id):
            if cg.concept_id != s3_form.concept_id:
                continue
            kept = [fid for fid in cg.form_ids if fid in non_borrowed_set]
            if len(kept) > len(best_fids):
                best_fids = kept
        return best_fids if best_fids else non_borrowed_fids

    # 5a. Borrowings (Stage-2 leaf borrowings + Stage-3 isolate & clade-level borrowings)
    #     Remap after_rule / before_rule to globally deduplicated stitched rule IDs!
    stitched_borrowings: dict[str, BorrowingAnnotation] = {}
    for clade_id, sub_ws in sorted(resolved_subs.items()):
        sub_snap = sub_ws.current_snapshot
        nmap = sub_node_maps[clade_id]
        bare_m, edge_m = sub_rule_maps.get(clade_id, ({}, {}))
        for fid, b in sorted(sub_snap.borrowings.items()):
            if fid not in raw_forms_by_id:
                continue
            mapped_donor = nmap.get(b.donor, b.donor)
            mapped_after = _remap_rule_ref(
                b.after_rule, nmap=nmap, bare_rule_map=bare_m, edge_rule_map=edge_m
            )
            mapped_before = _remap_rule_ref(
                b.before_rule, nmap=nmap, bare_rule_map=bare_m, edge_rule_map=edge_m
            )
            bid = allocator.next_borrowing_id()
            stitched_borrowings[fid] = b.model_copy(
                update={
                    "borrowing_id": bid,
                    "donor": mapped_donor,
                    "after_rule": mapped_after,
                    "before_rule": mapped_before,
                }
            )
    for fid, b in sorted(stage3_snap.borrowings.items()):
        mapped_after_s3 = _remap_rule_ref(
            b.after_rule,
            nmap={},
            bare_rule_map=stage3_bare_rule_map,
            edge_rule_map=stage3_edge_rule_map,
        )
        mapped_before_s3 = _remap_rule_ref(
            b.before_rule,
            nmap={},
            bare_rule_map=stage3_bare_rule_map,
            edge_rule_map=stage3_edge_rule_map,
        )
        if fid in raw_forms_by_id:
            bid = allocator.next_borrowing_id()
            stitched_borrowings[fid] = b.model_copy(
                update={
                    "borrowing_id": bid,
                    "after_rule": mapped_after_s3,
                    "before_rule": mapped_before_s3,
                }
            )
        elif b.status == "borrowed":
            # Stage-3 clade-level borrowing on promoted taxon -> propagate to non-borrowed member leaf forms
            for leaf_fid in _expand_stage3_form_id_to_leaves(fid):
                if leaf_fid in stitched_borrowings:
                    continue
                leaf_form = raw_forms_by_id[leaf_fid]
                bid = allocator.next_borrowing_id()
                stitched_borrowings[leaf_fid] = BorrowingAnnotation(
                    borrowing_id=bid,
                    form_id=leaf_fid,
                    taxon_id=leaf_form.taxon_id,
                    concept_id=leaf_form.concept_id,
                    status=b.status,
                    donor=b.donor,
                    after_rule=mapped_after_s3,
                    before_rule=mapped_before_s3,
                    stratum_label=b.stratum_label,
                    rationale=f"{b.rationale} [propagated from Stage-3 clade loan on {b.taxon_id}]",
                    created_at_rev=b.created_at_rev,
                    updated_at_rev=b.updated_at_rev,
                )

    # 5b. Orthography emendations (strictly attested leaves: disjoint across Stage-2 & Stage-3 isolates)
    stitched_emendations: dict[str, OrthographyEmendation] = {}
    for _clade_id, sub_ws in sorted(resolved_subs.items()):
        for fid, em in sorted(sub_ws.current_snapshot.orthography_emendations.items()):
            if fid in raw_forms_by_id and raw_forms_by_id[fid].origin == "attested":
                eid = allocator.next_orthography_emendation_id()
                stitched_emendations[fid] = em.model_copy(update={"emendation_id": eid})
    for fid, em in sorted(stage3_snap.orthography_emendations.items()):
        if fid in raw_forms_by_id and raw_forms_by_id[fid].origin == "attested":
            eid = allocator.next_orthography_emendation_id()
            stitched_emendations[fid] = em.model_copy(update={"emendation_id": eid})

    # 5c. Morpheme patterns & active segmentation overlay
    stitched_seg_entries: dict[str, tuple[str, ...]] = {}
    for _clade_id, sub_ws in sorted(resolved_subs.items()):
        sub_snap = sub_ws.current_snapshot
        ov_id = sub_snap.active_segmentation_overlay_id
        if ov_id and ov_id in sub_snap.segmentation_overlays:
            for fid, segs in sub_snap.segmentation_overlays[ov_id].items():
                if fid in raw_forms_by_id:
                    stitched_seg_entries[fid] = tuple(segs)
    if (
        stage3_snap.active_segmentation_overlay_id
        and stage3_snap.active_segmentation_overlay_id in stage3_snap.segmentation_overlays
    ):
        for fid, segs in stage3_snap.segmentation_overlays[
            stage3_snap.active_segmentation_overlay_id
        ].items():
            if fid in raw_forms_by_id:
                stitched_seg_entries[fid] = tuple(segs)

    stitched_seg_overlay_id: str | None = None
    stitched_seg_overlays: dict[str, dict[str, tuple[str, ...]]] = {}
    if stitched_seg_entries:
        stitched_seg_overlay_id = allocator.next_seg_overlay_id()
        stitched_seg_overlays[stitched_seg_overlay_id] = stitched_seg_entries

    stitched_morpheme_patterns: list[MorphemePatternRule] = []
    for _clade_id, sub_ws in sorted(resolved_subs.items()):
        for mp in sub_ws.current_snapshot.morpheme_patterns:
            mp_id = allocator.next_morpheme_pattern_id()
            stitched_morpheme_patterns.append(
                mp.model_copy(
                    update={
                        "pattern_id": mp_id,
                        "segmentation_overlay_id": stitched_seg_overlay_id,
                    }
                )
            )
    for mp in stage3_snap.morpheme_patterns:
        if mp.language_id in raw_input.taxa_by_id:
            mp_id = allocator.next_morpheme_pattern_id()
            stitched_morpheme_patterns.append(
                mp.model_copy(
                    update={
                        "pattern_id": mp_id,
                        "segmentation_overlay_id": stitched_seg_overlay_id,
                    }
                )
            )

    # 5d. Cognate clusters (expand Stage-3 merged clusters to attested leaf forms + keep remaining Stage-2 clusters)
    stitched_cognate_clusters: dict[str, CognateClusterState] = {}
    assigned_leaf_fids: set[str] = set()
    stage3_cg_to_stitched: dict[str, str] = {}
    sub_cg_to_stitched: dict[tuple[str, str], str] = {}
    leaf_fid_to_stitched_cg: dict[str, str] = {}

    for s3_cg_id, s3_cg in sorted(stage3_snap.cognate_clusters.items()):
        expanded_fids: list[str] = []
        seen_local: set[str] = set()
        for fid in s3_cg.form_ids:
            for leaf_fid in _expand_stage3_form_id_to_leaves(fid):
                if leaf_fid not in seen_local and leaf_fid not in assigned_leaf_fids:
                    seen_local.add(leaf_fid)
                    expanded_fids.append(leaf_fid)
        if expanded_fids:
            new_cg_id = allocator.next_cognate_cluster_id()
            stitched_cognate_clusters[new_cg_id] = CognateClusterState(
                cluster_id=new_cg_id,
                concept_id=s3_cg.concept_id,
                form_ids=tuple(expanded_fids),
                origin=s3_cg.origin,
                rationale=s3_cg.rationale,
                updated_at_rev=s3_cg.updated_at_rev,
            )
            assigned_leaf_fids.update(expanded_fids)
            stage3_cg_to_stitched[s3_cg_id] = new_cg_id
            for lf in expanded_fids:
                leaf_fid_to_stitched_cg[lf] = new_cg_id

    for clade_id, sub_ws in sorted(resolved_subs.items()):
        sub_snap = sub_ws.current_snapshot
        for sub_cg_id, sub_cg in sorted(sub_snap.cognate_clusters.items()):
            remaining = [
                fid
                for fid in sub_cg.form_ids
                if fid in raw_forms_by_id and fid not in assigned_leaf_fids
            ]
            if remaining:
                new_cg_id = allocator.next_cognate_cluster_id()
                stitched_cognate_clusters[new_cg_id] = CognateClusterState(
                    cluster_id=new_cg_id,
                    concept_id=sub_cg.concept_id,
                    form_ids=tuple(remaining),
                    origin=sub_cg.origin,
                    rationale=sub_cg.rationale,
                    updated_at_rev=sub_cg.updated_at_rev,
                )
                assigned_leaf_fids.update(remaining)
                sub_cg_to_stitched[(clade_id, sub_cg_id)] = new_cg_id
                for lf in remaining:
                    leaf_fid_to_stitched_cg[lf] = new_cg_id
            else:
                # If all members of this Stage-2 cluster were absorbed into a Stage-3 cluster,
                # record the absorbing stitched cluster ID so Stage-2 semantic shifts stay linked!
                for fid in sub_cg.form_ids:
                    if fid in leaf_fid_to_stitched_cg:
                        sub_cg_to_stitched[(clade_id, sub_cg_id)] = leaf_fid_to_stitched_cg[fid]
                        break

    # 5e. Semantic shifts (Stage-2 leaf shifts + Stage-3 expanded shifts)
    stitched_shifts: list[SemanticShiftLink] = []
    for clade_id, sub_ws in sorted(resolved_subs.items()):
        for s in sub_ws.current_snapshot.semantic_shifts:
            kept = tuple(fid for fid in s.linked_form_ids if fid in raw_forms_by_id)
            if len(kept) >= 2:
                sid = allocator.next_semantic_shift_id()
                mapped_sub_cg = (
                    sub_cg_to_stitched.get((clade_id, s.target_cognate_cluster_id))
                    if s.target_cognate_cluster_id
                    else None
                )
                stitched_shifts.append(
                    s.model_copy(
                        update={
                            "shift_id": sid,
                            "linked_form_ids": kept,
                            "target_cognate_cluster_id": mapped_sub_cg,
                        }
                    )
                )
    for s in stage3_snap.semantic_shifts:
        expanded: list[str] = []
        seen_s: set[str] = set()
        for fid in s.linked_form_ids:
            for leaf_fid in _expand_stage3_form_id_to_leaves(fid):
                if leaf_fid not in seen_s:
                    seen_s.add(leaf_fid)
                    expanded.append(leaf_fid)
        if len(expanded) >= 2:
            sid = allocator.next_semantic_shift_id()
            mapped_cg = (
                stage3_cg_to_stitched.get(s.target_cognate_cluster_id)
                if s.target_cognate_cluster_id
                else None
            )
            stitched_shifts.append(
                s.model_copy(
                    update={
                        "shift_id": sid,
                        "linked_form_ids": tuple(expanded),
                        "target_cognate_cluster_id": mapped_cg,
                    }
                )
            )

    # 5f. Archived clades (Stage-3 + Stage-2 with expanded member_leaf_ids)
    stitched_archived: list[ArchivedCladeRecord] = []
    for rec in stage3_snap.archived_clades:
        expanded_leaves: list[str] = []
        for member in rec.member_leaf_ids or rec.member_children:
            if member in resolved_subs:
                expanded_leaves.extend(resolved_subs[member].wordlist_input.taxon_ids)
            elif member in raw_input.taxa_by_id:
                expanded_leaves.append(member)
        arch_id = allocator.next_archived_clade_id()
        stitched_archived.append(
            rec.model_copy(
                update={
                    "archive_id": arch_id,
                    "member_leaf_ids": tuple(dict.fromkeys(expanded_leaves)),
                }
            )
        )
    for clade_id, sub_ws in sorted(resolved_subs.items()):
        nmap = sub_node_maps[clade_id]
        for rec in sub_ws.current_snapshot.archived_clades:
            arch_id = allocator.next_archived_clade_id()
            stitched_archived.append(
                rec.model_copy(
                    update={
                        "archive_id": arch_id,
                        "dissolved_node_id": nmap.get(
                            rec.dissolved_node_id, rec.dissolved_node_id
                        ),
                        "member_children": tuple(nmap.get(c, c) for c in rec.member_children),
                    }
                )
            )

    # 6. Assemble stitched WorkspaceSnapshot & hydrate full-family FamilyWorkspace
    open_diags = list(stage3_snap.open_diagnostics)
    for note in reconciliation_notes:
        if note not in open_diags:
            open_diags.append(note)

    valid_focus = tuple(
        nid for nid in stage3_snap.active_focus_node_ids if nid in stitched_nodes
    ) or ("Root",)

    stitched_snap = WorkspaceSnapshot(
        rev=0,
        trigger_tool="stitch_hierarchical_workspace",
        trigger_rationale=(
            f"Stitched Stage-3 Root session with {len(resolved_subs)} Stage-2 Fat Clade "
            f"sub-session(s) across {len(raw_input.taxon_ids)} attested leaves "
            f"({len(stitched_promoted_revisions)} promoted proto revision(s) reconciled)."
        ),
        nodes=stitched_nodes,
        active_focus_node_ids=valid_focus[:4],
        branch_rules=stitched_branch_rules,
        cognate_clusters=stitched_cognate_clusters,
        borrowings=stitched_borrowings,
        semantic_shifts=tuple(stitched_shifts),
        morpheme_patterns=tuple(stitched_morpheme_patterns),
        orthography_emendations=stitched_emendations,
        promoted_proto_revisions=stitched_promoted_revisions,
        node_proto_lexicons=stitched_proto_lexicons,
        archived_clades=tuple(stitched_archived),
        reverted_history_notes=stage3_snap.reverted_history_notes,
        open_diagnostics=tuple(open_diags),
        root_ambiguity_declared=stage3_snap.root_ambiguity_declared,
        active_alignment_overlay_id=None,
        active_segmentation_overlay_id=stitched_seg_overlay_id,
        segmentation_overlays=stitched_seg_overlays,
        alignment_overlays={},
    )

    stitched_ws = FamilyWorkspace(
        raw_input,
        id_counters=allocator.snapshot(),
        snapshot_store=WorkspaceSnapshotStore(stitched_snap),
    )

    # Refresh per-node forward_exact_match_rate across the full stitched tree cleanly
    # whenever Root has a non-empty committed/drafted proto-lexicon.
    stitched_root_lex = stitched_ws.current_snapshot.node_proto_lexicons.get("Root")
    if stitched_root_lex is not None and bool(stitched_root_lex.proto_forms_by_concept):
        from cognate_reconstruction.forward.verifier import verify_family_derivation

        fam_ver = verify_family_derivation(stitched_ws, failures_only=True)
        rates_by_parent: dict[str, list[float]] = defaultdict(list)
        stitched_lexs = stitched_ws.current_snapshot.node_proto_lexicons
        for b_rep in fam_ver.branch_rollups:
            if b_rep.evaluated_concept_count > 0:
                parent_lex = stitched_lexs.get(b_rep.parent_id)
                parent_has_stress = (
                    parent_lex is not None
                    and any(
                        any(ch in STRESS_MARKS for tok in segs for ch in tok)
                        for segs in parent_lex.proto_forms_by_concept.values()
                    )
                )
                eff_branch_rate = (
                    b_rep.stress_adjusted_exact_match_rate
                    if (
                        not parent_has_stress
                        and b_rep.stress_only_residual_count > 0
                        and b_rep.stress_adjusted_exact_match_rate is not None
                    )
                    else b_rep.exact_match_rate
                )
                rates_by_parent[b_rep.parent_id].append(eff_branch_rate)

        if rates_by_parent:
            refreshed_lexicons = dict(stitched_ws.current_snapshot.node_proto_lexicons)
            changed_any = False
            for nid, rates in rates_by_parent.items():
                if nid in refreshed_lexicons and rates:
                    mean_rate = round(sum(rates) / len(rates), 6)
                    if refreshed_lexicons[nid].forward_exact_match_rate != mean_rate:
                        refreshed_lexicons[nid] = refreshed_lexicons[nid].model_copy(
                            update={"forward_exact_match_rate": mean_rate}
                        )
                        changed_any = True
            if changed_any:
                updated_snap = stitched_ws.current_snapshot.model_copy(
                    update={"node_proto_lexicons": refreshed_lexicons}
                )
                stitched_ws = FamilyWorkspace(
                    raw_input,
                    id_counters=stitched_ws.id_counters(),
                    snapshot_store=WorkspaceSnapshotStore(updated_snap),
                )

    if dossiers:
        stitched_ws.attach_promoted_clade_dossiers(tuple(dossiers.values()))

    return stitched_ws


__all__ = [
    "compile_promoted_clade_dossier",
    "compose_stage3_wordlist_input",
    "load_subsession_workspace_and_dossier",
    "slice_wordlist_input_for_taxa",
    "stitch_hierarchical_workspace",
]
