"""Stage 2 (Branches 5a, 6a, 6b) mathematical & edge-case tests for beam and assembler scoring."""

from __future__ import annotations

import math

import pytest

from cognate_reconstruction.agent.context import AgentContext
from cognate_reconstruction.agent.tools.inventory_evidence import (
    column_bindings,
    node_inventory,
)
from cognate_reconstruction.agent.tools.proto_assembly import assemble_node
from cognate_reconstruction.alignment.lingpy_adapter import LingPyAligner
from cognate_reconstruction.alignment.units import EVIDENCE_CONTRACT_VERSION, source_analyses
from cognate_reconstruction.schemas.beam import (
    CandidateDerivation,
    ConceptCandidateDistribution,
    NodeBeamState,
    ReconstructionCandidate,
)
from cognate_reconstruction.schemas.evidence import (
    EvidencePiece,
    FormAnalysis,
    PieceSource,
)
from cognate_reconstruction.schemas.inventory import (
    ColumnResolution,
    CommitProtoInventoryArgs,
    CommittedProtoInventory,
    CorrespondenceCommitment,
    ProtoInventorySpec,
    ResiduePolicy,
)
from cognate_reconstruction.schemas.lexicon import LanguageLexicon, LexicalForm
from cognate_reconstruction.schemas.rules import ContextExpression, RuleEnvironment
from cognate_reconstruction.traversal.assembler import (
    RESIDUE_COLUMN_LOG_MASS,
    RESIDUE_TIE_SECONDARY_PENALTY,
    RESIDUE_WITNESS_SECONDARY_PENALTY,
    SINGLETON_COMPONENT_CLADISTIC_MARGIN,
    STEM_FIRST_TIE_BREAK_EPSILON,
    ColumnOutcome,
    ProtoInventoryAssembler,
    _cap_and_renormalize_distribution,
    _expand_tied_outcomes,
    _residue_tie_choices,
    build_plan,
    resolve_columns,
)
from cognate_reconstruction.traversal.beam import (
    TIE_BREAK_EPSILON,
    BeamPolicy,
    beam_to_lexicon,
    decided_by_tie_break,
    make_leaf_beam,
    normalize_and_prune,
)


def _whole_form(
    variety: str,
    concept: str,
    segments: tuple[str, ...],
    cog_id: str | None = None,
    *,
    suffix: str = "",
) -> LexicalForm:
    fid = f"{variety}:{concept}" + (f":{suffix}" if suffix else "")
    return LexicalForm(
        form_id=fid,
        variety_id=variety,
        concept_id=concept,
        segments=segments,
        cognate_set_id=cog_id,
    )


def _piece_form(
    variety: str,
    concept: str,
    segments: tuple[str, ...],
    pieces: tuple[tuple[str, str | None, str, tuple[int, ...]], ...],
    *,
    suffix: str = "",
) -> LexicalForm:
    fid = f"{variety}:{concept}" + (f":{suffix}" if suffix else "")
    analysis = FormAnalysis(
        claim="source",
        pieces=tuple(
            EvidencePiece(
                unit_id=uid,
                cognate_set_id=cid,
                kind=kind,
                segment_indices=idxs,
                sources=(
                    PieceSource(
                        form_id=fid,
                        cognate_set_id=cid,
                        segment_indices=idxs,
                    ),
                ),
            )
            for uid, cid, kind, idxs in pieces
        ),
    )
    return LexicalForm(
        form_id=fid,
        variety_id=variety,
        concept_id=concept,
        segments=segments,
        analysis=analysis,
    )


def _lex(variety: str, *forms: LexicalForm) -> LanguageLexicon:
    return LanguageLexicon(variety_id=variety, name=variety, forms=tuple(forms))


def _make_context(
    lexicons: tuple[LanguageLexicon, ...],
    *,
    beam_policy: BeamPolicy | None = None,
    child_beams: tuple[NodeBeamState, ...] = (),
) -> AgentContext:
    return AgentContext(
        node_id="P",
        child_lexicons=lexicons,
        child_beams=child_beams,
        aligner=LingPyAligner(),
        beam_policy=beam_policy or BeamPolicy(),
    )


def _reconstructed_beam(
    node_id: str,
    concept_id: str,
    entries: list[tuple[tuple[str, ...], float, str]],
    *,
    beam_width: int = 5,
) -> NodeBeamState:
    """Build a valid reconstructed NodeBeamState from (segments, probability, cog_id) rows."""
    total = sum(p for _, p, _ in entries)
    cands = []
    for idx, (segs, prob, cog_id) in enumerate(entries):
        norm_p = prob / total
        cid = f"{node_id}:{concept_id}:{idx}"
        idxs = tuple(range(len(segs)))
        analysis = FormAnalysis(
            claim="approved_assembly",
            pieces=(
                EvidencePiece(
                    unit_id=f"cog:{cog_id}",
                    cognate_set_id=cog_id,
                    kind="cognate",
                    segment_indices=idxs,
                    sources=(
                        PieceSource(
                            form_id=cid,
                            cognate_set_id=cog_id,
                            segment_indices=idxs,
                        ),
                    ),
                ),
            ),
        )
        cands.append(
            ReconstructionCandidate(
                candidate_id=cid,
                segments=segs,
                analysis=analysis,
                probability=norm_p,
                log_score=min(0.0, math.log(norm_p)),
                derivations=(
                    CandidateDerivation(
                        derivation_id=f"d:{cid}",
                        child_candidate_ids=(f"leaf_a:{idx}", f"leaf_b:{idx}"),
                        analysis=analysis,
                    ),
                ),
            )
        )
    dist = ConceptCandidateDistribution(concept_id=concept_id, candidates=tuple(cands))
    return NodeBeamState(
        node_id=node_id,
        distributions=(dist,),
        beam_width=beam_width,
        source_child_ids=(f"{node_id}_c1", f"{node_id}_c2"),
    )


def _residue_col(
    col_idx: int,
    reflexes: tuple[str | None, ...],
    proto: str | None,
    *,
    unit_id: str = "cog:stem",
) -> ColumnOutcome:
    return ColumnOutcome(
        resolution=ColumnResolution(
            column_index=col_idx,
            unit_id=unit_id,
            reflexes=reflexes,
            proto_segment=proto,
            resolved_by="residue_policy",
        ),
        log_mass=RESIDUE_COLUMN_LOG_MASS,
        reading=frozenset() if proto is None else frozenset({proto}),
    )


def _committed_col(
    col_idx: int,
    reflexes: tuple[str | None, ...],
    proto: str | None,
    confidence: float,
    *,
    set_id: str = "csu-1",
    unit_id: str = "cog:stem",
) -> ColumnOutcome:
    return ColumnOutcome(
        resolution=ColumnResolution(
            column_index=col_idx,
            unit_id=unit_id,
            reflexes=reflexes,
            set_id=set_id,
            proto_segment=proto,
            resolved_by="set",
        ),
        log_mass=math.log(confidence),
        reading=frozenset() if proto is None else frozenset({proto}),
    )


# ---------------------------------------------------------------------------
# Requirement 1: True ln(probability) <= 0.0 in beam.normalize_and_prune
# ---------------------------------------------------------------------------


def test_normalize_and_prune_log_scores_are_true_log_probabilities() -> None:
    """Every candidate carries log_score == ln(probability) <= 0.0 while keeping bucketing & _logsumexp."""
    deriv = lambda i: CandidateDerivation(derivation_id=f"d{i}", child_candidate_ids=())

    # Positive raw scores (which previously leaked positive log_score > 0), multi-derivation merge,
    # and near-tie within TIE_BREAK_EPSILON (must still bucket and tie-break lexicographically).
    raw = [
        (("b", "a"), 5.0, deriv(1)),
        (("b", "a"), 5.0, deriv(2)),  # _logsumexp -> 5.0 + ln(2)
        (("a", "a"), 5.0 + math.log(2.0) - 5e-10, deriv(3)),  # within TIE_BREAK_EPSILON of ('b','a')
        (("z", "a"), 2.0, deriv(4)),
    ]
    dist = normalize_and_prune("N", "c1", raw, beam_width=5)
    assert [c.segments for c in dist.candidates] == [("a", "a"), ("b", "a"), ("z", "a")]
    assert decided_by_tie_break(dist) is True
    for cand in dist.candidates:
        assert cand.log_score <= 0.0
        assert math.isclose(math.exp(cand.log_score), cand.probability, rel_tol=1e-12, abs_tol=1e-12)

    # Single-candidate distribution has exact log_score == 0.0 and probability == 1.0 even with positive input.
    single = normalize_and_prune("N", "c2", [(("p", "a"), 12.345, deriv(0))], beam_width=5)
    assert single.candidates[0].log_score == 0.0
    assert single.candidates[0].probability == 1.0


def test_assembler_single_and_multi_component_never_emits_positive_log_score() -> None:
    """Neither single-component nor multi-component assembly (attestation_mass > 1) emits log_score > 0."""
    lex_a = _lex(
        "A",
        _whole_form("A", "c_single", ("p", "a"), "s1"),
        _whole_form("A", "c_multi", ("t", "a"), "m1"),
    )
    lex_b = _lex(
        "B",
        _whole_form("B", "c_single", ("p", "a"), "s1"),
        _whole_form("B", "c_multi", ("t", "a"), "m1"),
    )
    lex_c = _lex(
        "C",
        _whole_form("C", "c_single", ("p", "a"), "s1"),
        _whole_form("C", "c_multi", ("k", "o"), "m2"),
    )
    ctx = _make_context(
        (lex_a, lex_b, lex_c),
        beam_policy=BeamPolicy(
            normalize_column_outcomes=True,
            soft_unequal_alternatives=True,
            expand_single_unit_residue_ties=True,
        ),
    )
    inv, _ = node_inventory(ctx, segmentation_overlay_id=None, alignment_overlay_id=None)
    commitments = tuple(
        CorrespondenceCommitment(
            set_id=s.set_id,
            reflexes=s.segments,
            proto_segment=next(seg for seg in s.segments if seg is not None),
            support=s.support,
            confidence=0.95,
            rationale="identity",
        )
        for s in inv.sets
    )
    spec = ProtoInventorySpec(
        child_node_ids=("A", "B", "C"),
        commitments=commitments,
        residue_policy=ResiduePolicy.RETAIN_FROM_WITNESS,
        residue_witness_child_id="A",
    )
    step, _ = assemble_node(ctx, spec, node_id="P", segmentation_overlay_id=None)
    for dist in step.output_beam.distributions:
        for cand in dist.candidates:
            assert cand.log_score <= 0.0, f"{dist.concept_id}: positive log_score {cand.log_score}"
            assert math.isclose(
                math.exp(cand.log_score), cand.probability, rel_tol=1e-12, abs_tol=1e-12
            )


# ---------------------------------------------------------------------------
# Requirement 2: Pre-normalization raw evidence_quality_m under normalize_column_outcomes=True
# ---------------------------------------------------------------------------


def test_raw_evidence_quality_m_not_inflated_by_normalize_column_outcomes() -> None:
    """A single-choice [h, h] -> *h column at confidence=0.05 is NOT inflated to 1.0 in delta_m."""
    # 4 daughters: A & B share cog:low ('h') at confidence=0.05; C & D share cog:high ('k') at confidence=0.95.
    lex_a = _lex("A", _whole_form("A", "c1", ("h",), "low"))
    lex_b = _lex("B", _whole_form("B", "c1", ("h",), "low"))
    lex_c = _lex("C", _whole_form("C", "c1", ("k",), "high"))
    lex_d = _lex("D", _whole_form("D", "c1", ("k",), "high"))

    policy = BeamPolicy(
        normalize_column_outcomes=True,
        soft_unequal_alternatives=True,
        expand_single_unit_residue_ties=True,
    )
    ctx = _make_context((lex_a, lex_b, lex_c, lex_d), beam_policy=policy)
    inv, _ = node_inventory(ctx, segmentation_overlay_id=None, alignment_overlay_id=None)
    commitments = []
    for s in inv.sets:
        if s.scope_id == "cog:low":
            commitments.append(
                CorrespondenceCommitment(
                    set_id=s.set_id,
                    reflexes=s.segments,
                    proto_segment="h",
                    support=s.support,
                    confidence=0.05,
                    rationale="very low-confidence single choice",
                )
            )
        elif s.scope_id == "cog:high":
            commitments.append(
                CorrespondenceCommitment(
                    set_id=s.set_id,
                    reflexes=s.segments,
                    proto_segment="k",
                    support=s.support,
                    confidence=0.95,
                    rationale="high-confidence single choice",
                )
            )
    spec = ProtoInventorySpec(
        child_node_ids=("A", "B", "C", "D"),
        commitments=tuple(commitments),
        residue_policy=ResiduePolicy.DROP,
    )
    step, _ = assemble_node(ctx, spec, node_id="P", segmentation_overlay_id=None)
    dist = next(d for d in step.output_beam.distributions if d.concept_id == "c1")

    assert dist.candidates[0].segments == ("k",)
    assert dist.candidates[1].segments == ("h",)
    # With raw evidence_quality_m: 0.95 / (0.95 + 0.05) = 0.95 vs 0.05 (NOT 0.50 / 0.50!).
    assert math.isclose(dist.candidates[0].probability, 0.95, abs_tol=1e-6)
    assert math.isclose(dist.candidates[1].probability, 0.05, abs_tol=1e-6)
    assert all(c.log_score <= 0.0 for c in dist.candidates)

    # Also verify directly that _expand_tied_outcomes keeps log_mass==0.0 (within-component normalized)
    # while preserving raw_log_mass==log(0.05)!
    low_outcome = _committed_col(0, ("h", "h"), "h", 0.05, set_id="csu-h")
    variants = _expand_tied_outcomes((low_outcome,), None, policy=policy)
    assert len(variants) == 1
    assert math.isclose(variants[0][0].log_mass, 0.0, abs_tol=1e-12)
    assert math.isclose(variants[0][0].effective_raw_log_mass, math.log(0.05), abs_tol=1e-12)


# ---------------------------------------------------------------------------
# Requirement 3: Renormalize _CappedDistribution under survey_child_beam_top_k
# ---------------------------------------------------------------------------


def test_capped_distribution_renormalizes_probabilities_and_log_scores() -> None:
    """Truncating to top-k renormalizes retained probabilities to 1.0 and log_scores to ln(p) <= 0."""
    beam = _reconstructed_beam(
        "N1",
        "c1",
        [
            (("p", "a"), 0.40, "cog1"),
            (("b", "a"), 0.20, "cog1"),
            (("m", "a"), 0.15, "cog1"),
            (("w", "a"), 0.15, "cog1"),
            (("v", "a"), 0.10, "cog1"),
        ],
    )
    orig_dist = beam.distributions[0]
    capped = _cap_and_renormalize_distribution(orig_dist, top_k=3)
    assert len(capped.candidates) == 3
    assert math.isclose(sum(c.probability for c in capped.candidates), 1.0, abs_tol=1e-12)
    expected_probs = [0.40 / 0.75, 0.20 / 0.75, 0.15 / 0.75]
    for cand, exp_p in zip(capped.candidates, expected_probs, strict=True):
        assert math.isclose(cand.probability, exp_p, abs_tol=1e-12)
        assert cand.log_score <= 0.0
        assert math.isclose(cand.log_score, math.log(exp_p), abs_tol=1e-12)
    # Original beam must stay untouched.
    assert len(orig_dist.candidates) == 5
    assert math.isclose(orig_dist.candidates[0].probability, 0.40, abs_tol=1e-12)


def test_capped_internal_clade_matches_leaf_attestation_mass_in_delta_m() -> None:
    """A wide-beam internal clade capped at top_k=3 contributes 1.0 attestation mass on par with a leaf."""
    # Internal child N1 has 5 candidates in cog:internal (top-3 raw probs sum to 0.64, tail 0.36).
    # Leaf child L2 has 1 form in cog:leaf (prob 1.0). Both are 1-child disjoint components.
    # After _CappedDistribution renormalization, N1's top-3 sum to 1.0 -> exact 50/50 split with L2!
    beam_n1 = _reconstructed_beam(
        "N1",
        "c1",
        [
            (("p", "a"), 0.25, "internal"),
            (("b", "a"), 0.20, "internal"),
            (("m", "a"), 0.19, "internal"),
            (("w", "a"), 0.18, "internal"),
            (("v", "a"), 0.18, "internal"),
        ],
    )
    # Also include a shared concept c_shared so inventory asserts something (non-empty commit).
    shared_n1 = _reconstructed_beam("N1", "c_shared", [(("t", "i"), 1.0, "shared")])
    beam_n1_full = NodeBeamState(
        node_id="N1",
        distributions=(beam_n1.distributions[0], shared_n1.distributions[0]),
        beam_width=5,
        source_child_ids=("N1_c1", "N1_c2"),
    )
    lex_l2 = _lex(
        "L2",
        _whole_form("L2", "c1", ("k", "o"), "leaf"),
        _whole_form("L2", "c_shared", ("t", "i"), "shared"),
    )
    beam_l2 = make_leaf_beam(lex_l2, beam_width=5)

    policy = BeamPolicy(survey_child_beam_top_k=3)
    ctx = _make_context(
        (beam_to_lexicon(beam_n1_full), lex_l2),
        beam_policy=policy,
        child_beams=(beam_n1_full, beam_l2),
    )
    inv, aln_map = node_inventory(ctx, segmentation_overlay_id=None, alignment_overlay_id=None)
    commitments = tuple(
        CorrespondenceCommitment(
            set_id=s.set_id,
            reflexes=s.segments,
            proto_segment=s.segments[0],
            support=s.support,
            confidence=1.0,
            rationale="shared identity",
        )
        for s in inv.sets
    )
    committed = CommittedProtoInventory(
        evidence_contract_version=EVIDENCE_CONTRACT_VERSION,
        evidence_revision=aln_map.evidence_revision,
        column_bindings=column_bindings(aln_map, ("N1", "L2")),
        request=CommitProtoInventoryArgs(
            node_id="P",
            child_node_ids=("N1", "L2"),
            commitments=commitments,
            residue_policy=ResiduePolicy.DROP,
            summary="capped internal clade attestation parity",
        ),
    )
    asm = ProtoInventoryAssembler(beam_width=5, beam_policy=policy)
    step = asm.reconstruct("P", (beam_n1_full, beam_l2), inventory=committed)
    d_c1 = next(d for d in step.output_beam.distributions if d.concept_id == "c1")

    by_seg = {c.segments: c.probability for c in d_c1.candidates}
    # Top candidate of N1 (('p','a')) and leaf L2 (('k','o')) both have attestation_mass=1.0
    # and evidence_quality_m=log(0.25), so their winning target scores are equal -> equal probability!
    assert math.isclose(by_seg[("p", "a")], by_seg[("k", "o")], abs_tol=1e-6)
    assert all(c.log_score <= 0.0 for c in d_c1.candidates)


# ---------------------------------------------------------------------------
# Requirement 4: 1-child singletons NEVER outrank multi-child cognates in delta_m
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("normalize_cols", [False, True])
def test_singleton_component_never_outranks_low_confidence_multi_child_cognate(
    normalize_cols: bool,
) -> None:
    """A 1-child singleton (even witness!) NEVER outranks a low-confidence 2-child cognate."""
    # A & B share cog:shared at raw confidence 0.05 (< 0.125!); witness C has 1-child cog:lone.
    lex_a = _lex("A", _whole_form("A", "c1", ("p", "a"), "shared"))
    lex_b = _lex("B", _whole_form("B", "c1", ("p", "a"), "shared"))
    lex_c = _lex("C", _whole_form("C", "c1", ("k", "o"), "lone"))
    # Add a 4th child D with another 1-child singleton to verify singleton ordering is preserved.
    lex_d = _lex("D", _whole_form("D", "c1", ("m", "u"), "lone2"))

    policy = BeamPolicy(normalize_column_outcomes=normalize_cols)
    ctx = _make_context((lex_a, lex_b, lex_c, lex_d), beam_policy=policy)
    inv, _ = node_inventory(ctx, segmentation_overlay_id=None, alignment_overlay_id=None)
    commitments = tuple(
        CorrespondenceCommitment(
            set_id=s.set_id,
            reflexes=s.segments,
            proto_segment=s.segments[0],
            support=s.support,
            confidence=0.05,
            rationale="very low confidence 2-child cognate",
        )
        for s in inv.sets
    )
    spec = ProtoInventorySpec(
        child_node_ids=("A", "B", "C", "D"),
        commitments=commitments,
        residue_policy=ResiduePolicy.RETAIN_FROM_WITNESS,
        residue_witness_child_id="C",
    )
    step, _ = assemble_node(ctx, spec, node_id="P", segmentation_overlay_id=None)
    dist = next(d for d in step.output_beam.distributions if d.concept_id == "c1")

    # 2-child cognate MUST win rank 1, beating witness singleton by >= SINGLETON_COMPONENT_CLADISTIC_MARGIN.
    assert dist.candidates[0].segments == ("p", "a")
    assert dist.candidates[1].segments == ("k", "o")  # witness singleton beats non-witness singleton
    assert dist.candidates[2].segments == ("m", "u")
    assert (
        dist.candidates[0].log_score - dist.candidates[1].log_score
        >= SINGLETON_COMPONENT_CLADISTIC_MARGIN - 1e-9
    )
    # Singletons stay clearly visible in lower beam ranks (not crushed to zero).
    assert dist.candidates[1].probability > 0.15
    assert dist.candidates[2].probability > 0.15
    assert all(c.log_score <= 0.0 for c in dist.candidates)


# ---------------------------------------------------------------------------
# Requirement 5: _logsumexp marginalization + 60/40 conservative-witness prior
# ---------------------------------------------------------------------------


def test_residue_witness_prior_60_40_and_resists_secondary_derivation_jitter() -> None:
    """Internal residue ties and witness_default peripheral spans use ~60/40 witness prior."""
    assert math.isclose(RESIDUE_WITNESS_SECONDARY_PENALTY, math.log(0.60 / 0.40), abs_tol=1e-12)
    assert RESIDUE_TIE_SECONDARY_PENALTY == 1e-6

    # 1. Direct _residue_tie_choices: exact 60/40 split.
    outcome = _residue_col(0, ("ʔ", None), "ʔ")
    choices = _residue_tie_choices(outcome)
    assert len(choices) == 2
    assert choices[0].proto_segment == "ʔ"
    assert choices[1].proto_segment is None
    assert math.isclose(
        choices[0].log_mass - choices[1].log_mass,
        RESIDUE_WITNESS_SECONDARY_PENALTY,
        abs_tol=1e-12,
    )
    dist_ratio = math.exp(choices[0].log_mass) / (
        math.exp(choices[0].log_mass) + math.exp(choices[1].log_mass)
    )
    assert math.isclose(dist_ratio, 0.60, abs_tol=1e-12)

    # 2. witness_default peripheral span (length 3): atomic 60/40 independent of span length!
    span_outcomes = (
        _residue_col(0, ("ʔ", None), "ʔ", unit_id="cog:pref"),
        _residue_col(1, ("i", None), "i", unit_id="cog:pref"),
        _residue_col(2, ("+", None), "+", unit_id="boundary:pref:stem:+"),
        _committed_col(3, ("f", "f"), "f", 1.0, set_id="csu-f"),
        _committed_col(4, ("e", "e"), "e", 1.0, set_id="csu-e"),
    )
    variants = _expand_tied_outcomes(
        span_outcomes,
        None,
        policy=BeamPolicy(
            expand_single_unit_residue_ties=True,
            peripheral_residue_policy="witness_default",
        ),
        residue_policy=ResiduePolicy.RETAIN_FROM_WITNESS,
        child_ids=("A", "B"),
    )
    assert len(variants) == 2
    s0 = sum(o.log_mass for o in variants[0])
    s1 = sum(o.log_mass for o in variants[1])
    assert math.isclose(s0 - s1, RESIDUE_WITNESS_SECONDARY_PENALTY, abs_tol=1e-12)

    # 3. End-to-end derivation-jitter regression (modeled on B09 Polynesian 1443 *saʔele vs *saele):
    # Child A (witness) has rank-1 ('s','a','ʔ','e','l','e') at p=0.95 and rank-2 ('s','a','e','l','e') at p=0.05.
    # Child B has ('s','a','e','l','e') at p=1.0.
    # The ('s','a','e','l','e') output gets 2 derivations (non-witness from rank-1 tuple + zero-residue rank-2 tuple),
    # while witness ('s','a','ʔ','e','l','e') gets 1 derivation. Under old 1e-6 penalty, ('s','a','e','l','e')
    # wrongly flipped top-1 (54.8% vs 45.2%); with the 60/40 witness prior, witness ('s','a','ʔ','e','l','e')
    # wins rank 1 (~53.3%) while runner-up ('s','a','e','l','e') stays strongly alive (~46.7%)!
    beam_a = _reconstructed_beam(
        "A",
        "1443",
        [
            (("s", "a", "ʔ", "e", "l", "e"), 0.95, "walk"),
            (("s", "a", "e", "l", "e"), 0.05, "walk"),
        ],
    )
    beam_b = _reconstructed_beam("B", "1443", [(("s", "a", "e", "l", "e"), 1.0, "walk")])
    policy = BeamPolicy(
        normalize_column_outcomes=True,
        soft_unequal_alternatives=True,
        expand_single_unit_residue_ties=True,
    )
    ctx = _make_context(
        (beam_to_lexicon(beam_a), beam_to_lexicon(beam_b)),
        beam_policy=policy,
        child_beams=(beam_a, beam_b),
    )
    inv, aln_map = node_inventory(ctx, segmentation_overlay_id=None, alignment_overlay_id=None)
    # Commit only identical core segments (s, a, e, l), leaving ('ʔ', None) as internal residue.
    commitments = tuple(
        CorrespondenceCommitment(
            set_id=s.set_id,
            reflexes=s.segments,
            proto_segment=s.segments[0],
            support=s.support,
            confidence=1.0,
            rationale="identity core",
        )
        for s in inv.sets
        if s.segments[0] == s.segments[1] and s.segments[0] is not None
    )
    committed = CommittedProtoInventory(
        evidence_contract_version=EVIDENCE_CONTRACT_VERSION,
        evidence_revision=aln_map.evidence_revision,
        column_bindings=column_bindings(aln_map, ("A", "B")),
        request=CommitProtoInventoryArgs(
            node_id="P",
            child_node_ids=("A", "B"),
            commitments=commitments,
            residue_policy=ResiduePolicy.RETAIN_FROM_WITNESS,
            residue_witness_child_id="A",
            summary="1443 witness prior over derivation jitter",
        ),
    )
    asm = ProtoInventoryAssembler(beam_width=5, beam_policy=policy)
    step = asm.reconstruct("P", (beam_a, beam_b), inventory=committed)
    d1443 = step.output_beam.distributions[0]
    assert d1443.candidates[0].segments == ("s", "a", "ʔ", "e", "l", "e")
    assert d1443.candidates[1].segments == ("s", "a", "e", "l", "e")
    assert len(d1443.candidates[1].derivations) >= 2
    # Witness wins clearly, while runner-up stays strongly alive (~35-48% in beam).
    assert d1443.candidates[0].probability > 0.52
    assert 0.35 <= d1443.candidates[1].probability <= 0.48


# ---------------------------------------------------------------------------
# Requirement 6: Stem-first cladistic_tie at d = 2 & Δg-exempt spans at d > 2
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("witness_child", ["A", "B"])
@pytest.mark.parametrize(
    "concept_id,affixed_segs,stem_segs,pieces_a",
    [
        # Prefix 'a+' < stem 'f...' in Unicode (previously Unicode sort wrongly chose 'a+fine'!)
        (
            "c_fine",
            ("a", "+", "f", "i", "n", "e"),
            ("f", "i", "n", "e"),
            (
                ("cog:pref_a", "pref_a", "cognate", (0,)),
                ("boundary:pref_a:fine:+", None, "boundary", (1,)),
                ("cog:fine", "fine", "cognate", (2, 3, 4, 5)),
            ),
        ),
        # Prefix 'i+' < stem 'l...' in Unicode
        (
            "c_lalo",
            ("i", "+", "l", "a", "l", "o"),
            ("l", "a", "l", "o"),
            (
                ("cog:pref_i", "pref_i", "cognate", (0,)),
                ("boundary:pref_i:lalo:+", None, "boundary", (1,)),
                ("cog:lalo", "lalo", "cognate", (2, 3, 4, 5)),
            ),
        ),
        # Suffix '+a' on 'loa+a'
        (
            "c_loa",
            ("l", "o", "a", "+", "a"),
            ("l", "o", "a"),
            (
                ("cog:loa", "loa", "cognate", (0, 1, 2)),
                ("boundary:loa:suf_a:+", None, "boundary", (3,)),
                ("cog:suf_a", "suf_a", "cognate", (4,)),
            ),
        ),
    ],
)
def test_cladistic_tie_d2_breaks_both_prefix_and_suffix_ties_stem_first(
    witness_child: str,
    concept_id: str,
    affixed_segs: tuple[str, ...],
    stem_segs: tuple[str, ...],
    pieces_a: tuple[tuple[str, str | None, str, tuple[int, ...]], ...],
) -> None:
    """At d=2 under cladistic_tie, BOTH prefixes and suffixes break ~50/50 ties stem-first (drop > retain)."""
    stem_unit = next(u for u, _cid, k, _idxs in pieces_a if k == "cognate" and u.split(":")[1] in concept_id)
    lex_a = _lex("A", _piece_form("A", concept_id, affixed_segs, pieces_a))
    lex_b = _lex(
        "B",
        _piece_form(
            "B",
            concept_id,
            stem_segs,
            ((stem_unit, stem_unit.split(":")[1], "cognate", tuple(range(len(stem_segs)))),),
        ),
    )
    policy = BeamPolicy(
        normalize_column_outcomes=True,
        soft_unequal_alternatives=True,
        expand_single_unit_residue_ties=True,
        peripheral_residue_policy="cladistic_tie",
    )
    ctx = _make_context((lex_a, lex_b), beam_policy=policy)
    inv, _ = node_inventory(ctx, segmentation_overlay_id=None, alignment_overlay_id=None)
    commitments = tuple(
        CorrespondenceCommitment(
            set_id=s.set_id,
            reflexes=s.segments,
            proto_segment=s.segments[0],
            support=s.support,
            confidence=1.0,
            rationale="core identity",
        )
        for s in inv.sets
        if len({seg for seg in s.segments if seg is not None}) == 1
        and all(seg is not None for seg in s.segments)
    )
    spec = ProtoInventorySpec(
        child_node_ids=("A", "B"),
        commitments=commitments,
        residue_policy=ResiduePolicy.RETAIN_FROM_WITNESS,
        residue_witness_child_id=witness_child,
    )
    step, _ = assemble_node(ctx, spec, node_id="P", segmentation_overlay_id=None)
    dist = next(d for d in step.output_beam.distributions if d.concept_id == concept_id)

    assert len(dist.candidates) == 2
    assert dist.candidates[0].segments == stem_segs
    assert dist.candidates[1].segments == affixed_segs
    # ~50/50 to 4 decimal places (< 0.01% shift), yet > TIE_BREAK_EPSILON so Unicode sort cannot flip it!
    assert round(dist.candidates[0].probability, 4) == 0.5000
    assert round(dist.candidates[1].probability, 4) == 0.5000
    assert dist.candidates[0].probability > dist.candidates[1].probability
    assert math.isclose(
        dist.candidates[0].log_score - dist.candidates[1].log_score,
        STEM_FIRST_TIE_BREAK_EPSILON,
        abs_tol=1e-12,
    )
    assert STEM_FIRST_TIE_BREAK_EPSILON > TIE_BREAK_EPSILON


def test_cladistic_tie_d3_peripheral_span_is_delta_g_exempt_under_max_group_deviations_1() -> None:
    """At d=3 under cladistic_tie, toggling a peripheral span consumes Δg=0 so core alternatives survive max_group_deviations=1."""
    # Columns 0..2: 1-daughter prefix 'ʔ i +' on child 0 (d=3 stem across 3 children).
    # Columns 3..4: core 'f', 'e' committed at 1.0.
    # Column 5: [None, 'a', None] committed to None at 0.85 -> flipping to 'a' costs Δg=1.
    outcomes = (
        _residue_col(0, ("ʔ", None, None), "ʔ", unit_id="cog:pref"),
        _residue_col(1, ("i", None, None), "i", unit_id="cog:pref"),
        _residue_col(2, ("+", None, None), "+", unit_id="boundary:pref:stem:+"),
        _committed_col(3, ("f", "f", "f"), "f", 1.0, set_id="csu-f"),
        _committed_col(4, ("e", "e", "e"), "e", 1.0, set_id="csu-e"),
        _committed_col(5, (None, "a", None), None, 0.85, set_id="csu-a"),
    )
    variants = _expand_tied_outcomes(
        outcomes,
        None,
        policy=BeamPolicy(
            normalize_column_outcomes=True,
            soft_unequal_alternatives=True,
            expand_single_unit_residue_ties=True,
            max_group_deviations=1,
            peripheral_residue_policy="cladistic_tie",
        ),
        residue_policy=ResiduePolicy.RETAIN_FROM_WITNESS,
        child_ids=("A", "B", "C"),
    )
    forms_and_scores = {
        tuple(o.resolution.proto_segment for o in v if o.resolution.proto_segment is not None): sum(
            o.log_mass for o in v
        )
        for v in variants
    }
    # ALL 4 combinations survive because the d=3 peripheral span has Δg=0!
    assert set(forms_and_scores) == {
        ("f", "e"),
        ("ʔ", "i", "+", "f", "e"),
        ("f", "e", "a"),
        ("ʔ", "i", "+", "f", "e", "a"),
    }
    # Check exact 2/3 vs 1/3 cladistic ratio (log(2/3) - log(1/3) == log(2)) on both core choices.
    assert math.isclose(
        forms_and_scores[("f", "e")] - forms_and_scores[("ʔ", "i", "+", "f", "e")],
        math.log(2.0),
        abs_tol=1e-12,
    )
    assert math.isclose(
        forms_and_scores[("f", "e", "a")] - forms_and_scores[("ʔ", "i", "+", "f", "e", "a")],
        math.log(2.0),
        abs_tol=1e-12,
    )


# ---------------------------------------------------------------------------
# Requirement 7: Strict Elsewhere Condition in resolve_columns (Branch 5a)
# ---------------------------------------------------------------------------


def test_resolve_columns_strict_elsewhere_condition() -> None:
    """Satisfied conditioned claims strictly supersede conditioning=None for both best and competing_choices."""
    env_before_i = RuleEnvironment(right=ContextExpression(slots=(("i",),)))
    env_initial = RuleEnvironment(word_initial=True)
    env_after_x = RuleEnvironment(left=ContextExpression(slots=(("x",),)))

    # 1. Single satisfied conditioned claim at confidence=0.10 MUST supersede elsewhere at confidence=0.95
    #    for BOTH winner (`best`) AND `competing_choices`!
    commitments_single = (
        CorrespondenceCommitment(
            set_id="csu-s-cond",
            reflexes=("s", "t"),
            proto_segment="t",
            support=2,
            confidence=0.10,
            conditioning=env_before_i,
            rationale="palatalization before *i (low confidence)",
        ),
        CorrespondenceCommitment(
            set_id="csu-s-else",
            reflexes=("s", "t"),
            proto_segment="s",
            support=5,
            confidence=0.95,
            conditioning=None,
            rationale="elsewhere default (high confidence)",
        ),
        CorrespondenceCommitment(
            set_id="csu-i",
            reflexes=("i", "i"),
            proto_segment="i",
            support=5,
            confidence=1.0,
            rationale="vowel i",
        ),
        CorrespondenceCommitment(
            set_id="csu-a",
            reflexes=("a", "a"),
            proto_segment="a",
            support=5,
            confidence=1.0,
            rationale="vowel a",
        ),
    )
    plan_single = build_plan(
        ("A", "B"),
        commitments_single,
        residue_policy=ResiduePolicy.DROP,
    )
    outcomes_hit, _ = resolve_columns([("s", "i"), ("t", "i")], "c_hit", plan_single)
    res0 = outcomes_hit[0].resolution
    assert res0.resolved_by == "conditioned_set"
    assert res0.set_id == "csu-s-cond"
    assert res0.proto_segment == "t"
    assert res0.competing_choices == ()
    assert res0.competing_set_ids == ()

    # When conditioning does NOT fire (before *a), elsewhere claim takes over cleanly.
    outcomes_miss, _ = resolve_columns([("s", "a"), ("t", "a")], "c_miss", plan_single)
    res0_miss = outcomes_miss[0].resolution
    assert res0_miss.resolved_by == "set"
    assert res0_miss.set_id == "csu-s-else"
    assert res0_miss.proto_segment == "s"

    # 2. Two satisfied conditioned claims (0.30, 0.20) + high-conf elsewhere (0.95):
    #    0.30 wins, competing_choices contains ONLY 0.20 (NOT elsewhere 0.95!).
    commitments_two = (
        CorrespondenceCommitment(
            set_id="csu-cond-1",
            reflexes=("s", "t"),
            proto_segment="t",
            support=2,
            confidence=0.30,
            conditioning=env_before_i,
            rationale="before i",
        ),
        CorrespondenceCommitment(
            set_id="csu-cond-2",
            reflexes=("s", "t"),
            proto_segment="ts",
            support=2,
            confidence=0.20,
            conditioning=env_initial,
            rationale="word-initial",
        ),
        CorrespondenceCommitment(
            set_id="csu-else",
            reflexes=("s", "t"),
            proto_segment="s",
            support=5,
            confidence=0.95,
            conditioning=None,
            rationale="elsewhere",
        ),
        CorrespondenceCommitment(
            set_id="csu-i",
            reflexes=("i", "i"),
            proto_segment="i",
            support=5,
            confidence=1.0,
            rationale="vowel i",
        ),
    )
    plan_two = build_plan(("A", "B"), commitments_two, residue_policy=ResiduePolicy.DROP)
    outcomes_two, _ = resolve_columns([("s", "i"), ("t", "i")], "c_two", plan_two)
    r0 = outcomes_two[0].resolution
    assert r0.resolved_by == "conditioned_set"
    assert r0.set_id == "csu-cond-1"
    assert r0.proto_segment == "t"
    assert [c.set_id for c in r0.competing_choices] == ["csu-cond-2"]

    # 3. Early-commit path: column 0 has satisfied cond (0.40, # _) dominating undecided cond (0.20, _ x)
    #    plus elsewhere (0.95), while column 1 is deferred on column 0. Elsewhere still excluded!
    commitments_early = (
        CorrespondenceCommitment(
            set_id="csu-c0-hit",
            reflexes=("s", "t"),
            proto_segment="t",
            support=2,
            confidence=0.40,
            conditioning=env_initial,
            rationale="initial",
        ),
        CorrespondenceCommitment(
            set_id="csu-c0-undec",
            reflexes=("s", "t"),
            proto_segment="k",
            support=1,
            confidence=0.20,
            conditioning=RuleEnvironment(right=ContextExpression(slots=(("x",),))),
            rationale="before x",
        ),
        CorrespondenceCommitment(
            set_id="csu-c0-else",
            reflexes=("s", "t"),
            proto_segment="s",
            support=5,
            confidence=0.95,
            conditioning=None,
            rationale="elsewhere",
        ),
        CorrespondenceCommitment(
            set_id="csu-c1-dep",
            reflexes=("u", "o"),
            proto_segment="u",
            support=2,
            confidence=0.80,
            conditioning=env_after_x,
            rationale="after x",
        ),
        CorrespondenceCommitment(
            set_id="csu-c1-else",
            reflexes=("u", "o"),
            proto_segment="o",
            support=3,
            confidence=0.80,
            conditioning=None,
            rationale="elsewhere vowel",
        ),
    )
    plan_early = build_plan(("A", "B"), commitments_early, residue_policy=ResiduePolicy.DROP)
    outcomes_early, _ = resolve_columns([("s", "u"), ("t", "o")], "c_early", plan_early)
    assert outcomes_early[0].resolution.resolved_by == "conditioned_set"
    assert outcomes_early[0].resolution.set_id == "csu-c0-hit"
    assert outcomes_early[0].resolution.competing_choices == ()
    assert outcomes_early[1].resolution.proto_segment == "o"


# ---------------------------------------------------------------------------
# Legacy default BeamPolicy compatibility
# ---------------------------------------------------------------------------


def test_legacy_default_beam_policy_preserves_ordering_and_probabilities() -> None:
    """Default pre-R01 BeamPolicy() preserves candidate ordering and exact relative probabilities."""
    lex_a = _lex(
        "A",
        _whole_form("A", "c1", ("a", "p", "⁵⁵"), "932"),
    )
    lex_b = _lex(
        "B",
        _whole_form("B", "c1", ("a", "p", "⁵⁵"), "930"),
    )
    lex_c = _lex(
        "C",
        _whole_form("C", "c1", ("ɑ", "ʔ", "⁴"), "930"),
    )
    ctx = _make_context((lex_a, lex_b, lex_c), beam_policy=BeamPolicy())
    inv, _ = node_inventory(ctx, segmentation_overlay_id=None, alignment_overlay_id=None)
    commitments = tuple(
        CorrespondenceCommitment(
            set_id=s.set_id,
            reflexes=s.segments,
            proto_segment=s.segments[1],
            support=s.support,
            confidence=0.95,
            rationale="legacy replay check",
            directionality_rationale="control",
        )
        for s in inv.sets
    )
    spec = ProtoInventorySpec(
        child_node_ids=("A", "B", "C"),
        commitments=commitments,
        residue_policy=ResiduePolicy.RETAIN_FROM_WITNESS,
        residue_witness_child_id="A",
    )
    step, _ = assemble_node(ctx, spec, node_id="P", segmentation_overlay_id=None)
    dist = step.output_beam.distributions[0]
    expected_p0 = (2.0 * 0.95) / (2.0 * 0.95 + 1.0 * 0.25 * math.exp(1e-6))
    assert len(dist.candidates) == 2
    assert dist.candidates[0].analysis.pieces[0].unit_id == "cog:930"
    assert dist.candidates[1].analysis.pieces[0].unit_id == "cog:932"
    assert math.isclose(dist.candidates[0].probability, expected_p0, abs_tol=1e-6)
    assert all(c.log_score <= 0.0 for c in dist.candidates)
    assert all(
        math.isclose(math.exp(c.log_score), c.probability, rel_tol=1e-12, abs_tol=1e-12)
        for c in dist.candidates
    )
