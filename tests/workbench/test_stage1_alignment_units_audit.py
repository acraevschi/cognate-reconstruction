"""Stage 1 Wave 1B audit regression tests for alignment, units, and correspondence sets.

Covers Part 1 audit items:
- 1A #5 & Branch 2b: boundary-only column exclusion in `correspondence_sets.py`
- 1A #9 part 1 & 1B #3 part 1: unknown-token `AlignmentFailure`, `mode="local"` rejection, lazy `_pairwise_map`
- 1A #10 part 1: `beam_rank` order preservation, leaf `form_id`/`membership_id` provenance,
  optional-unit `AlignmentOverride` in `align_tuple`, `one_reading_per_node` on internal beams
- 1A #17: `pattern_all_present` single-absence preservation & `complementary_candidates` context collision
- 1B #1: deterministic best-first top-M tuple enumeration for polytomies + `retained_tuple_mass`
"""

from __future__ import annotations

import math

import pytest

from cognate_reconstruction.agent.context import AgentContext
from cognate_reconstruction.agent.schemas import GetAlignmentsArgs
from cognate_reconstruction.agent.tools.get_alignments import get_alignments
from cognate_reconstruction.alignment import lingpy_adapter
from cognate_reconstruction.alignment.correspondence_sets import (
    build_correspondence_sets,
    complementary_candidates,
    context_association_pairs,
    is_boundary_only_column,
    one_reading_per_node,
)
from cognate_reconstruction.alignment.lingpy_adapter import LingPyAligner
from cognate_reconstruction.alignment.protocol import AlignmentFailure
from cognate_reconstruction.alignment.units import (
    align_tuple,
    best_first_product_tuples,
    evidence_map,
)
from cognate_reconstruction.schemas.alignment import (
    CorrespondenceDetail,
    CorrespondenceSet,
)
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
    digest,
)
from cognate_reconstruction.schemas.inventory import AlignmentOverride
from cognate_reconstruction.schemas.lexicon import (
    CognateMembership,
    CognateMembershipInterpretation,
    CognateMembershipProvenance,
    CognateMembershipScope,
    LanguageLexicon,
    LexicalForm,
)
from cognate_reconstruction.schemas.traversal import (
    EvidenceKind,
    EvidenceRelation,
    NodeEvidence,
    NodeReconstructionContext,
)
from cognate_reconstruction.traversal.beam import beam_to_lexicon, make_leaf_beam
from cognate_reconstruction.traversal.reconstructor import RuleBasedReconstructor


def _lexicon(
    variety_id: str,
    forms: tuple[LexicalForm, ...],
) -> LanguageLexicon:
    return LanguageLexicon(variety_id=variety_id, name=variety_id, forms=forms)


def _unit_form(
    variety_id: str,
    concept_id: str,
    segments: tuple[str, ...],
    units: tuple[tuple[str, str | None, tuple[int, ...]], ...],
    *,
    form_id: str | None = None,
    beam_rank: int | None = None,
    beam_log_score: float | None = None,
    prior_probability: float | None = None,
) -> LexicalForm:
    fid = form_id or f"{variety_id}:{concept_id}"
    pieces = tuple(
        EvidencePiece(
            unit_id=uid,
            cognate_set_id=cog,
            kind="boundary" if cog is None and uid.startswith("boundary") else ("cognate" if cog else "unknown"),
            segment_indices=indices,
            sources=(
                PieceSource(
                    form_id=fid,
                    membership_id=f"mem:{uid}" if cog else None,
                    cognate_set_id=cog,
                    segment_indices=indices,
                ),
            ),
        )
        for uid, cog, indices in units
    )
    return LexicalForm(
        form_id=fid,
        variety_id=variety_id,
        concept_id=concept_id,
        segments=segments,
        analysis=FormAnalysis(pieces=pieces, claim="source"),
        beam_rank=beam_rank,
        beam_log_score=beam_log_score,
        prior_probability=prior_probability,
    )


def _make_reconstructed_beam(
    node_id: str,
    concepts: dict[str, list[tuple[tuple[str, ...], float, str]]],
) -> NodeBeamState:
    distributions = []
    for concept_id, entries in sorted(concepts.items()):
        max_log = max(score for _, score, _ in entries)
        log_z = max_log + math.log(sum(math.exp(score - max_log) for _, score, _ in entries))
        candidates = []
        for idx, (segments, log_score, cog_id) in enumerate(entries):
            cid = f"{node_id}:{concept_id}:cand{idx}"
            analysis = FormAnalysis(
                claim="approved_assembly",
                pieces=(
                    EvidencePiece(
                        unit_id=f"cog:{cog_id}",
                        cognate_set_id=cog_id,
                        kind="whole",
                        segment_indices=tuple(range(len(segments))),
                        sources=(
                            PieceSource(
                                form_id=cid,
                                cognate_set_id=cog_id,
                                segment_indices=tuple(range(len(segments))),
                            ),
                        ),
                    ),
                ),
            )
            candidates.append(
                ReconstructionCandidate(
                    candidate_id=cid,
                    segments=segments,
                    analysis=analysis,
                    probability=math.exp(log_score - log_z),
                    log_score=log_score,
                    derivations=(
                        CandidateDerivation(
                            derivation_id=f"deriv:{cid}",
                            child_candidate_ids=(),
                            analysis=analysis,
                        ),
                    ),
                )
            )
        distributions.append(
            ConceptCandidateDistribution(
                concept_id=concept_id,
                candidates=tuple(candidates),
            )
        )
    return NodeBeamState(
        node_id=node_id,
        distributions=tuple(distributions),
        beam_width=max(len(d.candidates) for d in distributions),
        source_child_ids=(f"{node_id}_l", f"{node_id}_r"),
    )


# ---------------------------------------------------------------------------
# 1. LingPyAdapter: unknown tokens -> AlignmentFailure, mode="local", lazy _pairwise_map
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("token", ["˩", "?", "Ø", "0", "*"])
def test_lingpy_unknown_tokens_raise_alignment_failure_not_bare_value_error(
    token: str,
) -> None:
    lex_a = _lexicon(
        "A",
        (
            LexicalForm(
                form_id="A:tone",
                variety_id="A",
                concept_id="tone",
                segments=(token,),
                cognate_set_id="cog-tone",
            ),
        ),
    )
    lex_b = _lexicon(
        "B",
        (
            LexicalForm(
                form_id="B:tone",
                variety_id="B",
                concept_id="tone",
                segments=(token, token),
                cognate_set_id="cog-tone",
            ),
        ),
    )
    with pytest.raises(AlignmentFailure) as caught:
        LingPyAligner().align_multiple(
            (lex_a, lex_b),
            correspondence_detail=CorrespondenceDetail.SUMMARY,
        )
    assert "tone" in str(caught.value)
    assert "cog-tone" in str(caught.value)

    # RuleBasedReconstructor._correspondence_maps must degrade cleanly instead of crashing.
    ctx = NodeReconstructionContext(
        parent_node_id="PROTO",
        active_child_ids=("A", "B"),
        available_nodes=(
            NodeEvidence(
                node_id="A",
                kind=EvidenceKind.OBSERVED,
                relation=EvidenceRelation.ACTIVE_CHILD,
                lexicon=lex_a,
            ),
            NodeEvidence(
                node_id="B",
                kind=EvidenceKind.OBSERVED,
                relation=EvidenceRelation.ACTIVE_CHILD,
                lexicon=lex_b,
            ),
        ),
    )
    step = RuleBasedReconstructor().reconstruct(
        "PROTO",
        (make_leaf_beam(lex_a, beam_width=2), make_leaf_beam(lex_b, beam_width=2)),
        evidence_context=ctx,
    )
    assert step.correspondence_maps == ()
    assert step.diagnostics.correspondence_map_failure is not None
    assert "tone" in step.diagnostics.correspondence_map_failure


def test_lingpy_boundary_only_with_include_boundaries_false_raises_alignment_failure() -> None:
    lex_a = _lexicon(
        "A",
        (
            LexicalForm(
                form_id="A:b",
                variety_id="A",
                concept_id="b",
                segments=("+",),
                cognate_set_id="cog-b",
            ),
        ),
    )
    lex_b = _lexicon(
        "B",
        (
            LexicalForm(
                form_id="B:b",
                variety_id="B",
                concept_id="b",
                segments=("p", "a"),
                cognate_set_id="cog-b",
            ),
        ),
    )
    with pytest.raises(AlignmentFailure) as caught:
        LingPyAligner().align_multiple(
            (lex_a, lex_b),
            correspondence_detail=CorrespondenceDetail.SUMMARY,
            include_boundaries=False,
        )
    assert "b" in str(caught.value)


def test_lingpy_rejects_broken_local_mode_and_supports_valid_modes() -> None:
    with pytest.raises(ValueError, match="local"):
        LingPyAligner(mode="local")  # type: ignore[arg-type]

    lex_a = _lexicon(
        "A",
        (LexicalForm(form_id="A:w", variety_id="A", concept_id="w", segments=("p", "a", "k")),),
    )
    lex_b = _lexicon(
        "B",
        (LexicalForm(form_id="B:w", variety_id="B", concept_id="w", segments=("b", "a")),),
    )
    for mode in ("global", "overlap", "dialign"):
        aligner = LingPyAligner(mode=mode)  # type: ignore[arg-type]
        result = aligner.align_multiple(
            (lex_a, lex_b),
            respect_cognate_sets=False,
            correspondence_detail=CorrespondenceDetail.SUMMARY,
        )
        assert len(result.alignments) == 1


def test_lazy_pairwise_map_skipped_on_summary_and_computed_only_when_accessed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_pairwise = lingpy_adapter._pairwise_map
    calls = 0

    def spy_pairwise(*args, **kwargs):
        nonlocal calls
        calls += 1
        return real_pairwise(*args, **kwargs)

    monkeypatch.setattr(lingpy_adapter, "_pairwise_map", spy_pairwise)

    lexicons = tuple(
        _lexicon(
            f"L{i}",
            (
                LexicalForm(
                    form_id=f"L{i}:c1",
                    variety_id=f"L{i}",
                    concept_id="c1",
                    segments=("p", "a"),
                    cognate_set_id="cog1",
                ),
            ),
        )
        for i in range(5)
    )
    aligner = LingPyAligner()

    # SUMMARY call does 0 pairwise computations while reading alignments or dropping pairwise.
    summary_map = aligner.align_multiple(
        lexicons,
        correspondence_detail=CorrespondenceDetail.SUMMARY,
    )
    assert calls == 0
    assert len(summary_map.alignments) == 1
    assert calls == 0

    stripped = summary_map.model_copy(update={"pairwise_correspondences": ()})
    assert stripped.pairwise_correspondences == ()
    assert calls == 0

    # Lazy access computes C(5, 2) = 10 pairs once and caches them.
    pw = summary_map.pairwise_correspondences
    assert len(pw) == 10
    assert calls == 10
    _ = summary_map.pairwise_correspondences
    assert calls == 10

    # FULL call computes C(5, 2) = 10 pairs eagerly.
    calls = 0
    full_map = aligner.align_multiple(
        lexicons,
        correspondence_detail=CorrespondenceDetail.FULL,
    )
    assert calls == 10
    assert len(full_map.pairwise_correspondences) == 10


# ---------------------------------------------------------------------------
# 2. units.py & correspondence_sets.py: beam_rank order, provenance, override, one_reading_per_node
# ---------------------------------------------------------------------------


def test_evidence_map_preserves_beam_rank_order_in_get_alignments_and_unit_sets() -> None:
    # Deliberately pick rank-1 segments ('t', 'a') that sort lexicographically AFTER
    # rank-2 ('b', 'a') and rank-3 ('d', 'a') so make_leaf_beam would scramble them.
    beam_a = _make_reconstructed_beam(
        "N1",
        {
            "water": [
                (("t", "a"), -0.1, "cog1"),
                (("b", "a"), -1.0, "cog1"),
                (("d", "a"), -2.0, "cog1"),
            ]
        },
    )
    beam_b = _make_reconstructed_beam(
        "N2",
        {
            "water": [
                (("t", "a"), -0.1, "cog1"),
            ]
        },
    )
    lex_a = beam_to_lexicon(beam_a)
    lex_b = beam_to_lexicon(beam_b)
    assert [f.beam_rank for f in lex_a.forms] == [1, 2, 3]
    assert [f.segments for f in lex_a.forms] == [("t", "a"), ("b", "a"), ("d", "a")]

    aligner = LingPyAligner()
    reading, _ = evidence_map((lex_a, lex_b), aligner)
    observed_ranks = [
        next(m.beam_rank for m in aln.members if m.variety_id == "N1")
        for aln in reading.alignments
    ]
    assert observed_ranks == [1, 2, 3]

    # get_alignments with candidate_mode="beam" preserves [1, 2, 3] order.
    ctx = AgentContext(node_id="ROOT", child_lexicons=(lex_a, lex_b), aligner=aligner)
    ga_res = get_alignments(
        GetAlignmentsArgs(
            node_ids=("N1", "N2"),
            concept_ids=("water",),
            candidate_mode="beam",
        ),
        ctx,
        "ga-order",
    )
    ga_ranks = [
        next(m.beam_rank for m in aln.members if m.variety_id == "N1")
        for aln in ga_res.alignment_map.alignments
    ]
    assert ga_ranks == [1, 2, 3]

    # _unit_sets records top1_support=1 ONLY on rank-1 ('t', 't'), 0 on rank-2/3.
    inv = build_correspondence_sets(reading, node_ids=("N1", "N2"))
    by_seg = {s.segments: s for s in inv.recurrence_patterns}
    assert by_seg[("t", "t")].top1_support == 1
    assert by_seg[("b", "t")].top1_support == 0
    assert by_seg[("d", "t")].top1_support == 0


def test_evidence_map_preserves_original_leaf_form_id_and_membership_id_provenance() -> None:
    leaf_a = _lexicon(
        "A",
        (
            LexicalForm(
                form_id="cldf:A-water-42",
                variety_id="A",
                concept_id="water",
                segments=("p", "a"),
                cognate_memberships=(
                    CognateMembership(
                        membership_id="mem-A-42",
                        cognate_set_id="cog-water",
                        scope=CognateMembershipScope.WHOLE_FORM,
                        interpretation=CognateMembershipInterpretation.ASSERTED,
                        provenance=CognateMembershipProvenance(
                            source_table="CognateTable",
                            source_row=1,
                            source_cognateset_id="cog-water",
                        ),
                    ),
                ),
            ),
        ),
    )
    leaf_b = _lexicon(
        "B",
        (
            LexicalForm(
                form_id="cldf:B-water-99",
                variety_id="B",
                concept_id="water",
                segments=("f", "a"),
                cognate_memberships=(
                    CognateMembership(
                        membership_id="mem-B-99",
                        cognate_set_id="cog-water",
                        scope=CognateMembershipScope.WHOLE_FORM,
                        interpretation=CognateMembershipInterpretation.ASSERTED,
                        provenance=CognateMembershipProvenance(
                            source_table="CognateTable",
                            source_row=2,
                            source_cognateset_id="cog-water",
                        ),
                    ),
                ),
            ),
        ),
    )
    reading, _ = evidence_map((leaf_a, leaf_b), LingPyAligner())
    assert len(reading.alignments) == 1
    aln = reading.alignments[0]
    members_by_var = {m.variety_id: m for m in aln.members}
    assert members_by_var["A"].form_id == "cldf:A-water-42"
    assert members_by_var["B"].form_id == "cldf:B-water-99"

    col0_sources = {s.form_id: s for s in aln.evidence_columns[0].sources}
    assert "cldf:A-water-42" in col0_sources
    assert "cldf:B-water-99" in col0_sources
    assert col0_sources["cldf:A-water-42"].membership_id == "mem-A-42"
    assert col0_sources["cldf:B-water-99"].membership_id == "mem-B-99"


def test_align_tuple_override_does_not_crash_when_child_beam_optionally_lacks_unit() -> None:
    # Child A and B always have unit "root"; child C has two beam candidates:
    # rank 1 has "root" + "sfx", rank 2 has only "sfx" (lacks "root").
    fa = _unit_form("A", "w", ("p", "a", "k"), (("root", "root", (0, 1)), ("sfx", "sfx", (2,))), form_id="A:1", beam_rank=1)
    fb = _unit_form("B", "w", ("f", "a", "k"), (("root", "root", (0, 1)), ("sfx", "sfx", (2,))), form_id="B:1", beam_rank=1)
    fc_with = _unit_form("C", "w", ("b", "a", "k"), (("root", "root", (0, 1)), ("sfx", "sfx", (2,))), form_id="C:1", beam_rank=1)
    fc_without = _unit_form("C", "w", ("k",), (("sfx", "sfx", (0,)),), form_id="C:2", beam_rank=2)

    override = AlignmentOverride(
        concept_id="w",
        unit_id="root",
        rows=(("p", None, "a"), ("f", None, "a"), ("b", "a", None)),
        analysis_ids=(
            digest(fa.analysis.model_dump(mode="json")),
            digest(fb.analysis.model_dump(mode="json")),
            digest(fc_with.analysis.model_dump(mode="json")),
        ),
        rationale="override for 3-child root tuple",
    )
    aligner = LingPyAligner()

    # Tuple WITH root in C applies the override.
    res_with = align_tuple((fa, fb, fc_with), ("A", "B", "C"), aligner, overrides=(override,))
    rows_with = {m.variety_id: m.aligned_segments for m in res_with.members}
    assert rows_with["A"][:3] == ("p", None, "a")
    assert rows_with["C"][:3] == ("b", "a", None)

    # Tuple WITHOUT root in C must NOT crash with ValueError; aligns A and B normally.
    res_without = align_tuple((fa, fb, fc_without), ("A", "B", "C"), aligner, overrides=(override,))
    rows_without = {m.variety_id: m.aligned_segments for m in res_without.members}
    assert tuple(t for t in rows_without["A"] if t is not None) == ("p", "a", "k")
    assert tuple(t for t in rows_without["C"] if t is not None) == ("k",)

    # Also test unscoped override (empty analysis_ids) on the same optional-unit tuple.
    unscoped = override.model_copy(update={"analysis_ids": ()})
    res_unscoped_without = align_tuple(
        (fa, fb, fc_without), ("A", "B", "C"), aligner, overrides=(unscoped,)
    )
    assert len(res_unscoped_without.members) == 3


def test_one_reading_per_node_preserves_distinct_cognate_units_on_internal_beams() -> None:
    # Build an internal-node beam with 2 distinct cognate units for concept "eye"
    # (cog1 rank 1, cog1 rank 2, cog2 rank 3). beam_to_lexicon sets form.cognate_set_id=None!
    beam = _make_reconstructed_beam(
        "N1",
        {
            "eye": [
                (("m", "a", "t", "a"), -0.1, "cog1"),
                (("m", "a", "d", "a"), -0.5, "cog1"),
                (("k", "a", "n", "o"), -1.0, "cog2"),
            ]
        },
    )
    lex = beam_to_lexicon(beam)
    assert all(f.cognate_set_id is None for f in lex.forms)
    assert len(lex.forms) == 3

    (reduced,) = one_reading_per_node((lex,))
    # Must keep rank-1 of cog1 AND rank-3 of cog2, collapsing only rank-2 duplicate of cog1.
    assert [f.segments for f in reduced.forms] == [
        ("m", "a", "t", "a"),
        ("k", "a", "n", "o"),
    ]


# ---------------------------------------------------------------------------
# 3. Best-first top-M tuple enumeration for polytomies (1B #1)
# ---------------------------------------------------------------------------


def test_best_first_product_tuples_exact_when_under_limit_and_ordered_when_truncated() -> None:
    # 2 children x 3 forms each = 9 tuples.
    forms_a = tuple(
        _unit_form(
            "A",
            "c1",
            (seg, "a"),
            (("root", "cog1", (0, 1)),),
            form_id=f"A:{idx}",
            beam_rank=idx + 1,
            prior_probability=prob,
        )
        for idx, (seg, prob) in enumerate([("p", 0.7), ("b", 0.2), ("m", 0.1)])
    )
    forms_b = tuple(
        _unit_form(
            "B",
            "c1",
            (seg, "a"),
            (("root", "cog1", (0, 1)),),
            form_id=f"B:{idx}",
            beam_rank=idx + 1,
            prior_probability=prob,
        )
        for idx, (seg, prob) in enumerate([("f", 0.6), ("v", 0.3), ("w", 0.1)])
    )

    # Under limit: 100% enumerated, retained_tuple_mass == 1.0, truncated=False.
    full = best_first_product_tuples((forms_a, forms_b), max_tuples=9)
    assert not full.truncated
    assert full.total_tuples == 9
    assert len(full.tuples) == 9
    assert math.isclose(full.retained_tuple_mass, 1.0, rel_tol=1e-12)

    # Truncated to top 4: expected product probabilities in descending order:
    # (0.7*0.6=0.42), (0.7*0.3=0.21), (0.2*0.6=0.12), (0.7*0.1=0.07) -> sum = 0.82
    top4 = best_first_product_tuples((forms_a, forms_b), max_tuples=4)
    assert top4.truncated
    assert top4.total_tuples == 9
    assert [(a.segments[0], b.segments[0]) for a, b in top4.tuples] == [
        ("p", "f"),
        ("p", "v"),
        ("b", "f"),
        ("p", "w"),
    ]
    assert math.isclose(top4.retained_tuple_mass, 0.82, rel_tol=1e-9)

    # Deterministic tie-breaking by (beam_rank, form_id, segments).
    tied_a = tuple(
        _unit_form(
            "A",
            "c1",
            (seg, "a"),
            (("root", "cog1", (0, 1)),),
            form_id=fid,
            beam_rank=rank,
            prior_probability=0.5,
        )
        for seg, fid, rank in [("z", "A:1", 1), ("a", "A:2", 2)]
    )
    tied_b = tuple(
        _unit_form(
            "B",
            "c1",
            (seg, "a"),
            (("root", "cog1", (0, 1)),),
            form_id=fid,
            beam_rank=rank,
            prior_probability=0.5,
        )
        for seg, fid, rank in [("y", "B:1", 1), ("b", "B:2", 2)]
    )
    tied = best_first_product_tuples((tied_a, tied_b), max_tuples=2)
    assert [(a.form_id, b.form_id) for a, b in tied.tuples] == [
        ("A:1", "B:1"),
        ("A:1", "B:2"),
    ]
    assert math.isclose(tied.retained_tuple_mass, 0.5, rel_tol=1e-9)


def test_polytomy_d8_top_k3_and_k31_do_not_crash_and_record_retained_tuple_mass() -> None:
    # d=8 reconstructed children with top_k=3 -> 3^8 = 6,561 > MAX_UNIT_TUPLES (4,096).
    beams_d8 = tuple(
        _make_reconstructed_beam(
            f"C{i}",
            {
                "sun": [
                    (("p", "a"), -0.05, "cog_sun"),
                    (("b", "a"), -1.5, "cog_sun"),
                    (("m", "a"), -3.0, "cog_sun"),
                ]
            },
        )
        for i in range(8)
    )
    lexicons_d8 = tuple(beam_to_lexicon(b) for b in beams_d8)

    diag: dict = {}
    reading, work = evidence_map(
        lexicons_d8,
        LingPyAligner(),
        max_tuples=32,
        survey_child_beam_top_k=3,
        diagnostics=diag,
    )
    assert work.candidate_tuples == 32
    assert len(reading.alignments) == 32
    assert diag["truncated_tuple_concepts"] == ("sun",)
    assert work.truncated_tuple_concepts == ("sun",)
    assert 0.0 < diag["retained_tuple_mass"] < 1.0
    assert math.isclose(work.retained_tuple_mass, diag["retained_tuple_mass"])
    # Rank-1 across all 8 children must be the very first alignment tuple!
    assert all(m.beam_rank == 1 for m in reading.alignments[0].members)

    # k=31 polytomy (walworthpolynesian scale: 2^31 = 2.1B tuples) enumerates top-M rapidly!
    choices_k31 = tuple(
        (
            _unit_form(
                f"P{i}",
                "c1212",
                ("p", "a"),
                (("root", "cog1212", (0, 1)),),
                form_id=f"P{i}:1",
                beam_rank=1,
                prior_probability=0.95,
            ),
            _unit_form(
                f"P{i}",
                "c1212",
                ("b", "a"),
                (("root", "cog1212", (0, 1)),),
                form_id=f"P{i}:2",
                beam_rank=2,
                prior_probability=0.05,
            ),
        )
        for i in range(31)
    )
    enum_k31 = best_first_product_tuples(choices_k31, max_tuples=64)
    assert enum_k31.truncated
    assert enum_k31.total_tuples == 2**31
    assert len(enum_k31.tuples) == 64
    assert 0.0 < enum_k31.retained_tuple_mass <= 1.0
    # Top-1 tuple has all rank-1 forms (mass = 0.95^31 ≈ 0.2039),
    # top-32 tuples cover all 0- and 1-deviation tuples (mass ≈ 0.2039 + 31*0.95^30*0.05 ≈ 0.5366).
    assert all(f.beam_rank == 1 for f in enum_k31.tuples[0])
    assert enum_k31.retained_tuple_mass > 0.5


# ---------------------------------------------------------------------------
# 4. Boundary-only column exclusion in correspondence_sets.py (1A #5 & Branch 2b)
# ---------------------------------------------------------------------------


def test_boundary_only_columns_excluded_in_units_v2_and_opt_in_for_legacy() -> None:
    assert is_boundary_only_column(("+", "+"))
    assert is_boundary_only_column((None, None, None, "+"))
    assert is_boundary_only_column(("-", "+"))
    assert not is_boundary_only_column(("+", "p"))
    assert not is_boundary_only_column((None, None))

    lex_a = _lexicon(
        "A",
        (
            _unit_form(
                "A",
                "w1",
                ("p", "+", "a"),
                (("root", "cog_r", (0,)), ("boundary:r:s:+", None, (1,)), ("sfx", "cog_s", (2,))),
            ),
            _unit_form(
                "A",
                "w2",
                ("k", "-", "i"),
                (("root2", "cog_r2", (0,)), ("boundary:r2:s2:-", None, (1,)), ("sfx2", "cog_s2", (2,))),
            ),
        ),
    )
    lex_b = _lexicon(
        "B",
        (
            _unit_form(
                "B",
                "w1",
                ("f", "+", "a"),
                (("root", "cog_r", (0,)), ("boundary:r:s:+", None, (1,)), ("sfx", "cog_s", (2,))),
            ),
            _unit_form(
                "B",
                "w2",
                ("k", "i"),
                (("root2", "cog_r2", (0,)), ("sfx2", "cog_s2", (1,))),
            ),
        ),
    )
    aligner = LingPyAligner()
    reading, _ = evidence_map((lex_a, lex_b), aligner)

    # Default units-v2: NO boundary-only columns in sets or recurrence_patterns!
    inv_default = build_correspondence_sets(reading, node_ids=("A", "B"))
    assert all(not is_boundary_only_column(s.segments) for s in inv_default.sets)
    assert all(not is_boundary_only_column(p.segments) for p in inv_default.recurrence_patterns)
    assert ("p", "f") in {p.segments for p in inv_default.recurrence_patterns}

    # Explicit opt-in include_boundary_columns=True OR contract_version="legacy" includes them.
    inv_opt_in = build_correspondence_sets(
        reading, node_ids=("A", "B"), include_boundary_columns=True
    )
    assert ("+", "+") in {p.segments for p in inv_opt_in.recurrence_patterns}
    assert ("-", None) in {p.segments for p in inv_opt_in.recurrence_patterns}

    inv_legacy_flag = build_correspondence_sets(
        reading, node_ids=("A", "B"), contract_version="legacy"
    )
    assert ("+", "+") in {p.segments for p in inv_legacy_flag.recurrence_patterns}

    # Legacy alignment map (evidence_revision=None) keeps boundaries by default,
    # and respects explicit include_boundary_columns=False.
    legacy_map = aligner.align_multiple(
        (
            _lexicon("A", (LexicalForm(form_id="A:w", variety_id="A", concept_id="w", segments=("p", "+", "a")),)),
            _lexicon("B", (LexicalForm(form_id="B:w", variety_id="B", concept_id="w", segments=("f", "+", "a")),)),
        ),
        respect_cognate_sets=False,
    )
    assert ("+", "+") in {s.segments for s in build_correspondence_sets(legacy_map).sets}
    assert ("+", "+") not in {
        s.segments
        for s in build_correspondence_sets(legacy_map, include_boundary_columns=False).sets
    }


# ---------------------------------------------------------------------------
# 5. correspondence_sets.py (1A #17): pattern_all_present & complementary_candidates
# ---------------------------------------------------------------------------


def test_context_association_does_not_drop_daughter_globally_on_single_absence() -> None:
    # 3 daughters (A, B, C):
    # Pattern 1: ('k', 'k', 'k') in 10 concepts: A=ka, B=ka, C=ka (C present 10/10, right='a')
    # Pattern 2: ('k', 'k', None) in 9 concepts: A=ka, B=ka, C=o (C present 9/10, deleted k before 'o')
    #            PLUS 1 single concept where C is word-absent: A=ka, B=ka, C=missing!
    # Old `pattern_all_present` dropped C globally from `shared_cols` because of that 1 absent word,
    # blinding the genuine conditioned deletion before C's vowel 'o'!
    forms_a: list[LexicalForm] = []
    forms_b: list[LexicalForm] = []
    forms_c: list[LexicalForm] = []
    for idx in range(10):
        cid = f"keep_{idx}"
        cog = f"cog:keep_{idx}"
        forms_a.append(_unit_form("A", cid, ("k", "a"), ((f"u_{cid}", cog, (0, 1)),)))
        forms_b.append(_unit_form("B", cid, ("k", "a"), ((f"u_{cid}", cog, (0, 1)),)))
        forms_c.append(_unit_form("C", cid, ("k", "a"), ((f"u_{cid}", cog, (0, 1)),)))
    for idx in range(9):
        cid = f"del_{idx}"
        cog = f"cog:del_{idx}"
        forms_a.append(_unit_form("A", cid, ("k", "a"), ((f"u_{cid}", cog, (0, 1)),)))
        forms_b.append(_unit_form("B", cid, ("k", "a"), ((f"u_{cid}", cog, (0, 1)),)))
        forms_c.append(_unit_form("C", cid, ("o",), ((f"u_{cid}", cog, (0,)),)))
    # 1 single C-absent concept sharing ('k', 'k', None)
    forms_a.append(_unit_form("A", "abs_0", ("k", "a"), (("u_abs_0", "cog:abs_0", (0, 1)),)))
    forms_b.append(_unit_form("B", "abs_0", ("k", "a"), (("u_abs_0", "cog:abs_0", (0, 1)),)))

    reading, _ = evidence_map(
        (_lexicon("A", tuple(forms_a)), _lexicon("B", tuple(forms_b)), _lexicon("C", tuple(forms_c))),
        LingPyAligner(),
    )
    inv = build_correspondence_sets(reading, node_ids=("A", "B", "C"))
    pairs, total = context_association_pairs(
        reading,
        inv.recurrence_patterns,
        node_ids=("A", "B", "C"),
        recurrence_sets=inv.recurrence_patterns,
        min_support=2,
    )
    assert total >= 1
    hit = next(
        (
            p
            for p in pairs
            if set(p.segments) == {("k", "k", "k"), ("k", "k", None)}
        ),
        None,
    )
    assert hit is not None, "daughter C must not be dropped globally due to 1 absent occurrence"
    assert hit.token == "o"
    assert hit.side == "right"
    assert "C" in hit.contributing_node_ids

    # Meanwhile, a pure missing-witness artifact (10/10 C='o' in Pattern 1 vs 1/8 C='o' + 7/8 C-absent in Pattern 2)
    # must NOT produce a false positive!
    fp_a: list[LexicalForm] = []
    fp_b: list[LexicalForm] = []
    fp_c: list[LexicalForm] = []
    for idx in range(10):
        cid = f"fp_full_{idx}"
        cog = f"cog:fp_full_{idx}"
        fp_a.append(_unit_form("A", cid, ("k", "a"), ((f"u_{cid}", cog, (0, 1)),)))
        fp_b.append(_unit_form("B", cid, ("k", "a"), ((f"u_{cid}", cog, (0, 1)),)))
        fp_c.append(_unit_form("C", cid, ("k", "o"), ((f"u_{cid}", cog, (0, 1)),)))
    fp_a.append(_unit_form("A", "fp_one", ("k", "a"), (("u_fp_one", "cog:fp_one", (0, 1)),)))
    fp_b.append(_unit_form("B", "fp_one", ("k", "a"), (("u_fp_one", "cog:fp_one", (0, 1)),)))
    fp_c.append(_unit_form("C", "fp_one", ("o",), (("u_fp_one", "cog:fp_one", (0,)),)))
    for idx in range(7):
        cid = f"fp_miss_{idx}"
        cog = f"cog:fp_miss_{idx}"
        fp_a.append(_unit_form("A", cid, ("k", "a"), ((f"u_{cid}", cog, (0, 1)),)))
        fp_b.append(_unit_form("B", cid, ("k", "a"), ((f"u_{cid}", cog, (0, 1)),)))

    fp_reading, _ = evidence_map(
        (_lexicon("A", tuple(fp_a)), _lexicon("B", tuple(fp_b)), _lexicon("C", tuple(fp_c))),
        LingPyAligner(),
    )
    fp_inv = build_correspondence_sets(fp_reading, node_ids=("A", "B", "C"))
    fp_pairs, _ = context_association_pairs(
        fp_reading,
        fp_inv.recurrence_patterns,
        node_ids=("A", "B", "C"),
        recurrence_sets=fp_inv.recurrence_patterns,
        min_support=2,
    )
    assert all(
        set(p.segments) != {("k", "k", "k"), ("k", "k", None)}
        for p in fp_pairs
    )


def test_complementary_candidates_does_not_overwrite_boundary_vs_material_contexts() -> None:
    lex_a = _lexicon(
        "A",
        (_unit_form("A", "w1", ("p", "+", "i"), (("r", "cog_r", (0,)), ("boundary:r:s:+", None, (1,)), ("s", "cog_s", (2,)))),),
    )
    lex_b = _lexicon(
        "B",
        (_unit_form("B", "w1", ("f", "+", "i"), (("r", "cog_r", (0,)), ("boundary:r:s:+", None, (1,)), ("s", "cog_s", (2,)))),),
    )
    reading, _ = evidence_map((lex_a, lex_b), LingPyAligner())

    # Two distinct csp-* patterns sharing identical segments=("+", "+") and scope_id=None,
    # one boundary category and one material category, with completely disjoint contexts.
    pat_boundary = CorrespondenceSet(
        set_id="csp-boundary-plus",
        segments=("+", "+"),
        scope_id=None,
        support=2,
        concept_count=2,
        member_set_ids=("csu-b1",),
        left_context_tokens=("p",),
        right_context_tokens=("i",),
    )
    pat_material = CorrespondenceSet(
        set_id="csp-material-plus",
        segments=("+", "+"),
        scope_id=None,
        support=2,
        concept_count=2,
        member_set_ids=("csu-m1",),
        left_context_tokens=("k",),
        right_context_tokens=("u",),
    )
    candidates, total = complementary_candidates(
        reading,
        (pat_boundary, pat_material),
        node_ids=("A", "B"),
    )
    assert total == 1
    assert candidates[0].set_ids == ("csp-boundary-plus", "csp-material-plus")
    assert candidates[0].left_context_tokens == (("p",), ("k",))
    assert candidates[0].right_context_tokens == (("i",), ("u",))
