"""Stage 2 Wave 2A (Workstream S2-1) regression tests for alignment & boundary unification.

Covers Part 1 audit items 1A #9 pt 2, 1A #10, 1A #11, and 1C #2 (Branches 4a & 4b):
1. Boundary-free LingPy SCA alignment with deterministic boundary re-insertion
2. Boundary-transparent rule & conditioning environments (`RuleEngine` & `alignment/environments.py`)
3. `FormAnalysis` provenance preservation through `RuleBasedReconstructor`
4. Occurrence-indexed reduplication (`cog:<id>`, `cog:<id>#2`, ...) & canonical boundary unit IDs
5. Strict epistemic separation of `whole:unknown` vs `cog:*` and `kind="cognate"`/`"whole"` symmetry
"""

from __future__ import annotations

import pytest

from cognate_reconstruction.alignment.correspondence_sets import (
    build_correspondence_sets,
    context_association_pairs,
)
from cognate_reconstruction.alignment.environments import (
    UNDECIDED,
    WORD_EDGE_TOKEN,
    context_tokens,
    environment_matches,
    observed_readings,
)
from cognate_reconstruction.alignment.lingpy_adapter import LingPyAligner
from cognate_reconstruction.alignment.protocol import AlignmentFailure
from cognate_reconstruction.alignment.units import (
    align_tuple,
    concept_unit_components,
    describe_split_cognate_concepts,
    effective_cognate_set_ids,
    evidence_map,
    source_analyses,
)
from cognate_reconstruction.rules.engine import RuleEngine, remap_form_analysis_for_rule
from cognate_reconstruction.rules.parser import parse_environment, parse_rule
from cognate_reconstruction.schemas.alignment import CorrespondenceDetail
from cognate_reconstruction.schemas.evidence import (
    EvidencePiece,
    FormAnalysis,
    PieceSource,
)
from cognate_reconstruction.schemas.lexicon import (
    CognateMembership,
    CognateMembershipInterpretation,
    CognateMembershipProvenance,
    CognateMembershipScope,
    LanguageLexicon,
    LexicalForm,
)
from cognate_reconstruction.schemas.rules import ApplicationStatus, ReconstructionRule
from cognate_reconstruction.traversal.beam import make_leaf_beam
from cognate_reconstruction.traversal.reconstructor import RuleBasedReconstructor


def _lex(variety_id: str, *forms: LexicalForm) -> LanguageLexicon:
    return LanguageLexicon(variety_id=variety_id, name=variety_id, forms=tuple(forms))


def _form(
    variety_id: str,
    concept_id: str,
    segments: tuple[str, ...],
    *,
    form_id: str | None = None,
    cognate_set_id: str | None = None,
    memberships: tuple[CognateMembership, ...] = (),
    analysis: FormAnalysis | None = None,
) -> LexicalForm:
    return LexicalForm(
        form_id=form_id or f"{variety_id}:{concept_id}",
        variety_id=variety_id,
        concept_id=concept_id,
        segments=segments,
        cognate_set_id=cognate_set_id,
        cognate_memberships=memberships,
        analysis=analysis,
    )


def _slice_membership(
    membership_id: str,
    cognate_set_id: str,
    segment_indices: tuple[int, ...],
    *,
    slice_unit: str = "segment",
) -> CognateMembership:
    return CognateMembership(
        membership_id=membership_id,
        cognate_set_id=cognate_set_id,
        scope=CognateMembershipScope.SEGMENT_SLICE,
        interpretation=CognateMembershipInterpretation.PARTIAL_COGNATE,
        segment_indices=segment_indices,
        slice_unit=slice_unit,  # type: ignore[arg-type]
        provenance=CognateMembershipProvenance(
            source_table="CognateTable",
            source_row=1,
            source_cognateset_id=cognate_set_id,
        ),
    )


# ---------------------------------------------------------------------------
# 1. Boundary-free LingPy SCA alignment (Branch 4a, 1A #9 pt 2, 1C #2)
# ---------------------------------------------------------------------------


def test_lingpy_aligns_segmented_vs_unsegmented_without_block_splitting() -> None:
    lex_a = _lex("A", _form("A", "c1", ("p", "a", "+", "k", "u"), cognate_set_id="1"))
    lex_b = _lex("B", _form("B", "c1", ("p", "a", "k", "u"), cognate_set_id="1"))

    aligner = LingPyAligner()
    raw_map = aligner.align_multiple(
        (lex_a, lex_b),
        include_boundaries=True,
        correspondence_detail=CorrespondenceDetail.SUMMARY,
    )
    assert len(raw_map.alignments) == 1
    rows = {m.variety_id: m.aligned_segments for m in raw_map.alignments[0].members}
    assert rows["A"] == ("p", "a", "+", "k", "u")
    assert rows["B"] == ("p", "a", None, "k", "u")

    # `evidence_map` / `align_tuple` agrees completely with raw `align_multiple`.
    unit_map, _ = evidence_map((lex_a, lex_b), aligner)
    assert len(unit_map.alignments) == 1
    unit_rows = {m.variety_id: m.aligned_segments for m in unit_map.alignments[0].members}
    assert unit_rows == rows


def test_lingpy_aligns_co_positioned_boundaries_into_single_column_across_rows() -> None:
    lex_a = _lex("A", _form("A", "c1", ("p", "a", "+", "k", "u"), cognate_set_id="1"))
    lex_b = _lex("B", _form("B", "c1", ("p", "a", "-", "k", "u"), cognate_set_id="1"))
    lex_c = _lex("C", _form("C", "c1", ("p", "a", "k", "u"), cognate_set_id="1"))

    res = LingPyAligner().align_multiple(
        (lex_a, lex_b, lex_c),
        include_boundaries=True,
        correspondence_detail=CorrespondenceDetail.SUMMARY,
    )
    rows = {m.variety_id: m.aligned_segments for m in res.alignments[0].members}
    assert rows["A"] == ("p", "a", "+", "k", "u")
    assert rows["B"] == ("p", "a", "-", "k", "u")
    assert rows["C"] == ("p", "a", None, "k", "u")

    # Co-positioned boundary right before 'k' aligns into ONE column even with an indel before the seam.
    lex_d = _lex("D", _form("D", "c2", ("p", "a", "+", "k", "u"), cognate_set_id="2"))
    lex_e = _lex("E", _form("E", "c2", ("p", "a", "t", "+", "k", "u"), cognate_set_id="2"))
    res_indel = LingPyAligner().align_multiple(
        (lex_d, lex_e),
        include_boundaries=True,
        correspondence_detail=CorrespondenceDetail.SUMMARY,
    )
    indel_rows = {m.variety_id: m.aligned_segments for m in res_indel.alignments[0].members}
    assert indel_rows["D"] == ("p", "a", None, "+", "k", "u")
    assert indel_rows["E"] == ("p", "a", "t", "+", "k", "u")


def test_lingpy_handles_leading_trailing_and_boundary_only_rows() -> None:
    aligner = LingPyAligner()

    # Leading & trailing boundaries
    res_edges = aligner.align_multiple(
        (
            _lex("A", _form("A", "c1", ("+", "p", "a", "+"), cognate_set_id="1")),
            _lex("B", _form("B", "c1", ("p", "a", "-"), cognate_set_id="1")),
        ),
        include_boundaries=True,
        correspondence_detail=CorrespondenceDetail.SUMMARY,
    )
    edge_rows = {m.variety_id: m.aligned_segments for m in res_edges.alignments[0].members}
    assert edge_rows["A"] == ("+", "p", "a", "+")
    assert edge_rows["B"] == (None, "p", "a", "-")

    # Boundary-only forms (as passed by `align_tuple` for a canonical boundary unit)
    res_bonly = aligner.align_multiple(
        (
            _lex("A", _form("A", "b", ("+",))),
            _lex("B", _form("B", "b", ("-",))),
        ),
        respect_cognate_sets=False,
        include_boundaries=True,
        correspondence_detail=CorrespondenceDetail.SUMMARY,
    )
    bonly_rows = {m.variety_id: m.aligned_segments for m in res_bonly.alignments[0].members}
    assert bonly_rows["A"] == ("+",)
    assert bonly_rows["B"] == ("-",)

    # Boundary-only with include_boundaries=False still raises AlignmentFailure
    with pytest.raises(AlignmentFailure):
        aligner.align_multiple(
            (
                _lex("A", _form("A", "b", ("+",), cognate_set_id="1")),
                _lex("B", _form("B", "b", ("p", "a"), cognate_set_id="1")),
            ),
            include_boundaries=False,
            correspondence_detail=CorrespondenceDetail.SUMMARY,
        )


def test_lingpy_whole_string_burmic_style_compounds_preserve_all_segments() -> None:
    # Legacy whole-string alignment on Burmic-style compounds mixing '+' and '-' and tones.
    lex_a = _lex("A", _form("A", "eye", ("m", "j", "a", "k", "+", "t", "s", "i", "³¹")))
    lex_b = _lex("B", _form("B", "eye", ("m", "j", "a", "ʔ", "-", "t", "s", "i", "³¹")))
    lex_c = _lex("C", _form("C", "eye", ("m", "j", "a", "k", "t", "s", "i", "³¹")))

    res = LingPyAligner().align_multiple(
        (lex_a, lex_b, lex_c),
        respect_cognate_sets=False,
        include_boundaries=True,
        correspondence_detail=CorrespondenceDetail.SUMMARY,
    )
    rows = {m.variety_id: m.aligned_segments for m in res.alignments[0].members}
    assert tuple(t for t in rows["A"] if t is not None) == lex_a.forms[0].segments
    assert tuple(t for t in rows["B"] if t is not None) == lex_b.forms[0].segments
    assert tuple(t for t in rows["C"] if t is not None) == lex_c.forms[0].segments
    # Phonetic columns align cleanly across all 3 rows, with '+'/'-'/None in one seam column.
    assert rows["A"] == ("m", "j", "a", "k", "+", "t", "s", "i", "³¹")
    assert rows["B"] == ("m", "j", "a", "ʔ", "-", "t", "s", "i", "³¹")
    assert rows["C"] == ("m", "j", "a", "k", None, "t", "s", "i", "³¹")


# ---------------------------------------------------------------------------
# 2. Boundary-transparent rule & conditioning environments (Branch 4a, 1C #2)
# ---------------------------------------------------------------------------


def test_rule_engine_boundary_transparent_vs_explicit_boundary_contexts() -> None:
    engine = RuleEngine()

    # Default boundary-transparent left context: `k > tʃ / a _` matches across `+` and `-`.
    r_left = parse_rule("k > tʃ / a _")
    rep_left = engine.apply_rule(
        r_left,
        (
            _form("A", "c1", ("a", "+", "k", "i"), form_id="plus"),
            _form("A", "c2", ("a", "-", "k", "i"), form_id="minus"),
            _form("A", "c3", ("a", "k", "i"), form_id="bare"),
            _form("A", "c4", ("o", "+", "k", "i"), form_id="wrong_v"),
        ),
    )
    by_id = {r.form_id: r for r in rep_left.results}
    assert by_id["plus"].output_segments == ("a", "+", "tʃ", "i")
    assert by_id["minus"].output_segments == ("a", "-", "tʃ", "i")
    assert by_id["bare"].output_segments == ("a", "tʃ", "i")
    assert by_id["wrong_v"].status is ApplicationStatus.CONTEXT_MISMATCH

    # Explicit boundary slot: `k > tʃ / a + _` matches `('a', '+', 'k', 'i')` only.
    r_explicit_left = parse_rule("k > tʃ / a + _")
    rep_exp = engine.apply_rule(
        r_explicit_left,
        (
            _form("A", "c1", ("a", "+", "k", "i"), form_id="plus"),
            _form("A", "c2", ("a", "k", "i"), form_id="bare"),
            _form("A", "c3", ("a", "-", "k", "i"), form_id="minus"),
        ),
    )
    by_id = {r.form_id: r for r in rep_exp.results}
    assert by_id["plus"].status is ApplicationStatus.APPLIED
    assert by_id["plus"].output_segments == ("a", "+", "tʃ", "i")
    assert by_id["bare"].status is ApplicationStatus.CONTEXT_MISMATCH
    assert by_id["minus"].status is ApplicationStatus.CONTEXT_MISMATCH

    # Explicit morpheme-final boundary: `k > ʔ / _ +`
    r_morph_final = parse_rule("k > ʔ / _ +")
    rep_mf = engine.apply_rule(
        r_morph_final,
        (
            _form("A", "c1", ("a", "k", "+", "i"), form_id="before_plus"),
            _form("A", "c2", ("a", "k", "i"), form_id="medial"),
            _form("A", "c3", ("a", "k"), form_id="word_final"),
        ),
    )
    by_id = {r.form_id: r for r in rep_mf.results}
    assert by_id["before_plus"].output_segments == ("a", "ʔ", "+", "i")
    assert by_id["medial"].status is ApplicationStatus.CONTEXT_MISMATCH
    assert by_id["word_final"].status is ApplicationStatus.CONTEXT_MISMATCH

    # Transparent right context across `+`: `k > tʃ / _ i`
    r_right = parse_rule("k > tʃ / _ i")
    rep_right = engine.apply_rule(
        r_right,
        (_form("A", "c1", ("a", "k", "+", "i"), form_id="across_plus"),),
    )
    assert rep_right.results[0].output_segments == ("a", "tʃ", "+", "i")

    # Word-anchored `# a _` and `_ a #` anchor cleanly across leading/intervening/trailing boundaries.
    r_init = parse_rule("k > tʃ / # a _")
    rep_init = engine.apply_rule(
        r_init,
        (
            _form("A", "c1", ("a", "+", "k", "i"), form_id="init_across_plus"),
            _form("A", "c2", ("+", "a", "+", "k", "i"), form_id="leading_plus"),
            _form("A", "c3", ("x", "a", "+", "k", "i"), form_id="non_init"),
        ),
    )
    by_id = {r.form_id: r for r in rep_init.results}
    assert by_id["init_across_plus"].status is ApplicationStatus.APPLIED
    assert by_id["leading_plus"].status is ApplicationStatus.APPLIED
    assert by_id["non_init"].status is ApplicationStatus.CONTEXT_MISMATCH

    r_final = parse_rule("k > ʔ / _ a #")
    rep_final = engine.apply_rule(
        r_final,
        (
            _form("A", "c1", ("p", "k", "+", "a"), form_id="final_across_plus"),
            _form("A", "c2", ("p", "k", "-", "a", "+"), form_id="trailing_plus"),
            _form("A", "c3", ("p", "k", "+", "a", "x"), form_id="non_final"),
        ),
    )
    by_id = {r.form_id: r for r in rep_final.results}
    assert by_id["final_across_plus"].status is ApplicationStatus.APPLIED
    assert by_id["trailing_plus"].status is ApplicationStatus.APPLIED
    assert by_id["non_final"].status is ApplicationStatus.CONTEXT_MISMATCH


def test_alignment_environments_and_context_tokens_are_boundary_transparent() -> None:
    readings_plus = observed_readings((("a", "+", "k", "-", "i"), ("a", "+", "tʃ", "-", "i")))
    readings_bare = observed_readings((("a", "k", "i"), ("a", "tʃ", "i")))

    # Transparent `a _` and `_ i` match across `+`/`-` columns.
    assert environment_matches(parse_environment("a _"), readings_plus, 2) is True
    assert environment_matches(parse_environment("_ i"), readings_plus, 2) is True
    assert environment_matches(parse_environment("# a _ i #"), readings_plus, 2) is True

    # Explicit `a + _` matches only when `+` is present.
    assert environment_matches(parse_environment("a + _"), readings_plus, 2) is True
    assert environment_matches(parse_environment("a + _"), readings_bare, 1) is False

    # Explicit `_ -` matches before `-` column, not before `+` or bare `i`.
    assert environment_matches(parse_environment("_ -"), readings_plus, 2) is True
    assert environment_matches(parse_environment("_ +"), readings_plus, 2) is False
    assert environment_matches(parse_environment("_ -"), readings_bare, 1) is False

    # Leading/trailing boundary columns still satisfy `# a _` and `_ #`.
    edge_readings = observed_readings((("+", "a", "+", "k", "-"),))
    assert environment_matches(parse_environment("# a _ #"), edge_readings, 3) is True
    assert environment_matches(parse_environment("# _"), observed_readings((("+", "k"),)), 1) is True

    # Undecided (`None`) vs definitive `False` with boundary columns.
    assert (
        environment_matches(
            parse_environment("# a _"),
            (None, frozenset({"a"}), frozenset({"+"}), frozenset({"k"})),
            3,
        )
        == UNDECIDED
    )
    assert (
        environment_matches(
            parse_environment("# a _"),
            (None, frozenset({"o"}), frozenset({"+"}), frozenset({"k"})),
            3,
        )
        is False
    )

    # `context_tokens` steps across boundary-only columns to collect phonetic neighbors.
    left, right = context_tokens(readings_plus, 2)
    assert left == frozenset({"a"})
    assert right == frozenset({"i"})

    edge_left, edge_right = context_tokens(observed_readings((("+", "k", "-"),)), 1)
    assert edge_left == frozenset({WORD_EDGE_TOKEN})
    assert edge_right == frozenset({WORD_EDGE_TOKEN})


def test_context_association_pairs_sees_phonetic_neighbors_across_boundaries() -> None:
    # 6 concepts with `k:tʃ` followed by `+ i`, 6 concepts with `k:k` followed by `+ a`.
    forms_a: list[LexicalForm] = []
    forms_b: list[LexicalForm] = []
    for idx in range(6):
        cid_i = f"pal_{idx}"
        forms_a.append(
            _form(
                "A",
                cid_i,
                ("k", "+", "i"),
                memberships=(
                    _slice_membership(f"ma:{cid_i}:1", f"stem_{idx}", (0,)),
                    _slice_membership(f"ma:{cid_i}:2", f"sfx_i_{idx}", (2,)),
                ),
            )
        )
        forms_b.append(
            _form(
                "B",
                cid_i,
                ("tʃ", "+", "i"),
                memberships=(
                    _slice_membership(f"mb:{cid_i}:1", f"stem_{idx}", (0,)),
                    _slice_membership(f"mb:{cid_i}:2", f"sfx_i_{idx}", (2,)),
                ),
            )
        )
        cid_a = f"plain_{idx}"
        forms_a.append(
            _form(
                "A",
                cid_a,
                ("k", "-", "a"),
                memberships=(
                    _slice_membership(f"ma:{cid_a}:1", f"pstem_{idx}", (0,)),
                    _slice_membership(f"ma:{cid_a}:2", f"sfx_a_{idx}", (2,)),
                ),
            )
        )
        forms_b.append(
            _form(
                "B",
                cid_a,
                ("k", "+", "a"),
                memberships=(
                    _slice_membership(f"mb:{cid_a}:1", f"pstem_{idx}", (0,)),
                    _slice_membership(f"mb:{cid_a}:2", f"sfx_a_{idx}", (2,)),
                ),
            )
        )

    reading, _ = evidence_map(
        (_lex("A", *forms_a), _lex("B", *forms_b)),
        LingPyAligner(),
    )
    inv = build_correspondence_sets(reading, node_ids=("A", "B"))
    pairs, total = context_association_pairs(
        reading,
        inv.recurrence_patterns,
        node_ids=("A", "B"),
        recurrence_sets=inv.recurrence_patterns,
        min_support=2,
    )
    assert total >= 1
    assert any(
        set(p.segments) == {("k", "tʃ"), ("k", "k")}
        and p.side == "right"
        and p.token in {"i", "a"}
        for p in pairs
    )


# ---------------------------------------------------------------------------
# 3. Preserve `FormAnalysis` provenance through `RuleBasedReconstructor` (1C #2)
# ---------------------------------------------------------------------------


def test_rule_based_reconstructor_preserves_form_analysis_across_sub_del_ins() -> None:
    # Multi-piece form: [cog:pref (0,1) 'p a', boundary (2,) '+', cog:stem (3,4,5) 'k e t']
    def _compound_form(variety: str, segments: tuple[str, ...]) -> LexicalForm:
        fid = f"{variety}:w1"
        pieces = (
            EvidencePiece(
                unit_id="cog:pref",
                cognate_set_id="pref",
                kind="cognate",
                segment_indices=(0, 1),
                sources=(PieceSource(form_id=fid, cognate_set_id="pref", segment_indices=(0, 1)),),
                column_ids=("col-pref-0", "col-pref-1"),
            ),
            EvidencePiece(
                unit_id="boundary:cog:pref:cog:stem",
                cognate_set_id=None,
                kind="boundary",
                segment_indices=(2,),
                sources=(PieceSource(form_id=fid, cognate_set_id=None, segment_indices=(2,)),),
            ),
            EvidencePiece(
                unit_id="cog:stem",
                cognate_set_id="stem",
                kind="cognate",
                segment_indices=(3, 4, 5),
                sources=(PieceSource(form_id=fid, cognate_set_id="stem", segment_indices=(3, 4, 5)),),
                column_ids=("col-stem-0",),
            ),
        )
        return _form(
            variety,
            "w1",
            segments,
            form_id=fid,
            analysis=FormAnalysis(claim="source", pieces=pieces),
        )

    lex_a = _lex("A", _compound_form("A", ("p", "a", "+", "k", "e", "t")))
    # Daughter B already has the parent form ('f', '+', 'k', 'i', 'e', 't') with matching pieces
    b_pieces = (
        EvidencePiece(
            unit_id="cog:pref",
            cognate_set_id="pref",
            kind="cognate",
            segment_indices=(0,),
            sources=(PieceSource(form_id="B:w1", cognate_set_id="pref", segment_indices=(0,)),),
        ),
        EvidencePiece(
            unit_id="boundary:cog:pref:cog:stem",
            cognate_set_id=None,
            kind="boundary",
            segment_indices=(1,),
            sources=(PieceSource(form_id="B:w1", cognate_set_id=None, segment_indices=(1,)),),
        ),
        EvidencePiece(
            unit_id="cog:stem",
            cognate_set_id="stem",
            kind="cognate",
            segment_indices=(2, 3, 4, 5),
            sources=(PieceSource(form_id="B:w1", cognate_set_id="stem", segment_indices=(2, 3, 4, 5)),),
        ),
    )
    lex_b = _lex(
        "B",
        _form(
            "B",
            "w1",
            ("f", "+", "k", "i", "e", "t"),
            form_id="B:w1",
            analysis=FormAnalysis(claim="source", pieces=b_pieces),
        ),
    )

    rules = (
        ReconstructionRule(rule=parse_rule("p > f", rule_id="r_sub"), source_child_ids=("A",), confidence=0.95),
        ReconstructionRule(rule=parse_rule("a > Ø", rule_id="r_del"), source_child_ids=("A",), confidence=0.95),
        ReconstructionRule(rule=parse_rule("e > i e", rule_id="r_ins"), source_child_ids=("A",), confidence=0.95),
    )
    step = RuleBasedReconstructor(beam_width=5).reconstruct(
        "PROTO",
        (make_leaf_beam(lex_a, beam_width=5), make_leaf_beam(lex_b, beam_width=5)),
        rules=rules,
    )
    dist = step.output_beam.distributions[0]
    assert len(dist.candidates) == 1
    cand = dist.candidates[0]
    assert cand.segments == ("f", "+", "k", "i", "e", "t")
    assert cand.analysis is not None
    assert cand.analysis.claim == "source"
    assert [(p.unit_id, p.cognate_set_id, p.segment_indices) for p in cand.analysis.pieces] == [
        ("cog:pref", "pref", (0,)),
        ("boundary:cog:pref:cog:stem", None, (1,)),
        ("cog:stem", "stem", (2, 3, 4, 5)),
    ]
    # Merged provenance retains both A and B sources plus A's column_ids.
    assert {s.form_id for s in cand.analysis.pieces[0].sources} == {"A:w1", "B:w1"}
    assert cand.analysis.pieces[0].column_ids == ("col-pref-0", "col-pref-1")


def test_rule_based_reconstructor_drops_to_whole_unknown_on_cross_piece_or_emptied_piece() -> None:
    # Two adjacent pieces with no boundary: [cog:pref (0,1) 'p a', cog:stem (2,3) 'k u']
    pieces = (
        EvidencePiece(
            unit_id="cog:pref",
            cognate_set_id="pref",
            kind="cognate",
            segment_indices=(0, 1),
            sources=(PieceSource(form_id="A:w1", cognate_set_id="pref", segment_indices=(0, 1)),),
            column_ids=("col-0",),
        ),
        EvidencePiece(
            unit_id="cog:stem",
            cognate_set_id="stem",
            kind="cognate",
            segment_indices=(2, 3),
            sources=(PieceSource(form_id="A:w1", cognate_set_id="stem", segment_indices=(2, 3)),),
            column_ids=("col-1",),
        ),
    )
    analysis = FormAnalysis(claim="source", pieces=pieces)
    lex_a = _lex("A", _form("A", "w1", ("p", "a", "k", "u"), form_id="A:w1", analysis=analysis))
    lex_b = _lex("B", _form("B", "w1", ("p", "x", "u"), form_id="B:w1"))

    # Case 1: multi-token rule `a k > x` spans cog:pref and cog:stem -> ambiguous -> whole:unknown.
    step_cross = RuleBasedReconstructor(beam_width=5).reconstruct(
        "PROTO",
        (make_leaf_beam(lex_a, beam_width=5), make_leaf_beam(lex_b, beam_width=5)),
        rules=(
            ReconstructionRule(
                rule=parse_rule("a k > x", rule_id="r_cross"),
                source_child_ids=("A",),
                confidence=0.9,
            ),
        ),
    )
    cand_cross = next(
        c for c in step_cross.output_beam.distributions[0].candidates if c.segments == ("p", "x", "u")
    )
    assert cand_cross.analysis is not None
    assert cand_cross.analysis.claim == "unresolved_rules"
    assert [p.unit_id for p in cand_cross.analysis.pieces] == ["whole:unknown"]
    assert cand_cross.analysis.pieces[0].segment_indices == (0, 1, 2)
    assert {s.cognate_set_id for s in cand_cross.analysis.pieces[0].sources} >= {"pref", "stem"}

    # Case 2: deletion `p a > Ø` empties cog:pref cleanly -> drops to whole:unknown.
    step_empty_piece = RuleBasedReconstructor(beam_width=5).reconstruct(
        "PROTO",
        (make_leaf_beam(lex_a, beam_width=5), _lex_beam_b := make_leaf_beam(
            _lex("B", _form("B", "w1", ("k", "u"), form_id="B:w1")), beam_width=5
        )),
        rules=(
            ReconstructionRule(
                rule=parse_rule("p a > Ø", rule_id="r_drop_pref"),
                source_child_ids=("A",),
                confidence=0.9,
            ),
        ),
    )
    cand_empty = next(
        c for c in step_empty_piece.output_beam.distributions[0].candidates if c.segments == ("k", "u")
    )
    assert cand_empty.analysis is not None
    assert cand_empty.analysis.claim == "unresolved_rules"
    assert [p.unit_id for p in cand_empty.analysis.pieces] == ["whole:unknown"]
    assert cand_empty.analysis.pieces[0].segment_indices == (0, 1)

    # Direct helper check for `remap_form_analysis_for_rule`
    rule_cross = parse_rule("a k > x")
    rep = RuleEngine().apply_rule(rule_cross, (lex_a.forms[0],))
    assert remap_form_analysis_for_rule(analysis, rule_cross, rep.results[0]) is None


# ---------------------------------------------------------------------------
# 4. Occurrence-indexed reduplication & canonical boundary unit IDs (Branch 4b)
# ---------------------------------------------------------------------------


def test_source_analyses_boundary_spanning_segment_slice_stays_single_piece() -> None:
    # Subcase A: full-span SEGMENT_SLICE explicitly containing '+'
    f_full = _form(
        "A",
        "c1",
        ("p", "a", "+", "k", "u"),
        memberships=(_slice_membership("m1", "cog1", (0, 1, 2, 3, 4)),),
    )
    (ana_full,) = source_analyses(f_full)
    assert len(ana_full.pieces) == 1
    assert ana_full.pieces[0].unit_id == "cog:cog1"
    assert ana_full.pieces[0].cognate_set_id == "cog1"
    assert ana_full.pieces[0].segment_indices == (0, 1, 2, 3, 4)

    # Subcase B: morpheme-unit slice spanning two morphemes (omits '+' index 2) inside a longer word
    f_morph = _form(
        "A",
        "c2",
        ("p", "a", "+", "k", "u", "-", "t", "i"),
        memberships=(
            _slice_membership("m1", "cog1", (0, 1, 3, 4), slice_unit="morpheme"),
            _slice_membership("m2", "cog2", (6, 7), slice_unit="morpheme"),
        ),
    )
    (ana_morph,) = source_analyses(f_morph)
    assert [(p.unit_id, p.cognate_set_id, p.kind, p.segment_indices) for p in ana_morph.pieces] == [
        ("cog:cog1", "cog1", "cognate", (0, 1, 2, 3, 4)),
        ("boundary:cog:cog1:cog:cog2", None, "boundary", (5,)),
        ("cog:cog2", "cog2", "cognate", (6, 7)),
    ]


def test_source_analyses_occurrence_indexed_reduplication_and_canonical_boundaries() -> None:
    # Double reduplication `sa+sa` vs `sa-sa` across daughters
    f_a = _form(
        "A",
        "sand",
        ("s", "a", "+", "s", "a"),
        memberships=(
            _slice_membership("ma1", "42", (0, 1), slice_unit="morpheme"),
            _slice_membership("ma2", "42", (3, 4), slice_unit="morpheme"),
        ),
    )
    f_b = _form(
        "B",
        "sand",
        ("s", "a", "-", "s", "a"),
        memberships=(
            _slice_membership("mb1", "42", (0, 1), slice_unit="morpheme"),
            _slice_membership("mb2", "42", (3, 4), slice_unit="morpheme"),
        ),
    )
    (ana_a,) = source_analyses(f_a)
    (ana_b,) = source_analyses(f_b)
    assert [(p.unit_id, p.cognate_set_id, p.kind, p.segment_indices) for p in ana_a.pieces] == [
        ("cog:42", "42", "cognate", (0, 1)),
        ("boundary:cog:42:cog:42#2", None, "boundary", (2,)),
        ("cog:42#2", "42", "cognate", (3, 4)),
    ]
    # Surface `+` vs `-` produce the exact same canonical boundary unit_id!
    assert [p.unit_id for p in ana_a.pieces] == [p.unit_id for p in ana_b.pieces]
    assert effective_cognate_set_ids(f_a.model_copy(update={"analysis": ana_a})) == ("42",)

    # Align across daughters via `evidence_map`: all 3 units align cleanly, including `('+', '-')`!
    reading, _ = evidence_map((_lex("A", f_a), _lex("B", f_b)), LingPyAligner())
    assert len(reading.alignments) == 1
    aln = reading.alignments[0]
    assert [col.unit_id for col in aln.evidence_columns] == [
        "cog:42",
        "cog:42",
        "boundary:cog:42:cog:42#2",
        "cog:42#2",
        "cog:42#2",
    ]
    assert [col.etymon_id for col in aln.evidence_columns] == ["42", "42", None, "42", "42"]
    rows = {m.variety_id: m.aligned_segments for m in aln.members}
    assert rows["A"] == ("s", "a", "+", "s", "a")
    assert rows["B"] == ("s", "a", "-", "s", "a")

    # Triple reduplication `sa+sa+sa` yields distinct occurrence IDs and distinct canonical boundaries!
    f_triple = _form(
        "A",
        "triple",
        ("s", "a", "+", "s", "a", "+", "s", "a"),
        memberships=(
            _slice_membership("m1", "42", (0, 1), slice_unit="morpheme"),
            _slice_membership("m2", "42", (3, 4), slice_unit="morpheme"),
            _slice_membership("m3", "42", (6, 7), slice_unit="morpheme"),
        ),
    )
    (ana_triple,) = source_analyses(f_triple)
    assert [p.unit_id for p in ana_triple.pieces] == [
        "cog:42",
        "boundary:cog:42:cog:42#2",
        "cog:42#2",
        "boundary:cog:42#2:cog:42#3",
        "cog:42#3",
    ]
    assert [p.cognate_set_id for p in ana_triple.pieces] == ["42", None, "42", None, "42"]


def test_canonical_boundary_unit_ids_align_plus_and_minus_between_distinct_morphemes() -> None:
    f_a = _form(
        "A",
        "eye",
        ("p", "a", "+", "k", "u"),
        memberships=(
            _slice_membership("ma1", "root", (0, 1), slice_unit="morpheme"),
            _slice_membership("ma2", "sfx", (3, 4), slice_unit="morpheme"),
        ),
    )
    f_b = _form(
        "B",
        "eye",
        ("f", "a", "-", "k", "u"),
        memberships=(
            _slice_membership("mb1", "root", (0, 1), slice_unit="morpheme"),
            _slice_membership("mb2", "sfx", (3, 4), slice_unit="morpheme"),
        ),
    )
    (ana_a,) = source_analyses(f_a)
    (ana_b,) = source_analyses(f_b)
    assert ana_a.pieces[1].unit_id == "boundary:cog:root:cog:sfx"
    assert ana_b.pieces[1].unit_id == "boundary:cog:root:cog:sfx"

    reading, _ = evidence_map((_lex("A", f_a), _lex("B", f_b)), LingPyAligner())
    assert len(reading.alignments) == 1
    rows = {m.variety_id: m.aligned_segments for m in reading.alignments[0].members}
    assert rows["A"] == ("p", "a", "+", "k", "u")
    assert rows["B"] == ("f", "a", "-", "k", "u")


# ---------------------------------------------------------------------------
# 5. Strict epistemic separation of `whole:unknown` vs `cog:*` (Branch 4b)
# ---------------------------------------------------------------------------


def test_strict_epistemic_separation_whole_unknown_never_auto_merges_with_cog() -> None:
    f_a = _form("A", "c1", ("p", "a"), cognate_set_id="1")
    f_b = _form("B", "c1", ("b", "a"), cognate_set_id=None)

    # 2-child concept with cog:1 vs whole:unknown -> 2 disjoint components!
    comps = concept_unit_components(
        {"A": (f_a,), "B": (f_b,)},
        ("A", "B"),
        get_analysis=lambda f: source_analyses(f)[0],
    )
    assert len(comps) == 2
    assert [c.unit_ids for c in comps] == [frozenset({"cog:1"}), frozenset({"whole:unknown"})]
    assert [c.attesting_child_ids for c in comps] == [("A",), ("B",)]

    # `evidence_map` does NOT falsely align cog:1 with whole:unknown; split is surfaced explicitly.
    lex_a = _lex("A", f_a)
    lex_b = _lex("B", f_b)
    reading, _ = evidence_map((lex_a, lex_b), LingPyAligner())
    assert reading.alignments == ()
    splits, total_splits = describe_split_cognate_concepts((lex_a, lex_b), ("A", "B"))
    assert total_splits == 1
    assert splits[0].concept_id == "c1"

    # 3-child concept with A=cog:1, B=cog:1, C=whole:unknown -> A & B align under `cog:1`
    # WITHOUT erasing `cog:1` to `whole:unknown`!
    f_b_cog = _form("B", "c1", ("f", "a"), cognate_set_id="1")
    f_c_unk = _form("C", "c1", ("k", "o"), cognate_set_id=None)
    reading3, _ = evidence_map(
        (_lex("A", f_a), _lex("B", f_b_cog), _lex("C", f_c_unk)),
        LingPyAligner(),
    )
    assert len(reading3.alignments) == 1
    aln3 = reading3.alignments[0]
    assert all(col.unit_id == "cog:1" for col in aln3.evidence_columns)
    assert all(col.etymon_id == "1" for col in aln3.evidence_columns)
    c_member = next(m for m in aln3.members if m.variety_id == "C")
    assert c_member.form_id == "missing:C"
    assert c_member.aligned_segments == (None, None)

    # Direct `align_tuple` on (cog:1, whole:unknown) NEVER overwrites `cog:1` to `whole:unknown`!
    direct_a = f_a.model_copy(update={"analysis": source_analyses(f_a)[0]})
    direct_b = f_b.model_copy(update={"analysis": source_analyses(f_b)[0]})
    direct_aln = align_tuple((direct_a, direct_b), ("A", "B"), LingPyAligner())
    assert {col.unit_id for col in direct_aln.evidence_columns} == {"cog:1", "whole:unknown"}
    assert [col.etymon_id for col in direct_aln.evidence_columns if col.unit_id == "cog:1"] == ["1", "1"]
    assert [col.etymon_id for col in direct_aln.evidence_columns if col.unit_id == "whole:unknown"] == [None, None]

    # All-`whole:unknown` still groups into 1 component and aligns normally.
    f_a_unk = _form("A", "c1", ("p", "a"), cognate_set_id=None)
    reading_unk, _ = evidence_map((_lex("A", f_a_unk), _lex("B", f_b)), LingPyAligner())
    assert len(reading_unk.alignments) == 1
    assert all(col.unit_id == "whole:unknown" for col in reading_unk.alignments[0].evidence_columns)


def test_single_piece_kind_cognate_is_symmetric_with_kind_whole() -> None:
    f_whole = _form(
        "A",
        "c1",
        ("p", "a"),
        analysis=FormAnalysis(
            claim="source",
            pieces=(
                EvidencePiece(
                    unit_id="cog:1",
                    cognate_set_id="1",
                    kind="whole",
                    segment_indices=(0, 1),
                ),
            ),
        ),
    )
    f_cognate = _form(
        "B",
        "c1",
        ("f", "a"),
        analysis=FormAnalysis(
            claim="source",
            pieces=(
                EvidencePiece(
                    unit_id="cog:1",
                    cognate_set_id="1",
                    kind="cognate",
                    segment_indices=(0, 1),
                ),
            ),
        ),
    )
    f_unknown = _form("C", "c1", ("k", "o"), cognate_set_id=None)

    # Single-piece kind="cognate" + kind="whole" with same cog:1 -> 1 aligned component!
    comps_same = concept_unit_components(
        {"A": (f_whole,), "B": (f_cognate,)},
        ("A", "B"),
        get_analysis=lambda f: source_analyses(f)[0],
    )
    assert len(comps_same) == 1
    assert comps_same[0].unit_ids == frozenset({"cog:1"})

    reading_same, _ = evidence_map((_lex("A", f_whole), _lex("B", f_cognate)), LingPyAligner())
    assert len(reading_same.alignments) == 1
    assert all(col.unit_id == "cog:1" for col in reading_same.alignments[0].evidence_columns)

    # Single-piece kind="cognate" vs whole:unknown behaves identically to kind="whole" vs whole:unknown (2 components).
    comps_cog_unk = concept_unit_components(
        {"B": (f_cognate,), "C": (f_unknown,)},
        ("B", "C"),
        get_analysis=lambda f: source_analyses(f)[0],
    )
    comps_whole_unk = concept_unit_components(
        {"A": (f_whole,), "C": (f_unknown,)},
        ("A", "C"),
        get_analysis=lambda f: source_analyses(f)[0],
    )
    assert [c.unit_ids for c in comps_cog_unk] == [frozenset({"cog:1"}), frozenset({"whole:unknown"})]
    assert [c.unit_ids for c in comps_whole_unk] == [frozenset({"cog:1"}), frozenset({"whole:unknown"})]
