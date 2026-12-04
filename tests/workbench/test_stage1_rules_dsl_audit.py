"""Stage 1 Wave 1A tests for Part 1 audit items #11 and #6 (rules DSL, engine, contrast, environments)."""

from __future__ import annotations

import pytest

from cognate_reconstruction.alignment.environments import (
    UNDECIDED,
    environment_matches,
    observed_readings,
)
from cognate_reconstruction.rules import (
    ContrastReduction,
    RuleEngine,
    cascade_contrast_reductions,
    parse_rule,
    rule_contrast_reduction,
)
from cognate_reconstruction.rules.parser import _find_focus_positions, parse_environment
from cognate_reconstruction.schemas.evidence import EvidencePiece, FormAnalysis
from cognate_reconstruction.schemas.lexicon import (
    CognateMembership,
    CognateMembershipInterpretation,
    CognateMembershipProvenance,
    CognateMembershipScope,
    LanguageLexicon,
    LexicalForm,
)
from cognate_reconstruction.schemas.rules import (
    AnchorPolicy,
    ApplicationStatus,
    MatchLocation,
    ReconstructionRule,
)
from cognate_reconstruction.traversal import RuleBasedReconstructor
from cognate_reconstruction.traversal.beam import make_leaf_beam


def _form(
    form_id: str,
    segments: tuple[str, ...],
    *,
    variety_id: str = "child",
    concept_id: str = "concept",
) -> LexicalForm:
    return LexicalForm(
        form_id=form_id,
        variety_id=variety_id,
        concept_id=concept_id,
        segments=segments,
    )


# ---------------------------------------------------------------------------
# 1. Word-anchored left/right context environments: `# a _` and `_ a #`
# ---------------------------------------------------------------------------


def test_rule_engine_word_initial_with_left_context() -> None:
    rule = parse_rule("p > f / # a _")
    report = RuleEngine().apply_rule(
        rule,
        (
            _form("match", ("a", "p", "u")),
            _form("match_exact", ("a", "p")),
            _form("non_initial", ("x", "a", "p")),
            _form("wrong_left", ("o", "p")),
            _form("too_short", ("p",)),
        ),
    )
    by_id = {res.form_id: res for res in report.results}
    assert by_id["match"].status is ApplicationStatus.APPLIED
    assert by_id["match"].output_segments == ("a", "f", "u")
    assert by_id["match_exact"].status is ApplicationStatus.APPLIED
    assert by_id["match_exact"].output_segments == ("a", "f")
    assert by_id["non_initial"].status is ApplicationStatus.CONTEXT_MISMATCH
    assert by_id["wrong_left"].status is ApplicationStatus.CONTEXT_MISMATCH
    assert by_id["too_short"].status is ApplicationStatus.CONTEXT_MISMATCH


def test_rule_engine_word_final_with_right_context() -> None:
    rule = parse_rule("p > f / _ a #")
    report = RuleEngine().apply_rule(
        rule,
        (
            _form("match", ("u", "p", "a")),
            _form("match_exact", ("p", "a")),
            _form("non_final", ("p", "a", "x")),
            _form("wrong_right", ("p", "o")),
            _form("too_short", ("p",)),
        ),
    )
    by_id = {res.form_id: res for res in report.results}
    assert by_id["match"].status is ApplicationStatus.APPLIED
    assert by_id["match"].output_segments == ("u", "f", "a")
    assert by_id["match_exact"].status is ApplicationStatus.APPLIED
    assert by_id["match_exact"].output_segments == ("f", "a")
    assert by_id["non_final"].status is ApplicationStatus.CONTEXT_MISMATCH
    assert by_id["wrong_right"].status is ApplicationStatus.CONTEXT_MISMATCH
    assert by_id["too_short"].status is ApplicationStatus.CONTEXT_MISMATCH


def test_rule_engine_multi_slot_and_both_edges_anchored() -> None:
    rule = parse_rule("p t > f / # {a, o} _ b c #")
    report = RuleEngine().apply_rule(
        rule,
        (
            _form("match_a", ("a", "p", "t", "b", "c")),
            _form("match_o", ("o", "p", "t", "b", "c")),
            _form("extra_left", ("x", "a", "p", "t", "b", "c")),
            _form("extra_right", ("a", "p", "t", "b", "c", "x")),
        ),
    )
    by_id = {res.form_id: res for res in report.results}
    assert by_id["match_a"].output_segments == ("a", "f", "b", "c")
    assert by_id["match_o"].output_segments == ("o", "f", "b", "c")
    assert by_id["extra_left"].status is ApplicationStatus.CONTEXT_MISMATCH
    assert by_id["extra_right"].status is ApplicationStatus.CONTEXT_MISMATCH


def test_alignment_environment_matches_word_initial_left_and_word_final_right() -> None:
    env_init = parse_environment("# a _")
    env_final = parse_environment("_ a #")
    env_both = parse_environment("# a _ b #")

    # Simple matches and non-matches
    assert environment_matches(env_init, observed_readings((("a", "p"),)), 1) is True
    assert environment_matches(env_init, observed_readings((("x", "a", "p"),)), 2) is False
    assert environment_matches(env_init, observed_readings((("b", "p"),)), 1) is False
    assert environment_matches(env_init, observed_readings((("p",),)), 0) is False

    # Skipping leading and intervening all-gap columns
    gapped_init = observed_readings(((None, "a", None, "p", "u"),))
    assert environment_matches(env_init, gapped_init, 3) is True
    gapped_init_extra = observed_readings((("x", None, "a", None, "p"),))
    assert environment_matches(env_init, gapped_init_extra, 4) is False

    # Symmetrically for `_ a #`
    assert environment_matches(env_final, observed_readings((("p", "a"),)), 0) is True
    assert environment_matches(env_final, observed_readings((("p", "a", "x"),)), 0) is False
    assert environment_matches(env_final, observed_readings((("p", "b"),)), 0) is False
    assert environment_matches(env_final, observed_readings((("p",),)), 0) is False

    gapped_final = observed_readings((("u", "p", None, "a", None),))
    assert environment_matches(env_final, gapped_final, 1) is True
    gapped_final_extra = observed_readings((("p", None, "a", None, "x"),))
    assert environment_matches(env_final, gapped_final_extra, 0) is False

    # Both edges anchored
    assert environment_matches(env_both, observed_readings(((None, "a", None, "p", None, "b", None),)), 3) is True
    assert environment_matches(env_both, observed_readings((("x", "a", "p", "b"),)), 2) is False
    assert environment_matches(env_both, observed_readings((("a", "p", "b", "y"),)), 1) is False

    # Undecided (None) columns interact cleanly with word_initial/word_final + slots
    assert environment_matches(env_init, (None, frozenset({"a"}), frozenset({"p"})), 2) == UNDECIDED
    assert environment_matches(env_init, (None, frozenset({"b"}), frozenset({"p"})), 2) is False
    assert environment_matches(env_final, (frozenset({"p"}), frozenset({"a"}), None), 0) == UNDECIDED
    assert environment_matches(env_final, (frozenset({"p"}), frozenset({"b"}), None), 0) is False
    # Definitive False on right overrides UNDECIDED on left
    assert (
        environment_matches(
            env_both,
            (None, frozenset({"a"}), frozenset({"p"}), frozenset({"x"})),
            2,
        )
        is False
    )


# ---------------------------------------------------------------------------
# 2. Parser & DSL validation fixes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_dsl",
    (
        "{p, t} > f",
        "a > {b, c}",
        "p} > f",
        "a > b{",
        "$STOP > f",
        "a > $V",
        "!a > b",
        "a > !b",
        "p, t > f",
        "a Ø > b",
        "Ø a > b",
        "a ∅ > b",
        "a > b Ø",
        "a > Ø b",
        "a > b ∅",
    ),
)
def test_parser_rejects_dsl_syntax_chars_and_internal_null_in_targets_and_replacements(
    bad_dsl: str,
) -> None:
    with pytest.raises(ValueError):
        parse_rule(
            bad_dsl,
            phoneme_classes={"STOP": ("p", "t"), "V": ("a", "e")},
            phoneme_class_mode="model",
        )


def test_parser_still_allows_lone_deletion_and_lowercase_ipa_oe() -> None:
    del_rule = parse_rule("a > Ø")
    assert del_rule.replacement.tokens == ()
    del_rule_alt = parse_rule("a > ∅")
    assert del_rule_alt.replacement.tokens == ()
    ipa_rule = parse_rule("ø > e")
    assert ipa_rule.target.tokens == ("ø",)
    assert ipa_rule.replacement.tokens == ("e",)


def test_phoneme_class_mode_off_enforced_even_when_dict_passed() -> None:
    classes = {"STOP_CODA": ("p", "t", "k", "ʔ")}
    with pytest.raises(ValueError, match="phoneme classes are disabled"):
        parse_environment(
            "$STOP_CODA _",
            phoneme_classes=classes,
            phoneme_class_mode="off",
        )
    with pytest.raises(ValueError, match="phoneme classes are disabled"):
        parse_rule(
            "a > e / $STOP_CODA _",
            phoneme_classes=classes,
            phoneme_class_mode="off",
        )
    # Default phoneme_class_mode is "off" as well.
    with pytest.raises(ValueError, match="phoneme classes are disabled"):
        parse_environment("$STOP_CODA _", phoneme_classes=classes)


def test_find_focus_positions_handles_unspaced_class_before_focus_and_underscored_class_ids() -> None:
    classes = {"V": ("a", "e"), "STOP_CODA": ("p", "t", "k", "ʔ")}

    # `$V_i` parses as `$V _ i`, not class `V_i`
    env_vi = parse_environment("$V_i", phoneme_classes=classes, phoneme_class_mode="model")
    assert env_vi.left is not None and env_vi.left.slots == (("a", "e"),)
    assert env_vi.right is not None and env_vi.right.slots == (("i",),)

    rule_vi = parse_rule("k > tʃ / $V_i", phoneme_classes=classes, phoneme_class_mode="model")
    report = RuleEngine().apply_rule(rule_vi, (_form("f1", ("a", "k", "i")), _form("f2", ("t", "k", "i"))))
    assert report.results[0].output_segments == ("a", "tʃ", "i")
    assert report.results[1].status is ApplicationStatus.CONTEXT_MISMATCH

    # `$V_i` in off mode rejects `$V` as disabled rather than misparsing as missing focus
    with pytest.raises(ValueError, match=r"\$V.*disabled"):
        parse_environment("$V_i", phoneme_classes=classes, phoneme_class_mode="off")

    # `$V_i` with unknown `$V` reports unknown `$V` (not `$V_i`)
    with pytest.raises(ValueError, match=r"unknown phoneme class '\$V'"):
        parse_environment("$V_i", phoneme_classes={"OTHER": ("p",)}, phoneme_class_mode="model")

    # Underscored class IDs still work cleanly both spaced and unspaced before right context
    env_stop = parse_environment("$STOP_CODA _", phoneme_classes=classes, phoneme_class_mode="model")
    assert env_stop.left is not None and env_stop.left.slots == (("k", "p", "t", "ʔ"),)
    assert env_stop.right is None

    env_stop_i = parse_environment("$STOP_CODA_i", phoneme_classes=classes, phoneme_class_mode="model")
    assert env_stop_i.left is not None and env_stop_i.left.slots == (("k", "p", "t", "ʔ"),)
    assert env_stop_i.right is not None and env_stop_i.right.slots == (("i",),)

    # Non-ASCII IPA right neighbor after `$V_` works without being swallowed into class name
    env_v_eps = parse_environment("$V_ɛ", phoneme_classes=classes, phoneme_class_mode="model")
    assert env_v_eps.left is not None and env_v_eps.left.slots == (("a", "e"),)
    assert env_v_eps.right is not None and env_v_eps.right.slots == (("ɛ",),)

    # Bare known class ID without focus marker is still rejected as missing '_'
    with pytest.raises(ValueError, match="exactly one '_'"):
        parse_environment("$STOP_CODA", phoneme_classes=classes, phoneme_class_mode="model")

    # Direct helper check
    assert _find_focus_positions("$V_i") == [2]
    assert _find_focus_positions("$STOP_CODA _") == [11]


# ---------------------------------------------------------------------------
# 3. RuleEngine fixes: boundary-only WOULD_EMPTY_FORM, overlapping targets,
#    untouched metadata preservation, and conservative retention anchor match
# ---------------------------------------------------------------------------


def test_deletion_leaving_only_morphological_boundaries_triggers_would_empty_form() -> None:
    rule = parse_rule("a > Ø")
    report = RuleEngine().apply_rule(
        rule,
        (
            _form("boundary_right", ("a", "+")),
            _form("boundary_both", ("+", "a", "-")),
            _form("keeps_segment", ("a", "+", "b")),
        ),
    )
    by_id = {res.form_id: res for res in report.results}
    assert by_id["boundary_right"].status is ApplicationStatus.WOULD_EMPTY_FORM
    assert by_id["boundary_right"].output_segments == ("a", "+")
    assert by_id["boundary_right"].locations == ()

    assert by_id["boundary_both"].status is ApplicationStatus.WOULD_EMPTY_FORM
    assert by_id["boundary_both"].output_segments == ("+", "a", "-")
    assert by_id["boundary_both"].locations == ()

    assert by_id["keeps_segment"].status is ApplicationStatus.APPLIED
    assert by_id["keeps_segment"].output_segments == ("+", "b")


def test_overlapping_multi_token_target_records_applied_locations_and_detects_merger() -> None:
    rule = parse_rule("a a > a")
    forms = (_form("aaa", ("a", "a", "a")),)
    report = RuleEngine().apply_rule(rule, forms)
    res = report.results[0]
    assert res.status is ApplicationStatus.APPLIED
    assert res.output_segments == ("a", "a")
    assert res.target_occurrences == 2
    assert res.locations == (MatchLocation(start_token=0, end_token=2),)
    assert res.explanation == "rule applied at 1 location(s)"

    reduction = rule_contrast_reduction(rule, forms)
    assert reduction is not None
    assert reduction.merges is True
    assert reduction.deletes is False
    assert reduction.discarded_segments == ("a", "a")
    assert reduction.merged_into == ("a",)


def test_apply_rules_preserves_analysis_memberships_and_beam_fields_on_untouched_forms() -> None:
    membership = CognateMembership(
        membership_id="m1",
        cognate_set_id="cog1",
        scope=CognateMembershipScope.SEGMENT_SLICE,
        interpretation=CognateMembershipInterpretation.PARTIAL_COGNATE,
        segment_indices=(0, 1),
        slice_unit="segment",
        provenance=CognateMembershipProvenance(
            source_table="CognateTable",
            source_row=1,
            source_cognateset_id="cog1",
        ),
    )
    analysis = FormAnalysis(
        pieces=(EvidencePiece(kind="cognate", unit_id="cog:1", segment_indices=(0, 1)),),
        claim="source",
    )
    untouched = LexicalForm(
        form_id="untouched",
        variety_id="A",
        concept_id="c1",
        segments=("b", "a"),
        cognate_memberships=(membership,),
        analysis=analysis,
        beam_rank=1,
        beam_log_score=-0.25,
        prior_probability=0.75,
    )
    touched = LexicalForm(
        form_id="touched",
        variety_id="A",
        concept_id="c2",
        segments=("p", "a"),
        cognate_memberships=(membership,),
        analysis=analysis,
        beam_rank=2,
        beam_log_score=-1.0,
        prior_probability=0.25,
    )
    out_forms, _reports = RuleEngine().apply_rules((parse_rule("p > f"),), (untouched, touched))
    out_untouched, out_touched = out_forms

    assert out_untouched == untouched
    assert out_untouched.analysis == analysis
    assert out_untouched.cognate_memberships == (membership,)
    assert out_untouched.beam_rank == 1
    assert out_untouched.beam_log_score == pytest.approx(-0.25)
    assert out_untouched.prior_probability == pytest.approx(0.75)

    assert out_touched.segments == ("f", "a")
    assert out_touched.cognate_memberships == ()
    assert out_touched.analysis is None


def test_conservative_retention_matches_anchors_in_engine_and_scored_reconstructor() -> None:
    rule = parse_rule("p > f")
    report = RuleEngine().apply_rule(
        rule,
        (
            _form("conservative", ("b", "a")),
            _form("innovated", ("p", "a")),
        ),
        anchor_expected={
            "conservative": {"anchor:c": ("b", "a")},
            "innovated": {"anchor:i": ("f", "a")},
        },
    )
    conservative_res, innovated_res = report.results
    assert conservative_res.status is ApplicationStatus.TARGET_ABSENT
    assert conservative_res.matched_anchor_ids == ("anchor:c",)
    assert innovated_res.status is ApplicationStatus.APPLIED
    assert innovated_res.matched_anchor_ids == ("anchor:i",)
    assert report.anchors_matched == 2

    # End-to-end: under AnchorPolicy.SCORED, a conservative retention matching
    # the anchor must receive anchor_match_log_boost rather than losing to a
    # non-anchor innovated candidate.
    lex_a = LanguageLexicon(
        variety_id="A",
        name="A",
        forms=(
            _form("A:w:0", ("p",), variety_id="A", concept_id="water"),
            _form("A:w:1", ("b",), variety_id="A", concept_id="water"),
        ),
    )
    lex_b = LanguageLexicon(
        variety_id="B",
        name="B",
        forms=(
            _form("B:w:0", ("p",), variety_id="B", concept_id="water"),
            _form("B:w:1", ("b",), variety_id="B", concept_id="water"),
        ),
    )
    children = (make_leaf_beam(lex_a, beam_width=2), make_leaf_beam(lex_b, beam_width=2))
    anchor = LexicalForm(
        form_id="anchor:water",
        variety_id="PROTO",
        concept_id="water",
        segments=("b",),
    )
    scoped_rule = ReconstructionRule(
        rule=parse_rule("p > f", rule_id="frication"),
        source_child_ids=("A", "B"),
        confidence=1.0,
    )
    neutral = RuleBasedReconstructor(
        beam_width=2,
        anchor_policy=AnchorPolicy.SCORED,
        anchor_match_factor=1.0,
    ).reconstruct("PROTO", children, rules=(scoped_rule,), anchors=(anchor,))
    boosted = RuleBasedReconstructor(
        beam_width=2,
        anchor_policy=AnchorPolicy.SCORED,
        anchor_match_factor=100.0,
    ).reconstruct("PROTO", children, rules=(scoped_rule,), anchors=(anchor,))
    neutral_by_seg = {
        c.segments: c.probability for c in neutral.output_beam.distributions[0].candidates
    }
    assert neutral_by_seg[("b",)] == pytest.approx(0.5)
    top = boosted.output_beam.distributions[0].candidates[0]
    assert top.segments == ("b",)
    assert top.probability > 0.99
    assert any(
        res.output_segments == ("b",) and res.matched_anchor_ids == ("anchor:water",)
        for report in boosted.rule_reports
        for res in report.results
    )


# ---------------------------------------------------------------------------
# 4. Contrast: duplicate rule_id handling in cascade_contrast_reductions
# ---------------------------------------------------------------------------


def test_cascade_contrast_reductions_preserves_distinct_rules_sharing_rule_id() -> None:
    r1 = ReconstructionRule(
        rule=parse_rule("a > Ø", rule_id="shared-id"),
        source_child_ids=("A",),
        confidence=0.9,
    )
    r2 = ReconstructionRule(
        rule=parse_rule("t > k", rule_id="shared-id"),
        source_child_ids=("B",),
        confidence=0.9,
    )
    forms_by_child = {
        "A": (_form("A:1", ("a", "p"), variety_id="A"),),
        "B": (_form("B:1", ("t", "a"), variety_id="B"), _form("B:2", ("k", "a"), variety_id="B")),
    }
    reductions = cascade_contrast_reductions((r1, r2), forms_by_child)
    assert len(reductions) == 2
    assert reductions[0].rule_id == "shared-id"
    assert reductions[0].source == "a > Ø"
    assert reductions[0].deletes is True
    assert reductions[0].source_child_ids == ("A",)

    assert reductions[1].rule_id == "shared-id"
    assert reductions[1].source == "t > k"
    assert reductions[1].merges is True
    assert reductions[1].source_child_ids == ("B",)

    # Direct merged() refuses distinct rules even with matching rule_id.
    with pytest.raises(ValueError, match="different rules cannot merge"):
        reductions[0].merged(reductions[1])

    # Single rule scoped across multiple children still folds into one entry.
    r_shared = ReconstructionRule(
        rule=parse_rule("a > Ø", rule_id="single-multi-child"),
        source_child_ids=("A", "B"),
        confidence=0.9,
    )
    folded = cascade_contrast_reductions((r_shared,), forms_by_child)
    assert len(folded) == 1
    assert isinstance(folded[0], ContrastReduction)
    assert folded[0].source_child_ids == ("A", "B")
