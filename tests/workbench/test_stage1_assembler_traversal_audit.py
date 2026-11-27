"""Stage 1 Wave 1B audit tests for assembler, assembly_provenance, beam, reconstructor, and traverser."""

from __future__ import annotations

import itertools
import math

import pytest

from cognate_reconstruction.alignment.lingpy_adapter import LingPyAligner
from cognate_reconstruction.alignment.units import MAX_UNIT_TUPLES
from cognate_reconstruction.ingestion import ingest_payload
from cognate_reconstruction.rules.parser import parse_environment, parse_rule
from cognate_reconstruction.schemas.beam import (
    CandidateDerivation,
    ConceptCandidateDistribution,
    NodeBeamState,
    ReconstructionCandidate,
)
from cognate_reconstruction.schemas.evidence import (
    EvidenceColumn,
    EvidencePiece,
    FormAnalysis,
    PieceSource,
)
from cognate_reconstruction.schemas.ingestion import WorkbenchPayload
from cognate_reconstruction.schemas.inventory import (
    ColumnResolution,
    CommitProtoInventoryArgs,
    CommittedProtoInventory,
    ConceptAssemblyReport,
    CorrespondenceCommitment,
    ResiduePolicy,
    SegmentRestoration,
    SpanDisposition,
    derive_set_id,
    tolerant_legacy_deserialization,
)
from cognate_reconstruction.schemas.lexicon import LanguageLexicon, LexicalForm
from cognate_reconstruction.schemas.rules import AnchorPolicy, ReconstructionRule
from cognate_reconstruction.schemas.traversal import (
    ReconstructionDiagnostics,
    ReconstructionStep,
)
from cognate_reconstruction.traversal.assembler import (
    ColumnOutcome,
    ProtoInventoryAssembler,
    _assemble_segments,
    _assembled_analysis,
    _expand_tied_outcomes,
    build_plan,
    derive_branch_rules,
    inventory_contrast_reductions,
    resolve_columns,
)
from cognate_reconstruction.traversal.assembly_provenance import (
    compute_peripheral_span_id,
    detect_sliced_peripheral_spans,
    identify_peripheral_spans,
    summarize_assembly_provenance,
)
from cognate_reconstruction.traversal.beam import (
    BeamPolicy,
    TIE_BREAK_EPSILON,
    make_leaf_beam,
    normalize_and_prune,
)
from cognate_reconstruction.traversal.reconstructor import RuleBasedReconstructor
from cognate_reconstruction.traversal.traverser import (
    TreeTraverser,
    fallback_tainted_by_node,
)


def _commitment(
    reflexes: tuple[str | None, ...],
    proto: str | None,
    *,
    children: tuple[str, ...] = ("A", "B"),
    set_id: str | None = None,
    support: int = 2,
    confidence: float = 0.9,
    conditioning=None,
    merges_with_set_id: str | None = None,
) -> CorrespondenceCommitment:
    return CorrespondenceCommitment(
        set_id=set_id
        or derive_set_id(
            reflexes,
            children,
            segmentation_overlay_id=None,
            alignment_overlay_id=None,
        ),
        reflexes=reflexes,
        proto_segment=proto,
        support=support,
        confidence=confidence,
        conditioning=conditioning,
        merges_with_set_id=merges_with_set_id,
        rationale="test commitment",
    )


def _lex(variety: str, forms: dict[str, tuple[str, ...]]) -> LanguageLexicon:
    return LanguageLexicon(
        variety_id=variety,
        name=variety,
        forms=tuple(
            LexicalForm(
                form_id=f"{variety}:{cid}",
                variety_id=variety,
                concept_id=cid,
                segments=segs,
            )
            for cid, segs in sorted(forms.items())
        ),
    )


def _piece_form(
    variety: str,
    concept: str,
    segments: tuple[str, ...],
    pieces: tuple[tuple[str, str | None, str, tuple[int, ...]], ...],
) -> LexicalForm:
    fid = f"{variety}:{concept}"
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


# ---------------------------------------------------------------------------
# 1. Structural boundary handling (1A #5 & Branch 2b)
# ---------------------------------------------------------------------------


def test_boundary_only_columns_filtered_out_of_uncommitted_patterns() -> None:
    report = ConceptAssemblyReport(
        concept_id="c1",
        alignment_id="asm:p:c1:1",
        assembled_segments=("p", "a", "+", "t", "i"),
        columns=(
            ColumnResolution(
                column_index=0,
                reflexes=("p", "p"),
                proto_segment="p",
                resolved_by="set",
                set_id="csu-p",
            ),
            ColumnResolution(
                column_index=1,
                reflexes=("a", "a"),
                proto_segment="a",
                resolved_by="residue_policy",
            ),
            ColumnResolution(
                column_index=2,
                reflexes=(None, "+"),
                proto_segment="+",
                resolved_by="residue_policy",
                unit_id="boundary:1",
            ),
            ColumnResolution(
                column_index=3,
                reflexes=("+", "+"),
                proto_segment="+",
                resolved_by="residue_policy",
                unit_id="boundary:2",
            ),
            ColumnResolution(
                column_index=4,
                reflexes=("-", None),
                proto_segment="-",
                resolved_by="residue_policy",
            ),
            ColumnResolution(
                column_index=5,
                reflexes=("t", "t"),
                proto_segment="t",
                resolved_by="set",
                set_id="csu-t",
            ),
        ),
        column_count=6,
        unaccounted_column_count=1,
    )
    summary = summarize_assembly_provenance((report,), ("A", "B"))
    reflex_tuples = {p.reflexes for p in summary.uncommitted_patterns}
    assert ("a", "a") in reflex_tuples
    assert (None, "+") not in reflex_tuples
    assert ("+", "+") not in reflex_tuples
    assert ("-", None) not in reflex_tuples
    assert summary.all_concepts[0].uncommitted_emitted_columns == (1,)


def test_modern_inventory_structural_boundaries_never_unaccounted_dangling_or_doubled() -> None:
    # Modern inventory has NO boundary commitments.
    commitments = (
        _commitment(("p", "p"), "p"),
        _commitment(("a", "a"), "a"),
        _commitment(("t", "t"), "t"),
        _commitment(("i", "i"), "i"),
        _commitment(("x", "x"), None),  # deletes middle/edge unit
    )
    plan = build_plan(
        ("A", "B"),
        commitments,
        residue_policy=ResiduePolicy.DROP,
    )
    assert plan.has_legacy_boundary_commitments is False

    # 1. Interior boundary between two non-empty units under DROP: emitted structurally, 0 unaccounted!
    rows_mid = (("p", "a", "+", "t", "i"), ("p", "a", "+", "t", "i"))
    outcomes, stats = resolve_columns(rows_mid, "c_mid", plan)
    assert stats.unaccounted == 0
    assert stats.residue_policy_decided == 0
    assert _assemble_segments(outcomes, {}) == ("p", "a", "+", "t", "i")

    # 2. Leading dangling boundary (prefix unit deleted to empty) is NEVER emitted!
    rows_lead = (("x", "+", "t", "i"), ("x", "+", "t", "i"))
    outcomes_lead, stats_lead = resolve_columns(rows_lead, "c_lead", plan)
    assert stats_lead.unaccounted == 0
    assert _assemble_segments(outcomes_lead, {}) == ("t", "i")

    # 3. Trailing dangling boundary (suffix unit deleted to empty) is NEVER emitted!
    rows_trail = (("p", "a", "-", "x"), ("p", "a", "-", "x"))
    outcomes_trail, _ = resolve_columns(rows_trail, "c_trail", plan)
    assert _assemble_segments(outcomes_trail, {}) == ("p", "a")

    # 4. Doubled boundary when middle unit drops to empty: collapses to single '+'!
    rows_dbl = (("p", "+", "x", "+", "t"), ("p", "+", "x", "+", "t"))
    outcomes_dbl, _ = resolve_columns(rows_dbl, "c_dbl", plan)
    assembled_dbl = _assemble_segments(outcomes_dbl, {})
    assert assembled_dbl == ("p", "+", "t")

    # Verify _assembled_analysis stays 1-to-1 with _assemble_segments!
    ev_cols = tuple(
        EvidenceColumn(
            column_id=f"col:{idx}",
            unit_id=uid,
            scope_id=uid,
        )
        for idx, uid in enumerate(("cog:u1", "boundary:1", "cog:u2", "boundary:2", "cog:u3"))
    )
    form_a = _piece_form(
        "A",
        "c_dbl",
        ("p", "+", "x", "+", "t"),
        (
            ("cog:u1", "u1", "cognate", (0,)),
            ("boundary:1", None, "boundary", (1,)),
            ("cog:u2", "u2", "cognate", (2,)),
            ("boundary:2", None, "boundary", (3,)),
            ("cog:u3", "u3", "cognate", (4,)),
        ),
    )
    analysis = _assembled_analysis(outcomes_dbl, ev_cols, {}, (form_a,))
    analysis.validate_segments(len(assembled_dbl))
    assert [p.unit_id for p in analysis.pieces] == ["cog:u1", "boundary:1", "cog:u3"]


def test_legacy_inventory_with_boundary_commitments_preserves_legacy_resolution() -> None:
    with tolerant_legacy_deserialization():
        legacy_plus = _commitment(("+", "+"), "+")
        legacy_p = _commitment(("p", "p"), "p")
    plan = build_plan(
        ("A", "B"),
        (legacy_plus, legacy_p),
        residue_policy=ResiduePolicy.DROP,
    )
    assert plan.has_legacy_boundary_commitments is True
    # Legacy inventory resolves ('+', '+') via committed set and preserves legacy emission even at edge.
    outcomes, stats = resolve_columns((("+", "p"), ("+", "p")), "c_leg", plan)
    assert outcomes[0].resolution.resolved_by == "set"
    assert outcomes[0].resolution.proto_segment == "+"
    assert _assemble_segments(outcomes, {}, structural_boundaries=False) == ("+", "p")


# ---------------------------------------------------------------------------
# 2. Semantic pspan-* keying, Branch 3 commitment precedence & all-gap sync
# ---------------------------------------------------------------------------


def test_semantic_pspan_id_stable_across_candidate_tuples_and_all_gap_columns() -> None:
    # Tuple 1 vs Tuple 2 carry completely different evidence_column_ids,
    # AND Tuple 2 also has a leading all-gap column (None, None).
    spans_t1 = identify_peripheral_spans(
        "c_lalo",
        ("A", "B"),
        [("ʔ", None), ("i", None), ("+", None), ("l", "l"), ("a", "a")],
        evidence_column_ids=["ev:t1:0", "ev:t1:1", "ev:t1:2", "ev:t1:3", "ev:t1:4"],
        unit_ids=["cog:pref", "cog:pref", "boundary:p", "cog:stem", "cog:stem"],
    )
    spans_t2 = identify_peripheral_spans(
        "c_lalo",
        ("A", "B"),
        [(None, None), ("ʔ", None), ("i", None), ("+", None), ("l", "l"), ("a", "a")],
        evidence_column_ids=["ev:t2:gap", "ev:t2:0", "ev:t2:1", "ev:t2:2", "ev:t2:3", "ev:t2:4"],
        unit_ids=[None, "cog:pref", "cog:pref", "boundary:p", "cog:stem", "cog:stem"],
    )
    assert len(spans_t1) == 1 and len(spans_t2) == 1
    expected_id = compute_peripheral_span_id(
        "c_lalo", "prefix", "A", ("ʔ", "i"), ("cog:pref", "cog:pref")
    )
    assert spans_t1[0].peripheral_span_id == expected_id
    assert spans_t2[0].peripheral_span_id == expected_id
    # All-gap column at index 0 mapped span indices cleanly to (1, 2, 3) in caller coordinates.
    assert spans_t1[0].column_indices == (0, 1, 2)
    assert spans_t2[0].column_indices == (1, 2, 3)

    # Verify resolve_columns applies SpanDisposition identically when an all-gap column precedes the span!
    plan = build_plan(
        ("A", "B"),
        (_commitment(("l", "l"), "l"), _commitment(("a", "a"), "a")),
        residue_policy=ResiduePolicy.RETAIN_FROM_WITNESS,
        residue_witness_child_id="A",
        span_dispositions=(
            SpanDisposition(
                concept_id="c_lalo",
                peripheral_span_id=expected_id,
                action="drop",
                rationale="drop prefix",
            ),
        ),
    )
    ev_cols_with_gap = tuple(
        EvidenceColumn(
            column_id=f"ev:gap:{idx}",
            unit_id=uid,
            scope_id=uid,
        )
        for idx, uid in enumerate(("whole:gap", "cog:pref", "cog:pref", "boundary:p", "cog:stem", "cog:stem"))
    )
    outcomes, _ = resolve_columns(
        ((None, "ʔ", "i", "+", "l", "a"), (None, None, None, None, "l", "a")),
        "c_lalo",
        plan,
        evidence_columns=ev_cols_with_gap,
    )
    assert [o.resolution.resolved_by for o in outcomes[:3]] == [
        "residue_disposition",
        "residue_disposition",
        "residue_disposition",
    ]
    assert _assemble_segments(outcomes, {}) == ("l", "a")


def test_commitment_precedence_and_sliced_peripheral_spans_diagnostic() -> None:
    # Polynesian 1741-style case: geometric prefix ('ʔ', 'o', '+') on A has col 0 ('ʔ', None)
    # claimed by a phonological commitment -> *ʔ, while SpanDisposition says action="drop".
    span_id = compute_peripheral_span_id("1741", "prefix", "A", ("ʔ", "o"), (None, None))
    plan = build_plan(
        ("A", "B"),
        (
            _commitment(("ʔ", None), "ʔ", set_id="csu-q"),
            _commitment(("l", "l"), "l", set_id="csu-l"),
            _commitment(("u", "u"), "u", set_id="csu-u"),
        ),
        residue_policy=ResiduePolicy.RETAIN_FROM_WITNESS,
        residue_witness_child_id="A",
        span_dispositions=(
            SpanDisposition(
                concept_id="1741",
                peripheral_span_id=span_id,
                action="drop",
                rationale="try dropping prefix",
            ),
        ),
    )
    rows = (("ʔ", "o", "+", "l", "u"), (None, None, None, "l", "u"))
    outcomes, _ = resolve_columns(rows, "1741", plan)
    # Phonological commitment stays strictly higher priority than SpanDisposition!
    assert outcomes[0].resolution.resolved_by == "set"
    assert outcomes[0].resolution.proto_segment == "ʔ"
    assert outcomes[1].resolution.resolved_by == "residue_disposition"
    assert outcomes[1].resolution.proto_segment is None
    assert outcomes[2].resolution.resolved_by == "residue_disposition"
    assert outcomes[2].resolution.proto_segment is None

    # cladistic_tie also NEVER overrides committed col 0!
    variants = _expand_tied_outcomes(
        outcomes,
        None,
        policy=BeamPolicy(
            expand_single_unit_residue_ties=True,
            peripheral_residue_policy="cladistic_tie",
        ),
        residue_policy=ResiduePolicy.RETAIN_FROM_WITNESS,
        child_ids=("A", "B"),
    )
    assert all(v[0].resolution.proto_segment == "ʔ" for v in variants)

    # Provenance surfaces sliced_peripheral_spans explicitly!
    report = ConceptAssemblyReport(
        concept_id="1741",
        alignment_id="asm:p:1741:1",
        assembled_segments=_assemble_segments(outcomes, {}),
        columns=tuple(o.resolution for o in outcomes),
        column_count=len(outcomes),
    )
    sliced = detect_sliced_peripheral_spans(report, ("A", "B"))
    assert len(sliced) == 1
    assert sliced[0].peripheral_span_id == span_id
    assert sliced[0].committed_column_indices == (0,)
    assert sliced[0].uncommitted_column_indices == (1, 2)
    assert sliced[0].committed_set_ids == ("csu-q",)

    prov = summarize_assembly_provenance((report,), ("A", "B"))
    assert len(prov.sliced_peripheral_spans) == 1
    assert prov.all_concepts[0].sliced_peripheral_spans == sliced


# ---------------------------------------------------------------------------
# 3. _child_environment, inventory_contrast_reductions, resolve_columns (1A #12)
# ---------------------------------------------------------------------------


def test_child_environment_unspellable_and_fallback_deduplication() -> None:
    # Child B has literal '_' and '#' reflexes for proto 'i' and 'u' -> must NOT crash derive_branch_rules!
    commitments = (
        _commitment(("i", "_"), "i", set_id="csu-i"),
        _commitment(("u", "#"), "u", set_id="csu-u"),
        _commitment(
            ("k", "tʃ"),
            "k",
            set_id="csu-kt1",
            confidence=0.9,
            conditioning=parse_environment("_ i"),
        ),
        _commitment(
            ("k", "tʃ"),
            "c",
            set_id="csu-kt2",
            confidence=0.7,
            conditioning=parse_environment("_ u"),
        ),
    )
    derived = derive_branch_rules(commitments, ("A", "B"))
    assert "B" in derived.unconditioned_context_child_ids
    # Conflicting unconditioned fallback rules on child B for reflex 'tʃ' are deduplicated to 1 deterministic rule!
    b_tsh_rules = [
        r
        for r in derived.rules
        if r.source_child_ids == ("B",) and r.rule.target.tokens == ("tʃ",)
    ]
    assert len(b_tsh_rules) == 1
    assert b_tsh_rules[0].rule.replacement.tokens == ("k",)

    # If an explicit unconditioned rule already exists for ('B', 'tʃ'), fallback does NOT emit a conflicting duplicate!
    with_explicit = commitments + (
        _commitment(("x", "tʃ"), "x", set_id="csu-xt", confidence=0.6),
    )
    derived_exp = derive_branch_rules(with_explicit, ("A", "B"))
    b_tsh_exp = [
        r
        for r in derived_exp.rules
        if r.source_child_ids == ("B",) and r.rule.target.tokens == ("tʃ",)
    ]
    assert len(b_tsh_exp) == 1
    assert b_tsh_exp[0].rule.replacement.tokens == ("x",)


def test_inventory_contrast_reductions_conditioned_mergers_partial_attestation_and_claim_key() -> None:
    # 1. Conditioned merger: two conditioned commitments with SAME conditioning -> FLAGGED!
    c1 = _commitment(("l", "l"), "l", set_id="s1", conditioning=parse_environment("_ i"))
    c2 = _commitment(("l", "n"), "l", set_id="s2", conditioning=parse_environment("_ i"))
    reds_same_cond = inventory_contrast_reductions((c1, c2))
    assert {r.set_id for r in reds_same_cond} == {"s1", "s2"}
    assert all(r.merges for r in reds_same_cond)

    # 2. Conditioned + unconditioned without claimed split -> FLAGGED!
    c3 = _commitment(("l", "n"), "l", set_id="s3", conditioning=None)
    reds_mixed = inventory_contrast_reductions((c1, c3))
    assert {r.set_id for r in reds_mixed} == {"s1", "s3"}

    # 3. Distinct conditionings WITHOUT merges_with_set_id -> FLAGGED!
    c4 = _commitment(("l", "n"), "l", set_id="s4", conditioning=parse_environment("_ a"))
    reds_unlinked = inventory_contrast_reductions((c1, c4))
    assert {r.set_id for r in reds_unlinked} == {"s1", "s4"}

    # 4. Distinct conditionings WITH merges_with_set_id -> EXEMPT (claimed split)!
    c4_split = c4.model_copy(update={"merges_with_set_id": "s1"})
    assert inventory_contrast_reductions((c1, c4_split)) == ()

    # 5. 3-child partial attestation with 0 within-child merger -> NOT flagged!
    three = ("A", "B", "C")
    p1 = _commitment(("p", "b", None), "p", children=three, set_id="sp1")
    p2 = _commitment(("p", None, "f"), "p", children=three, set_id="sp2")
    assert inventory_contrast_reductions((p1, p2)) == ()

    # 6. Disjoint-witness sets with distinct segments -> STILL flagged!
    d1 = _commitment(("p", None), "p", set_id="sd1")
    d2 = _commitment((None, "t"), "p", set_id="sd2")
    assert {r.set_id for r in inventory_contrast_reductions((d1, d2))} == {"sd1", "sd2"}

    # 7. Keyed by claim_key (set_id, conditioning): does not collide across same set_id!
    k_cond = _commitment(("k", "tʃ"), "k", set_id="s-kt", conditioning=parse_environment("_ i"))
    k_other = _commitment(("k", "k"), "k", set_id="s-kk", conditioning=None)
    tsh_else = _commitment(("k", "tʃ"), "tʃ", set_id="s-kt", conditioning=None)
    reds_ck = inventory_contrast_reductions((k_cond, k_other, tsh_else))
    assert len(reds_ck) == 2
    assert {(r.set_id, r.conditioning) for r in reds_ck} == {
        ("s-kt", parse_environment("_ i")),
        ("s-kk", None),
    }


def test_resolve_columns_order_independence_and_multi_unconditioned() -> None:
    # Two unconditioned commitments matching the same reflexes in legacy mode:
    # must resolve deterministically (NEVER drop to residue_policy) and be order-independent!
    u1 = _commitment(("p", "f"), "p", set_id="s1", confidence=0.8)
    u2 = _commitment(("p", "f"), "b", set_id="s2", confidence=0.8)
    for order in ((u1, u2), (u2, u1)):
        plan = build_plan(("A", "B"), order, residue_policy=ResiduePolicy.DROP)
        outcomes, stats = resolve_columns((("p",), ("f",)), "c1", plan)
        assert stats.unaccounted == 0
        assert outcomes[0].resolution.resolved_by == "set"
        assert outcomes[0].resolution.proto_segment == "b"  # 'b' < 'p'
        assert outcomes[0].resolution.decided_by_equal_confidence is True
        assert outcomes[0].resolution.competing_set_ids == ("s1",)

    # Multi-unconditioned fallback when a conditioned claim evaluates False: order-independent!
    cond = _commitment(("p", "f"), "k", set_id="s3", confidence=0.95, conditioning=parse_environment("_ i"))
    for order in ((cond, u1, u2), (u1, cond, u2), (u2, u1, cond)):
        plan = build_plan(("A", "B"), order, residue_policy=ResiduePolicy.DROP)
        outcomes, stats = resolve_columns((("p", "a"), ("f", "a")), "c2", plan)
        assert outcomes[0].resolution.resolved_by == "set"
        assert outcomes[0].resolution.proto_segment == "b"
        assert outcomes[0].resolution.decided_by_equal_confidence is True

    # Equal-key conditioned tie on same set_id with same confidence & proto_segment (different conditioning):
    e1 = _commitment(("p", "f"), "p", set_id="s-same", confidence=0.9, conditioning=parse_environment("# _"))
    e2 = _commitment(("p", "f"), "p", set_id="s-same", confidence=0.9, conditioning=parse_environment("_ #"))
    res_12, _ = resolve_columns((("p",), ("f",)), "c3", build_plan(("A", "B"), (e1, e2), residue_policy=ResiduePolicy.DROP))
    res_21, _ = resolve_columns((("p",), ("f",)), "c3", build_plan(("A", "B"), (e2, e1), residue_policy=ResiduePolicy.DROP))
    assert res_12[0].resolution == res_21[0].resolution


def test_resolve_columns_higher_key_true_not_stalled_by_lower_key_undecided_rival() -> None:
    # Col 0: high-key '# _ -> p (0.9)' (True on iter 1) + lower-key '_ i -> b (0.7)' (UNDECIDED on iter 1)
    # Col 1: 'p _ -> i (0.9)' (depends on Col 0!)
    # Col 0 MUST commit 'p' immediately so Col 1 resolves cleanly with 0 cyclic_columns,
    # while still finalizing competing_choices=[b@0.7] on Col 0!
    commitments = (
        _commitment(("p", "f"), "p", set_id="s0", confidence=0.9, conditioning=parse_environment("# _")),
        _commitment(("p", "f"), "b", set_id="s0", confidence=0.7, conditioning=parse_environment("_ i")),
        _commitment(("i", "e"), "i", set_id="s1", confidence=0.9, conditioning=parse_environment("p _")),
    )
    plan = build_plan(("A", "B"), commitments, residue_policy=ResiduePolicy.DROP)
    outcomes, stats = resolve_columns((("p", "i"), ("f", "e")), "c_unstalled", plan)
    assert stats.cyclic_columns == []
    assert [o.resolution.proto_segment for o in outcomes] == ["p", "i"]
    assert [o.resolution.resolved_by for o in outcomes] == ["conditioned_set", "conditioned_set"]
    assert len(outcomes[0].resolution.competing_choices) == 1
    assert outcomes[0].resolution.competing_choices[0].proto_segment == "b"


def test_resolve_columns_scc_scoped_cycle_breaking_elsewhere_and_multislot_missed() -> None:
    # Cycle on {0, 1}: col 0 ('_ i -> p'), col 1 ('p _ -> i' + fallback 'None -> i').
    # Acyclic downstream chain: col 2 ('i _ -> t'), col 3 ('t _ -> a').
    commitments = (
        _commitment(("p", "f"), "p", set_id="s0", confidence=0.9, conditioning=parse_environment("_ i")),
        _commitment(("i", "e"), "i", set_id="s1", confidence=0.9, conditioning=parse_environment("p _")),
        _commitment(("i", "e"), "i", set_id="s1", confidence=0.5, conditioning=None),
        _commitment(("t", "d"), "t", set_id="s2", confidence=0.9, conditioning=parse_environment("i _")),
        _commitment(("a", "o"), "a", set_id="s3", confidence=0.9, conditioning=parse_environment("t _")),
    )
    plan = build_plan(("A", "B"), commitments, residue_policy=ResiduePolicy.DROP)
    rows = (("p", "i", "t", "a"), ("f", "e", "d", "o"))
    outcomes, stats = resolve_columns(rows, "c_scc", plan)
    # ONLY cols 0 and 1 are cyclic — cols 2 and 3 resolve cleanly after breaking the {0, 1} SCC!
    assert stats.cyclic_columns == [("c_scc", 0), ("c_scc", 1)]
    assert outcomes[1].resolution.proto_segment == "i"
    assert outcomes[2].resolution.proto_segment == "t"
    assert outcomes[2].resolution.resolved_by == "conditioned_set"
    assert outcomes[3].resolution.proto_segment == "a"
    assert outcomes[3].resolution.resolved_by == "conditioned_set"

    # Firing record cyclic_columns scoped ONLY to claims touching cyclic columns!
    by_sid = {rec.set_id: rec for rec in stats.firing_records}
    assert by_sid["s0"].cyclic_columns == (("c_scc", 0),)
    assert by_sid["s1"].cyclic_columns == (("c_scc", 1),)
    assert by_sid["s2"].cyclic_columns == ()
    assert by_sid["s3"].cyclic_columns == ()

    # Strict Elsewhere Condition: satisfied conditioned claim (0.4) supersedes higher-conf elsewhere (0.95)!
    sec_plan = build_plan(
        ("A", "B"),
        (
            _commitment(("p", "f"), "p", set_id="s_pf", confidence=0.4, conditioning=parse_environment("_ i")),
            _commitment(("p", "f"), "f", set_id="s_pf", confidence=0.95, conditioning=None),
            _commitment(("i", "i"), "i", set_id="s_i", confidence=0.95),
        ),
        residue_policy=ResiduePolicy.DROP,
    )
    sec_out, _ = resolve_columns((("p", "i"), ("f", "i")), "c_sec", sec_plan)
    assert sec_out[0].resolution.proto_segment == "p"
    assert sec_out[0].resolution.resolved_by == "conditioned_set"
    assert sec_out[0].resolution.competing_choices == ()

    # Multi-slot "a b _" failing at slot -2 (col 0 is 'c', col 1 is 'b') blames 'c', NOT 'b'!
    ms_plan = build_plan(
        ("A", "B"),
        (
            _commitment(("c", "c"), "c", set_id="sc"),
            _commitment(("b", "b"), "b", set_id="sb"),
            _commitment(("k", "t"), "k", set_id="sk", conditioning=parse_environment("a b _")),
        ),
        residue_policy=ResiduePolicy.DROP,
    )
    _, ms_stats = resolve_columns((("c", "b", "k"), ("c", "b", "t")), "c_ms", ms_plan)
    assert ms_stats.firing_records[0].missed_neighbors == (("left", "c", 1),)


# ---------------------------------------------------------------------------
# 4. _assembled_analysis restoration & cladistic_tie empty variant 0 (1A #13)
# ---------------------------------------------------------------------------


def test_assembled_analysis_restoration_unit_id_none_inside_multi_column_unit() -> None:
    outcomes = (
        ColumnOutcome(
            resolution=ColumnResolution(
                column_index=0, reflexes=("p", "p"), proto_segment="p", resolved_by="set", set_id="s0", unit_id="cog:1"
            ),
            log_mass=0.0,
            reading=frozenset({"p"}),
        ),
        ColumnOutcome(
            resolution=ColumnResolution(
                column_index=1, reflexes=("a", "a"), proto_segment="a", resolved_by="set", set_id="s1", unit_id="cog:1"
            ),
            log_mass=0.0,
            reading=frozenset({"a"}),
        ),
    )
    ev_cols = (
        EvidenceColumn(column_id="ev:0", unit_id="cog:1", scope_id="cog:1"),
        EvidenceColumn(column_id="ev:1", unit_id="cog:1", scope_id="cog:1"),
    )
    form_a = _piece_form("A", "w", ("p", "a"), (("cog:1", "1", "cognate", (0, 1)),))
    restoration = SegmentRestoration(
        concept_id="w",
        unit_id=None,
        before_column_index=1,
        proto_segment="i",
        restored_from_node_ids=("OG",),
        directionality_rationale="lost medial *i attested in OG",
    )
    assembled = _assemble_segments(outcomes, {1: restoration})
    assert assembled == ("p", "i", "a")
    analysis = _assembled_analysis(outcomes, ev_cols, {1: restoration}, (form_a,))
    analysis.validate_segments(len(assembled))
    assert len(analysis.pieces) == 1
    assert analysis.pieces[0].unit_id == "cog:1"
    assert analysis.pieces[0].segment_indices == (0, 1, 2)


def test_cladistic_tie_and_equal_confidence_empty_variant0_do_not_delete_concept() -> None:
    # 1. d=3 cladistic_tie + RETAIN_FROM_WITNESS where core deletes to None and peripheral prefix is retained at variant 1:
    lex_a = _lex("A", {"c1": ("ʔ", "i", "x", "y")})
    lex_b = _lex("B", {"c1": ("x", "y")})
    lex_c = _lex("C", {"c1": ("x", "y")})
    beams_3 = tuple(make_leaf_beam(lx, beam_width=5) for lx in (lex_a, lex_b, lex_c))
    inv_3 = CommittedProtoInventory(
        request=CommitProtoInventoryArgs(
            node_id="P",
            child_node_ids=("A", "B", "C"),
            commitments=(
                _commitment(("x", "x", "x"), None, children=("A", "B", "C")),
                _commitment(("y", "y", "y"), None, children=("A", "B", "C")),
            ),
            residue_policy=ResiduePolicy.RETAIN_FROM_WITNESS,
            residue_witness_child_id="A",
            summary="core deleted, peripheral span retained",
        )
    )
    step_3 = ProtoInventoryAssembler(
        beam_width=5,
        beam_policy=BeamPolicy(
            normalize_column_outcomes=True,
            soft_unequal_alternatives=True,
            expand_single_unit_residue_ties=True,
            peripheral_residue_policy="cladistic_tie",
        ),
    ).reconstruct("P", beams_3, inventory=inv_3)
    assert len(step_3.output_beam.distributions) == 1
    assert ("ʔ", "i") in {
        c.segments for c in step_3.output_beam.distributions[0].candidates
    }

    # 2. 50/50 equal-confidence tie between proto=None and proto="t": must NOT delete the concept!
    beams_2 = (
        make_leaf_beam(_lex("A", {"c2": ("t",)}), beam_width=5),
        make_leaf_beam(_lex("B", {"c2": ("k",)}), beam_width=5),
    )
    inv_tie = CommittedProtoInventory(
        request=CommitProtoInventoryArgs(
            node_id="P",
            child_node_ids=("A", "B"),
            commitments=(
                _commitment(("t", "k"), None, set_id="s-del", confidence=0.5),
                _commitment(("t", "k"), "t", set_id="s-keep", confidence=0.5),
            ),
            residue_policy=ResiduePolicy.DROP,
            summary="50/50 deletion tie",
        )
    )
    step_tie = ProtoInventoryAssembler(
        beam_width=5,
        beam_policy=BeamPolicy(
            normalize_column_outcomes=True,
            soft_unequal_alternatives=True,
        ),
    ).reconstruct("P", beams_2, inventory=inv_tie)
    assert len(step_tie.output_beam.distributions) == 1
    assert step_tie.output_beam.distributions[0].candidates[0].segments == ("t",)

    # 3. Non-tied explicit deletion under DROP still deletes the concept!
    inv_del = CommittedProtoInventory(
        request=CommitProtoInventoryArgs(
            node_id="P",
            child_node_ids=("A", "B"),
            commitments=(_commitment(("t", "k"), None, set_id="s-del", confidence=0.8),),
            residue_policy=ResiduePolicy.DROP,
            summary="explicit deletion",
        )
    )
    step_del = ProtoInventoryAssembler(
        beam_width=5,
        beam_policy=BeamPolicy(
            normalize_column_outcomes=True,
            soft_unequal_alternatives=True,
        ),
    ).reconstruct("P", beams_2, inventory=inv_del)
    assert step_del.output_beam.distributions == ()


# ---------------------------------------------------------------------------
# 5. RuleBasedReconstructor anchor boost on conservative retentions (1A #6 pt 2)
# ---------------------------------------------------------------------------


def test_rule_based_reconstructor_anchor_boost_on_conservative_retentions() -> None:
    # Child A has conservative retention ('p', 'a') matching anchor ('p', 'a') with 0 rules on A!
    # Child B has ('k', 'a') with 0 rules (does not match anchor).
    beams = (
        make_leaf_beam(_lex("A", {"c1": ("p", "a")}), beam_width=5),
        make_leaf_beam(_lex("B", {"c1": ("k", "a")}), beam_width=5),
    )
    anchor = LexicalForm(
        form_id="anc:c1",
        variety_id="PROTO",
        concept_id="c1",
        segments=("p", "a"),
    )
    step_scored = RuleBasedReconstructor(
        beam_width=5,
        anchor_policy=AnchorPolicy.SCORED,
        anchor_match_factor=100.0,
    ).reconstruct("PROTO", beams, rules=(), anchors=(anchor,))
    cands = {
        c.segments: c.probability
        for c in step_scored.output_beam.distributions[0].candidates
    }
    assert math.isclose(cands[("p", "a")], 100.0 / 101.0, abs_tol=1e-6)
    assert math.isclose(cands[("k", "a")], 1.0 / 101.0, abs_tol=1e-6)

    # Also symmetric when Child B innovates via a rule (t > p) vs Child A conservative retention (0 rules):
    beams_sym = (
        make_leaf_beam(_lex("A", {"c1": ("p", "a")}), beam_width=5),
        make_leaf_beam(_lex("B", {"c1": ("t", "a")}), beam_width=5),
    )
    rule_b = ReconstructionRule(
        rule=parse_rule("t > k"),
        source_child_ids=("B",),
        confidence=1.0,
    )
    step_sym = RuleBasedReconstructor(
        beam_width=5,
        anchor_policy=AnchorPolicy.SCORED,
        anchor_match_factor=50.0,
    ).reconstruct("PROTO", beams_sym, rules=(rule_b,), anchors=(anchor,))
    cands_sym = {
        c.segments: c.probability
        for c in step_sym.output_beam.distributions[0].candidates
    }
    assert math.isclose(cands_sym[("p", "a")], 50.0 / 51.0, abs_tol=1e-6)

    # AnchorPolicy.IGNORE awards zero boost:
    step_ign = RuleBasedReconstructor(
        beam_width=5,
        anchor_policy=AnchorPolicy.IGNORE,
        anchor_match_factor=100.0,
    ).reconstruct("PROTO", beams, rules=(), anchors=(anchor,))
    cands_ign = {
        c.segments: c.probability
        for c in step_ign.output_beam.distributions[0].candidates
    }
    assert math.isclose(cands_ign[("p", "a")], 0.5, abs_tol=1e-9)


# ---------------------------------------------------------------------------
# 6. Polytomy best-first _candidate_tuples & bounded RawCandidate (1B #1)
# ---------------------------------------------------------------------------


def test_candidate_tuples_best_first_polytomy_no_crash_and_mass_renormalization() -> None:
    # k=8 polytomy, 3 candidates each -> 3^8 = 6561 > MAX_UNIT_TUPLES (4096)
    probs = (0.7, 0.2, 0.1)
    distributions = []
    for child_idx in range(8):
        cid = f"C{child_idx}"
        cands = tuple(
            ReconstructionCandidate(
                candidate_id=f"{cid}:w:{rank}",
                segments=(f"s{rank}", "a"),
                probability=p,
                log_score=math.log(p),
                derivations=(
                    CandidateDerivation(derivation_id=f"d:{cid}:{rank}", child_candidate_ids=()),
                ),
            )
            for rank, p in enumerate(probs)
        )
        distributions.append(
            (cid, ConceptCandidateDistribution(concept_id="w", candidates=cands))
        )
    asm = ProtoInventoryAssembler(beam_width=5)
    info: dict = {}
    tuples = asm._candidate_tuples(distributions, preserve_all=True, truncation_info=info)
    assert len(tuples) == MAX_UNIT_TUPLES
    assert info["truncated"] is True
    assert 0.0 < info["retained_tuple_mass"] < 1.0
    assert info["renorm_shift"] > 0.0
    # Tuples must be in monotonically non-increasing order of summed log_score!
    scores = [math.fsum(entry[3] for entry in t) for t in tuples]
    assert scores == sorted(scores, reverse=True)
    # Top tuple is all rank-0 candidates (score = 8 * log(0.7))
    assert math.isclose(scores[0], 8 * math.log(0.7), abs_tol=1e-12)
    # Renormalized retained mass equals 1.0 (total_log_mass == 0.0)
    renorm_mass = sum(math.exp(sc + info["renorm_shift"]) for sc in scores)
    assert math.isclose(renorm_mass, 1.0, abs_tol=1e-9)


def test_polytomy_reconstruct_and_bounded_raw_materialization() -> None:
    # k=6 polytomy with 5 candidates each -> 5^6 = 15625 > MAX_UNIT_TUPLES (4096)
    child_ids = tuple(f"L{i}" for i in range(6))
    probs = (0.5, 0.2, 0.15, 0.1, 0.05)
    beams = []
    for cid in child_ids:
        cands = tuple(
            ReconstructionCandidate(
                candidate_id=f"{cid}:c1:{r}",
                segments=(chr(ord("a") + r), "t"),
                probability=p,
                log_score=math.log(p),
                derivations=(
                    CandidateDerivation(derivation_id=f"d:{cid}:{r}", child_candidate_ids=()),
                ),
            )
            for r, p in enumerate(probs)
        )
        beams.append(
            NodeBeamState(
                node_id=cid,
                beam_width=5,
                distributions=(
                    ConceptCandidateDistribution(concept_id="c1", candidates=cands),
                ),
            )
        )
    inv = CommittedProtoInventory(
        request=CommitProtoInventoryArgs(
            node_id="P",
            child_node_ids=child_ids,
            commitments=(
                _commitment(("t",) * 6, "t", children=child_ids, set_id="s-t"),
            ),
            residue_policy=ResiduePolicy.RETAIN_FROM_WITNESS,
            residue_witness_child_id="L0",
            summary="6-way polytomy",
        )
    )
    asm = ProtoInventoryAssembler(
        beam_width=5,
        max_candidate_tuples=128,
        beam_policy=BeamPolicy(
            normalize_column_outcomes=True,
            soft_unequal_alternatives=True,
            expand_single_unit_residue_ties=True,
        ),
    )
    step = asm.reconstruct("P", tuple(beams), inventory=inv)
    assert len(step.output_beam.distributions) == 1
    assert step.output_beam.distributions[0].candidates[0].segments == ("a", "t")
    assert "c1" in asm.last_truncated_tuple_concepts
    assert 0.0 < asm.last_retained_tuple_mass["c1"] < 1.0

    # Also test _expand_tied_outcomes bounded min-heap directly (15 binary tied cols = 32768 > 16):
    outcomes = tuple(
        ColumnOutcome(
            resolution=ColumnResolution(
                column_index=i,
                reflexes=("a", "b"),
                proto_segment="a",
                resolved_by="set",
                set_id=f"s{i}",
            ),
            log_mass=math.log(0.6),
            reading=frozenset({"a"}),
        )
        for i in range(15)
    )
    trunc = [0]
    variants = _expand_tied_outcomes(
        outcomes,
        None,
        policy=BeamPolicy(
            normalize_column_outcomes=True,
            soft_unequal_alternatives=True,
        ),
        truncation_counter=trunc,
        max_variants=32,
    )
    assert len(variants) == 32
    assert trunc[0] >= 1
    # Variant 0 is always the all-base ('a',)*15 variant!
    assert tuple(o.resolution.proto_segment for o in variants[0]) == ("a",) * 15


# ---------------------------------------------------------------------------
# 7. Beam tie-bucketing & Newick rotation invariance (1B #5)
# ---------------------------------------------------------------------------


def test_beam_tie_bucketing_immune_to_1ulp_noise_and_constant_shift() -> None:
    base = -0.6931471805599453
    # Candidate ('z', 'y') has +2e-16 noise above ('a', 'b'), strictly within TIE_BREAK_EPSILON (1e-9).
    for shift in (0.0, 17.3, -1000.0):
        raw = [
            (
                ("z", "y"),
                base + 2e-16 + shift,
                CandidateDerivation(derivation_id="dz", child_candidate_ids=()),
            ),
            (
                ("a", "b"),
                base + shift,
                CandidateDerivation(derivation_id="da", child_candidate_ids=()),
            ),
        ]
        dist = normalize_and_prune("P", "c1", raw, beam_width=2)
        assert [c.segments for c in dist.candidates] == [("a", "b"), ("z", "y")]


def test_rule_based_reconstructor_polytomy_invariant_under_newick_sibling_rotations() -> None:
    # 4-way polytomy with beam_width=2 forces intermediate pruning after each child!
    def _beam(cid: str, weighted: list[tuple[tuple[str, ...], float]]) -> NodeBeamState:
        cands = tuple(
            ReconstructionCandidate(
                candidate_id=f"{cid}:w:{idx}",
                segments=segs,
                probability=p,
                log_score=math.log(p),
                derivations=(
                    CandidateDerivation(derivation_id=f"d:{cid}:{idx}", child_candidate_ids=()),
                ),
            )
            for idx, (segs, p) in enumerate(weighted)
        )
        return NodeBeamState(
            node_id=cid,
            beam_width=3,
            distributions=(
                ConceptCandidateDistribution(concept_id="w", candidates=cands),
            ),
        )

    b_map = {
        "A": _beam("A", [(("p", "a"), 0.5), (("b", "a"), 0.3), (("m", "a"), 0.2)]),
        "B": _beam("B", [(("k", "a"), 0.5), (("b", "a"), 0.3), (("m", "a"), 0.2)]),
        "C": _beam("C", [(("b", "a"), 0.5), (("p", "a"), 0.3), (("t", "a"), 0.2)]),
        "D": _beam("D", [(("m", "a"), 0.5), (("b", "a"), 0.3), (("p", "a"), 0.2)]),
    }
    rec = RuleBasedReconstructor(beam_width=2)
    baseline = None
    for perm in (
        ("A", "B", "C", "D"),
        ("D", "C", "B", "A"),
        ("C", "A", "D", "B"),
        ("B", "D", "A", "C"),
    ):
        step = rec.reconstruct("ROOT", tuple(b_map[cid] for cid in perm))
        summary = [
            (c.segments, round(c.probability, 12))
            for c in step.output_beam.distributions[0].candidates
        ]
        if baseline is None:
            baseline = summary
        else:
            assert summary == baseline


# ---------------------------------------------------------------------------
# 8. Traverser persisted fallback_tainted provenance (1B #6)
# ---------------------------------------------------------------------------


class _FailingXReconstructor:
    def __init__(self) -> None:
        self._inner = RuleBasedReconstructor(beam_width=3)

    def reconstruct(self, parent_node_id, children, **kwargs) -> ReconstructionStep:
        step = self._inner.reconstruct(parent_node_id, children, **kwargs)
        if parent_node_id == "X":
            return step.model_copy(
                update={
                    "diagnostics": step.diagnostics.model_copy(
                        update={"failure_fallback": True}
                    )
                }
            )
        return step


def test_traverser_persists_fallback_tainted_provenance_for_ancestors() -> None:
    dataset = ingest_payload(
        WorkbenchPayload(
            lexicons=(
                _lex("A", {"w": ("p", "a")}),
                _lex("B", {"w": ("f", "a")}),
                _lex("C", {"w": ("f", "a")}),
            ),
            newick="((A,B)X,C)ROOT;",
        )
    )
    checkpointed: list[str] = []
    traverser = TreeTraverser(beam_width=3, reconstructor=_FailingXReconstructor())
    snapshot = traverser.traverse(
        dataset,
        on_step_complete=lambda step: checkpointed.append(step.parent_node_id),
    )
    # Neither X nor its ancestor ROOT is checkpointed:
    assert checkpointed == []
    # Direct failure_fallback stays True on X and False on ROOT:
    by_node = {s.parent_node_id: s for s in snapshot.steps}
    assert by_node["X"].diagnostics.failure_fallback is True
    assert by_node["ROOT"].diagnostics.failure_fallback is False
    # Ancestor fallback provenance persists after traverse() returns AND is derivable from snapshot.steps!
    assert traverser.last_fallback_tainted_nodes == frozenset({"X", "ROOT"})
    assert traverser.last_fallback_tainted_sources == {"X": ("X",), "ROOT": ("X",)}
    assert fallback_tainted_by_node(snapshot.steps) == {"X": ("X",), "ROOT": ("X",)}
