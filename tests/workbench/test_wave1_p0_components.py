"""Unit and integration tests for Wave 1 P0:
Unit Co-Occurrence Connected Components & Split-Cognate Unification Ergonomics.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from cognate_reconstruction.agent.context import AgentContext
from cognate_reconstruction.agent.reconstructor import _apply_overlay
from cognate_reconstruction.agent.schemas import (
    DisjointUnitComponent,
    GetAlignmentsArgs,
    LLMToolCall,
    SplitCognateConceptSummary,
    SummarizeCorrespondencesResult,
    TestProtoAssemblyResult as ProtoAssemblyResult,
)
from cognate_reconstruction.agent.tools import default_tool_registry
from cognate_reconstruction.agent.tools.inventory_evidence import node_inventory
from cognate_reconstruction.agent.tools.proto_assembly import assemble_node
from cognate_reconstruction.alignment.lingpy_adapter import LingPyAligner
from cognate_reconstruction.alignment.units import (
    concept_unit_components,
    describe_split_cognate_concepts,
    effective_cognate_set_ids,
    evidence_map,
    source_analyses,
)
from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
    VertexGeminiConfig,
)
from cognate_reconstruction.schemas.evidence import (
    EvidencePiece,
    FormAnalysis,
    PieceSource,
    UnitOrderClaim,
    digest,
)
from cognate_reconstruction.schemas.inventory import (
    CorrespondenceCommitment,
    ProtoInventorySpec,
    ResiduePolicy,
)
from cognate_reconstruction.schemas.lexicon import (
    CognateMembership,
    ConceptMetadata,
    LanguageLexicon,
    LexicalForm,
)
from cognate_reconstruction.traversal.assembler import ProtoInventoryAssembler
from cognate_reconstruction.traversal.beam import (
    BeamPolicy,
    beam_to_lexicon,
    decided_by_tie_break,
    make_leaf_beam,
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


def _exec(
    ctx: AgentContext,
    name: str,
    call_id: str,
    *,
    protocol: str = "stored-hypothesis",
    **arguments,
):
    reg = default_tool_registry(inventory_protocol=protocol)
    return reg.execute(
        LLMToolCall(call_id=call_id, name=name, arguments=arguments), ctx
    )


# ---------------------------------------------------------------------------
# 1. Co-occurrence graph & conservative `whole:unknown` matrix
# ---------------------------------------------------------------------------


def test_whole_unknown_and_polymorphemic_component_matrix() -> None:
    child_ids = ("A", "B", "C")

    # (a) All `whole:unknown`: |V| == 1 -> 1 component.
    f_a = _whole_form("A", "c1", ("p", "a"), None)
    f_b = _whole_form("B", "c1", ("b", "a"), None)
    comps = concept_unit_components(
        {"A": (f_a,), "B": (f_b,)},
        ("A", "B"),
        get_analysis=lambda f: source_analyses(f)[0],
    )
    assert len(comps) == 1
    assert comps[0].unit_ids == frozenset({"whole:unknown"})
    assert comps[0].attesting_child_ids == ("A", "B")

    # (b) Strict epistemic separation: `whole:unknown` NEVER silently merges with `cog:1`.
    f_a1 = _whole_form("A", "c1", ("p", "a"), "1")
    f_b_unk = _whole_form("B", "c1", ("b", "a"), None)
    comps2 = concept_unit_components(
        {"A": (f_a1,), "B": (f_b_unk,)},
        ("A", "B"),
        get_analysis=lambda f: source_analyses(f)[0],
    )
    assert len(comps2) == 2
    assert [c.unit_ids for c in comps2] == [
        frozenset({"cog:1"}),
        frozenset({"whole:unknown"}),
    ]
    assert [c.attesting_child_ids for c in comps2] == [("A",), ("B",)]

    # (c) `all_whole` with {"whole:unknown", "cog:1", "cog:2"} (|V| == 3) -> 3 components:
    #     `whole:unknown` NEVER transitively glues disjoint explicit cognate sets!
    f_c2 = _whole_form("C", "c1", ("k", "o"), "2")
    comps3 = concept_unit_components(
        {"A": (f_a1,), "B": (f_b_unk,), "C": (f_c2,)},
        child_ids,
        get_analysis=lambda f: source_analyses(f)[0],
    )
    assert len(comps3) == 3
    assert [c.unit_ids for c in comps3] == [
        frozenset({"cog:1"}),
        frozenset({"whole:unknown"}),
        frozenset({"cog:2"}),
    ]

    # (d) Polymorphemic form + `whole:unknown` -> 2 components (never glued).
    f_poly = _piece_form(
        "A",
        "c1",
        ("p", "a", "+", "k", "i"),
        (
            ("cog:10", "10", "cognate", (0, 1)),
            ("boundary:10:20:+", None, "boundary", (2,)),
            ("cog:20", "20", "cognate", (3, 4)),
        ),
    )
    comps_poly_unk = concept_unit_components(
        {"A": (f_poly,), "B": (f_b_unk,)},
        ("A", "B"),
        get_analysis=lambda f: source_analyses(f)[0],
    )
    assert len(comps_poly_unk) == 2
    assert frozenset({"whole:unknown"}) in [c.unit_ids for c in comps_poly_unk]

    # (e) Polymorphemic sharing one unit (`[A, +, B]` and `[A]`) -> 1 component.
    f_simplex_10 = _piece_form(
        "B", "c1", ("b", "a"), (("cog:10", "10", "cognate", (0, 1)),)
    )
    comps_shared = concept_unit_components(
        {"A": (f_poly,), "B": (f_simplex_10,)},
        ("A", "B"),
        get_analysis=lambda f: source_analyses(f)[0],
    )
    assert len(comps_shared) == 1
    assert comps_shared[0].attesting_child_ids == ("A", "B")

    # (f) Disjoint compounds (`[10, +, 20]` vs `[30, +, 40]`) -> 2 components.
    f_poly2 = _piece_form(
        "B",
        "c1",
        ("t", "u", "+", "n", "a"),
        (
            ("cog:30", "30", "cognate", (0, 1)),
            ("boundary:30:40:+", None, "boundary", (2,)),
            ("cog:40", "40", "cognate", (3, 4)),
        ),
    )
    comps_disjoint = concept_unit_components(
        {"A": (f_poly,), "B": (f_poly2,)},
        ("A", "B"),
        get_analysis=lambda f: source_analyses(f)[0],
    )
    assert len(comps_disjoint) == 2


# ---------------------------------------------------------------------------
# 2. Burmish `*doghund` chimera elimination (1382 NEEDLE, 1274, binary tie, anchor)
# ---------------------------------------------------------------------------


def test_burmish_needle_1382_and_1274_zero_chimera_and_clade_ranking() -> None:
    """Reproduces B08 `burmic` 1382 (NEEDLE) and 1274: zero `*ap⁵⁵ap⁵⁵` or `*tɕʰɔ³¹³⁵` chimeras."""
    achang = _lex(
        "hillburmish:AchangLongchuan",
        _whole_form("hillburmish:AchangLongchuan", "1382", ("a", "p", "⁵⁵"), "932"),
        _whole_form("hillburmish:AchangLongchuan", "1274", ("tɕʰ", "ɔ", "³¹"), "605"),
    )
    xiandao = _lex(
        "hillburmish:Xiandao",
        _whole_form("hillburmish:Xiandao", "1382", ("a", "p", "⁵⁵"), "930"),
        _whole_form("hillburmish:Xiandao", "1274", ("tɕʰ", "ɔ", "³⁵"), "603"),
    )
    rangoon = _lex(
        "hillburmish:Rangoon",
        _whole_form("hillburmish:Rangoon", "1382", ("ɑ", "ʔ", "⁴"), "930"),
        _whole_form("hillburmish:Rangoon", "1274", ("tɕʰ", "ɔ", "²²"), "603"),
    )
    child_lexicons = (achang, xiandao, rangoon)
    ctx = AgentContext(
        node_id="burmic",
        child_lexicons=child_lexicons,
        aligner=LingPyAligner(),
    )

    inv, reading = node_inventory(ctx, segmentation_overlay_id=None, alignment_overlay_id=None)
    # 1-daughter disjoint components (cog:932, cog:605) must NOT pollute evidence_map!
    all_scopes = {s.scope_id for s in inv.sets}
    assert "cog:930" in all_scopes
    assert "cog:603" in all_scopes
    assert "cog:932" not in all_scopes
    assert "cog:605" not in all_scopes

    # Commit all 3 columns of cog:930 (a, p, ⁵⁵) at confidence 0.95, and ONLY tone of cog:603 (³⁵).
    commitments = []
    for s in inv.sets:
        if s.scope_id == "cog:930":
            proto = s.segments[1]  # Xiandao's a / p / ⁵⁵
            commitments.append(
                CorrespondenceCommitment(
                    set_id=s.set_id,
                    reflexes=s.segments,
                    proto_segment=proto,
                    support=s.support,
                    confidence=0.95,
                    rationale="burmic needle cog:930",
                    directionality_rationale="control",
                )
            )
        elif s.scope_id == "cog:603" and s.segments == (None, "³⁵", "²²"):
            commitments.append(
                CorrespondenceCommitment(
                    set_id=s.set_id,
                    reflexes=s.segments,
                    proto_segment="³⁵",
                    support=s.support,
                    confidence=0.95,
                    rationale="burmic 1274 tone cog:603",
                    directionality_rationale="control",
                )
            )

    spec = ProtoInventorySpec(
        child_node_ids=ctx.child_ids,
        commitments=tuple(commitments),
        residue_policy=ResiduePolicy.RETAIN_FROM_WITNESS,
        residue_witness_child_id="hillburmish:AchangLongchuan",
    )
    step, _committed = assemble_node(
        ctx, spec, node_id="burmic", segmentation_overlay_id=None
    )
    by_concept = {d.concept_id: d for d in step.output_beam.distributions}

    # Concept 1382 (NEEDLE): ZERO `*ap⁵⁵ap⁵⁵` chimera!
    # 2-daughter committed cog:930 beats 1-daughter pass-through cog:932 (~0.884 vs ~0.116),
    # and BOTH etymons stay cleanly retained with distinct compatibility keys.
    d1382 = by_concept["1382"]
    assert len(d1382.candidates) == 2
    assert d1382.candidates[0].segments == ("a", "p", "⁵⁵")
    assert d1382.candidates[0].analysis.pieces[0].unit_id == "cog:930"
    assert d1382.candidates[1].segments == ("a", "p", "⁵⁵")
    assert d1382.candidates[1].analysis.pieces[0].unit_id == "cog:932"
    expected_p0 = (2.0 * 0.95) / (2.0 * 0.95 + 1.0 * 0.25 * math.exp(1e-6))
    assert math.isclose(d1382.candidates[0].probability, expected_p0, abs_tol=1e-4)

    # Concept 1274: ZERO `*tɕʰɔ³¹³⁵` chimera!
    d1274 = by_concept["1274"]
    assert all(len(c.segments) <= 3 for c in d1274.candidates)
    assert ("tɕʰ", "ɔ", "³¹", "³⁵") not in {c.segments for c in d1274.candidates}
    assert ("tɕʰ", "ɔ", "³¹") in {c.segments for c in d1274.candidates}


def test_binary_equal_arity_split_witness_tie_break_and_anchor_boost() -> None:
    """1-vs-1 binary split honors witness under retain_from_witness, ties under drop, and preserves anchor boost."""
    lex_a = _lex(
        "A",
        _whole_form("A", "c1", ("p", "a"), "1"),
        _whole_form("A", "c2", ("t", "i"), "shared"),
    )
    lex_b = _lex(
        "B",
        _whole_form("B", "c1", ("k", "o"), "2"),
        _whole_form("B", "c2", ("t", "i"), "shared"),
    )
    ctx = AgentContext(node_id="P", child_lexicons=(lex_a, lex_b), aligner=LingPyAligner())
    inv, _ = node_inventory(ctx, segmentation_overlay_id=None, alignment_overlay_id=None)
    commitments = tuple(
        CorrespondenceCommitment(
            set_id=s.set_id,
            reflexes=s.segments,
            proto_segment=s.segments[0],
            support=s.support,
            confidence=1.0,
            rationale="identity",
        )
        for s in inv.sets
    )

    # Under retain_from_witness="B", B's component wins top-1 at ~0.50000025 while retaining A at ~0.49999975.
    spec_ret = ProtoInventorySpec(
        child_node_ids=("A", "B"),
        commitments=commitments,
        residue_policy=ResiduePolicy.RETAIN_FROM_WITNESS,
        residue_witness_child_id="B",
    )
    step_ret, _ = assemble_node(ctx, spec_ret, node_id="P", segmentation_overlay_id=None)
    d_ret = next(d for d in step_ret.output_beam.distributions if d.concept_id == "c1")
    assert d_ret.candidates[0].segments == ("k", "o")
    assert d_ret.candidates[1].segments == ("p", "a")
    assert math.isclose(d_ret.candidates[0].probability, 0.5, abs_tol=1e-5)

    # Under drop, exact honest tie (decided_by_tie_break=True).
    spec_drop = ProtoInventorySpec(
        child_node_ids=("A", "B"),
        commitments=commitments,
        residue_policy=ResiduePolicy.DROP,
    )
    step_drop, committed_drop = assemble_node(
        ctx, spec_drop, node_id="P", segmentation_overlay_id=None
    )
    d_drop = next(d for d in step_drop.output_beam.distributions if d.concept_id == "c1")
    assert decided_by_tie_break(d_drop) is True
    assert math.isclose(d_drop.candidates[0].probability, 0.5, abs_tol=1e-9)

    # Anchor boost stays un-normalized across components: matching anchor for ("p", "a") lifts A cleanly!
    anchor = LexicalForm(
        form_id="anc:c1", variety_id="P", concept_id="c1", segments=("p", "a")
    )
    asm = ProtoInventoryAssembler(
        aligner=LingPyAligner(),
        beam_width=5,
        anchor_policy="scored",
        anchor_match_factor=10.0,
    )
    step_anc = asm.reconstruct(
        "P",
        (make_leaf_beam(lex_a, beam_width=5), make_leaf_beam(lex_b, beam_width=5)),
        inventory=committed_drop,
        anchors=(anchor,),
    )
    d_anc = next(d for d in step_anc.output_beam.distributions if d.concept_id == "c1")
    assert d_anc.candidates[0].segments == ("p", "a")
    assert d_anc.candidates[0].probability > 0.85


# ---------------------------------------------------------------------------
# 3. `unit_orders` intra-component reconciliation without cross-component edges
# ---------------------------------------------------------------------------


def test_unit_orders_reconciles_within_component_without_gluing_disjoint_component() -> None:
    # A and B share compound {root, affix} in conflicting order; C has unrelated whole unit cog:other.
    a = _lex(
        "A",
        _piece_form(
            "A",
            "c1",
            ("p", "a"),
            (("cog:root", "root", "cognate", (0,)), ("cog:affix", "affix", "cognate", (1,))),
        ),
    )
    b = _lex(
        "B",
        _piece_form(
            "B",
            "c1",
            ("a", "f"),
            (("cog:affix", "affix", "cognate", (0,)), ("cog:root", "root", "cognate", (1,))),
        ),
    )
    c = _lex("C", _whole_form("C", "c1", ("k", "o"), "other"))

    # Without unit_orders, conflicting order inside {cog:root, cog:affix} raises ValueError.
    with pytest.raises(ValueError, match="conflicting unit orders"):
        evidence_map((a, b, c), LingPyAligner())

    # Valid intra-component unit_order succeeds and leaves cog:other untouched (not glued!).
    good_order = UnitOrderClaim(
        concept_id="c1",
        unit_ids=("cog:root", "cog:affix"),
        rationale="root precedes affix in proto-order",
    )
    reading, work = evidence_map((a, b, c), LingPyAligner(), unit_orders=(good_order,))
    assert work.candidate_tuples == 1
    assert len(reading.alignments) == 1
    assert [col.unit_id for col in reading.alignments[0].evidence_columns] == [
        "cog:root",
        "cog:affix",
    ]
    # C is missing from the aligned {cog:root, cog:affix} component (never concatenated!).
    c_member = next(m for m in reading.alignments[0].members if m.variety_id == "C")
    assert c_member.form_id == "missing:C"
    assert c_member.aligned_segments == (None, None)

    # R03b: unit_order that omits a unit from a component it touches is refused.
    incomplete_order = UnitOrderClaim(
        concept_id="c1",
        unit_ids=("cog:root",),
        rationale="incomplete",
    )
    with pytest.raises(ValueError, match="must include"):
        evidence_map((a, b, c), LingPyAligner(), unit_orders=(incomplete_order,))

    # R03b: unit_order naming only a non-aligned 1-child component is refused.
    unrelated_order = UnitOrderClaim(
        concept_id="c1",
        unit_ids=("cog:other",),
        rationale="unrelated 1-child component",
    )
    with pytest.raises(ValueError, match="does not match any multi-child aligned component"):
        evidence_map((a, b, c), LingPyAligner(), unit_orders=(unrelated_order,))


# ---------------------------------------------------------------------------
# 4. Single-component bit-for-bit `evidence_revision` invariance
# ---------------------------------------------------------------------------


def test_single_component_evidence_revision_is_bit_for_bit_unchanged() -> None:
    lex_a = _lex("A", _whole_form("A", "c1", ("p", "a"), "1"))
    lex_b = _lex("B", _whole_form("B", "c1", ("f", "a"), "1"))
    aligner = LingPyAligner()
    reading, _ = evidence_map((lex_a, lex_b), aligner)

    # Recompute exact pre-P0 revision payload (no p0_components_v1 tag).
    from cognate_reconstruction.alignment.units import (
        alignment_identity,
        expanded_lexicons,
        semantic_form,
    )

    canonical = expanded_lexicons(
        tuple(
            beam_to_lexicon(make_leaf_beam(lex, beam_width=1))
            for lex in (lex_a, lex_b)
        )
    )
    legacy_revision = digest(
        [
            alignment_identity(aligner),
            ("A", "B"),
            [
                (
                    l.variety_id,
                    sorted([(f.concept_id, semantic_form(f)) for f in l.forms], key=digest),
                )
                for l in canonical
            ],
            (None, None),
            [],
            [],
        ]
    )
    assert reading.evidence_revision == legacy_revision

    # Multi-component node MUST change evidence_revision via p0_components_v1 tag.
    lex_b_split = _lex("B", _whole_form("B", "c1", ("f", "a"), "2"))
    reading_split, _ = evidence_map((lex_a, lex_b_split), aligner)
    canonical_split = expanded_lexicons(
        tuple(
            beam_to_lexicon(make_leaf_beam(lex, beam_width=1))
            for lex in (lex_a, lex_b_split)
        )
    )
    pre_p0_split_rev = digest(
        [
            alignment_identity(aligner),
            ("A", "B"),
            [
                (
                    l.variety_id,
                    sorted(
                        [(f.concept_id, semantic_form(f)) for f in l.forms], key=digest
                    ),
                )
                for l in canonical_split
            ],
            (None, None),
            [],
            [],
        ]
    )
    assert reading_split.evidence_revision != pre_p0_split_rev


# ---------------------------------------------------------------------------
# 5. `split_cognate_concepts` diagnostics serialization & schema/wire checks
# ---------------------------------------------------------------------------


def test_split_cognate_concepts_serialization_and_schema_docs() -> None:
    # Zero-split node: completely omitted from JSON on survey, full preview, and summary preview!
    ctx_clean = AgentContext(
        node_id="P",
        child_lexicons=(
            _lex("A", _whole_form("A", "c1", ("p", "a"), "1")),
            _lex("B", _whole_form("B", "c1", ("f", "a"), "1")),
        ),
        aligner=LingPyAligner(),
    )
    s_clean = _exec(ctx_clean, "summarize_correspondences", "s0", include_outgroup=False)
    assert s_clean.ok, s_clean.error
    assert "split_cognate_concepts" not in s_clean.result
    assert "split_cognate_concept_count" not in s_clean.result

    p_clean = _exec(
        ctx_clean,
        "test_proto_assembly",
        "p0",
        choices=[],
        residue_policy="retain_from_witness",
        residue_witness_child_id="A",
    )
    assert p_clean.ok, p_clean.error
    assert "split_cognate_concepts" not in p_clean.result
    assert "split_cognate_concept_count" not in p_clean.result
    full_obj = ctx_clean.assembly_validations["p0"]
    dumped_full = full_obj.model_dump(mode="json")
    assert "split_cognate_concepts" not in dumped_full
    assert "split_cognate_concept_count" not in dumped_full

    # Split node: deterministically populated on survey AND preview, omitted when respect_cognate_sets=False.
    ctx_split = AgentContext(
        node_id="P",
        child_lexicons=(
            _lex(
                "A",
                _whole_form("A", "c_split", ("a", "p"), "932"),
                _whole_form("A", "c_same", ("m", "a"), "100"),
            ),
            _lex(
                "B",
                _whole_form("B", "c_split", ("a", "p"), "930"),
                _whole_form("B", "c_same", ("m", "a"), "100"),
            ),
            _lex(
                "C",
                _whole_form("C", "c_split", ("ɑ", "ʔ"), "930"),
                _whole_form("C", "c_same", ("m", "a"), "100"),
            ),
        ),
        aligner=LingPyAligner(),
    )
    s_split = _exec(ctx_split, "summarize_correspondences", "s1", include_outgroup=False)
    assert s_split.ok, s_split.error
    assert s_split.result["split_cognate_concept_count"] == 1
    entry = s_split.result["split_cognate_concepts"][0]
    assert entry["concept_id"] == "c_split"
    assert entry["component_count"] == 2
    # Ordered by descending attesting node count: 2-node cog:930 first, 1-node cog:932 second.
    assert entry["components"][0]["unit_ids"] == ["cog:930"]
    assert entry["components"][0]["node_ids"] == ["B", "C"]
    assert entry["components"][1]["unit_ids"] == ["cog:932"]
    assert entry["components"][1]["node_ids"] == ["A"]

    # respect_cognate_sets=False omits split_cognate_concepts.
    s_legacy = _exec(
        ctx_split,
        "summarize_correspondences",
        "s2",
        respect_cognate_sets=False,
        include_outgroup=False,
    )
    assert s_legacy.ok, s_legacy.error
    assert "split_cognate_concepts" not in s_legacy.result

    # Scoped preview respects concept_ids.
    p_scoped_clean = _exec(
        ctx_split,
        "test_proto_assembly",
        "p1",
        choices=[],
        concept_ids=["c_same"],
        residue_policy="retain_from_witness",
        residue_witness_child_id="A",
    )
    assert p_scoped_clean.ok
    assert "split_cognate_concepts" not in p_scoped_clean.result

    p_full_split = _exec(
        ctx_split,
        "test_proto_assembly",
        "p2",
        choices=[],
        residue_policy="retain_from_witness",
        residue_witness_child_id="A",
    )
    assert p_full_split.ok
    assert p_full_split.result["split_cognate_concept_count"] == 1
    assert p_full_split.result["split_cognate_concepts"][0]["concept_id"] == "c_split"

    # Schema validators enforce count/list pairing.
    with pytest.raises(ValueError, match="split_cognate_concepts"):
        SummarizeCorrespondencesResult(
            node_ids=("A", "B"),
            alignment_count=0,
            total_set_count=0,
            suppressed_below_min_support=0,
            matched_set_count=0,
            min_support=1,
            sets=(),
            split_cognate_concept_count=1,
        )
    with pytest.raises(ValueError, match="split_cognate_concepts"):
        ProtoAssemblyResult(
            validation_call_id="v1",
            split_cognate_concepts=(
                SplitCognateConceptSummary(
                    concept_id="c1",
                    component_count=2,
                    components=(
                        DisjointUnitComponent(
                            unit_ids=("cog:1",), node_ids=("A",), form_count=1
                        ),
                        DisjointUnitComponent(
                            unit_ids=("cog:2",), node_ids=("B",), form_count=1
                        ),
                    ),
                ),
            ),
        )

    # Every field of new models carries a description, and Gemini tool declarations compile cleanly.
    for cls in (DisjointUnitComponent, SplitCognateConceptSummary):
        for fname, finfo in cls.model_fields.items():
            assert finfo.description, f"{cls.__name__}.{fname} missing description"
    gemini = VertexGeminiConfig()
    for proto in ("stored-hypothesis", "full-payload"):
        defs = default_tool_registry(inventory_protocol=proto).definitions()
        ga_def = next(d for d in defs if d.name == "get_alignments").model_dump(mode="json")
        declarations = gemini._map_function(
            value=[
                {
                    "type": "function",
                    "function": {
                        "name": ga_def["name"],
                        "description": ga_def["description"],
                        "parameters": json.loads(json.dumps(ga_def["parameters"])),
                    },
                }
            ],
            optional_params={},
        )[0]["function_declarations"]
        assert "cognate_set_ids" in declarations[0]["parameters"]["properties"]


# ---------------------------------------------------------------------------
# 6. `effective_cognate_set_ids`, `get_alignments(cognate_set_ids=...)`,
#    `search_forms(cognate_set_ids=...)`, and `segment_morphemes` boundary polish
# ---------------------------------------------------------------------------


def test_beam_to_lexicon_cognate_filtering_and_boundary_kind_polish() -> None:
    # Build child lexicons through `beam_to_lexicon` (exact live-run representation where
    # raw `form.cognate_set_id` is None and cognate provenance lives ONLY on `form.analysis`).
    raw_a = _lex(
        "A",
        _whole_form("A", "1382", ("a", "p", "⁵⁵"), "932"),
        _whole_form("A", "100", ("m", "a"), "500"),
    )
    raw_b = _lex(
        "B",
        _whole_form("B", "1382", ("a", "p", "⁵⁵"), "930"),
        _whole_form("B", "100", ("m", "a"), "500"),
    )
    raw_c = _lex(
        "C",
        _whole_form("C", "1382", ("ɑ", "ʔ", "⁴"), "930"),
        _whole_form("C", "100", ("m", "a"), "500"),
    )
    child_beams = tuple(make_leaf_beam(l, beam_width=5) for l in (raw_a, raw_b, raw_c))
    child_lexicons = tuple(beam_to_lexicon(b) for b in child_beams)

    # Verify the bug condition: raw `form.cognate_set_ids` is empty on `beam_to_lexicon` forms,
    # while `effective_cognate_set_ids` recovers the exact cognate IDs!
    f_a_1382 = next(f for f in child_lexicons[0].forms if f.concept_id == "1382")
    assert f_a_1382.cognate_set_ids == ()
    assert effective_cognate_set_ids(f_a_1382) == ("932",)

    anchor_1382 = LexicalForm(
        form_id="anc:1382", variety_id="P", concept_id="1382", segments=("a", "p", "⁵⁵")
    )
    anchor_100 = LexicalForm(
        form_id="anc:100", variety_id="P", concept_id="100", segments=("m", "a")
    )
    ctx = AgentContext(
        node_id="burmic",
        child_lexicons=child_lexicons,
        child_beams=child_beams,
        aligner=LingPyAligner(),
        concepts=(
            ConceptMetadata(concept_id="1382", gloss="needle"),
            ConceptMetadata(concept_id="100", gloss="mother"),
        ),
        anchors=(anchor_1382, anchor_100),
    )

    # search_forms matches BOTH bare `<id>` and `cog:<id>` on beam_to_lexicon forms!
    sf_bare = _exec(ctx, "search_forms", "sf1", cognate_set_ids=["932"])
    assert sf_bare.ok, sf_bare.error
    assert sf_bare.result["total_match_count"] == 1
    assert sf_bare.result["hits"][0]["form"]["form_id"] == f_a_1382.form_id

    sf_prefixed = _exec(ctx, "search_forms", "sf2", cognate_set_ids=["cog:930"])
    assert sf_prefixed.ok, sf_prefixed.error
    assert sf_prefixed.result["total_match_count"] == 2
    assert {h["node_id"] for h in sf_prefixed.result["hits"]} == {"B", "C"}

    # get_alignments accepts cognate_set_ids alone (mixing bare and cog: prefix) with respect_cognate_sets=False!
    ga = _exec(
        ctx,
        "get_alignments",
        "ga1",
        node_ids=["A", "B", "C"],
        cognate_set_ids=["932", "cog:930"],
        respect_cognate_sets=False,
    )
    assert ga.ok, ga.error
    alns = ga.result["alignment_map"]["alignments"]
    assert len(alns) == 1
    assert alns[0]["concept_id"] == "1382"
    assert len(alns[0]["members"]) == 3

    # include_anchors=True with cognate_set_ids filters anchors to matched concepts only!
    ga_anc = _exec(
        ctx,
        "get_alignments",
        "ga2",
        node_ids=["A", "B", "C"],
        cognate_set_ids=["932", "930"],
        respect_cognate_sets=False,
        include_anchors=True,
    )
    assert ga_anc.ok, ga_anc.error
    anc_alns = ga_anc.result["alignment_map"]["alignments"]
    assert [a["concept_id"] for a in anc_alns] == ["1382"]

    # GetAlignmentsArgs rejects duplicate cognate_set_ids and empty selectors.
    with pytest.raises(ValueError, match="cognate_set_ids must be unique"):
        GetAlignmentsArgs(node_ids=("A", "B"), cognate_set_ids=("930", "930"))
    with pytest.raises(ValueError, match="cognate_set_ids"):
        GetAlignmentsArgs(node_ids=("A", "B"))

    # segment_morphemes boundary polish: kind="boundary" when cognate_set_id is None and tokens are in {'+', '-'}.
    seg_res = _exec(
        ctx,
        "segment_morphemes",
        "seg-boundary",
        segmentations=[
            {
                "form_id": f_a_1382.form_id,
                "segments": ["a", "+", "p", "⁵⁵"],
                "analysis_claim": [
                    {"unit_id": "u1", "cognate_set_id": None, "segment_indices": [0]},
                    {"unit_id": "b1", "cognate_set_id": None, "segment_indices": [1]},
                    {"unit_id": "cog:932", "cognate_set_id": "932", "segment_indices": [2, 3]},
                ],
            }
        ],
        rationale="test boundary kind classification",
    )
    assert seg_res.ok, seg_res.error
    pieces = seg_res.result["forms"][0]["analysis"]["pieces"]
    assert [p["kind"] for p in pieces] == ["unknown", "boundary", "cognate"]


# ---------------------------------------------------------------------------
# 7. Full end-to-end 3-step split-cognate unification -> commit -> _apply_overlay
# ---------------------------------------------------------------------------


def test_end_to_end_3_step_split_cognate_unification_and_apply_overlay() -> None:
    """Full 3-step workflow: inspect -> segment_morphemes unify -> re-survey -> preview -> commit -> _apply_overlay."""
    raw_a = _lex("Achang", _whole_form("Achang", "1382", ("a", "p", "⁵⁵"), "932"))
    raw_b = _lex("Xiandao", _whole_form("Xiandao", "1382", ("a", "p", "⁵⁵"), "930"))
    raw_c = _lex("Rangoon", _whole_form("Rangoon", "1382", ("ɑ", "ʔ", "⁴"), "930"))
    child_beams = tuple(make_leaf_beam(l, beam_width=5) for l in (raw_a, raw_b, raw_c))
    child_lexicons = tuple(beam_to_lexicon(b) for b in child_beams)
    ctx = AgentContext(
        node_id="burmic",
        child_lexicons=child_lexicons,
        child_beams=child_beams,
        aligner=LingPyAligner(),
        concepts=(ConceptMetadata(concept_id="1382", gloss="needle"),),
    )

    # Step 1: Survey surfaces `1382` in `split_cognate_concepts`; inspect via `search_forms` + `get_alignments`.
    s0 = _exec(ctx, "summarize_correspondences", "s0", min_support=1, include_outgroup=False)
    assert s0.ok, s0.error
    assert s0.result["split_cognate_concept_count"] == 1
    assert s0.result["split_cognate_concepts"][0]["concept_id"] == "1382"

    sf = _exec(ctx, "search_forms", "sf0", concept_ids=["1382"])
    assert sf.ok, sf.error
    achang_hit = next(h for h in sf.result["hits"] if h["node_id"] == "Achang")
    achang_form_id = achang_hit["form"]["form_id"]
    achang_segments = achang_hit["form"]["segments"]
    assert achang_segments == ["a", "p", "⁵⁵"]

    ga = _exec(
        ctx,
        "get_alignments",
        "ga0",
        node_ids=["Achang", "Xiandao", "Rangoon"],
        cognate_set_ids=["930", "932"],
        respect_cognate_sets=False,
    )
    assert ga.ok, ga.error
    assert len(ga.result["alignment_map"]["alignments"]) == 1

    # Negative check: omitting `cognate_set_id` while setting `unit_id="cog:930"` triggers conflict error on survey.
    bad_seg = _exec(
        ctx,
        "segment_morphemes",
        "seg-bad",
        segmentations=[
            {
                "form_id": achang_form_id,
                "segments": achang_segments,
                "analysis_claim": [
                    {
                        "unit_id": "cog:930",
                        "cognate_set_id": None,
                        "segment_indices": [0, 1, 2],
                    }
                ],
            }
        ],
        rationale="intentionally missing cognate_set_id",
    )
    assert bad_seg.ok
    bad_survey = _exec(
        ctx,
        "summarize_correspondences",
        "s-bad",
        segmentation_overlay_id=bad_seg.result["segmentation_overlay_id"],
        min_support=1,
        include_outgroup=False,
    )
    assert not bad_survey.ok
    assert "conflicting cognate claims" in bad_survey.error.message

    # Step 2: Unify properly with BOTH `unit_id="cog:930"` and `cognate_set_id="930"`.
    seg = _exec(
        ctx,
        "segment_morphemes",
        "seg-unify",
        segmentations=[
            {
                "form_id": achang_form_id,
                "segments": achang_segments,
                "analysis_claim": [
                    {
                        "unit_id": "cog:930",
                        "cognate_set_id": "930",
                        "segment_indices": [0, 1, 2],
                    }
                ],
            }
        ],
        rationale="Achang ap55 is transparently cognate with Xiandao ap55 / Rangoon ɑʔ4 (cog:930)",
    )
    assert seg.ok, seg.error
    overlay_id = seg.result["segmentation_overlay_id"]

    # Step 3: Re-survey under overlay -> ZERO split concepts, all 3 daughters aligned in one cog:930!
    s1 = _exec(
        ctx,
        "summarize_correspondences",
        "s1",
        reading="local",
        min_support=1,
        segmentation_overlay_id=overlay_id,
        include_outgroup=False,
    )
    assert s1.ok, s1.error
    assert "split_cognate_concepts" not in s1.result
    assert len(s1.result["sets"]) == 3
    assert all(all(seg is not None for seg in row["segments"]) for row in s1.result["sets"])

    # Preview & commit using the unified 3-daughter sets!
    choices = [
        {
            "set_id": row["set_id"],
            "proto_segment": row["segments"][0],
            "confidence": 1.0,
            "rationale": "unified 3-daughter needle correspondence",
            **(
                {"directionality_rationale": "Rangoon innovated weakening/tone split"}
                if len(set(row["segments"])) > 1
                else {}
            ),
        }
        for row in s1.result["sets"]
    ]
    prev = _exec(
        ctx,
        "test_proto_assembly",
        "prev-unify",
        choices=choices,
        segmentation_overlay_id=overlay_id,
        residue_policy="retain_from_witness",
        residue_witness_child_id="Achang",
    )
    assert prev.ok, prev.error
    assert prev.result["commit_ready"] is True
    assert "split_cognate_concepts" not in prev.result
    assert prev.result["concepts"][0]["assembled_segments"] == ["a", "p", "⁵⁵"]

    commit = _exec(
        ctx,
        "commit_reconstruction",
        "commit-unify",
        node_id="burmic",
        hypothesis_id=prev.result["hypothesis_id"],
        anomalies=[],
        summary="Unified split cog:932 into cog:930 and reconstructed *ap⁵⁵.",
    )
    assert commit.ok, commit.error
    committed_inv = ctx.commit

    # Verify `_apply_overlay` + `ProtoInventoryAssembler.reconstruct` match `evidence_revision` exactly!
    overlaid_beams = tuple(_apply_overlay(b, ctx, overlay_id) for b in child_beams)
    step = ProtoInventoryAssembler(aligner=LingPyAligner(), beam_width=5).reconstruct(
        "burmic", overlaid_beams, inventory=committed_inv
    )
    assert len(step.output_beam.distributions) == 1
    top = step.output_beam.distributions[0].candidates[0]
    assert top.segments == ("a", "p", "⁵⁵")
    assert top.probability == pytest.approx(1.0)
    assert top.analysis.pieces[0].unit_id == "cog:930"
    assert top.analysis.pieces[0].cognate_set_id == "930"


# ---------------------------------------------------------------------------
# 8. Multi-component `SegmentRestoration` isolation & per-unit width validation
# ---------------------------------------------------------------------------


def test_word_final_segment_restoration_isolated_to_target_component_and_validated_by_unit_width() -> None:
    """Word-final append restoration on `cog:1` must never leak onto disjoint `cog:2`,
    and width validation must check the targeted `unit_id`'s alignment width."""
    from cognate_reconstruction.schemas.inventory import SegmentRestoration
    from cognate_reconstruction.schemas.traversal import (
        EvidenceKind,
        EvidenceRelation,
        NodeEvidence,
    )

    # 4-child node with two disjoint 2-child components in `c1`:
    #   A, B attest `cog:1` (width 2: p a)
    #   C, D attest `cog:2` (width 2: k o)
    # Outgroup `OG` attests `cog:1` with final `ʔ` (`p a ʔ`).
    lex_a = _lex("A", _whole_form("A", "c1", ("p", "a"), "1"))
    lex_b = _lex("B", _whole_form("B", "c1", ("p", "a"), "1"))
    lex_c = _lex("C", _whole_form("C", "c1", ("k", "o"), "2"))
    lex_d = _lex("D", _whole_form("D", "c1", ("k", "o"), "2"))
    lex_og = _lex("OG", _whole_form("OG", "c1", ("p", "a", "ʔ"), "1"))

    evidence = (
        *(
            NodeEvidence(
                node_id=lex.variety_id,
                kind=EvidenceKind.OBSERVED,
                relation=EvidenceRelation.ACTIVE_CHILD,
                lexicon=lex,
            )
            for lex in (lex_a, lex_b, lex_c, lex_d)
        ),
        NodeEvidence(
            node_id="OG",
            kind=EvidenceKind.OBSERVED,
            relation=EvidenceRelation.OUTGROUP,
            lexicon=lex_og,
        ),
    )
    ctx = AgentContext(
        node_id="P",
        child_lexicons=(lex_a, lex_b, lex_c, lex_d),
        aligner=LingPyAligner(),
        evidence=evidence,
    )
    inv, _ = node_inventory(ctx, segmentation_overlay_id=None, alignment_overlay_id=None)
    commitments = tuple(
        CorrespondenceCommitment(
            set_id=s.set_id,
            reflexes=s.segments,
            proto_segment=next(seg for seg in s.segments if seg is not None),
            support=s.support,
            confidence=1.0,
            rationale="identity retention within component",
        )
        for s in inv.sets
    )

    restoration_cog1 = SegmentRestoration(
        concept_id="c1",
        before_column_index=2,
        unit_id="cog:1",
        proto_segment="ʔ",
        restored_from_node_ids=("OG",),
        directionality_rationale="Final *ʔ lost in A/B while retained in outgroup OG.",
    )
    prev = _exec(
        ctx,
        "test_proto_assembly",
        "prev-restore-ok",
        choices=[
            {
                "set_id": c.set_id,
                "proto_segment": c.proto_segment,
                "confidence": c.confidence,
                "rationale": c.rationale,
            }
            for c in commitments
        ],
        restorations=[restoration_cog1.model_dump(mode="json")],
        residue_policy="retain_from_witness",
        residue_witness_child_id="A",
    )
    assert prev.ok, prev.error

    spec = ProtoInventorySpec(
        child_node_ids=ctx.child_ids,
        commitments=commitments,
        restorations=(restoration_cog1,),
        residue_policy=ResiduePolicy.RETAIN_FROM_WITNESS,
        residue_witness_child_id="A",
    )
    step, _ = assemble_node(ctx, spec, node_id="P", segmentation_overlay_id=None)
    dist = step.output_beam.distributions[0]
    by_unit = {
        tuple(p.unit_id for p in cand.analysis.pieces): cand
        for cand in dist.candidates
    }
    assert ("cog:1",) in by_unit
    assert ("cog:2",) in by_unit
    # cog:1 receives restored *ʔ; cog:2 MUST remain clean ('k', 'o') with ZERO cog:1 leak!
    assert by_unit[("cog:1",)].segments == ("p", "a", "ʔ")
    assert by_unit[("cog:1",)].analysis.pieces[0].cognate_set_id == "1"
    assert by_unit[("cog:2",)].segments == ("k", "o")
    assert by_unit[("cog:2",)].analysis.pieces[0].cognate_set_id == "2"
    assert ("k", "o", "ʔ") not in {cand.segments for cand in dist.candidates}

    # Ambiguous word-final append omitting `unit_id` across two components must be refused!
    restoration_no_unit = SegmentRestoration(
        concept_id="c1",
        before_column_index=2,
        unit_id=None,
        proto_segment="ʔ",
        restored_from_node_ids=("OG",),
        directionality_rationale="missing unit_id",
    )
    bad_no_unit = _exec(
        ctx,
        "test_proto_assembly",
        "prev-restore-nounit",
        choices=[
            {
                "set_id": c.set_id,
                "proto_segment": c.proto_segment,
                "confidence": c.confidence,
                "rationale": c.rationale,
            }
            for c in commitments
        ],
        restorations=[restoration_no_unit.model_dump(mode="json")],
        residue_policy="retain_from_witness",
        residue_witness_child_id="A",
    )
    assert not bad_no_unit.ok

    # Per-unit width validation: when `cog:2` has width 4 and `cog:1` has width 2,
    # `before_column_index=3` with `unit_id="cog:1"` MUST be refused (past cog:1's width 2)!
    lex_c_wide = _lex("C", _whole_form("C", "c1", ("k", "o", "t", "u"), "2"))
    lex_d_wide = _lex("D", _whole_form("D", "c1", ("k", "o", "t", "u"), "2"))
    evidence_wide = (
        *(
            NodeEvidence(
                node_id=lex.variety_id,
                kind=EvidenceKind.OBSERVED,
                relation=EvidenceRelation.ACTIVE_CHILD,
                lexicon=lex,
            )
            for lex in (lex_a, lex_b, lex_c_wide, lex_d_wide)
        ),
        NodeEvidence(
            node_id="OG",
            kind=EvidenceKind.OBSERVED,
            relation=EvidenceRelation.OUTGROUP,
            lexicon=lex_og,
        ),
    )
    ctx_wide = AgentContext(
        node_id="P",
        child_lexicons=(lex_a, lex_b, lex_c_wide, lex_d_wide),
        aligner=LingPyAligner(),
        evidence=evidence_wide,
    )
    inv_wide, _ = node_inventory(
        ctx_wide, segmentation_overlay_id=None, alignment_overlay_id=None
    )
    wide_choices = [
        {
            "set_id": s.set_id,
            "proto_segment": next(seg for seg in s.segments if seg is not None),
            "confidence": 1.0,
            "rationale": "identity retention",
        }
        for s in inv_wide.sets
    ]
    oob_restoration = SegmentRestoration(
        concept_id="c1",
        before_column_index=3,
        unit_id="cog:1",
        proto_segment="ʔ",
        restored_from_node_ids=("OG",),
        directionality_rationale="past cog:1 width",
    )
    bad_oob = _exec(
        ctx_wide,
        "test_proto_assembly",
        "prev-restore-oob",
        choices=wide_choices,
        restorations=[oob_restoration.model_dump(mode="json")],
        residue_policy="retain_from_witness",
        residue_witness_child_id="A",
    )
    assert not bad_oob.ok
    assert bad_oob.error.code in {"restoration-unattested", "alignment-failed"}

    # While valid `before_column_index=2` on `unit_id="cog:1"` STILL succeeds even though `cog:2` has width 4!
    ok_wide = _exec(
        ctx_wide,
        "test_proto_assembly",
        "prev-restore-wide-ok",
        choices=wide_choices,
        restorations=[restoration_cog1.model_dump(mode="json")],
        residue_policy="retain_from_witness",
        residue_witness_child_id="A",
    )
    assert ok_wide.ok, ok_wide.error

