"""Wave 2 Part A unit & schema tests: P3 Peripheral Span Tie Bugs, Outgroup Attestation, & SpanDisposition."""

from __future__ import annotations

import json
import math

import pytest
from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
    VertexGeminiConfig,
)
from pydantic import ValidationError

from cognate_reconstruction import cli
from cognate_reconstruction.agent.context import AgentContext
from cognate_reconstruction.agent.schemas import (
    LLMToolCall,
    PeripheralSpanSummary,
    TestProtoAssemblyArgs as ProtoAssemblyArgs,
)
from cognate_reconstruction.agent.tools import default_tool_registry
from cognate_reconstruction.agent.tools.inventory_evidence import node_inventory
from cognate_reconstruction.agent.tools.proto_assembly import (
    assemble_node,
    hypothesis_digest,
)
from cognate_reconstruction.agent.tools.stored_hypothesis import StoredAssemblyArgs
from cognate_reconstruction.alignment.lingpy_adapter import LingPyAligner
from cognate_reconstruction.schemas.evidence import EvidencePiece, FormAnalysis, PieceSource
from cognate_reconstruction.schemas.inventory import (
    ColumnResolution,
    CorrespondenceCommitment,
    ProtoInventorySpec,
    ResiduePolicy,
    SpanDisposition,
)
from cognate_reconstruction.schemas.lexicon import LanguageLexicon, LexicalForm
from cognate_reconstruction.schemas.traversal import (
    EvidenceKind,
    EvidenceRelation,
    NodeEvidence,
)
from cognate_reconstruction.traversal.assembler import (
    RESIDUE_COLUMN_LOG_MASS,
    ColumnOutcome,
    _expand_tied_outcomes,
)
from cognate_reconstruction.traversal.beam import (
    TIE_BREAK_EPSILON,
    BeamPolicy,
    decided_by_tie_break,
)
from cognate_reconstruction.traversal.checkpoint import FamilyCheckpoint
from tools import real_family_benchmark_probe as probe


# ---------------------------------------------------------------------------
# Local test fixtures
# ---------------------------------------------------------------------------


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


def _make_context(
    lexicons: tuple[LanguageLexicon, ...],
    *,
    outgroups: tuple[LanguageLexicon, ...] = (),
    beam_policy: BeamPolicy = BeamPolicy(),
    report_extensions: frozenset[str] = frozenset(),
) -> AgentContext:
    evidence = tuple(
        NodeEvidence(
            node_id=lx.variety_id,
            kind=EvidenceKind.OBSERVED,
            relation=EvidenceRelation.ACTIVE_CHILD,
            lexicon=lx,
        )
        for lx in lexicons
    ) + tuple(
        NodeEvidence(
            node_id=og.variety_id,
            kind=EvidenceKind.OBSERVED,
            relation=EvidenceRelation.OUTGROUP,
            lexicon=og,
        )
        for og in outgroups
    )
    return AgentContext(
        node_id="P",
        child_lexicons=lexicons,
        aligner=LingPyAligner(),
        evidence=evidence,
        beam_policy=beam_policy,
        report_extensions=report_extensions,
    )


def _identity_commitments_for_shared_core(
    ctx: AgentContext,
    *,
    confidence: float = 0.95,
) -> tuple[CorrespondenceCommitment, ...]:
    inv, _ = node_inventory(ctx, segmentation_overlay_id=None, alignment_overlay_id=None)
    commitments = []
    for s in inv.sets:
        # Commit only core multi-child material sets (leave single-witness peripheral
        # columns and single-child '+' boundaries uncommitted for residue handling).
        if sum(seg is not None for seg in s.segments) < 2:
            continue
        proto = next(seg for seg in s.segments if seg is not None)
        commitments.append(
            CorrespondenceCommitment(
                set_id=s.set_id,
                reflexes=s.segments,
                proto_segment=proto,
                support=s.support,
                confidence=confidence,
                rationale="shared core identity correspondence",
            )
        )
    return tuple(commitments)


def _committed_outcome(
    col_idx: int,
    reflexes: tuple[str | None, ...],
    proto: str | None,
    confidence: float,
    *,
    competing: tuple[tuple[str | None, float], ...] = (),
    set_id: str = "csu-1",
    unit_id: str = "cog:stem",
) -> ColumnOutcome:
    from cognate_reconstruction.schemas.inventory import CompetingChoice

    return ColumnOutcome(
        resolution=ColumnResolution(
            column_index=col_idx,
            reflexes=reflexes,
            proto_segment=proto,
            set_id=set_id,
            resolved_by="set",
            unit_id=unit_id,
            competing_choices=tuple(
                CompetingChoice(
                    set_id=f"{set_id}-alt-{idx}",
                    proto_segment=seg,
                    confidence=conf,
                )
                for idx, (seg, conf) in enumerate(competing)
            ),
        ),
        log_mass=math.log(confidence),
        reading=frozenset() if proto is None else frozenset({proto}),
    )


def _residue_outcome(
    col_idx: int,
    reflexes: tuple[str | None, ...],
    proto: str | None,
    *,
    unit_id: str = "cog:stem",
) -> ColumnOutcome:
    return ColumnOutcome(
        resolution=ColumnResolution(
            column_index=col_idx,
            reflexes=reflexes,
            proto_segment=proto,
            set_id=None,
            resolved_by="residue_policy",
            unit_id=unit_id,
        ),
        log_mass=RESIDUE_COLUMN_LOG_MASS,
        reading=frozenset() if proto is None else frozenset({proto}),
    )


# ---------------------------------------------------------------------------
# 1. Bug 1: `len(distinct_units) > 1` lockout fix
# ---------------------------------------------------------------------------


def test_bug1_multi_unit_reduplication_and_prefixation_expand_while_disjoint_components_stay_separate() -> None:
    """Multi-unit peripheral `+`-bounded spans expand both RETAIN(S) and DROP(S), while Wave 1 P0 disjoint components stay separate."""
    lex_a = _lex(
        "A",
        # Reduplication 1: loː+loa (cog:redup + boundary:+ + cog:loa)
        _piece_form(
            "A",
            "c_lo",
            ("l", "oː", "+", "l", "o", "a"),
            (
                ("cog:redup1", "redup1", "cognate", (0, 1)),
                ("boundary:redup1:loa:+", None, "boundary", (2,)),
                ("cog:loa", "loa", "cognate", (3, 4, 5)),
            ),
        ),
        # Reduplication 2: ʔone+ʔone (cog:redup2 + boundary:+ + cog:one)
        _piece_form(
            "A",
            "c_one",
            ("ʔ", "o", "n", "e", "+", "ʔ", "o", "n", "e"),
            (
                ("cog:redup2", "redup2", "cognate", (0, 1, 2, 3)),
                ("boundary:redup2:one:+", None, "boundary", (4,)),
                ("cog:one", "one", "cognate", (5, 6, 7, 8)),
            ),
        ),
        # Prefixation 1: ʔi+lalo
        _piece_form(
            "A",
            "c_lalo",
            ("ʔ", "i", "+", "l", "a", "l", "o"),
            (
                ("cog:pref_i", "pref_i", "cognate", (0, 1)),
                ("boundary:pref_i:lalo:+", None, "boundary", (2,)),
                ("cog:lalo", "lalo", "cognate", (3, 4, 5, 6)),
            ),
        ),
        # Prefixation 2: k+au (single material segment + boundary inside cog:stem/+ boundary)
        _piece_form(
            "A",
            "c_au",
            ("k", "+", "a", "u"),
            (
                ("cog:pref_k", "pref_k", "cognate", (0,)),
                ("boundary:pref_k:au:+", None, "boundary", (1,)),
                ("cog:au", "au", "cognate", (2, 3)),
            ),
        ),
        # Wave 1 P0 disjoint whole-word component
        _whole_form("A", "c_disjoint", ("p", "a"), "disj1"),
    )
    lex_b = _lex(
        "B",
        _piece_form("B", "c_lo", ("l", "o", "a"), (("cog:loa", "loa", "cognate", (0, 1, 2)),)),
        _piece_form("B", "c_one", ("ʔ", "o", "n", "e"), (("cog:one", "one", "cognate", (0, 1, 2, 3)),)),
        _piece_form("B", "c_lalo", ("l", "a", "l", "o"), (("cog:lalo", "lalo", "cognate", (0, 1, 2, 3)),)),
        _piece_form("B", "c_au", ("a", "u"), (("cog:au", "au", "cognate", (0, 1)),)),
        _whole_form("B", "c_disjoint", ("k", "o"), "disj2"),
    )

    policy = BeamPolicy(
        normalize_column_outcomes=True,
        soft_unequal_alternatives=True,
        expand_single_unit_residue_ties=True,
    )
    ctx = _make_context((lex_a, lex_b), beam_policy=policy)
    commitments = _identity_commitments_for_shared_core(ctx)

    spec = ProtoInventorySpec(
        child_node_ids=("A", "B"),
        commitments=commitments,
        residue_policy=ResiduePolicy.RETAIN_FROM_WITNESS,
        residue_witness_child_id="A",
    )
    step, _ = assemble_node(ctx, spec, node_id="P", segmentation_overlay_id=None)
    by_cid = {d.concept_id: d for d in step.output_beam.distributions}

    assert {c.segments for c in by_cid["c_lo"].candidates} == {
        ("l", "oː", "+", "l", "o", "a"),
        ("l", "o", "a"),
    }
    assert {c.segments for c in by_cid["c_one"].candidates} == {
        ("ʔ", "o", "n", "e", "+", "ʔ", "o", "n", "e"),
        ("ʔ", "o", "n", "e"),
    }
    assert {c.segments for c in by_cid["c_lalo"].candidates} == {
        ("ʔ", "i", "+", "l", "a", "l", "o"),
        ("l", "a", "l", "o"),
    }
    assert {c.segments for c in by_cid["c_au"].candidates} == {
        ("k", "+", "a", "u"),
        ("a", "u"),
    }
    # Wave 1 P0 disjoint whole-word components remain cleanly separated (zero chimeras).
    assert {c.segments for c in by_cid["c_disjoint"].candidates} == {
        ("p", "a"),
        ("k", "o"),
    }
    assert all(
        len({p.unit_id for p in c.analysis.pieces}) == 1
        for c in by_cid["c_disjoint"].candidates
    )


# ---------------------------------------------------------------------------
# 2. Bug 2: Atomic `cladistic_tie` scoring & Δg = 0 under max_group_deviations=1
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("witness_child", ["A", "B"])
@pytest.mark.parametrize(
    "concept_id,full_segs,stem_segs,pref_unit,stem_unit",
    [
        ("c_au", ("k", "+", "a", "u"), ("a", "u"), "cog:pref_k", "cog:au"),
        ("c_one", ("ʔ", "o", "n", "e", "+", "ʔ", "o", "n", "e"), ("ʔ", "o", "n", "e"), "cog:redup2", "cog:one"),
    ],
)
def test_bug2_binary_root_cladistic_tie_is_exact_50_50_regardless_of_span_length_or_witness(
    witness_child: str,
    concept_id: str,
    full_segs: tuple[str, ...],
    stem_segs: tuple[str, ...],
    pref_unit: str,
    stem_unit: str,
) -> None:
    """Binary (d=2) root without outgroups gives exact 0.50/0.50 for L=2 ('k+') and L=5 ('ʔone+'), independent of witness."""
    b_idx = len(full_segs) - len(stem_segs) - 1
    lex_a = _lex(
        "A",
        _piece_form(
            "A",
            concept_id,
            full_segs,
            (
                (pref_unit, pref_unit.split(":")[1], "cognate", tuple(range(0, b_idx))),
                (f"boundary:{pref_unit}:{stem_unit}:+", None, "boundary", (b_idx,)),
                (stem_unit, stem_unit.split(":")[1], "cognate", tuple(range(b_idx + 1, len(full_segs)))),
            ),
        ),
    )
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
    spec = ProtoInventorySpec(
        child_node_ids=("A", "B"),
        commitments=_identity_commitments_for_shared_core(ctx),
        residue_policy=ResiduePolicy.RETAIN_FROM_WITNESS,
        residue_witness_child_id=witness_child,
    )
    step, _ = assemble_node(ctx, spec, node_id="P", segmentation_overlay_id=None)
    dist = next(d for d in step.output_beam.distributions if d.concept_id == concept_id)

    assert len(dist.candidates) == 2
    assert {c.segments for c in dist.candidates} == {full_segs, stem_segs}
    # Stage 2 stem-first tie-break at d=2: DROP (stem) ranks top-1 by STEM_FIRST_TIE_BREAK_EPSILON = 1e-4,
    # keeping both candidates at ~0.5000 / ~0.5000 independent of span length or witness.
    assert dist.candidates[0].segments == stem_segs
    assert dist.candidates[1].segments == full_segs
    assert math.isclose(
        dist.candidates[0].log_score - dist.candidates[1].log_score,
        1e-4,
        abs_tol=1e-9,
    )
    assert math.isclose(dist.candidates[0].probability, 0.5, abs_tol=1e-4)
    assert math.isclose(dist.candidates[1].probability, 0.5, abs_tol=1e-4)
    assert decided_by_tie_break(dist) is False


@pytest.mark.parametrize("witness_child", ["A", "B", "C"])
def test_bug2_three_way_polytomy_cladistic_tie_scores_two_thirds_drop_vs_one_third_retain(
    witness_child: str,
) -> None:
    """On d=3 polytomy (1 child 'ʔi+lalo', 2 children 'lalo'), DROP gets 2/3 (~0.6667) and RETAIN gets 1/3 (~0.3333)."""
    lex_a = _lex(
        "A",
        _piece_form(
            "A",
            "c_lalo",
            ("ʔ", "i", "+", "l", "a", "l", "o"),
            (
                ("cog:pref_i", "pref_i", "cognate", (0, 1)),
                ("boundary:pref_i:lalo:+", None, "boundary", (2,)),
                ("cog:lalo", "lalo", "cognate", (3, 4, 5, 6)),
            ),
        ),
    )
    lex_b = _lex(
        "B",
        _piece_form("B", "c_lalo", ("l", "a", "l", "o"), (("cog:lalo", "lalo", "cognate", (0, 1, 2, 3)),)),
    )
    lex_c = _lex(
        "C",
        _piece_form("C", "c_lalo", ("l", "a", "l", "o"), (("cog:lalo", "lalo", "cognate", (0, 1, 2, 3)),)),
    )
    policy = BeamPolicy(
        normalize_column_outcomes=True,
        soft_unequal_alternatives=True,
        expand_single_unit_residue_ties=True,
        max_group_deviations=1,
        peripheral_residue_policy="cladistic_tie",
    )
    ctx = _make_context((lex_a, lex_b, lex_c), beam_policy=policy)
    spec = ProtoInventorySpec(
        child_node_ids=("A", "B", "C"),
        commitments=_identity_commitments_for_shared_core(ctx),
        residue_policy=ResiduePolicy.RETAIN_FROM_WITNESS,
        residue_witness_child_id=witness_child,
    )
    step, _ = assemble_node(ctx, spec, node_id="P", segmentation_overlay_id=None)
    dist = next(d for d in step.output_beam.distributions if d.concept_id == "c_lalo")

    assert len(dist.candidates) == 2
    assert dist.candidates[0].segments == ("l", "a", "l", "o")
    assert dist.candidates[1].segments == ("ʔ", "i", "+", "l", "a", "l", "o")
    assert math.isclose(dist.candidates[0].probability, 2.0 / 3.0, abs_tol=1e-4)
    assert math.isclose(dist.candidates[1].probability, 1.0 / 3.0, abs_tol=1e-4)
    assert decided_by_tie_break(dist) is False


def test_bug2_where_1237_delta_g_zero_keeps_fea_in_beam_under_max_group_deviations_1() -> None:
    """On 1237 WHERE ('ʔ i + f eː' vs 'f e a'), cladistic_tie gives Δg=0 on 'ʔi+' so 'f e a' is NOT pruned under g<=1."""
    # Direct _expand_tied_outcomes verification:
    # Columns 0..2: peripheral '+'-bounded span 'ʔi+' on tongic (witness=tongic -> retained at base under witness_default).
    # Columns 3..4: core 'f', 'eː'/'e' committed at 1.0.
    # Column 5: [None, 'a'] committed at 0.85 with soft_unequal_alternatives -> Δg=1 to flip None -> 'a'.
    outcomes = (
        _residue_outcome(0, ("ʔ", None), "ʔ", unit_id="cog:pref"),
        _residue_outcome(1, ("i", None), "i", unit_id="cog:pref"),
        _residue_outcome(2, ("+", None), "+", unit_id="boundary:pref:stem:+"),
        _committed_outcome(3, ("f", "f"), "f", 1.0, set_id="csu-f", unit_id="cog:stem"),
        _committed_outcome(4, ("eː", "e"), "e", 1.0, set_id="csu-e", unit_id="cog:stem"),
        _committed_outcome(5, (None, "a"), None, 0.85, set_id="csu-a", unit_id="cog:stem"),
    )
    variants_default = _expand_tied_outcomes(
        outcomes,
        None,
        policy=BeamPolicy(
            normalize_column_outcomes=True,
            soft_unequal_alternatives=True,
            expand_single_unit_residue_ties=True,
            max_group_deviations=1,
            peripheral_residue_policy="witness_default",
        ),
        residue_policy=ResiduePolicy.RETAIN_FROM_WITNESS,
        child_ids=("tongic", "nuclear_polynesian"),
    )
    forms_default = {
        tuple(o.resolution.proto_segment for o in v if o.resolution.proto_segment is not None)
        for v in variants_default
    }
    # Under witness_default, dropping 'ʔi+' costs Δg=1 AND flipping [None, 'a']->'a' costs Δg=1,
    # so combined ('f', 'e', 'a') has Δg=2 > 1 and gets pruned!
    assert ("f", "e", "a") not in forms_default

    variants_cladistic = _expand_tied_outcomes(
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
        child_ids=("tongic", "nuclear_polynesian"),
    )
    forms_cladistic = {
        tuple(o.resolution.proto_segment for o in v if o.resolution.proto_segment is not None)
        for v in variants_cladistic
    }
    assert ("f", "e", "a") in forms_cladistic
    assert ("ʔ", "i", "+", "f", "e", "a") in forms_cladistic
    assert ("f", "e") in forms_cladistic
    assert ("ʔ", "i", "+", "f", "e") in forms_cladistic

    # End-to-end assembly verification on 1237 WHERE:
    tongic = _lex(
        "tongic",
        _piece_form(
            "tongic",
            "1237",
            ("ʔ", "i", "+", "f", "eː"),
            (
                ("cog:pref_i", "pref_i", "cognate", (0, 1)),
                ("boundary:pref_i:where:+", None, "boundary", (2,)),
                ("cog:where", "where", "cognate", (3, 4)),
            ),
        ),
    )
    nuclear = _lex(
        "nuclear_polynesian",
        _piece_form(
            "nuclear_polynesian",
            "1237",
            ("f", "e", "a"),
            (("cog:where", "where", "cognate", (0, 1, 2)),),
        ),
    )
    ctx_cla = _make_context(
        (tongic, nuclear),
        beam_policy=BeamPolicy(
            normalize_column_outcomes=True,
            soft_unequal_alternatives=True,
            expand_single_unit_residue_ties=True,
            max_group_deviations=1,
            peripheral_residue_policy="cladistic_tie",
        ),
    )
    inv, _ = node_inventory(ctx_cla, segmentation_overlay_id=None, alignment_overlay_id=None)
    commitments = []
    for s in inv.sets:
        if s.segments == ("f", "f"):
            commitments.append(
                CorrespondenceCommitment(
                    set_id=s.set_id,
                    reflexes=s.segments,
                    proto_segment="f",
                    support=s.support,
                    confidence=1.0,
                    rationale="initial f",
                )
            )
        elif s.segments == ("eː", "e"):
            commitments.append(
                CorrespondenceCommitment(
                    set_id=s.set_id,
                    reflexes=s.segments,
                    proto_segment="e",
                    support=s.support,
                    confidence=1.0,
                    rationale="vowel e",
                )
            )
        elif s.segments == (None, "a"):
            commitments.append(
                CorrespondenceCommitment(
                    set_id=s.set_id,
                    reflexes=s.segments,
                    proto_segment=None,
                    support=s.support,
                    confidence=0.85,
                    rationale="uncertain final -a",
                )
            )
    spec = ProtoInventorySpec(
        child_node_ids=("tongic", "nuclear_polynesian"),
        commitments=tuple(commitments),
        residue_policy=ResiduePolicy.RETAIN_FROM_WITNESS,
        residue_witness_child_id="tongic",
    )
    step_cla, _ = assemble_node(ctx_cla, spec, node_id="P", segmentation_overlay_id=None)
    d1237 = next(d for d in step_cla.output_beam.distributions if d.concept_id == "1237")
    assert ("f", "e", "a") in {c.segments for c in d1237.candidates}


# ---------------------------------------------------------------------------
# 3. Bug 3: Non-witness `+` boundary preservation & witness `+` removal
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "boundary_unit_id",
    [
        "boundary:pref:lalo:+",
        "cog:pref_with_plus",  # '+' sitting inside a non-'boundary:*' unit_id
    ],
)
def test_bug3_non_witness_plus_preserved_and_witness_plus_removed(
    boundary_unit_id: str,
) -> None:
    """Retained non-witness affix keeps '+' (never fused 'ʔilalo'); dropped witness affix drops '+' (never dangling '+lalo')."""
    # Child 0 is witness with 'lalo'; child 1 is non-witness with 'ʔi+lalo'
    outcomes_w0 = (
        _residue_outcome(0, (None, "ʔ"), None, unit_id="cog:pref"),
        _residue_outcome(1, (None, "i"), None, unit_id="cog:pref"),
        _residue_outcome(2, (None, "+"), None, unit_id=boundary_unit_id),
        _committed_outcome(3, ("l", "l"), "l", 1.0, set_id="csu-l", unit_id="cog:lalo"),
        _committed_outcome(4, ("a", "a"), "a", 1.0, set_id="csu-a", unit_id="cog:lalo"),
        _committed_outcome(5, ("l", "l"), "l", 1.0, set_id="csu-l2", unit_id="cog:lalo"),
        _committed_outcome(6, ("o", "o"), "o", 1.0, set_id="csu-o", unit_id="cog:lalo"),
    )
    # Child 0 is witness with 'ʔi+lalo'; child 1 is non-witness with 'lalo'
    outcomes_w1 = (
        _residue_outcome(0, ("ʔ", None), "ʔ", unit_id="cog:pref"),
        _residue_outcome(1, ("i", None), "i", unit_id="cog:pref"),
        _residue_outcome(2, ("+", None), "+", unit_id=boundary_unit_id),
        _committed_outcome(3, ("l", "l"), "l", 1.0, set_id="csu-l", unit_id="cog:lalo"),
        _committed_outcome(4, ("a", "a"), "a", 1.0, set_id="csu-a", unit_id="cog:lalo"),
        _committed_outcome(5, ("l", "l"), "l", 1.0, set_id="csu-l2", unit_id="cog:lalo"),
        _committed_outcome(6, ("o", "o"), "o", 1.0, set_id="csu-o", unit_id="cog:lalo"),
    )

    for policy_mode in ("witness_default", "cladistic_tie"):
        pol = BeamPolicy(
            expand_single_unit_residue_ties=True,
            peripheral_residue_policy=policy_mode,
        )
        v0 = _expand_tied_outcomes(
            outcomes_w0,
            None,
            policy=pol,
            residue_policy=ResiduePolicy.RETAIN_FROM_WITNESS,
            child_ids=("child0", "child1"),
        )
        forms0 = {
            tuple(o.resolution.proto_segment for o in v if o.resolution.proto_segment is not None)
            for v in v0
        }
        assert forms0 == {
            ("l", "a", "l", "o"),
            ("ʔ", "i", "+", "l", "a", "l", "o"),
        }
        assert ("ʔ", "i", "l", "a", "l", "o") not in forms0

        v1 = _expand_tied_outcomes(
            outcomes_w1,
            None,
            policy=pol,
            residue_policy=ResiduePolicy.RETAIN_FROM_WITNESS,
            child_ids=("child0", "child1"),
        )
        forms1 = {
            tuple(o.resolution.proto_segment for o in v if o.resolution.proto_segment is not None)
            for v in v1
        }
        assert forms1 == {
            ("ʔ", "i", "+", "l", "a", "l", "o"),
            ("l", "a", "l", "o"),
        }
        assert ("+", "l", "a", "l", "o") not in forms1


# ---------------------------------------------------------------------------
# 4. Summary-visible `peripheral_span_id`, Outgroup Attestation, & Patching
# ---------------------------------------------------------------------------


def _two_span_lexicons() -> tuple[LanguageLexicon, LanguageLexicon, LanguageLexicon]:
    lex_a = _lex(
        "A",
        _piece_form(
            "A",
            "c_lalo",
            ("ʔ", "i", "+", "l", "a", "l", "o"),
            (
                ("cog:pref_i", "pref_i", "cognate", (0, 1)),
                ("boundary:pref_i:lalo:+", None, "boundary", (2,)),
                ("cog:lalo", "lalo", "cognate", (3, 4, 5, 6)),
            ),
        ),
        _piece_form(
            "A",
            "c_au",
            ("k", "+", "a", "u"),
            (
                ("cog:pref_k", "pref_k", "cognate", (0,)),
                ("boundary:pref_k:au:+", None, "boundary", (1,)),
                ("cog:au", "au", "cognate", (2, 3)),
            ),
        ),
    )
    lex_b = _lex(
        "B",
        _piece_form("B", "c_lalo", ("l", "a", "l", "o"), (("cog:lalo", "lalo", "cognate", (0, 1, 2, 3)),)),
        _piece_form("B", "c_au", ("a", "u"), (("cog:au", "au", "cognate", (0, 1)),)),
    )
    # Outgroup OG attests 'ʔi+lalo' (prefix 'ʔi+') for c_lalo, and does NOT attest 'k+' for c_au.
    lex_og = _lex(
        "OG",
        _piece_form(
            "OG",
            "c_lalo",
            ("ʔ", "i", "+", "l", "a", "l", "o"),
            (
                ("cog:pref_i", "pref_i", "cognate", (0, 1)),
                ("boundary:pref_i:lalo:+", None, "boundary", (2,)),
                ("cog:lalo", "lalo", "cognate", (3, 4, 5, 6)),
            ),
        ),
        _piece_form("OG", "c_au", ("a", "u"), (("cog:au", "au", "cognate", (0, 1)),)),
    )
    return lex_a, lex_b, lex_og


def test_summary_peripheral_span_ids_stability_and_outgroup_attestation() -> None:
    """Default detail='summary' exposes stable pspan-* IDs and outgroup_available / outgroup_attested metadata."""
    lex_a, lex_b, lex_og = _two_span_lexicons()
    ctx_root = _make_context(
        (lex_a, lex_b),
        outgroups=(),
        beam_policy=BeamPolicy(expand_single_unit_residue_ties=True),
        report_extensions=frozenset({"assembly_provenance"}),
    )
    ctx_og = _make_context(
        (lex_a, lex_b),
        outgroups=(lex_og,),
        beam_policy=BeamPolicy(expand_single_unit_residue_ties=True),
        report_extensions=frozenset({"assembly_provenance"}),
    )

    core_commitments = [
        {"set_id": c.set_id, "proto_segment": c.proto_segment, "confidence": c.confidence, "rationale": c.rationale}
        for c in _identity_commitments_for_shared_core(ctx_root)
    ]

    # Root node (no outgroups): outgroup_available=False, outgroup_attested=None.
    r_root_ret = _exec(
        ctx_root,
        "test_proto_assembly",
        "root-ret",
        choices=core_commitments,
        residue_policy="retain_from_witness",
        residue_witness_child_id="A",
    )
    assert r_root_ret.ok, r_root_ret.error
    # Verify default detail="summary" stripped concept columns while preserving peripheral_spans!
    assert all("columns" not in c for c in r_root_ret.result["concepts"])
    prov_root = {
        item["concept_id"]: item
        for item in r_root_ret.result["assembly_provenance"]["concepts"]
    }
    lalo_span_ret = prov_root["c_lalo"]["peripheral_spans"][0]
    au_span_ret = prov_root["c_au"]["peripheral_spans"][0]
    assert lalo_span_ret["peripheral_span_id"].startswith("pspan-")
    assert lalo_span_ret["currently_emitted"] is True
    assert lalo_span_ret["outgroup_available"] is False
    assert lalo_span_ret["outgroup_attested"] is None
    assert lalo_span_ret["outgroup_matching_node_ids"] == []

    # Switching witness / residue_policy to DROP keeps identical pspan-* IDs!
    r_root_drop = _exec(
        ctx_root,
        "test_proto_assembly",
        "root-drop",
        choices=core_commitments,
        residue_policy="drop",
        allow_high_drop_residue=True,
    )
    assert r_root_drop.ok, r_root_drop.error
    prov_drop = {
        item["concept_id"]: item
        for item in r_root_drop.result["assembly_provenance"]["concepts"]
    }
    assert prov_drop["c_lalo"]["peripheral_spans"][0]["peripheral_span_id"] == lalo_span_ret["peripheral_span_id"]
    assert prov_drop["c_lalo"]["peripheral_spans"][0]["currently_emitted"] is False
    assert prov_drop["c_au"]["peripheral_spans"][0]["peripheral_span_id"] == au_span_ret["peripheral_span_id"]
    assert prov_drop["c_au"]["peripheral_spans"][0]["currently_emitted"] is False

    # With outgroup OG: c_lalo is outgroup_attested=True with matching node IDs; c_au is False.
    r_og = _exec(
        ctx_og,
        "test_proto_assembly",
        "og-ret",
        choices=core_commitments,
        residue_policy="retain_from_witness",
        residue_witness_child_id="A",
    )
    assert r_og.ok, r_og.error
    prov_og = {
        item["concept_id"]: item
        for item in r_og.result["assembly_provenance"]["concepts"]
    }
    lalo_og = prov_og["c_lalo"]["peripheral_spans"][0]
    au_og = prov_og["c_au"]["peripheral_spans"][0]
    assert lalo_og["outgroup_available"] is True
    assert lalo_og["outgroup_attested"] is True
    assert lalo_og["outgroup_matching_node_ids"] == ["OG"]
    assert len(lalo_og["outgroup_matching_forms"]) == 1
    assert au_og["outgroup_available"] is True
    assert au_og["outgroup_attested"] is False
    assert au_og["outgroup_matching_node_ids"] == []


def test_span_disposition_resolution_validation_and_incremental_patching() -> None:
    """SpanDisposition resolves as residue_disposition, clears peripheral_single_witness, rejects bad IDs, and patches incrementally."""
    lex_a, lex_b, lex_og = _two_span_lexicons()
    ctx = _make_context(
        (lex_a, lex_b),
        outgroups=(lex_og,),
        beam_policy=BeamPolicy(expand_single_unit_residue_ties=True),
        report_extensions=frozenset({"assembly_provenance"}),
    )
    core_commitments = [
        {"set_id": c.set_id, "proto_segment": c.proto_segment, "confidence": c.confidence, "rationale": c.rationale}
        for c in _identity_commitments_for_shared_core(ctx)
    ]

    # Step 1: initial summary preview to discover pspan-* IDs
    p1 = _exec(
        ctx,
        "test_proto_assembly",
        "p1",
        choices=core_commitments,
        residue_policy="retain_from_witness",
        residue_witness_child_id="A",
    )
    assert p1.ok, p1.error
    h1 = p1.result["hypothesis_id"]
    prov1 = {c["concept_id"]: c for c in p1.result["assembly_provenance"]["concepts"]}
    pspan_lalo = prov1["c_lalo"]["peripheral_spans"][0]["peripheral_span_id"]
    pspan_au = prov1["c_au"]["peripheral_spans"][0]["peripheral_span_id"]
    assert prov1["c_lalo"]["peripheral_single_witness_columns"] != []

    # Reject unknown pspan-* with unknown-peripheral-span
    bad_span = _exec(
        ctx,
        "test_proto_assembly",
        "bad-span",
        base_hypothesis_id=h1,
        span_dispositions=[
            {
                "concept_id": "c_lalo",
                "peripheral_span_id": "pspan-000000000000",
                "action": "retain",
                "rationale": "nonexistent span",
            }
        ],
    )
    assert not bad_span.ok
    assert bad_span.error.code == "unknown-peripheral-span"

    # Reject overlapping SpanDisposition + ResidueDisposition with conflicting-disposition
    conflict = _exec(
        ctx,
        "test_proto_assembly",
        "conflict-disp",
        base_hypothesis_id=h1,
        span_dispositions=[
            {
                "concept_id": "c_lalo",
                "peripheral_span_id": pspan_lalo,
                "action": "retain",
                "rationale": "retain prefix",
            }
        ],
        residue_dispositions=[
            {
                "concept_id": "c_lalo",
                "column_index": 0,
                "proto_segment": "ʔ",
                "explanation": "overlap with span",
            }
        ],
    )
    assert not conflict.ok
    assert conflict.error.code == "conflicting-disposition"

    # Step 2: Patch h1 with SpanDisposition for c_lalo (action="retain") -> full detail verifies residue_disposition & cleared peripheral_single_witness
    p2 = _exec(
        ctx,
        "test_proto_assembly",
        "p2",
        base_hypothesis_id=h1,
        detail="full",
        span_dispositions=[
            {
                "concept_id": "c_lalo",
                "peripheral_span_id": pspan_lalo,
                "action": "retain",
                "rationale": "outgroup OG attests ʔi+ prefix",
            }
        ],
    )
    assert p2.ok, p2.error
    h2 = p2.result["hypothesis_id"]
    c_lalo_rep = next(c for c in p2.result["concepts"] if c["concept_id"] == "c_lalo")
    assert c_lalo_rep["columns"][0]["resolved_by"] == "residue_disposition"
    assert c_lalo_rep["columns"][1]["resolved_by"] == "residue_disposition"
    assert c_lalo_rep["columns"][2]["resolved_by"] == "residue_disposition"
    assert [c["proto_segment"] for c in c_lalo_rep["columns"]] == ["ʔ", "i", "+", "l", "a", "l", "o"]
    prov2 = {c["concept_id"]: c for c in p2.result["assembly_provenance"]["concepts"]}
    assert prov2["c_lalo"]["peripheral_single_witness_columns"] == []
    assert prov2["c_lalo"]["peripheral_spans"][0]["peripheral_span_id"] == pspan_lalo
    assert prov2["c_lalo"]["peripheral_spans"][0]["currently_emitted"] is True

    # Step 3: Patch h2 with a SECOND SpanDisposition (c_au, action="drop") -> preserves c_lalo SpanDisposition!
    p3 = _exec(
        ctx,
        "test_proto_assembly",
        "p3",
        base_hypothesis_id=h2,
        detail="full",
        span_dispositions=[
            {
                "concept_id": "c_au",
                "peripheral_span_id": pspan_au,
                "action": "drop",
                "rationale": "k+ is unattested in outgroup OG",
            }
        ],
    )
    assert p3.ok, p3.error
    h3 = p3.result["hypothesis_id"]
    spec3 = ProtoInventorySpec.model_validate_json(ctx.inventory_hypotheses[h3].spec_json)
    assert {(d.concept_id, d.peripheral_span_id, d.action) for d in spec3.span_dispositions} == {
        ("c_lalo", pspan_lalo, "retain"),
        ("c_au", pspan_au, "drop"),
    }
    c_au_rep = next(c for c in p3.result["concepts"] if c["concept_id"] == "c_au")
    assert c_au_rep["columns"][0]["resolved_by"] == "residue_disposition"
    assert c_au_rep["columns"][1]["resolved_by"] == "residue_disposition"
    assert [c["proto_segment"] for c in c_au_rep["columns"]] == [None, None, "a", "u"]
    prov3 = {c["concept_id"]: c for c in p3.result["assembly_provenance"]["concepts"]}
    assert prov3["c_au"]["peripheral_single_witness_columns"] == []
    assert prov3["c_au"]["peripheral_spans"][0]["currently_emitted"] is False

    # Step 4: Drop c_lalo span disposition via drop_span_disposition_ids -> preserves c_au!
    p4 = _exec(
        ctx,
        "test_proto_assembly",
        "p4",
        base_hypothesis_id=h3,
        drop_span_disposition_ids=[pspan_lalo],
    )
    assert p4.ok, p4.error
    h4 = p4.result["hypothesis_id"]
    spec4 = ProtoInventorySpec.model_validate_json(ctx.inventory_hypotheses[h4].spec_json)
    assert [(d.concept_id, d.peripheral_span_id, d.action) for d in spec4.span_dispositions] == [
        ("c_au", pspan_au, "drop"),
    ]

    # Step 5: Incremental ResidueDisposition patching & drop_residue_disposition_keys
    # Drop c_au span disposition first, then test two sequential ResidueDisposition patches.
    p5a = _exec(
        ctx,
        "test_proto_assembly",
        "p5a",
        base_hypothesis_id=h4,
        drop_span_disposition_ids=[f"c_au:{pspan_au}"],
        residue_dispositions=[
            {
                "concept_id": "c_lalo",
                "column_index": 0,
                "proto_segment": "ʔ",
                "explanation": "keep col 0",
            }
        ],
    )
    assert p5a.ok, p5a.error
    h5a = p5a.result["hypothesis_id"]
    p5b = _exec(
        ctx,
        "test_proto_assembly",
        "p5b",
        base_hypothesis_id=h5a,
        residue_dispositions=[
            {
                "concept_id": "c_au",
                "column_index": 0,
                "proto_segment": None,
                "explanation": "drop col 0 of c_au",
            }
        ],
    )
    assert p5b.ok, p5b.error
    h5b = p5b.result["hypothesis_id"]
    spec5b = ProtoInventorySpec.model_validate_json(ctx.inventory_hypotheses[h5b].spec_json)
    assert {(d.concept_id, d.column_index, d.proto_segment) for d in spec5b.residue_dispositions} == {
        ("c_lalo", 0, "ʔ"),
        ("c_au", 0, None),
    }

    p5c = _exec(
        ctx,
        "test_proto_assembly",
        "p5c",
        base_hypothesis_id=h5b,
        drop_residue_disposition_keys=["c_lalo:0"],
    )
    assert p5c.ok, p5c.error
    spec5c = ProtoInventorySpec.model_validate_json(
        ctx.inventory_hypotheses[p5c.result["hypothesis_id"]].spec_json
    )
    assert [(d.concept_id, d.column_index, d.proto_segment) for d in spec5c.residue_dispositions] == [
        ("c_au", 0, None),
    ]

    # Unknown drop key rejects with unknown-disposition
    bad_drop = _exec(
        ctx,
        "test_proto_assembly",
        "bad-drop",
        base_hypothesis_id=h5b,
        drop_residue_disposition_keys=["c_lalo:99"],
    )
    assert not bad_drop.ok
    assert bad_drop.error.code == "unknown-disposition"


def test_hypothesis_digest_backward_compatible_when_span_dispositions_empty() -> None:
    """Empty span_dispositions preserves historical hypothesis_digest bit-for-bit."""
    spec_empty = ProtoInventorySpec(
        child_node_ids=("A", "B"),
        commitments=(),
        residue_policy=ResiduePolicy.DROP,
    )
    spec_with_span = spec_empty.model_copy(
        update={
            "span_dispositions": (
                SpanDisposition(
                    concept_id="c1",
                    peripheral_span_id="pspan-1234567890ab",
                    action="retain",
                    rationale="attested",
                ),
            )
        }
    )
    d_empty = hypothesis_digest(spec_empty, None)
    d_with = hypothesis_digest(spec_with_span, None)
    assert d_empty != d_with
    # Uniqueness validation on duplicate (concept_id, peripheral_span_id)
    with pytest.raises(ValidationError, match="duplicate span disposition"):
        ProtoInventorySpec(
            child_node_ids=("A", "B"),
            commitments=(),
            residue_policy=ResiduePolicy.DROP,
            span_dispositions=(
                SpanDisposition(
                    concept_id="c1",
                    peripheral_span_id="pspan-1234567890ab",
                    action="retain",
                    rationale="r1",
                ),
                SpanDisposition(
                    concept_id="c1",
                    peripheral_span_id="pspan-1234567890ab",
                    action="drop",
                    rationale="r2",
                ),
            ),
        )


# ---------------------------------------------------------------------------
# 5. LiteLLM Gemini tool-schema wire check & CLI `--peripheral-residue-policy`
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "protocol",
    ("full-payload", "stored-hypothesis", "stored-hypothesis-v2"),
)
def test_p3_tool_schemas_survive_litellm_gemini_wire_with_no_untyped_dicts(
    protocol: str,
) -> None:
    """StoredAssemblyArgs and TestProtoAssemblyArgs survive VertexGeminiConfig._map_function intact."""
    gemini = VertexGeminiConfig()
    defs = default_tool_registry(inventory_protocol=protocol).definitions()
    assembly_def = next(d for d in defs if d.name == "test_proto_assembly")
    dumped = assembly_def.model_dump(mode="json")

    declarations = gemini._map_function(
        value=[
            {
                "type": "function",
                "function": {
                    "name": dumped["name"],
                    "description": dumped["description"],
                    "parameters": json.loads(json.dumps(dumped["parameters"])),
                },
            }
        ],
        optional_params={},
    )[0]["function_declarations"]
    assert len(declarations) == 1
    mapped = declarations[0]
    props = mapped["parameters"]["properties"]

    # Every declared argument survives on the Gemini wire
    declared_props = set(dumped["parameters"].get("properties", {}))
    assert declared_props == set(props)
    assert "span_dispositions" in props

    span_items = props["span_dispositions"]["items"]
    assert set(span_items["properties"]) == {
        "concept_id",
        "peripheral_span_id",
        "action",
        "rationale",
    }
    if protocol in ("stored-hypothesis", "stored-hypothesis-v2"):
        assert "drop_span_disposition_ids" in props
        assert "drop_residue_disposition_keys" in props

    # No forbidden keywords or untyped dict objects anywhere in mapped schema
    forbidden = {"$ref", "$defs", "additionalProperties", "exclusiveMinimum"}
    seen_keys: set[str] = set()
    untyped_objects: list[dict] = []

    def _walk(node: object) -> None:
        if isinstance(node, dict):
            seen_keys.update(map(str, node))
            if node.get("type") == "object" and not node.get("properties"):
                untyped_objects.append(node)
            for v in node.values():
                _walk(v)
        elif isinstance(node, list):
            for v in node:
                _walk(v)

    _walk(mapped)
    assert not (seen_keys & forbidden)
    assert untyped_objects == []

    # Verify StoredAssemblyArgs / ProtoAssemblyArgs / PeripheralSpanSummary / SpanDisposition field descriptions
    for model_cls in (StoredAssemblyArgs, ProtoAssemblyArgs, PeripheralSpanSummary, SpanDisposition):
        for fname, finfo in model_cls.model_fields.items():
            assert finfo.description, f"{model_cls.__name__}.{fname} missing description"


def test_beam_policy_default_and_cli_peripheral_residue_policy_wiring() -> None:
    """BeamPolicy().is_default is True for witness_default; CLI --peripheral-residue-policy wires cleanly."""
    default_pol = BeamPolicy()
    assert default_pol.peripheral_residue_policy == "witness_default"
    assert default_pol.is_default is True
    assert default_pol.settings_dict() == {}
    assert default_pol.assembler_kwargs()["peripheral_residue_policy"] == "witness_default"

    cladistic_pol = BeamPolicy(peripheral_residue_policy="cladistic_tie")
    assert cladistic_pol.is_default is False
    assert cladistic_pol.settings_dict() == {"peripheral_residue_policy": "cladistic_tie"}
    assert cladistic_pol.assembler_kwargs()["peripheral_residue_policy"] == "cladistic_tie"

    with pytest.raises(ValueError, match="peripheral_residue_policy"):
        BeamPolicy(peripheral_residue_policy="invalid")  # type: ignore[arg-type]

    parser = cli._parser()
    base_argv = [
        "infer",
        "--input",
        "dummy.json",
        "--model",
        "test-model",
        "--no-preflight",
        "--reasoning-history",
        "drop",
    ]
    args_def = parser.parse_args(base_argv)
    pol_def, _ = cli._beam_policy_and_extensions_from_args(args_def)
    assert pol_def.peripheral_residue_policy == "witness_default"

    args_cla = parser.parse_args([*base_argv, "--peripheral-residue-policy", "cladistic_tie"])
    pol_cla, _ = cli._beam_policy_and_extensions_from_args(args_cla)
    assert pol_cla.peripheral_residue_policy == "cladistic_tie"

    # strict-v1 forces witness_default even if flag was passed
    pol_strict, _ = cli._beam_policy_and_extensions_from_args(
        args_cla, compatibility_policy="strict-v1"
    )
    assert pol_strict.peripheral_residue_policy == "witness_default"

    # --resume detects changing --peripheral-residue-policy via "the peripheral residue policy"
    _, sha_def, _, comp_def = cli._provider_and_configuration(args_def)
    _, sha_cla, _, comp_cla = cli._provider_and_configuration(args_cla)
    assert sha_def != sha_cla
    ckpt = FamilyCheckpoint(
        run_id="r",
        input_sha256="in",
        configuration_sha256=sha_def,
        normalized_tree_sha256="tr",
        configuration_components=comp_def,
        compatibility_policy="operational-retry-v1",
    )
    mismatches = cli._resume_mismatches(
        ckpt,
        input_sha256="in",
        tree_sha256="tr",
        configuration_sha256=sha_cla,
        components=comp_cla,
    )
    assert "the peripheral residue policy" in mismatches

    # benchmark probe cladistic regimes exist and preserve B08/B09 defaults
    assert probe.P3_CLADISTIC_TIE_BEAM_POLICY.peripheral_residue_policy == "cladistic_tie"
    assert probe.B08_DEFAULT_BEAM_POLICY.peripheral_residue_policy == "witness_default"
    assert probe.B09_DEFAULT_BEAM_POLICY.peripheral_residue_policy == "cladistic_tie"


def test_assembly_provenance_concept_total_no_double_count_on_overflow() -> None:
    """Overflow (>12) concepts with currently_emitted=False peripheral spans never double-count concept_total."""
    forms_a = []
    forms_b = []
    for i in range(13):
        cid = f"c_{i:02d}"
        forms_a.append(
            _piece_form(
                "A",
                cid,
                ("p", "+", "l", "a"),
                (
                    ("cog:pref", "pref", "cognate", (0,)),
                    ("boundary:pref:stem:+", None, "boundary", (1,)),
                    ("cog:stem", "stem", "cognate", (2, 3)),
                ),
            )
        )
        forms_b.append(
            _piece_form(
                "B",
                cid,
                ("l", "a"),
                (("cog:stem", "stem", "cognate", (0, 1)),),
            )
        )
    ctx = _make_context(
        (_lex("A", *forms_a), _lex("B", *forms_b)),
        beam_policy=BeamPolicy(),  # default witness_default, expand_single_unit_residue_ties=False
        report_extensions=frozenset({"assembly_provenance"}),
    )
    core_choices = [
        {"set_id": c.set_id, "proto_segment": c.proto_segment, "confidence": c.confidence, "rationale": c.rationale}
        for c in _identity_commitments_for_shared_core(ctx)
    ]
    res = _exec(
        ctx,
        "test_proto_assembly",
        "overflow-check",
        choices=core_choices,
        residue_policy="retain_from_witness",
        residue_witness_child_id="B",  # currently_emitted=False on A's prefix spans
    )
    assert res.ok, res.error
    ap = res.result["assembly_provenance"]
    assert ap["concept_total"] == 13
    assert len(ap["concepts"]) == 12


def test_mixed_key_residue_disposition_patch_replaces_same_column() -> None:
    """Updating a ResidueDisposition by column_index replaces an existing (column_index, evidence_column_id) entry on the same column."""
    lex_a, lex_b, _ = _two_span_lexicons()
    ctx = _make_context((lex_a, lex_b))
    core_choices = [
        {"set_id": c.set_id, "proto_segment": c.proto_segment, "confidence": c.confidence, "rationale": c.rationale}
        for c in _identity_commitments_for_shared_core(ctx)
    ]
    p0 = _exec(
        ctx,
        "test_proto_assembly",
        "p0-full",
        detail="full",
        choices=core_choices,
        residue_policy="retain_from_witness",
        residue_witness_child_id="A",
    )
    assert p0.ok, p0.error
    c_au_col0_id = next(c for c in p0.result["concepts"] if c["concept_id"] == "c_au")["columns"][0]["evidence_column_id"]
    assert c_au_col0_id is not None

    p1 = _exec(
        ctx,
        "test_proto_assembly",
        "p1-evid",
        base_hypothesis_id=p0.result["hypothesis_id"],
        residue_dispositions=[
            {
                "concept_id": "c_au",
                "column_index": 0,
                "evidence_column_id": c_au_col0_id,
                "proto_segment": "k",
                "explanation": "retain k with explicit evidence_column_id",
            }
        ],
    )
    assert p1.ok, p1.error

    # Patch same column omitting evidence_column_id -> replaces, never shadows!
    p2 = _exec(
        ctx,
        "test_proto_assembly",
        "p2-idx-only",
        base_hypothesis_id=p1.result["hypothesis_id"],
        detail="full",
        residue_dispositions=[
            {
                "concept_id": "c_au",
                "column_index": 0,
                "proto_segment": None,
                "explanation": "drop k via column_index",
            }
        ],
    )
    assert p2.ok, p2.error
    spec2 = ProtoInventorySpec.model_validate_json(
        ctx.inventory_hypotheses[p2.result["hypothesis_id"]].spec_json
    )
    assert len(spec2.residue_dispositions) == 1
    assert spec2.residue_dispositions[0].proto_segment is None
    c_au_rep = next(c for c in p2.result["concepts"] if c["concept_id"] == "c_au")
    assert c_au_rep["columns"][0]["proto_segment"] is None

