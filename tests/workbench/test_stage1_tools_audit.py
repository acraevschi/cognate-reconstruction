"""Stage 1 Wave 1B audit tests for agent/schemas.py and agent/tools/* ($0, offline)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from cognate_reconstruction.agent.context import AgentContext
from cognate_reconstruction.agent.schemas import (
    MAX_INLINE_PATTERN_MEMBER_SET_IDS,
    ConceptHoldout,
    GetAlignmentsArgs,
    LLMToolCall,
    NodeLexiconSummary,
    NodePromptPayload,
    SearchFormsArgs,
    SummarizeCorrespondencesArgs,
)
from cognate_reconstruction.agent.tools import default_tool_registry
from cognate_reconstruction.agent.tools.correspondences import summarize_correspondences
from cognate_reconstruction.agent.tools.errors import ToolInputError
from cognate_reconstruction.agent.tools.evidence import search_forms
from cognate_reconstruction.agent.tools.get_alignments import get_alignments
from cognate_reconstruction.agent.tools.inventory_evidence import (
    apply_alignment_overrides,
    check_complementary_splits,
    node_inventory,
)
from cognate_reconstruction.agent.tools.local_witnesses import (
    MAX_OUTGROUP_VARIETIES_PER_QUERY,
    align_sequence_to_profile,
    local_witnesses,
)
from cognate_reconstruction.agent.tools.polarize import polarize
from cognate_reconstruction.agent.tools.proto_assembly import (
    assemble_node,
)
from cognate_reconstruction.agent.tools.realign import realign
from cognate_reconstruction.agent.tools.segment_morphemes import (
    remap_analysis,
    segment_morphemes,
)
from cognate_reconstruction.agent.tools.stored_hypothesis import (
    LocalCorrespondenceChoice,
    StoredAssemblyArgs,
)
from cognate_reconstruction.alignment.lingpy_adapter import LingPyAligner
from cognate_reconstruction.schemas.alignment import (
    AlignmentMember,
    AlignmentResult,
    CorrespondenceDetail,
    MultipleAlignmentMap,
)
from cognate_reconstruction.schemas.evidence import (
    EvidenceColumn,
    EvidencePiece,
    FormAnalysis,
    PieceSource,
)
from cognate_reconstruction.schemas.inventory import (
    AlignmentOverride,
    ProtoInventorySpec,
    ResiduePolicy,
    tolerant_legacy_deserialization,
)
from cognate_reconstruction.schemas.lexicon import (
    CognateMembership,
    CognateMembershipInterpretation,
    CognateMembershipProvenance,
    CognateMembershipScope,
    LanguageLexicon,
    LexicalForm,
)
from cognate_reconstruction.schemas.rules import AnchorPolicy
from cognate_reconstruction.schemas.traversal import (
    EvidenceKind,
    EvidenceRelation,
    NodeEvidence,
)
from tests.workbench.test_evidence_contract import context, form, lex


def _exec(
    ctx: AgentContext,
    name: str,
    call_id: str,
    *,
    protocol: str = "stored-hypothesis",
    **arguments,
):
    registry = default_tool_registry(inventory_protocol=protocol)
    return registry.execute(
        LLMToolCall(call_id=call_id, name=name, arguments=arguments),
        ctx,
    )


def _plain_form(
    variety_id: str,
    concept_id: str,
    segments: tuple[str, ...],
    *,
    form_id: str | None = None,
    cog_id: str | None = None,
    beam_rank: int | None = None,
    analysis: FormAnalysis | None = None,
) -> LexicalForm:
    fid = form_id or f"{variety_id}:{concept_id}:1"
    memberships = ()
    if cog_id is not None:
        memberships = (
            CognateMembership(
                membership_id=f"{fid}:m1",
                cognate_set_id=cog_id,
                scope=CognateMembershipScope.WHOLE_FORM,
                interpretation=CognateMembershipInterpretation.ASSERTED,
                segment_indices=(),
                provenance=CognateMembershipProvenance(
                    dataset_id="audit-test",
                    source_table="CognateTable",
                    source_row=1,
                    source_cognateset_id=cog_id,
                ),
            ),
        )
    return LexicalForm(
        form_id=fid,
        variety_id=variety_id,
        concept_id=concept_id,
        segments=segments,
        cognate_set_id=cog_id,
        cognate_memberships=memberships,
        beam_rank=beam_rank,
        analysis=analysis,
    )


def _node_evidence(
    lexicon: LanguageLexicon,
    relation: EvidenceRelation,
    kind: EvidenceKind = EvidenceKind.OBSERVED,
) -> NodeEvidence:
    return NodeEvidence(
        node_id=lexicon.variety_id,
        kind=kind,
        relation=relation,
        lexicon=lexicon,
        descendant_leaf_ids=(lexicon.variety_id,) if kind is EvidenceKind.OBSERVED else (),
    )


# ---------------------------------------------------------------------------
# 1. LocalCorrespondenceChoice.proto_segment validation (1A #1, #5)
# ---------------------------------------------------------------------------


def test_local_correspondence_choice_proto_segment_validation() -> None:
    for spelling in ("null", "None", "Ø", "∅"):
        choice = LocalCorrespondenceChoice(
            set_id="csu-1",
            proto_segment=spelling,
            confidence=0.9,
        )
        assert choice.proto_segment is None

    with pytest.raises(ValidationError, match="cannot be empty"):
        LocalCorrespondenceChoice(set_id="csu-1", proto_segment="", confidence=0.9)

    for boundary in ("+", "-"):
        with pytest.raises(ValidationError, match="structural separators"):
            LocalCorrespondenceChoice(
                set_id="csu-1", proto_segment=boundary, confidence=0.9
            )

    # Legacy tolerant mode preserves historical values without raising
    with tolerant_legacy_deserialization():
        legacy_plus = LocalCorrespondenceChoice(
            set_id="csu-1", proto_segment="+", confidence=0.9
        )
        legacy_null = LocalCorrespondenceChoice(
            set_id="csu-1", proto_segment="null", confidence=0.9
        )
    assert legacy_plus.proto_segment == "+"
    assert legacy_null.proto_segment == "null"

    via_context = LocalCorrespondenceChoice.model_validate(
        {"set_id": "csu-1", "proto_segment": "+", "confidence": 0.9},
        context={"legacy_tolerant": True},
    )
    assert via_context.proto_segment == "+"


# ---------------------------------------------------------------------------
# 2. NodePromptPayload phoneme_class_mode & concept_ids_omitted (1A #3, 1B #2)
# ---------------------------------------------------------------------------


def test_node_prompt_payload_serialization_omits_defaults_and_emits_active() -> None:
    children = (
        NodeLexiconSummary(node_id="A", name="A", form_count=2, concept_count=2),
        NodeLexiconSummary(node_id="B", name="B", form_count=2, concept_count=2),
    )
    off_payload = NodePromptPayload(
        node_id="P",
        active_children=children,
        phoneme_class_mode="off",
    )
    dumped_off = off_payload.model_dump(mode="json")
    assert "phoneme_class_mode" not in dumped_off
    assert "concept_ids_omitted" not in dumped_off
    assert "concept_ids_note" not in dumped_off

    model_payload = NodePromptPayload(
        node_id="P",
        active_children=children,
        phoneme_class_mode="model",
        concept_holdout=ConceptHoldout(held_out_share=0.2),
        concept_ids_omitted=True,
        concept_ids_note="Use list_concepts to browse all 900 concepts.",
    )
    dumped_model = model_payload.model_dump(mode="json")
    assert dumped_model["phoneme_class_mode"] == "model"
    assert dumped_model["concept_ids_omitted"] is True
    assert dumped_model["concept_ids_note"] == "Use list_concepts to browse all 900 concepts."

    file_payload = NodePromptPayload(
        node_id="P",
        active_children=children,
        phoneme_class_mode="file",
    )
    assert file_payload.model_dump(mode="json")["phoneme_class_mode"] == "file"


# ---------------------------------------------------------------------------
# 3. Incremental patching, symbolic $CLASS_ID, subset carve, restorations, splits (1A #7)
# ---------------------------------------------------------------------------


def _patching_context(*, phoneme_class_mode: str = "model") -> AgentContext:
    lex_a = lex(
        "A",
        form("A", ("p", "a"), (("c1", (0, 1)),), concept="c1"),
        form("A", ("t", "a"), (("c2", (0, 1)),), concept="c2"),
        form("A", ("k", "a"), (("c3", (0, 1)),), concept="c3"),
        form("A", ("m", "a"), (("c4", (0, 1)),), concept="c4"),
    )
    lex_b = lex(
        "B",
        form("B", ("p", "e"), (("c1", (0, 1)),), concept="c1"),
        form("B", ("t", "e"), (("c2", (0, 1)),), concept="c2"),
        form("B", ("k", "e"), (("c3", (0, 1)),), concept="c3"),
        form("B", ("m", "e"), (("c4", (0, 1)),), concept="c4"),
    )
    lex_out = lex(
        "OUT",
        form("OUT", ("ʔ", "p", "a"), (("c1", (0, 1, 2)),), concept="c1"),
        form("OUT", ("h", "t", "a"), (("c2", (0, 1, 2)),), concept="c2"),
    )
    return AgentContext(
        node_id="P",
        child_lexicons=(lex_a, lex_b),
        aligner=LingPyAligner(),
        evidence=(
            _node_evidence(lex_a, EvidenceRelation.ACTIVE_CHILD),
            _node_evidence(lex_b, EvidenceRelation.ACTIVE_CHILD),
            _node_evidence(lex_out, EvidenceRelation.OUTGROUP),
        ),
        phoneme_class_mode=phoneme_class_mode,
    )


def test_symbolic_phoneme_class_redesugars_on_patch_and_drop_fails_closed() -> None:
    ctx = _patching_context(phoneme_class_mode="model")
    inv, _ = node_inventory(ctx, segmentation_overlay_id=None, alignment_overlay_id=None)
    ae_pat = next(p for p in inv.recurrence_patterns if p.segments == ("a", "e"))
    p_set = next(s for s in inv.sets if s.segments == ("p", "p"))
    t_set = next(s for s in inv.sets if s.segments == ("t", "t"))
    k_set = next(s for s in inv.sets if s.segments == ("k", "k"))
    m_set = next(s for s in inv.sets if s.segments == ("m", "m"))

    # Initial preview defines STOP = {p, t} and references "$STOP _" on shared_claim.
    p1 = _exec(
        ctx,
        "test_proto_assembly",
        "pc1",
        phoneme_classes=[{"class_id": "STOP", "members": ["p", "t"]}],
        choices=[
            {"set_id": p_set.set_id, "proto_segment": "p", "confidence": 0.9, "rationale": "p"},
            {"set_id": t_set.set_id, "proto_segment": "t", "confidence": 0.9, "rationale": "t"},
            {"set_id": k_set.set_id, "proto_segment": "k", "confidence": 0.9, "rationale": "k"},
            {"set_id": m_set.set_id, "proto_segment": "m", "confidence": 0.9, "rationale": "m"},
        ],
        shared_claims=[
            {
                "pattern_id": ae_pat.set_id,
                "proto_segment": "a",
                "confidence": 0.9,
                "conditioning": "$STOP _",
                "rationale": "vowel after stop",
            }
        ],
        residue_policy="retain_from_witness",
        residue_witness_child_id="A",
    )
    assert p1.ok, p1.error
    h1 = p1.result["hypothesis_id"]
    diag1 = p1.result["conditioned_claim_diagnostics"][0]
    assert diag1["matched_columns"] == 2  # only after p, t

    # Snapshot preserves raw symbolic "$STOP _"
    snap1 = ctx.inventory_hypotheses[h1]
    assert snap1.raw_spec_json is not None
    assert "$STOP _" in snap1.raw_spec_json

    # Patch STOP to {p, t, k} WITHOUT re-emitting shared_claims -> inherited "$STOP _" re-desugars!
    p2 = _exec(
        ctx,
        "test_proto_assembly",
        "pc2",
        base_hypothesis_id=h1,
        phoneme_classes=[{"class_id": "STOP", "members": ["p", "t", "k"]}],
    )
    assert p2.ok, p2.error
    diag2 = p2.result["conditioned_claim_diagnostics"][0]
    assert diag2["matched_columns"] == 3  # now matches after p, t, AND k!

    # Dropping STOP while inherited shared_claim still references "$STOP _" must fail closed!
    p3 = _exec(
        ctx,
        "test_proto_assembly",
        "pc3",
        base_hypothesis_id=p2.result["hypothesis_id"],
        drop_phoneme_class_ids=["STOP"],
    )
    assert not p3.ok
    assert p3.error.code == "invalid-phoneme-class"


def test_shared_claims_subset_patch_carves_and_preserves_other_members() -> None:
    ctx = _patching_context(phoneme_class_mode="off")
    inv, _ = node_inventory(ctx, segmentation_overlay_id=None, alignment_overlay_id=None)
    ae_pat = next(p for p in inv.recurrence_patterns if p.segments == ("a", "e"))
    members = sorted(ae_pat.member_set_ids)
    assert len(members) == 4

    p1 = _exec(
        ctx,
        "test_proto_assembly",
        "sub1",
        shared_claims=[
            {
                "pattern_id": ae_pat.set_id,
                "proto_segment": "a",
                "confidence": 0.9,
                "rationale": "all four",
            }
        ],
        residue_policy="retain_from_witness",
        residue_witness_child_id="A",
    )
    assert p1.ok, p1.error
    h1 = p1.result["hypothesis_id"]

    # Patch explicit 1-member subset on the same (pattern_id, conditioning=None):
    # must carve members[0] out of the existing claim and preserve members[1:]!
    p2 = _exec(
        ctx,
        "test_proto_assembly",
        "sub2",
        base_hypothesis_id=h1,
        shared_claims=[
            {
                "pattern_id": ae_pat.set_id,
                "member_set_ids": [members[0]],
                "proto_segment": "e",
                "confidence": 0.8,
                "rationale": "subset override",
            }
        ],
    )
    assert p2.ok, p2.error
    assert set(p2.result["covered_set_ids"]) == set(members)
    spec2 = ProtoInventorySpec.model_validate_json(
        ctx.inventory_hypotheses[p2.result["hypothesis_id"]].spec_json
    )
    assert len(spec2.shared_claims) == 2
    by_proto = {sc.proto_segment: sc for sc in spec2.shared_claims}
    assert by_proto["e"].member_set_ids == (members[0],)
    assert by_proto["a"].exclude_set_ids == (members[0],)


def test_incremental_restorations_merge_drop_and_unknown_drop_ids_reject() -> None:
    ctx = _patching_context(phoneme_class_mode="off")
    inv, _ = node_inventory(ctx, segmentation_overlay_id=None, alignment_overlay_id=None)
    ae_pat = next(p for p in inv.recurrence_patterns if p.segments == ("a", "e"))
    p_set = next(s for s in inv.sets if s.segments == ("p", "p"))

    p1 = _exec(
        ctx,
        "test_proto_assembly",
        "rest1",
        choices=[
            {"set_id": p_set.set_id, "proto_segment": "p", "confidence": 0.9, "rationale": "p"}
        ],
        shared_claims=[
            {"pattern_id": ae_pat.set_id, "proto_segment": "a", "confidence": 0.9, "rationale": "a"}
        ],
        restorations=[
            {
                "concept_id": "c1",
                "unit_id": "c1",
                "before_column_index": 0,
                "proto_segment": "ʔ",
                "restored_from_node_ids": ["OUT"],
                "directionality_rationale": "OUT retains glottal stop",
            }
        ],
        residue_policy="retain_from_witness",
        residue_witness_child_id="A",
    )
    assert p1.ok, p1.error
    h1 = p1.result["hypothesis_id"]

    # Patch a second restoration on c2 -> merges incrementally, keeping c1's restoration!
    p2 = _exec(
        ctx,
        "test_proto_assembly",
        "rest2",
        base_hypothesis_id=h1,
        restorations=[
            {
                "concept_id": "c2",
                "unit_id": "c2",
                "before_column_index": 0,
                "proto_segment": "h",
                "restored_from_node_ids": ["OUT"],
                "directionality_rationale": "OUT retains h",
            }
        ],
    )
    assert p2.ok, p2.error
    h2 = p2.result["hypothesis_id"]
    spec2 = ProtoInventorySpec.model_validate_json(ctx.inventory_hypotheses[h2].spec_json)
    assert {(r.concept_id, r.proto_segment) for r in spec2.restorations} == {
        ("c1", "ʔ"),
        ("c2", "h"),
    }

    # Drop c1 restoration via drop_restoration_keys -> preserves c2
    p3 = _exec(
        ctx,
        "test_proto_assembly",
        "rest3",
        base_hypothesis_id=h2,
        drop_restoration_keys=["c1:0"],
    )
    assert p3.ok, p3.error
    spec3 = ProtoInventorySpec.model_validate_json(
        ctx.inventory_hypotheses[p3.result["hypothesis_id"]].spec_json
    )
    assert [(r.concept_id, r.proto_segment) for r in spec3.restorations] == [("c2", "h")]

    # Unknown drop_restoration_keys rejected
    bad_drop_rest = _exec(
        ctx,
        "test_proto_assembly",
        "rest-bad",
        base_hypothesis_id=h2,
        drop_restoration_keys=["c99:0"],
    )
    assert not bad_drop_rest.ok
    assert bad_drop_rest.error.code == "unknown-restoration"

    # Unknown or wrong-prefix drop_set_ids / drop_pattern_ids rejected cleanly
    bad_drop_set = _exec(
        ctx,
        "test_proto_assembly",
        "drop-wrong-set",
        base_hypothesis_id=h1,
        drop_set_ids=[ae_pat.set_id],  # csp-* in drop_set_ids
    )
    assert not bad_drop_set.ok
    assert bad_drop_set.error.code == "invalid-hypothesis-patch"
    assert "drop_pattern_ids" in (bad_drop_set.error.remediation or "")

    bad_drop_pat = _exec(
        ctx,
        "test_proto_assembly",
        "drop-wrong-pat",
        base_hypothesis_id=h1,
        drop_pattern_ids=[p_set.set_id],  # csu-* in drop_pattern_ids
    )
    assert not bad_drop_pat.ok
    assert bad_drop_pat.error.code == "invalid-hypothesis-patch"
    assert "drop_set_ids" in (bad_drop_pat.error.remediation or "")


def test_choice_underscore_merges_and_asymmetric_or_vacuous_splits_rejected() -> None:
    ctx = context(
        lex(
            "A",
            form("A", ("p", "i"), (("c1", (0, 1)),), concept="c1"),
            form("A", ("p", "a"), (("c2", (0, 1)),), concept="c2"),
        ),
        lex(
            "B",
            form("B", ("f", "i"), (("c1", (0, 1)),), concept="c1"),
            form("B", ("v", "a"), (("c2", (0, 1)),), concept="c2"),
        ),
    )
    inv, _ = node_inventory(ctx, segmentation_overlay_id=None, alignment_overlay_id=None)
    s_pf = next(s for s in inv.sets if s.segments == ("p", "f"))
    s_pv = next(s for s in inv.sets if s.segments == ("p", "v"))
    s_i = next(s for s in inv.sets if s.segments == ("i", "i"))
    s_a = next(s for s in inv.sets if s.segments == ("a", "a"))

    # 1. LocalCorrespondenceChoice(conditioning="_", merges_with_set_id=...) -> ToolInputError (not raw ValidationError)
    res_under = _exec(
        ctx,
        "test_proto_assembly",
        "under-merge",
        choices=[
            {
                "set_id": s_pf.set_id,
                "proto_segment": "p",
                "confidence": 0.9,
                "conditioning": "_",
                "merges_with_set_id": s_pv.set_id,
                "rationale": "bad underscore merge",
            }
        ],
        residue_policy="drop",
    )
    assert not res_under.ok
    assert res_under.error.error_type == "ToolInputError"
    assert res_under.error.code == "non-complementary-split"

    # 2. One-way asymmetric merges_with_set_id rejected
    res_asym = _exec(
        ctx,
        "test_proto_assembly",
        "asym-merge",
        choices=[
            {
                "set_id": s_pf.set_id,
                "proto_segment": "p",
                "confidence": 0.9,
                "conditioning": "_ i",
                "merges_with_set_id": s_pv.set_id,
                "rationale": "only left declares merge",
            },
            {
                "set_id": s_pv.set_id,
                "proto_segment": "p",
                "confidence": 0.9,
                "conditioning": "_ a",
                "rationale": "right omits merges_with_set_id",
            },
            {"set_id": s_i.set_id, "proto_segment": "i", "confidence": 0.9, "rationale": "i"},
            {"set_id": s_a.set_id, "proto_segment": "a", "confidence": 0.9, "rationale": "a"},
        ],
        residue_policy="drop",
    )
    assert not res_asym.ok
    assert res_asym.error.code == "non-complementary-split"

    # 3. Vacuous split (0 occurrences in claimed environment) shadowed by unconditioned elsewhere -> rejected!
    res_vacuous = _exec(
        ctx,
        "test_proto_assembly",
        "vacuous-split",
        choices=[
            {
                "set_id": s_pf.set_id,
                "proto_segment": "p",
                "confidence": 0.9,
                "conditioning": "_ u",  # never occurs!
                "merges_with_set_id": s_pv.set_id,
                "rationale": "vacuous env",
            },
            {
                "set_id": s_pf.set_id,
                "proto_segment": "f",
                "confidence": 0.6,
                "conditioning": None,
                "rationale": "elsewhere covers c1",
                "directionality_rationale": "elsewhere",
            },
            {
                "set_id": s_pv.set_id,
                "proto_segment": "p",
                "confidence": 0.9,
                "conditioning": "_ a",
                "merges_with_set_id": s_pf.set_id,
                "rationale": "before a",
            },
            {"set_id": s_i.set_id, "proto_segment": "i", "confidence": 0.9, "rationale": "i"},
            {"set_id": s_a.set_id, "proto_segment": "a", "confidence": 0.9, "rationale": "a"},
        ],
        residue_policy="drop",
    )
    assert not res_vacuous.ok
    assert res_vacuous.error.code == "non-complementary-split"


# ---------------------------------------------------------------------------
# 4. Peripheral span all-gap parity & orphaned SpanDisposition rejection (1A #4)
# ---------------------------------------------------------------------------


def test_orphaned_span_disposition_rejected_when_covered_by_committed_set() -> None:
    lex_a = lex(
        "A",
        form("A", ("ʔ", "a", "+", "p", "a"), (("c1", (0, 1, 2, 3, 4)),), concept="c1"),
    )
    lex_b = lex(
        "B",
        form("B", ("p", "a"), (("c1", (0, 1)),), concept="c1"),
    )
    ctx = AgentContext(
        node_id="P",
        child_lexicons=(lex_a, lex_b),
        aligner=LingPyAligner(),
        report_extensions=frozenset({"assembly_provenance"}),
    )
    inv, _ = node_inventory(ctx, segmentation_overlay_id=None, alignment_overlay_id=None)
    p_set = next(s for s in inv.sets if s.segments == ("p", "p"))
    a_set = next(s for s in inv.sets if s.segments == ("a", "a"))
    pref_q_set = next(s for s in inv.sets if s.segments == ("ʔ", None))
    pref_a_set = next(s for s in inv.sets if s.segments == ("a", None))

    # First preview discovers active pspan-* on the uncommitted prefix 'ʔ a +'
    pv1 = _exec(
        ctx,
        "test_proto_assembly",
        "span1",
        choices=[
            {"set_id": p_set.set_id, "proto_segment": "p", "confidence": 0.9, "rationale": "p"},
            {"set_id": a_set.set_id, "proto_segment": "a", "confidence": 0.9, "rationale": "a"},
        ],
        residue_policy="retain_from_witness",
        residue_witness_child_id="A",
    )
    assert pv1.ok, pv1.error
    spans = pv1.result["assembly_provenance"]["concepts"][0]["peripheral_spans"]
    assert len(spans) == 1
    pspan_id = spans[0]["peripheral_span_id"]

    # Applying span_disposition on uncommitted span succeeds
    pv2 = _exec(
        ctx,
        "test_proto_assembly",
        "span2",
        base_hypothesis_id=pv1.result["hypothesis_id"],
        span_dispositions=[
            {
                "concept_id": "c1",
                "peripheral_span_id": pspan_id,
                "action": "drop",
                "rationale": "innovation in A",
            }
        ],
    )
    assert pv2.ok, pv2.error

    # Committing sets over all columns of that span makes the SpanDisposition a dead no-op
    # -> must be rejected with unknown-peripheral-span instead of silently succeeding!
    # (Commit 'ʔ' and 'a' and '+'? Note '+' cannot be committed, so commit sets over a
    #  non-boundary 2-column peripheral span to verify full coverage orphan detection.)
    lex_a2 = lex("A", form("A", ("ʔ", "o", "p", "a"), (("c2", (0, 1, 2, 3)),), concept="c2"))
    lex_b2 = lex("B", form("B", ("p", "a"), (("c2", (0, 1)),), concept="c2"))
    ctx2 = AgentContext(
        node_id="P",
        child_lexicons=(lex_a2, lex_b2),
        aligner=LingPyAligner(),
        report_extensions=frozenset({"assembly_provenance"}),
    )
    inv2, _ = node_inventory(ctx2, segmentation_overlay_id=None, alignment_overlay_id=None)
    p2 = next(s for s in inv2.sets if s.segments == ("p", "p"))
    a2 = next(s for s in inv2.sets if s.segments == ("a", "a"))
    q2 = next(s for s in inv2.sets if s.segments == ("ʔ", None))
    o2 = next(s for s in inv2.sets if s.segments == ("o", None))
    pv_base = _exec(
        ctx2,
        "test_proto_assembly",
        "s2-base",
        choices=[
            {"set_id": p2.set_id, "proto_segment": "p", "confidence": 0.9, "rationale": "p"},
            {"set_id": a2.set_id, "proto_segment": "a", "confidence": 0.9, "rationale": "a"},
        ],
        residue_policy="retain_from_witness",
        residue_witness_child_id="A",
    )
    assert pv_base.ok, pv_base.error
    pspan2 = pv_base.result["assembly_provenance"]["concepts"][0]["peripheral_spans"][0][
        "peripheral_span_id"
    ]
    pv_orphan = _exec(
        ctx2,
        "test_proto_assembly",
        "s2-orphan",
        base_hypothesis_id=pv_base.result["hypothesis_id"],
        choices=[
            {"set_id": q2.set_id, "proto_segment": "ʔ", "confidence": 0.9, "rationale": "q"},
            {"set_id": o2.set_id, "proto_segment": "o", "confidence": 0.9, "rationale": "o"},
        ],
        span_dispositions=[
            {
                "concept_id": "c2",
                "peripheral_span_id": pspan2,
                "action": "drop",
                "rationale": "now dead no-op",
            }
        ],
    )
    assert not pv_orphan.ok
    assert pv_orphan.error.code == "unknown-peripheral-span"


# ---------------------------------------------------------------------------
# 5. anchor_match_factor propagation in proto_assembly (1A #6)
# ---------------------------------------------------------------------------


def test_proto_assembly_reads_context_anchor_match_factor() -> None:
    lex_a = lex("A", form("A", ("p", "a"), (("c1", (0, 1)),), concept="c1"))
    lex_b = lex("B", form("B", ("f", "a"), (("c1", (0, 1)),), concept="c1"))
    anchor = _plain_form("P", "c1", ("p", "a"), form_id="anc:c1")
    ctx = AgentContext(
        node_id="P",
        child_lexicons=(lex_a, lex_b),
        aligner=LingPyAligner(),
        anchors=(anchor,),
        anchor_policy=AnchorPolicy.SCORED,
    )
    inv, _ = node_inventory(ctx, segmentation_overlay_id=None, alignment_overlay_id=None)
    pf = next(s for s in inv.sets if s.segments == ("p", "f"))
    aa = next(s for s in inv.sets if s.segments == ("a", "a"))
    spec = ProtoInventorySpec(
        child_node_ids=("A", "B"),
        commitments=(
            {
                "set_id": pf.set_id,
                "reflexes": ("p", "f"),
                "proto_segment": "p",
                "support": pf.support,
                "confidence": 0.5,
                "rationale": "p",
            },
            {
                "set_id": aa.set_id,
                "reflexes": ("a", "a"),
                "proto_segment": "a",
                "support": aa.support,
                "confidence": 0.9,
                "rationale": "a",
            },
        ),
        residue_policy=ResiduePolicy.DROP,
    )
    # Use tied_confidence_threshold=0.5 so ("p", "a") (anchor match) competes with ("f", "a")
    # under Stage 2 normalized log_scores (where a 1-candidate beam always has log_score == 0.0).
    from cognate_reconstruction.traversal.assembler import BeamPolicy

    ctx = AgentContext(
        node_id="P",
        child_lexicons=(lex_a, lex_b),
        aligner=LingPyAligner(),
        anchors=(anchor,),
        anchor_policy=AnchorPolicy.SCORED,
        beam_policy=BeamPolicy(tied_confidence_threshold=0.5),
    )
    step_default, _ = assemble_node(ctx, spec, node_id="P", segmentation_overlay_id=None)
    ctx.anchor_match_factor = 7.5  # type: ignore[attr-defined]
    step_custom, _ = assemble_node(ctx, spec, node_id="P", segmentation_overlay_id=None)
    cand_default = next(
        c for c in step_default.output_beam.distributions[0].candidates if c.segments == ("p", "a")
    )
    cand_custom = next(
        c for c in step_custom.output_beam.distributions[0].candidates if c.segments == ("p", "a")
    )
    assert cand_default.log_score <= 0.0 and cand_custom.log_score <= 0.0
    assert cand_default.probability != pytest.approx(cand_custom.probability)
    assert cand_default.probability > cand_custom.probability


# ---------------------------------------------------------------------------
# 6. Overlays & alignment-edit tools (1A #8)
# ---------------------------------------------------------------------------


def test_get_alignments_alignment_overlay_id_and_search_forms_segmentation_overlay_id() -> None:
    lex_a = lex("A", form("A", ("m", "a", "t", "a"), (("c1", (0, 1, 2, 3)),), concept="c1"))
    lex_b = lex("B", form("B", ("t", "a"), (("c1", (0, 1)),), concept="c1"))
    ctx = AgentContext(
        node_id="P",
        child_lexicons=(lex_a, lex_b),
        aligner=LingPyAligner(),
    )

    # 1. realign with "analysis_ids": null -> no unhandled TypeError!
    r_res = _exec(
        ctx,
        "realign",
        "realign-null",
        overrides=[
            {
                "concept_id": "c1",
                "unit_id": "c1",
                "analysis_ids": None,
                "rows": [
                    ["m", "a", "t", "a"],
                    [None, None, "t", "a"],
                ],
                "joins_set_id": None,
                "rationale": "align stem ta",
            }
        ],
        rationale="test null analysis_ids",
    )
    assert r_res.ok, r_res.error
    aln_overlay_id = r_res.result["alignment_overlay_id"]

    # 2. get_alignments accepts alignment_overlay_id and reflects realigned columns
    ga_res = _exec(
        ctx,
        "get_alignments",
        "ga-overlay",
        node_ids=["A", "B"],
        concept_ids=["c1"],
        alignment_overlay_id=aln_overlay_id,
    )
    assert ga_res.ok, ga_res.error
    assert ga_res.result["alignment_overlay_id"] == aln_overlay_id
    members = {
        m["variety_id"]: m["aligned_segments"]
        for m in ga_res.result["alignment_map"]["alignments"][0]["members"]
    }
    assert members["B"] == [None, None, "t", "a"]

    # 3. segment_morphemes + search_forms(segmentation_overlay_id=...)
    form_a_id = lex_a.forms[0].form_id
    seg_res = _exec(
        ctx,
        "segment_morphemes",
        "seg-1",
        segmentations=[{"form_id": form_a_id, "segments": ["m", "a", "+", "t", "a"]}],
        rationale="split prefix",
    )
    assert seg_res.ok, seg_res.error
    seg_overlay_id = seg_res.result["segmentation_overlay_id"]

    # Verify remap_analysis did NOT absorb '+' into a phonetic piece
    seg_form = ctx.forms_for_overlay(seg_overlay_id)[form_a_id]
    assert seg_form.analysis is not None
    boundary_pieces = [p for p in seg_form.analysis.pieces if p.kind == "boundary"]
    assert len(boundary_pieces) == 1
    assert boundary_pieces[0].segment_indices == (2,)
    for piece in seg_form.analysis.pieces:
        if piece.kind != "boundary":
            assert all(seg_form.segments[i] not in {"+", "-"} for i in piece.segment_indices)

    sf_res = _exec(
        ctx,
        "search_forms",
        "sf-overlay",
        segment_pattern=["+"],
        segmentation_overlay_id=seg_overlay_id,
    )
    assert sf_res.ok, sf_res.error
    assert sf_res.result["segmentation_overlay_id"] == seg_overlay_id
    assert sf_res.result["total_match_count"] == 1
    assert sf_res.result["hits"][0]["form"]["segments"] == ["m", "a", "+", "t", "a"]

    # Without overlay, '+' is not present
    sf_base = _exec(ctx, "search_forms", "sf-base", segment_pattern=["+"])
    assert sf_base.ok
    assert sf_base.result["total_match_count"] == 0


def test_realign_no_overlay_leak_and_duplicate_leaf_digest_match() -> None:
    # Duplicate identical leaf forms in A merge via merge_compatible_analyses in evidence_map.
    f_a1 = _plain_form("A", "c1", ("m", "a", "t", "a"), form_id="A:c1:1", cog_id="g1")
    f_a2 = _plain_form("A", "c1", ("m", "a", "t", "a"), form_id="A:c1:2", cog_id="g1")
    f_b1 = _plain_form("B", "c1", ("t", "a"), form_id="B:c1:1", cog_id="g1")
    ctx = AgentContext(
        node_id="P",
        child_lexicons=(
            LanguageLexicon(variety_id="A", name="A", forms=(f_a1, f_a2)),
            LanguageLexicon(variety_id="B", name="B", forms=(f_b1,)),
        ),
        aligner=LingPyAligner(),
    )
    r_ok = _exec(
        ctx,
        "realign",
        "r-dup",
        overrides=[
            {
                "concept_id": "c1",
                "rows": [
                    ["m", "a", "t", "a"],
                    [None, None, "t", "a"],
                ],
                "joins_set_id": None,
                "rationale": "align stem despite merged duplicate leaf forms",
            }
        ],
        rationale="merged leaf digest parity",
    )
    assert r_ok.ok, r_ok.error
    ov_id = r_ok.result["alignment_overlay_id"]
    # Verify evidence_map actually applies the override (no silent digest mismatch!)
    _, aln_map = node_inventory(ctx, segmentation_overlay_id=None, alignment_overlay_id=ov_id)
    members = {m.variety_id: m.aligned_segments for m in aln_map.alignments[0].members}
    assert members["B"] == (None, None, "t", "a")

    # Failed realign (bogus joins_set_id) must NOT leak overlay into context.alignment_overlays
    before_keys = set(ctx.alignment_overlays)
    r_fail = _exec(
        ctx,
        "realign",
        "r-fail",
        overrides=[
            {
                "concept_id": "c1",
                "rows": [
                    ["m", "a", "t", "a"],
                    ["t", "a", None, None],
                ],
                "joins_set_id": "csu-does-not-exist",
                "rationale": "should fail join check",
            }
        ],
        rationale="must not leak overlay",
    )
    assert not r_fail.ok
    assert set(ctx.alignment_overlays) == before_keys


def test_polarize_subset_reordered_children_and_single_child_validation() -> None:
    lex_a = lex("A", form("A", ("p", "a"), (("c1", (0, 1)),), concept="c1"))
    lex_b = lex("B", form("B", ("f", "a"), (("c1", (0, 1)),), concept="c1"))
    lex_c = lex("C", form("C", ("p", "a"), (("c1", (0, 1)),), concept="c1"))
    lex_out = lex("OUT", form("OUT", ("p", "a"), (("c1", (0, 1)),), concept="c1"))
    ctx = AgentContext(
        node_id="P",
        child_lexicons=(lex_a, lex_b, lex_c),
        aligner=LingPyAligner(),
        evidence=(
            _node_evidence(lex_a, EvidenceRelation.ACTIVE_CHILD),
            _node_evidence(lex_b, EvidenceRelation.ACTIVE_CHILD),
            _node_evidence(lex_c, EvidenceRelation.ACTIVE_CHILD),
            _node_evidence(lex_out, EvidenceRelation.OUTGROUP),
        ),
    )
    inv, _ = node_inventory(ctx, segmentation_overlay_id=None, alignment_overlay_id=None)
    pfp = next(s for s in inv.sets if s.segments == ("p", "f", "p"))

    # Reordered child_ids with full-node set_id succeeds cleanly
    pol_reord = _exec(
        ctx,
        "polarize",
        "pol-reord",
        child_ids=["B", "A", "C"],
        correspondence=["f", "p", "p"],
        set_id=pfp.set_id,
    )
    assert pol_reord.ok, pol_reord.error
    assert pol_reord.result["columns_matched"] == 1
    assert pol_reord.result["witness_count"] == 1

    # Subset child_ids succeeds cleanly
    pol_sub = _exec(
        ctx,
        "polarize",
        "pol-sub",
        child_ids=["B", "A"],
        correspondence=["f", "p"],
    )
    assert pol_sub.ok, pol_sub.error
    assert pol_sub.result["columns_matched"] == 1

    # Single-child polarize still enforces alignment_overlay_id & set_id validation
    pol_bad_ov = _exec(
        ctx,
        "polarize",
        "pol-bad-ov",
        child_ids=["A"],
        correspondence=["p"],
        alignment_overlay_id="aln-bogus",
    )
    assert not pol_bad_ov.ok
    assert pol_bad_ov.error.code == "unknown-overlay"

    pol_single_set = _exec(
        ctx,
        "polarize",
        "pol-single-set",
        child_ids=["A"],
        correspondence=["p"],
        set_id=pfp.set_id,
    )
    assert not pol_single_set.ok
    assert pol_single_set.error.code == "unknown-correspondence-set"

    # respect_cognate_sets=False still enforces set_id validation
    pol_false_set = _exec(
        ctx,
        "polarize",
        "pol-false-set",
        child_ids=["A", "B", "C"],
        correspondence=["p", "f", "p"],
        respect_cognate_sets=False,
        set_id="cs-bogus",
    )
    assert not pol_false_set.ok
    assert pol_false_set.error.code == "unknown-correspondence-set"


def test_apply_alignment_overrides_reordered_and_multi_unit_safe() -> None:
    aln_u1 = AlignmentResult(
        alignment_id="a1",
        concept_id="c1",
        members=(
            AlignmentMember(form_id="B:1", variety_id="B", concept_id="c1", aligned_segments=("p", "a")),
            AlignmentMember(form_id="A:1", variety_id="A", concept_id="c1", aligned_segments=("k", "i")),
        ),
        evidence_columns=(
            EvidenceColumn(column_id="col1", unit_id="u1", scope_id="u1", kind="cognate"),
            EvidenceColumn(column_id="col2", unit_id="u1", scope_id="u1", kind="cognate"),
        ),
    )
    aln_u2 = AlignmentResult(
        alignment_id="a2",
        concept_id="c1",
        members=(
            AlignmentMember(form_id="B:1", variety_id="B", concept_id="c1", aligned_segments=("t", "u")),
            AlignmentMember(form_id="A:1", variety_id="A", concept_id="c1", aligned_segments=("d", "u")),
        ),
        evidence_columns=(
            EvidenceColumn(column_id="col3", unit_id="u2", scope_id="u2", kind="cognate"),
            EvidenceColumn(column_id="col4", unit_id="u2", scope_id="u2", kind="cognate"),
        ),
    )
    amap = MultipleAlignmentMap(
        variety_ids=("B", "A"),
        alignments=(aln_u1, aln_u2),
        pairwise_correspondences=(),
        detail=CorrespondenceDetail.SUMMARY,
    )
    ov_u1 = AlignmentOverride(
        concept_id="c1",
        unit_id="u1",
        rows=(("k", None, "i"), ("p", "a", None)),  # child_ids order ("A", "B")
        rationale="u1 override",
    )
    ov_u2 = AlignmentOverride(
        concept_id="c1",
        unit_id="u2",
        rows=((None, "d", "u"), ("t", None, "u")),  # child_ids order ("A", "B")
        rationale="u2 override",
    )
    rebuilt = apply_alignment_overrides(amap, (ov_u1, ov_u2), ("A", "B"))
    m1 = {m.variety_id: m.aligned_segments for m in rebuilt.alignments[0].members}
    m2 = {m.variety_id: m.aligned_segments for m in rebuilt.alignments[1].members}
    assert m1["A"] == ("k", None, "i")
    assert m1["B"] == ("p", "a", None)
    assert m2["A"] == (None, "d", "u")
    assert m2["B"] == ("t", None, "u")


# ---------------------------------------------------------------------------
# 7 & 8. Preview/commit parity, survey fixes & context-window caps (1A #17, 1B #2)
# ---------------------------------------------------------------------------


def test_commit_conditioned_diagnostics_scoped_firing_and_full_payload_residue_guard() -> None:
    ctx = _patching_context(phoneme_class_mode="model")
    inv, _ = node_inventory(ctx, segmentation_overlay_id=None, alignment_overlay_id=None)
    ae_pat = next(p for p in inv.recurrence_patterns if p.segments == ("a", "e"))
    p_set = next(s for s in inv.sets if s.segments == ("p", "p"))
    t_set = next(s for s in inv.sets if s.segments == ("t", "t"))
    k_set = next(s for s in inv.sets if s.segments == ("k", "k"))
    m_set = next(s for s in inv.sets if s.segments == ("m", "m"))

    # 1. Scoped test_proto_assembly(concept_ids=["c1"]) scopes firing_records strictly to c1!
    scoped_pv = _exec(
        ctx,
        "test_proto_assembly",
        "pv-scoped",
        concept_ids=["c1"],
        choices=[
            {"set_id": p_set.set_id, "proto_segment": "p", "confidence": 0.9, "rationale": "p"},
            {"set_id": t_set.set_id, "proto_segment": "t", "confidence": 0.9, "rationale": "t"},
            {"set_id": k_set.set_id, "proto_segment": "k", "confidence": 0.9, "rationale": "k"},
            {"set_id": m_set.set_id, "proto_segment": "m", "confidence": 0.9, "rationale": "m"},
        ],
        shared_claims=[
            {
                "pattern_id": ae_pat.set_id,
                "proto_segment": "a",
                "confidence": 0.9,
                "conditioning": "{p, t} _",
                "rationale": "vowel after p/t",
            }
        ],
        residue_policy="retain_from_witness",
        residue_witness_child_id="A",
    )
    assert scoped_pv.ok, scoped_pv.error
    scoped_diag = scoped_pv.result["conditioned_claim_diagnostics"][0]
    assert scoped_diag["total_pattern_columns"] == 1
    assert scoped_diag["matched_columns"] == 1

    # 2. Full preview + commit populates CommitReconstructionResult.assembly.conditioned_claim_diagnostics!
    full_pv = _exec(
        ctx,
        "test_proto_assembly",
        "pv-full",
        choices=[
            {"set_id": p_set.set_id, "proto_segment": "p", "confidence": 0.9, "rationale": "p"},
            {"set_id": t_set.set_id, "proto_segment": "t", "confidence": 0.9, "rationale": "t"},
            {"set_id": k_set.set_id, "proto_segment": "k", "confidence": 0.9, "rationale": "k"},
            {"set_id": m_set.set_id, "proto_segment": "m", "confidence": 0.9, "rationale": "m"},
        ],
        shared_claims=[
            {
                "pattern_id": ae_pat.set_id,
                "proto_segment": "a",
                "confidence": 0.9,
                "conditioning": "{p, t} _",
                "rationale": "vowel after p/t",
            }
        ],
        residue_policy="retain_from_witness",
        residue_witness_child_id="A",
    )
    assert full_pv.ok, full_pv.error
    commit_res = _exec(
        ctx,
        "commit_reconstruction",
        "commit-1",
        node_id="P",
        hypothesis_id=full_pv.result["hypothesis_id"],
        anomalies=[],
        summary="Conditioned vowel rule.",
    )
    assert commit_res.ok, commit_res.error
    commit_diags = commit_res.result["assembly"]["conditioned_claim_diagnostics"]
    assert commit_diags is not None
    assert commit_diags[0]["matched_columns"] == 2
    assert commit_diags[0]["total_pattern_columns"] == 4

    # 3. full-payload (stored=False) enforces excessive-unaccounted-residue-drop!
    ctx_fp = _patching_context(phoneme_class_mode="off")
    inv_fp, _ = node_inventory(ctx_fp, segmentation_overlay_id=None, alignment_overlay_id=None)
    p_fp = next(s for s in inv_fp.sets if s.segments == ("p", "p"))
    fp_comm = {
        "set_id": p_fp.set_id,
        "reflexes": ["p", "p"],
        "proto_segment": "p",
        "support": p_fp.support,
        "confidence": 0.9,
        "rationale": "only one set",
    }
    fp_pv = _exec(
        ctx_fp,
        "test_proto_assembly",
        "fp-drop",
        protocol="full-payload",
        commitments=[fp_comm],
        residue_policy="drop",
    )
    assert fp_pv.ok, fp_pv.error
    assert fp_pv.result["commit_ready"] is False
    assert any(
        req["code"] == "excessive-unaccounted-residue-drop"
        for req in fp_pv.result["missing_commit_requirements"]
    )
    fp_commit = _exec(
        ctx_fp,
        "commit_reconstruction",
        "fp-commit-blocked",
        protocol="full-payload",
        node_id="P",
        inventory={
            "child_node_ids": ["A", "B"],
            "commitments": [fp_comm],
            "residue_policy": "drop",
            "assembly_validation_call_id": "fp-drop",
        },
        anomalies=[],
        summary="should be blocked by drop guard",
    )
    assert not fp_commit.ok
    assert fp_commit.error.code == "excessive-unaccounted-residue-drop"

    # Acknowledging allow_high_drop_residue=True unblocks full-payload commit
    fp_pv_ok = _exec(
        ctx_fp,
        "test_proto_assembly",
        "fp-drop-ack",
        protocol="full-payload",
        commitments=[fp_comm],
        residue_policy="drop",
        allow_high_drop_residue=True,
    )
    assert fp_pv_ok.ok and fp_pv_ok.result["commit_ready"] is True
    fp_commit_ok = _exec(
        ctx_fp,
        "commit_reconstruction",
        "fp-commit-ok",
        protocol="full-payload",
        node_id="P",
        inventory={
            "child_node_ids": ["A", "B"],
            "commitments": [fp_comm],
            "residue_policy": "drop",
            "assembly_validation_call_id": "fp-drop-ack",
        },
        anomalies=[],
        summary="explicitly acknowledged drop residue",
    )
    assert fp_commit_ok.ok, fp_commit_ok.error


def test_cascade_validation_canonicalizes_child_order_and_rejects_scoped_preview() -> None:
    ctx = _patching_context(phoneme_class_mode="off")
    # 1. Scoped 1-concept cascade preview is rejected for whole-node commit
    sc = _exec(
        ctx,
        "test_rule_cascade",
        "casc-scoped",
        rules=[{"dsl": "e > a", "source_child_ids": ["B"]}],
        concept_ids=["c1"],
    )
    assert sc.ok, sc.error
    bad_commit = _exec(
        ctx,
        "commit_reconstruction",
        "commit-scoped-casc",
        node_id="P",
        rules=[
            {
                "dsl": "e > a",
                "source_child_ids": ["B"],
                "confidence": 0.9,
                "validation_call_id": "casc-scoped",
                "rationale": "e to a",
            }
        ],
        cascade_validation_call_id="casc-scoped",
        anomalies=[],
        summary="scoped cascade should fail",
    )
    assert not bad_commit.ok
    assert bad_commit.error.code == "cascade-scope-incomplete"

    # 2. Reordered source_child_ids on full-node cascade commit succeeds!
    full_c = _exec(
        ctx,
        "test_rule_cascade",
        "casc-full",
        rules=[{"dsl": "a > o", "source_child_ids": ["B", "A"]}],
    )
    assert full_c.ok, full_c.error
    ok_commit = _exec(
        ctx,
        "commit_reconstruction",
        "commit-reord-casc",
        node_id="P",
        rules=[
            {
                "dsl": "a > o",
                "source_child_ids": ["A", "B"],  # reversed order vs cascade!
                "confidence": 0.9,
                "validation_call_id": "casc-full",
                "rationale": "a to o",
            }
        ],
        cascade_validation_call_id="casc-full",
        anomalies=[],
        summary="canonicalized child order",
    )
    assert ok_commit.ok, ok_commit.error


def test_survey_caps_scoped_support_outgroup_relations_gap_boundary_and_model_mode() -> None:
    # Build 14 concepts all sharing ('p', 'f') and ('a', 'a') so csp-* has >10 members!
    a_forms = []
    b_forms = []
    out_forms = []
    desc_forms = []
    for i in range(1, 15):
        cid = f"c{i:02d}"
        a_forms.append(form("A", ("p", "a"), ((cid, (0, 1)),), concept=cid))
        b_forms.append(form("B", ("f", "a"), ((cid, (0, 1)),), concept=cid))
        out_forms.append(form("OUT", ("p", "a"), ((cid, (0, 1)),), concept=cid))
        desc_forms.append(form("DESC", ("f", "a"), ((cid, (0, 1)),), concept=cid))
    # Add a boundary-bearing concept so ('+', None) exists under segment="Ø"
    a_forms.append(form("A", ("+", "p", "a"), (("c15", (0, 1, 2)),), concept="c15"))
    b_forms.append(form("B", ("f", "a"), (("c15", (0, 1)),), concept="c15"))
    # Add a pruned rank-4 candidate containing glyph 'ʒ' that must NOT leak into attested_inventories
    a_forms.append(_plain_form("A", "c01", ("ʒ", "a"), form_id="A:c01:pruned", beam_rank=4))

    lex_a = LanguageLexicon(variety_id="A", name="A", forms=tuple(a_forms))
    lex_b = LanguageLexicon(variety_id="B", name="B", forms=tuple(b_forms))
    lex_out = LanguageLexicon(variety_id="OUT", name="OUT", forms=tuple(out_forms))
    lex_desc = LanguageLexicon(variety_id="DESC", name="DESC", forms=tuple(desc_forms))
    ctx = AgentContext(
        node_id="P",
        child_lexicons=(lex_a, lex_b),
        aligner=LingPyAligner(),
        evidence=(
            _node_evidence(lex_a, EvidenceRelation.ACTIVE_CHILD),
            _node_evidence(lex_b, EvidenceRelation.ACTIVE_CHILD),
            _node_evidence(lex_out, EvidenceRelation.OUTGROUP),
            _node_evidence(lex_desc, EvidenceRelation.DESCENDANT),
        ),
        survey_child_beam_top_k=2,
        report_extensions=frozenset({"context_association"}),
        phoneme_class_mode="model",
    )

    # Page 0: member_set_ids capped at 10, phoneme_class_mode='model' surfaced,
    # pruned 'ʒ' excluded from attested_inventories, OUTGROUP vs DESCENDANT labeled,
    # context_association_pairs present on offset=0!
    res0 = _exec(ctx, "summarize_correspondences", "s0", limit=1, offset=0)
    assert res0.ok, res0.error
    d0 = res0.result
    assert d0["phoneme_class_mode"] == "model"
    assert "ʒ" not in d0["union_attested_segments"]
    assert "context_association_pairs" in d0
    first_pat = d0["sets"][0]
    assert len(first_pat["member_set_ids"]) == MAX_INLINE_PATTERN_MEMBER_SET_IDS
    assert first_pat["member_set_count"] == 15
    assert first_pat["member_set_ids_truncated"] is True

    # OutgroupReflex distinguishes OUTGROUP vs DESCENDANT
    pf_res = _exec(ctx, "summarize_correspondences", "s-pf", segment="f")
    assert pf_res.ok, pf_res.error
    out_profiles = pf_res.result["outgroup_reflexes"]
    assert out_profiles
    relations_seen = {}
    for reflex in out_profiles[0]["reflexes"]:
        relations_seen.update(reflex["node_relations"])
    assert relations_seen["OUT"] == "outgroup"
    assert relations_seen["DESC"] == "descendant"

    # Page 1 (offset > 0): context_association_pairs OMITTED!
    res1 = _exec(ctx, "summarize_correspondences", "s1", limit=1, offset=1)
    assert res1.ok, res1.error
    assert "context_association_pairs" not in res1.result
    assert "context_association_pair_count" not in res1.result

    # Expand full member_set_ids on demand via pattern_id
    exp = _exec(
        ctx,
        "summarize_correspondences",
        "s-exp",
        pattern_id=first_pat["set_id"],
    )
    assert exp.ok, exp.error
    assert len(exp.result["sets"]) == 1
    assert len(exp.result["sets"][0]["member_set_ids"]) == 15
    assert "member_set_ids_truncated" not in exp.result["sets"][0]

    # Scoped survey preserves full-node support alongside scoped_support
    scoped = _exec(
        ctx,
        "summarize_correspondences",
        "s-scoped",
        concept_ids=["c01", "c02"],
        min_support=1,
    )
    assert scoped.ok, scoped.error
    pf_scoped = next(s for s in scoped.result["sets"] if s["segments"] == ["p", "f"])
    assert pf_scoped["support"] == 15
    assert pf_scoped["scoped_support"] == 2

    # In units-v2 (Branch 2b), boundary-only ('+', None) columns are excluded from survey sets
    # even under segment="Ø"; verify exclusion in units-v2 and verify segment="Ø" does NOT suppress
    # ('+', None) when boundary columns are explicitly included (legacy mode).
    gap_res = _exec(
        ctx,
        "summarize_correspondences",
        "s-gap",
        segment="Ø",
        min_support=1,
    )
    assert gap_res.ok, gap_res.error
    assert not any(s["segments"] == ["+", None] for s in gap_res.result["sets"])
    from cognate_reconstruction.alignment.correspondence_sets import build_correspondence_sets
    from cognate_reconstruction.alignment.units import evidence_map as _ev_map

    legacy_reading, _ = _ev_map(ctx.child_lexicons, ctx.aligner)
    legacy_inv = build_correspondence_sets(
        legacy_reading,
        node_ids=ctx.child_ids,
        include_boundary_columns=True,
    )
    assert any(s.segments == ("+", None) for s in legacy_inv.recurrence_patterns)


# ---------------------------------------------------------------------------
# 9. Sequence-to-profile DP local_witnesses (1B #3)
# ---------------------------------------------------------------------------


def test_profile_local_witnesses_honors_override_dedups_and_caps_massive_outgroups() -> None:
    # 1. Direct sequence-to-profile DP check including SCA-unknown tone glyph '˩'
    profile = (("p", "f"), ("a", "a"), ("˩", "˩"))
    mapping = align_sequence_to_profile(profile, ("p", "a", "˩"))
    assert mapping == (0, 1, 2)

    # 2. Honors AlignmentOverride without shifting child columns or dropping witnesses to 0
    lex_a = lex("A", form("A", ("m", "a", "t", "a"), (("c1", (0, 1, 2, 3)),), concept="c1"))
    lex_b = lex("B", form("B", ("t", "a"), (("c1", (0, 1)),), concept="c1"))
    out1 = lex("OUT1", form("OUT1", ("m", "a", "t", "a"), (("c1", (0, 1, 2, 3)),), concept="c1"))
    out2 = lex("OUT2", form("OUT2", ("m", "a", "t", "a"), (("c1", (0, 1, 2, 3)),), concept="c1"))
    ctx = AgentContext(
        node_id="P",
        child_lexicons=(lex_a, lex_b),
        aligner=LingPyAligner(),
        evidence=(
            _node_evidence(lex_a, EvidenceRelation.ACTIVE_CHILD),
            _node_evidence(lex_b, EvidenceRelation.ACTIVE_CHILD),
            _node_evidence(out1, EvidenceRelation.OUTGROUP),
            _node_evidence(out2, EvidenceRelation.OUTGROUP),
        ),
    )
    r = _exec(
        ctx,
        "realign",
        "r-lw",
        overrides=[
            {
                "concept_id": "c1",
                "unit_id": "c1",
                "rows": [["m", "a", "t", "a"], [None, None, "t", "a"]],
                "joins_set_id": None,
                "rationale": "align stem",
            }
        ],
        rationale="realign before local_witnesses",
    )
    assert r.ok, r.error
    ov_id = r.result["alignment_overlay_id"]
    _, reading = node_inventory(ctx, segmentation_overlay_id=None, alignment_overlay_id=ov_id)
    outside = tuple(
        item for item in ctx.evidence if item.relation is EvidenceRelation.OUTGROUP
    )
    witnesses, work = local_witnesses(ctx, reading, outside)
    assert len(witnesses) > 0
    # OUT1 and OUT2 share identical (profile, out_tokens) -> deduplicated to 1 DP call!
    assert work["unit_form_pairs"] == 2
    assert work["alignment_calls"] == 1
    # Column 0 ('m', None) gets witness 'm' from both OUT1 and OUT2!
    col0_id = reading.alignments[0].evidence_columns[0].column_id
    col0_witnesses = [w for w in witnesses if w.evidence_column_id == col0_id]
    assert {(w.node_id, w.segment) for w in col0_witnesses} == {("OUT1", "m"), ("OUT2", "m")}

    # 3. Massive outgroup cap (420 outgroups, like abvdoceanic) never hits 250k crash
    massive_outside = []
    for idx in range(420):
        oid = f"OUT_{idx:03d}"
        olex = lex(oid, form(oid, ("m", "a", "t", "a"), (("c1", (0, 1, 2, 3)),), concept="c1"))
        massive_outside.append(_node_evidence(olex, EvidenceRelation.OUTGROUP))
    ctx_big = AgentContext(
        node_id="P",
        child_lexicons=(lex_a, lex_b),
        aligner=LingPyAligner(),
        evidence=(
            _node_evidence(lex_a, EvidenceRelation.ACTIVE_CHILD),
            _node_evidence(lex_b, EvidenceRelation.ACTIVE_CHILD),
            *massive_outside,
        ),
    )
    _, reading_big = node_inventory(ctx_big, segmentation_overlay_id=None, alignment_overlay_id=None)
    big_witnesses, big_work = local_witnesses(ctx_big, reading_big, tuple(massive_outside))
    assert len(big_witnesses) > 0
    assert big_work["outgroups_total"] == 420
    assert big_work["outgroups_considered"] == MAX_OUTGROUP_VARIETIES_PER_QUERY
    assert big_work["alignment_calls"] == 1
