"""Wave 1 P4a tests: auto-expanding SharedCorrespondenceClaim (member_set_ids=None + exclude_set_ids)."""

from __future__ import annotations

import json

import pytest
from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
    VertexGeminiConfig,
)
from pydantic import ValidationError

from cognate_reconstruction.agent.context import AgentContext
from cognate_reconstruction.agent.schemas import LLMToolCall
from cognate_reconstruction.agent.tools import default_tool_registry
from cognate_reconstruction.agent.tools.inventory_evidence import (
    expand_shared_claims,
    node_inventory,
)
from cognate_reconstruction.agent.tools.proto_assembly import (
    assemble_node,
    hypothesis_digest,
)
from cognate_reconstruction.evaluation.usability import expand_arguments
from cognate_reconstruction.schemas.inventory import (
    CommittedProtoInventory,
    CorrespondenceCommitment,
    ProtoInventorySpec,
    ResiduePolicy,
    SharedCorrespondenceClaim,
)
from cognate_reconstruction.schemas.rules import RuleEnvironment, SegmentExpression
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


def _three_concept_context() -> AgentContext:
    return context(
        lex(
            "A",
            form("A", ("p", "a"), (("one", (0, 1)),), concept="one"),
            form("A", ("p", "a"), (("two", (0, 1)),), concept="two"),
            form("A", ("p", "i"), (("three", (0, 1)),), concept="three"),
        ),
        lex(
            "B",
            form("B", ("f", "a"), (("one", (0, 1)),), concept="one"),
            form("B", ("f", "a"), (("two", (0, 1)),), concept="two"),
            form("B", ("f", "i"), (("three", (0, 1)),), concept="three"),
        ),
    )


# ---------------------------------------------------------------------------
# 1. Schema validation & error diagnostics
# ---------------------------------------------------------------------------


def test_shared_claim_schema_validation_rules() -> None:
    # Default member_set_ids is None, exclude_set_ids is ()
    auto = SharedCorrespondenceClaim(
        pattern_id="csp-abc",
        proto_segment="p",
        confidence=0.9,
        rationale="auto-expand all members",
    )
    assert auto.member_set_ids is None
    assert auto.exclude_set_ids == ()

    # Specifying both member_set_ids and non-empty exclude_set_ids is rejected
    with pytest.raises(
        ValidationError,
        match="specify either member_set_ids or exclude_set_ids, not both",
    ):
        SharedCorrespondenceClaim(
            pattern_id="csp-abc",
            member_set_ids=("csu-1",),
            exclude_set_ids=("csu-2",),
            proto_segment="p",
            confidence=0.9,
            rationale="conflict",
        )

    # Empty explicit member_set_ids=() is still rejected (min_length=1)
    with pytest.raises(ValidationError):
        SharedCorrespondenceClaim(
            pattern_id="csp-abc",
            member_set_ids=(),
            proto_segment="p",
            confidence=0.9,
            rationale="empty explicit list",
        )

    # Duplicate member_set_ids rejected
    with pytest.raises(ValidationError, match="name each local set once"):
        SharedCorrespondenceClaim(
            pattern_id="csp-abc",
            member_set_ids=("csu-1", "csu-1"),
            proto_segment="p",
            confidence=0.9,
            rationale="dup member",
        )

    # Duplicate exclude_set_ids rejected
    with pytest.raises(ValidationError, match="name each excluded local set once"):
        SharedCorrespondenceClaim(
            pattern_id="csp-abc",
            exclude_set_ids=("csu-1", "csu-1"),
            proto_segment="p",
            confidence=0.9,
            rationale="dup exclude",
        )


def test_expand_shared_claims_auto_expand_canonical_sorting_and_actionable_errors() -> None:
    ctx = _three_concept_context()
    inv, _ = node_inventory(ctx, segmentation_overlay_id=None, alignment_overlay_id=None)
    pf = next(p for p in inv.recurrence_patterns if p.segments == ("p", "f"))
    assert len(pf.member_set_ids) == 3
    sorted_pf_members = tuple(sorted(pf.member_set_ids))

    # 1. Auto-expansion expands to deterministic sorted csu-* order
    claim_all = SharedCorrespondenceClaim(
        pattern_id=pf.set_id,
        proto_segment="p",
        confidence=0.9,
        rationale="all labial members",
    )
    spec_all = ProtoInventorySpec(
        child_node_ids=ctx.child_ids,
        commitments=(),
        shared_claims=(claim_all,),
        residue_policy=ResiduePolicy.DROP,
    )
    expanded = expand_shared_claims(spec_all, inv)
    assert tuple(c.set_id for c in expanded.commitments) == sorted_pf_members

    # 2. exclude_set_ids subset carving
    excluded = sorted_pf_members[1]
    claim_carved = SharedCorrespondenceClaim(
        pattern_id=pf.set_id,
        exclude_set_ids=(excluded,),
        proto_segment="p",
        confidence=0.9,
        rationale="all except one",
    )
    expanded_carved = expand_shared_claims(
        spec_all.model_copy(update={"shared_claims": (claim_carved,)}),
        inv,
    )
    assert tuple(c.set_id for c in expanded_carved.commitments) == (
        sorted_pf_members[0],
        sorted_pf_members[2],
    )

    # 3. hypothesis_digest is deterministic regardless of exclude_set_ids order
    c_ord1 = SharedCorrespondenceClaim(
        pattern_id=pf.set_id,
        exclude_set_ids=(sorted_pf_members[0], sorted_pf_members[2]),
        proto_segment="p",
        confidence=0.9,
        rationale="exclude two",
    )
    c_ord2 = SharedCorrespondenceClaim(
        pattern_id=pf.set_id,
        exclude_set_ids=(sorted_pf_members[2], sorted_pf_members[0]),
        proto_segment="p",
        confidence=0.9,
        rationale="exclude two",
    )
    d1 = hypothesis_digest(
        spec_all.model_copy(update={"shared_claims": (c_ord1,)}), None
    )
    d2 = hypothesis_digest(
        spec_all.model_copy(update={"shared_claims": (c_ord2,)}), None
    )
    assert d1 == d2

    # 4. Reject excluding ALL members of pattern_id
    all_excluded = _exec(
        ctx,
        "test_proto_assembly",
        "exclude-all",
        shared_claims=[
            {
                "pattern_id": pf.set_id,
                "exclude_set_ids": list(pf.member_set_ids),
                "proto_segment": "p",
                "confidence": 0.9,
                "rationale": "empty remainder",
            }
        ],
        residue_policy="drop",
    )
    assert not all_excluded.ok
    assert all_excluded.error.code == "invalid-shared-claim"
    assert pf.set_id in all_excluded.error.message

    # 5. Actionable per-ID error diff for invalid explicit member_set_ids
    bad_member = _exec(
        ctx,
        "test_proto_assembly",
        "bad-member",
        shared_claims=[
            {
                "pattern_id": pf.set_id,
                "member_set_ids": [sorted_pf_members[0], "csu-bogus-1"],
                "proto_segment": "p",
                "confidence": 0.9,
                "rationale": "bad member",
            }
        ],
        residue_policy="drop",
    )
    assert not bad_member.ok
    assert bad_member.error.code == "unknown-correspondence-set"
    assert "csu-bogus-1" in bad_member.error.message
    assert pf.set_id in bad_member.error.message
    for mid in sorted_pf_members:
        assert mid in bad_member.error.message

    # 6. Actionable per-ID error diff for invalid exclude_set_ids
    bad_exclude = _exec(
        ctx,
        "test_proto_assembly",
        "bad-exclude",
        shared_claims=[
            {
                "pattern_id": pf.set_id,
                "exclude_set_ids": ["csu-bogus-exclude"],
                "proto_segment": "p",
                "confidence": 0.9,
                "rationale": "bad exclude",
            }
        ],
        residue_policy="drop",
    )
    assert not bad_exclude.ok
    assert bad_exclude.error.code == "unknown-correspondence-set"
    assert "csu-bogus-exclude" in bad_exclude.error.message
    assert pf.set_id in bad_exclude.error.message
    for mid in sorted_pf_members:
        assert mid in bad_exclude.error.message

    # 7. Actionable error when passing a local csu-* ID as pattern_id
    local_as_pattern = _exec(
        ctx,
        "test_proto_assembly",
        "local-as-pattern",
        shared_claims=[
            {
                "pattern_id": sorted_pf_members[0],
                "proto_segment": "p",
                "confidence": 0.9,
                "rationale": "wrong id kind",
            }
        ],
        residue_policy="drop",
    )
    assert not local_as_pattern.ok
    assert local_as_pattern.error.code == "unknown-correspondence-set"
    assert sorted_pf_members[0] in local_as_pattern.error.message
    assert "local csu-*" in local_as_pattern.error.message


# ---------------------------------------------------------------------------
# 2. base_hypothesis_id patching with member_set_ids=None & exclude_set_ids
# ---------------------------------------------------------------------------


def test_base_hypothesis_patching_with_auto_expanding_shared_claims() -> None:
    ctx = _three_concept_context()
    inv, _ = node_inventory(ctx, segmentation_overlay_id=None, alignment_overlay_id=None)
    pf = next(p for p in inv.recurrence_patterns if p.segments == ("p", "f"))
    aa = next(p for p in inv.recurrence_patterns if p.segments == ("a", "a"))
    ii_local = next(s for s in inv.sets if s.segments == ("i", "i"))
    three_pf = next(
        s.set_id for s in inv.sets if s.segments == ("p", "f") and s.scope_id == "three"
    )
    other_pf = sorted(set(pf.member_set_ids) - {three_pf})

    # Step 1: Initial preview omitting member_set_ids on both shared_claims
    p1 = _exec(
        ctx,
        "test_proto_assembly",
        "p1",
        shared_claims=[
            {
                "pattern_id": pf.set_id,
                "proto_segment": "p",
                "confidence": 0.9,
                "rationale": "auto labial retention",
            },
            {
                "pattern_id": aa.set_id,
                "proto_segment": "a",
                "confidence": 1.0,
                "rationale": "auto low vowel retention",
            },
        ],
        choices=[
            {
                "set_id": ii_local.set_id,
                "proto_segment": "i",
                "confidence": 1.0,
                "rationale": "high vowel retention",
            }
        ],
        residue_policy="retain_from_witness",
        residue_witness_child_id="A",
    )
    assert p1.ok, p1.error
    h1 = p1.result["hypothesis_id"]
    assert p1.result["commit_ready"] is True
    assert len(p1.result["covered_set_ids"]) == 6

    # Same-call self-overlap between auto-expanding shared_claim and local choice is rejected
    overlap = _exec(
        ctx,
        "test_proto_assembly",
        "p-overlap",
        base_hypothesis_id=h1,
        shared_claims=[
            {
                "pattern_id": pf.set_id,
                "proto_segment": "p",
                "confidence": 0.9,
                "rationale": "auto labial",
            }
        ],
        choices=[
            {
                "set_id": three_pf,
                "proto_segment": "t",
                "confidence": 0.7,
                "rationale": "conflict in same call",
            }
        ],
    )
    assert not overlap.ok
    assert overlap.error.code == "invalid-shared-claim"

    # Step 2: Patch with a local choice on three_pf -> carves three_pf into pf's exclude_set_ids!
    p2 = _exec(
        ctx,
        "test_proto_assembly",
        "p2",
        base_hypothesis_id=h1,
        choices=[
            {
                "set_id": three_pf,
                "proto_segment": "t",
                "confidence": 0.7,
                "rationale": "exception before i",
            }
        ],
    )
    assert p2.ok, p2.error
    h2 = p2.result["hypothesis_id"]
    spec2 = ProtoInventorySpec.model_validate_json(ctx.inventory_hypotheses[h2].spec_json)
    pf_claim2 = next(sc for sc in spec2.shared_claims if sc.pattern_id == pf.set_id)
    assert pf_claim2.member_set_ids is None
    assert pf_claim2.exclude_set_ids == (three_pf,)

    # Step 3: Patch with drop_set_ids on one more pf member -> appends to exclude_set_ids
    p3 = _exec(
        ctx,
        "test_proto_assembly",
        "p3",
        base_hypothesis_id=h2,
        drop_set_ids=[other_pf[0]],
    )
    assert p3.ok, p3.error
    h3 = p3.result["hypothesis_id"]
    spec3 = ProtoInventorySpec.model_validate_json(ctx.inventory_hypotheses[h3].spec_json)
    pf_claim3 = next(sc for sc in spec3.shared_claims if sc.pattern_id == pf.set_id)
    assert pf_claim3.member_set_ids is None
    assert pf_claim3.exclude_set_ids == tuple(sorted([three_pf, other_pf[0]]))

    # Step 4: Drop the final remaining member of pf -> pf claim is cleanly dropped (not 0-member)
    p4 = _exec(
        ctx,
        "test_proto_assembly",
        "p4",
        base_hypothesis_id=h3,
        drop_set_ids=[other_pf[1]],
    )
    assert p4.ok, p4.error
    h4 = p4.result["hypothesis_id"]
    spec4 = ProtoInventorySpec.model_validate_json(ctx.inventory_hypotheses[h4].spec_json)
    assert [sc.pattern_id for sc in spec4.shared_claims] == [aa.set_id]

    # Step 5: drop_pattern_ids drops auto-expanding aa claim
    p5 = _exec(
        ctx,
        "test_proto_assembly",
        "p5",
        base_hypothesis_id=h4,
        drop_pattern_ids=[aa.set_id],
    )
    assert p5.ok, p5.error
    spec5 = ProtoInventorySpec.model_validate_json(
        ctx.inventory_hypotheses[p5.result["hypothesis_id"]].spec_json
    )
    assert spec5.shared_claims == ()

    # Step 6: Incoming auto-expanding shared_claim supersedes earlier local choice on three_pf
    p6 = _exec(
        ctx,
        "test_proto_assembly",
        "p6",
        base_hypothesis_id=h2,
        shared_claims=[
            {
                "pattern_id": pf.set_id,
                "proto_segment": "p",
                "confidence": 0.95,
                "rationale": "re-unify all pf members",
            }
        ],
    )
    assert p6.ok, p6.error
    spec6 = ProtoInventorySpec.model_validate_json(
        ctx.inventory_hypotheses[p6.result["hypothesis_id"]].spec_json
    )
    assert three_pf not in {c.set_id for c in spec6.commitments}
    pf_claim6 = next(sc for sc in spec6.shared_claims if sc.pattern_id == pf.set_id)
    assert pf_claim6.member_set_ids is None
    assert pf_claim6.exclude_set_ids == ()
    assert pf_claim6.confidence == 0.95

    # Step 7: Commit h2 (with carved exclude_set_ids) via handle and verify materialization + JSON roundtrip!
    c2 = _exec(
        ctx,
        "commit_reconstruction",
        "commit-h2",
        node_id=ctx.node_id,
        hypothesis_id=h2,
        anomalies=[],
        summary="Auto-expanded shared claims with carved local exception.",
    )
    assert c2.ok, c2.error
    assert ctx.commit is not None
    assert len(ctx.commit.request.commitments) == 6
    pf_approved = next(
        sc for sc in ctx.commit.approved_shared_claims if sc.pattern_id == pf.set_id
    )
    assert pf_approved.member_set_ids == tuple(sorted(other_pf))
    assert pf_approved.exclude_set_ids == (three_pf,)
    aa_approved = next(
        sc for sc in ctx.commit.approved_shared_claims if sc.pattern_id == aa.set_id
    )
    assert aa_approved.member_set_ids == tuple(sorted(aa.member_set_ids))
    assert aa_approved.exclude_set_ids == ()
    # Full JSON round-trip preserves both materialized member_set_ids and exclude_set_ids
    roundtripped = CommittedProtoInventory.model_validate_json(
        ctx.commit.model_dump_json()
    )
    assert roundtripped == ctx.commit


def test_conditioned_auto_expanding_claim_and_full_payload_roundtrip() -> None:
    ctx = _three_concept_context()
    inv, _ = node_inventory(ctx, segmentation_overlay_id=None, alignment_overlay_id=None)
    pf = next(p for p in inv.recurrence_patterns if p.segments == ("p", "f"))
    aa = next(p for p in inv.recurrence_patterns if p.segments == ("a", "a"))
    ii_local = next(s for s in inv.sets if s.segments == ("i", "i"))
    three_pf = next(
        s.set_id for s in inv.sets if s.segments == ("p", "f") and s.scope_id == "three"
    )
    other_pf = tuple(sorted(set(pf.member_set_ids) - {three_pf}))

    cond = RuleEnvironment(right=SegmentExpression(tokens=("i",)))
    spec = ProtoInventorySpec(
        child_node_ids=ctx.child_ids,
        commitments=(
            CorrespondenceCommitment(
                set_id=ii_local.set_id,
                reflexes=ii_local.segments,
                support=ii_local.support,
                proto_segment="i",
                confidence=1.0,
                rationale="high vowel retention",
            ),
        ),
        shared_claims=(
            SharedCorrespondenceClaim(
                pattern_id=pf.set_id,
                exclude_set_ids=(three_pf,),
                proto_segment="p",
                confidence=0.9,
                rationale="unconditioned labial",
            ),
            SharedCorrespondenceClaim(
                pattern_id=pf.set_id,
                exclude_set_ids=other_pf,
                proto_segment="t",
                confidence=0.85,
                conditioning=cond,
                rationale="conditioned before i",
            ),
            SharedCorrespondenceClaim(
                pattern_id=aa.set_id,
                proto_segment="a",
                confidence=1.0,
                rationale="low vowel retention",
            ),
        ),
        residue_policy=ResiduePolicy.DROP,
    )

    preview_args = spec.model_dump(
        mode="json", exclude={"child_node_ids", "assembly_validation_call_id"}
    )
    prev = _exec(
        ctx,
        "test_proto_assembly",
        "full-prev",
        protocol="full-payload",
        **preview_args,
    )
    assert prev.ok, prev.error
    assert prev.result["commit_ready"] is True

    committed = _exec(
        ctx,
        "commit_reconstruction",
        "full-commit",
        protocol="full-payload",
        node_id=ctx.node_id,
        inventory=spec.model_dump(mode="json"),
        anomalies=[],
        summary="Full-payload auto-expanded conditioned shared claims.",
    )
    assert committed.ok, committed.error
    assert ctx.commit is not None
    assert len(ctx.commit.approved_shared_claims) == 3
    roundtripped = CommittedProtoInventory.model_validate_json(
        ctx.commit.model_dump_json()
    )
    assert roundtripped == ctx.commit

    # Unmaterialized member_set_ids=None on CommittedProtoInventory is rejected
    raw_bad = json.loads(ctx.commit.model_dump_json())
    raw_bad["approved_shared_claims"][0]["member_set_ids"] = None
    with pytest.raises(ValidationError, match="resolved member_set_ids"):
        CommittedProtoInventory.model_validate_json(json.dumps(raw_bad))


def test_segmentation_overlay_change_fresh_reevaluation_and_stale_patch_guard() -> None:
    ctx = _three_concept_context()
    inv1, _ = node_inventory(ctx, segmentation_overlay_id=None, alignment_overlay_id=None)
    pf1 = next(p for p in inv1.recurrence_patterns if p.segments == ("p", "f"))
    p1 = _exec(
        ctx,
        "test_proto_assembly",
        "base-p1",
        shared_claims=[
            {
                "pattern_id": pf1.set_id,
                "proto_segment": "p",
                "confidence": 0.9,
                "rationale": "initial labial",
            }
        ],
        residue_policy="retain_from_witness",
        residue_witness_child_id="A",
    )
    assert p1.ok, p1.error
    h1 = p1.result["hypothesis_id"]

    # Create a new segmentation overlay on A's 'three' form ('p','i' -> 'p','+','i') via segment_morphemes
    target_form_id = next(
        f.form_id for f in ctx.child_lexicons[0].forms if f.concept_id == "three"
    )
    reseg = _exec(
        ctx,
        "segment_morphemes",
        "reseg-1",
        segmentations=[
            {
                "form_id": target_form_id,
                "segments": ["p", "+", "i"],
            }
        ],
        rationale="boundary overlay test",
    )
    assert reseg.ok, reseg.error
    overlay_id = reseg.result["segmentation_overlay_id"]

    # Patching h1 across the new segmentation_overlay_id must reject with hypothesis-stale
    stale_patch = _exec(
        ctx,
        "test_proto_assembly",
        "stale-patch",
        base_hypothesis_id=h1,
        segmentation_overlay_id=overlay_id,
    )
    assert not stale_patch.ok
    assert stale_patch.error.code == "hypothesis-stale"

    # Fresh preview on the new overlay auto-expands the new csp-* pattern cleanly
    inv2, _ = node_inventory(
        ctx, segmentation_overlay_id=overlay_id, alignment_overlay_id=None
    )
    pf2 = next(p for p in inv2.recurrence_patterns if p.segments == ("p", "f"))
    assert len(pf2.member_set_ids) == 3
    assert pf2.set_id != pf1.set_id
    fresh = _exec(
        ctx,
        "test_proto_assembly",
        "fresh-overlay",
        segmentation_overlay_id=overlay_id,
        shared_claims=[
            {
                "pattern_id": pf2.set_id,
                "proto_segment": "p",
                "confidence": 0.9,
                "rationale": "fresh labial under new overlay",
            }
        ],
        residue_policy="retain_from_witness",
        residue_witness_child_id="A",
    )
    assert fresh.ok, fresh.error
    assert set(fresh.result["covered_set_ids"]) == set(pf2.member_set_ids)


# ---------------------------------------------------------------------------
# 3. Usability helper & Gemini wire-schema / documentation gate
# ---------------------------------------------------------------------------


def test_usability_expand_arguments_handles_auto_expanding_shared_claims() -> None:
    patterns = {"csp-1": ("csu-a", "csu-b", "csu-c")}
    expanded = expand_arguments(
        {
            "shared_claims": [
                {
                    "pattern_id": "csp-1",
                    "exclude_set_ids": ["csu-b"],
                    "proto_segment": "p",
                    "confidence": 0.9,
                    "rationale": "auto minus b",
                }
            ],
            "residue_policy": "drop",
        },
        patterns=patterns,
    )
    assert expanded["shared_patterns"] == {"csp-1": ("csu-a", "csu-c")}
    assert {c[0] for c in expanded["claims"]} == {"csu-a", "csu-c"}


@pytest.mark.parametrize(
    "inventory_protocol",
    ("full-payload", "stored-hypothesis", "stored-hypothesis-v2"),
)
def test_p4a_shared_claim_schema_survives_gemini_wire_and_docs_gate(
    inventory_protocol: str,
) -> None:
    reg = default_tool_registry(inventory_protocol=inventory_protocol)
    gemini = VertexGeminiConfig()
    assembly_def = next(
        d for d in reg.definitions() if d.name == "test_proto_assembly"
    )
    dumped = assembly_def.model_dump(mode="json")

    # 100% $defs documentation on SharedCorrespondenceClaim fields
    claim_def = dumped["parameters"]["$defs"]["SharedCorrespondenceClaim"]
    assert claim_def["properties"]["member_set_ids"]["description"].strip()
    assert claim_def["properties"]["exclude_set_ids"]["description"].strip()

    # LiteLLM VertexGeminiConfig wire mapping keeps both fields cleanly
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
    mapped = declarations[0]
    shared_items = mapped["parameters"]["properties"]["shared_claims"]["items"]
    props = shared_items["properties"]
    assert "member_set_ids" in props
    member_prop = props["member_set_ids"]
    assert (
        member_prop.get("nullable") is True
        or any(
            isinstance(branch, dict) and branch.get("nullable") is True
            for branch in (member_prop.get("anyOf") or ())
        )
    )
    assert "exclude_set_ids" in props
    assert "member_set_ids" not in set(shared_items.get("required") or ())


def test_stored_hypothesis_inline_inventory_commit_and_conditioned_carve_invariance() -> None:
    ctx = _three_concept_context()
    inv, _ = node_inventory(ctx, segmentation_overlay_id=None, alignment_overlay_id=None)
    pf = next(p for p in inv.recurrence_patterns if p.segments == ("p", "f"))
    aa = next(p for p in inv.recurrence_patterns if p.segments == ("a", "a"))
    ii_local = next(s for s in inv.sets if s.segments == ("i", "i"))
    three_pf = next(
        s.set_id for s in inv.sets if s.segments == ("p", "f") and s.scope_id == "three"
    )
    other_pf = sorted(set(pf.member_set_ids) - {three_pf})

    # Preview with auto-expanding pf + aa and local ii
    p1 = _exec(
        ctx,
        "test_proto_assembly",
        "p1",
        shared_claims=[
            {
                "pattern_id": pf.set_id,
                "proto_segment": "p",
                "confidence": 0.9,
                "rationale": "general labial",
            },
            {
                "pattern_id": aa.set_id,
                "proto_segment": "a",
                "confidence": 1.0,
                "rationale": "low vowel",
            },
        ],
        choices=[
            {
                "set_id": ii_local.set_id,
                "proto_segment": "i",
                "confidence": 1.0,
                "rationale": "high vowel",
            }
        ],
        residue_policy="drop",
    )
    assert p1.ok, p1.error
    h1 = p1.result["hypothesis_id"]

    # Conditioned local choice on three_pf MUST NOT carve unconditioned auto-expanding pf!
    cond = {"right": {"tokens": ["i"]}}
    p_cond = _exec(
        ctx,
        "test_proto_assembly",
        "p-cond",
        base_hypothesis_id=h1,
        choices=[
            {
                "set_id": three_pf,
                "proto_segment": "t",
                "confidence": 0.95,
                "conditioning": cond,
                "rationale": "conditioned before i",
            }
        ],
    )
    assert p_cond.ok, p_cond.error
    h_cond = p_cond.result["hypothesis_id"]
    spec_cond = ProtoInventorySpec.model_validate_json(
        ctx.inventory_hypotheses[h_cond].spec_json
    )
    pf_after_cond = next(sc for sc in spec_cond.shared_claims if sc.pattern_id == pf.set_id)
    assert pf_after_cond.member_set_ids is None
    assert pf_after_cond.exclude_set_ids == ()

    # Carving ALL remaining members of pf via unconditioned choices drops pf cleanly
    p_carve_all = _exec(
        ctx,
        "test_proto_assembly",
        "p-carve-all",
        base_hypothesis_id=h1,
        choices=[
            {
                "set_id": mid,
                "proto_segment": "p",
                "confidence": 0.8,
                "rationale": "manual override",
            }
            for mid in [three_pf, *other_pf]
        ],
    )
    assert p_carve_all.ok, p_carve_all.error
    spec_carved_all = ProtoInventorySpec.model_validate_json(
        ctx.inventory_hypotheses[p_carve_all.result["hypothesis_id"]].spec_json
    )
    assert [sc.pattern_id for sc in spec_carved_all.shared_claims] == [aa.set_id]

    # Inline inventory commit under stored-hypothesis with member_set_ids=None + exclude_set_ids
    p_excl = _exec(
        ctx,
        "test_proto_assembly",
        "p-excl",
        shared_claims=[
            {
                "pattern_id": pf.set_id,
                "exclude_set_ids": [three_pf],
                "proto_segment": "p",
                "confidence": 0.9,
                "rationale": "general labial except three",
            },
            {
                "pattern_id": aa.set_id,
                "proto_segment": "a",
                "confidence": 1.0,
                "rationale": "low vowel",
            },
        ],
        choices=[
            {
                "set_id": three_pf,
                "proto_segment": "t",
                "confidence": 0.7,
                "rationale": "exception before i",
            },
            {
                "set_id": ii_local.set_id,
                "proto_segment": "i",
                "confidence": 1.0,
                "rationale": "high vowel",
            },
        ],
        residue_policy="drop",
    )
    assert p_excl.ok, p_excl.error
    snap_excl = ctx.inventory_hypotheses[p_excl.result["hypothesis_id"]]
    inline_commit = _exec(
        ctx,
        "commit_reconstruction",
        "inline-commit",
        node_id=ctx.node_id,
        inventory=json.loads(snap_excl.spec_json),
        anomalies=[],
        summary="Stored-hypothesis inline commit with auto-expanding shared claims.",
    )
    assert inline_commit.ok, inline_commit.error
    assert ctx.commit is not None
    pf_approved = next(
        sc for sc in ctx.commit.approved_shared_claims if sc.pattern_id == pf.set_id
    )
    assert pf_approved.member_set_ids == tuple(sorted(other_pf))
    assert pf_approved.exclude_set_ids == (three_pf,)


def test_critic_collect_navigation_evidence_returns_pattern_members() -> None:
    from types import SimpleNamespace

    from cognate_reconstruction.agent.schemas import (
        LLMMessage,
        LLMToolCall,
        MessageRole,
    )
    from cognate_reconstruction.evaluation.critic import _collect_navigation_evidence

    traj = SimpleNamespace(
        messages=(
            LLMMessage(
                role=MessageRole.ASSISTANT,
                content="",
                tool_calls=(
                    LLMToolCall(
                        call_id="c1",
                        name="summarize_correspondences",
                        arguments={"reading": "recurrence"},
                    ),
                ),
            ),
            LLMMessage(
                role=MessageRole.TOOL,
                tool_call_id="c1",
                name="summarize_correspondences",
                content=json.dumps(
                    {
                        "ok": True,
                        "result": {
                            "reading": "recurrence",
                            "sets": [
                                {
                                    "set_id": "csp-pf",
                                    "segments": ["p", "f"],
                                    "member_set_ids": ["csu-1", "csu-2", "csu-3"],
                                    "example_concept_ids": ["one", "two", "three"],
                                }
                            ],
                        },
                    }
                ),
            ),
        ),
    )
    (
        _seen_og,
        _pol_sets,
        _pol_corr,
        _insp_ids,
        _set_concepts,
        set_reflexes,
        surveyed_locals,
        _og_nodes,
        pattern_members,
    ) = _collect_navigation_evidence(traj, frozenset())
    assert pattern_members == {"csp-pf": ("csu-1", "csu-2", "csu-3")}
    assert surveyed_locals == {"csu-1", "csu-2", "csu-3"}
    assert set_reflexes["csu-1"] == ("p", "f")

