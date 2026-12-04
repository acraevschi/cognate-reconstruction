"""Wave 2 Part B (P2-Slim) tests: canonical slot IR, compact conditioning,
monotone fixed-point column resolution, and survey-to-assembly neighbor bridge.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
    VertexGeminiConfig,
)
from pydantic import ValidationError

from cognate_reconstruction.agent.context import AgentContext
from cognate_reconstruction.agent.schemas import (
    ConditionedClaimDiagnostic,
    LLMToolCall,
    SummarizeCorrespondencesV2Args,
)
from cognate_reconstruction.agent.tools import default_tool_registry
from cognate_reconstruction.agent.tools.correspondences import summarize_correspondences
from cognate_reconstruction.agent.tools.inventory_evidence import (
    build_plan,
    node_inventory,
)
from cognate_reconstruction.agent.tools.proto_assembly import assemble_node
from cognate_reconstruction.agent.tools.stored_hypothesis import (
    LocalCorrespondenceChoice,
)
from cognate_reconstruction.alignment.lingpy_adapter import LingPyAligner
from cognate_reconstruction.benchmarks import build_benchmark, load_definition
from cognate_reconstruction.evaluation.usability import (
    _conditioning_key as usability_conditioning_key,
)
from cognate_reconstruction.ingestion import ingest_payload
from cognate_reconstruction.rules.engine import RuleEngine
from cognate_reconstruction.rules.parser import parse_environment, parse_rule
from cognate_reconstruction.schemas.alignment import (
    ContextAssociationPair,
    NeighborTupleCount,
)
from cognate_reconstruction.schemas.inventory import (
    CorrespondenceCommitment,
    ProtoInventorySpec,
    ResiduePolicy,
    SegmentRestoration,
    SharedCorrespondenceClaim,
)
from cognate_reconstruction.schemas.lexicon import LanguageLexicon, LexicalForm
from cognate_reconstruction.schemas.rules import (
    ContextExpression,
    RuleEnvironment,
    SegmentExpression,
)
from cognate_reconstruction.schemas.traversal import (
    EvidenceKind,
    EvidenceRelation,
    NodeEvidence,
)
from cognate_reconstruction.traversal.assembler import (
    derive_branch_rules,
    resolve_columns,
)
from cognate_reconstruction.traversal.beam import BeamPolicy
from tests.workbench.test_evidence_contract import context, form, lex

REPO_ROOT = Path(__file__).resolve().parents[2]
BURMISH_DEF_PATH = REPO_ROOT / "benchmarks" / "burmish.json"


def _exec(
    ctx: AgentContext,
    name: str,
    cid: str,
    *,
    protocol: str = "stored-hypothesis",
    **args: Any,
):
    return default_tool_registry(inventory_protocol=protocol).execute(
        LLMToolCall(call_id=cid, name=name, arguments=args),
        ctx,
    )


def _walk_gemini_schema(node: Any, path: str = "") -> list[str]:
    errors: list[str] = []
    if isinstance(node, dict):
        if "anyOf" in node and len(node["anyOf"]) >= 3:
            errors.append(f"3-way anyOf at {path}: {node['anyOf']}")
        if "any_of" in node and len(node["any_of"]) >= 3:
            errors.append(f"3-way any_of at {path}: {node['any_of']}")
        if node.get("type") == "OBJECT" and not node.get("properties"):
            errors.append(f"untyped OBJECT without properties at {path}: {node}")
        if "additionalProperties" in node and node["additionalProperties"] not in (
            False,
            None,
        ):
            errors.append(f"untyped additionalProperties at {path}: {node}")
        for key, value in node.items():
            errors.extend(_walk_gemini_schema(value, f"{path}.{key}"))
    elif isinstance(node, list):
        for idx, item in enumerate(node):
            errors.extend(_walk_gemini_schema(item, f"{path}[{idx}]"))
    return errors


# ---------------------------------------------------------------------------
# 1. RuleEnvironment Single Canonical Slot IR & Anti-Bug Check #1
# ---------------------------------------------------------------------------


def test_canonical_slot_ir_sorting_deduplication_and_singleton_compat() -> None:
    env_ie = parse_environment("_ {i, e}")
    env_eii = parse_environment("_ {e, i, i}")
    assert env_ie == env_eii
    assert env_ie.right is not None
    assert env_ie.right.slots == (("e", "i"),)
    assert env_ie.model_dump_json() == env_eii.model_dump_json()
    assert json.loads(env_ie.model_dump_json())["right"]["slots"] == [["e", "i"]]
    assert env_ie.to_dsl() == "_ {e, i}"
    with pytest.raises(ValueError, match="multi-token disjunction"):
        _ = env_ie.right.tokens

    # Four-way singleton equivalence: identical objects & identical legacy JSON.
    env_bare = parse_environment("_ i")
    env_braced = parse_environment("_ {i}")
    env_legacy_json = RuleEnvironment.model_validate_json('{"right": {"tokens": ["i"]}}')
    env_seg_expr = RuleEnvironment(right=SegmentExpression(tokens=("i",)))

    assert env_bare == env_braced == env_legacy_json == env_seg_expr
    dumps = {
        env_bare.model_dump_json(),
        env_braced.model_dump_json(),
        env_legacy_json.model_dump_json(),
        env_seg_expr.model_dump_json(),
    }
    assert len(dumps) == 1
    parsed_json = json.loads(next(iter(dumps)))
    assert parsed_json["right"]["tokens"] == ["i"]
    assert "slots" not in parsed_json["right"]
    assert env_bare.right is not None
    assert env_bare.right.tokens == ("i",)

    # Usability scorer maps compact DSL and legacy dict to the exact same key.
    assert usability_conditioning_key("_ i") == usability_conditioning_key(
        {"right": {"tokens": ["i"]}}
    )


def test_negation_rejected_in_parser_schemas_and_tools() -> None:
    for raw_env in ("!i _", "_ !(i)", "_ !{i, e}"):
        with pytest.raises(ValueError, match="negation"):
            parse_environment(raw_env)

    with pytest.raises(ValueError, match="negation"):
        parse_rule("k > tʃ / _ !i")

    with pytest.raises(ValidationError, match="negation"):
        SharedCorrespondenceClaim(
            pattern_id="csp-x",
            proto_segment="k",
            confidence=0.8,
            rationale="negated",
            conditioning="_ !i",
        )
    with pytest.raises(ValidationError, match="negation"):
        LocalCorrespondenceChoice(
            set_id="csu-x",
            proto_segment="k",
            confidence=0.8,
            rationale="negated",
            conditioning="!{a, o} _",
        )

    ctx = context(
        lex("A", form("A", ("k", "a"), (("core", (0, 1)),))),
        lex("B", form("B", ("tʃ", "a"), (("core", (0, 1)),))),
    )
    inv, _ = node_inventory(ctx, segmentation_overlay_id=None, alignment_overlay_id=None)
    target_set = next(s for s in inv.sets if "tʃ" in s.segments)
    res = _exec(
        ctx,
        "test_proto_assembly",
        "neg",
        choices=[
            {
                "set_id": target_set.set_id,
                "proto_segment": "k",
                "confidence": 0.8,
                "rationale": "negated",
                "conditioning": "_ !(i)",
            }
        ],
        residue_policy="drop",
    )
    assert not res.ok
    assert "negation" in res.error.message


# ---------------------------------------------------------------------------
# 2. Compact String Conditioning, derive_branch_rules, parse_rule, RuleEngine
# ---------------------------------------------------------------------------


def test_gemini_wire_schemas_compact_string_and_zero_untyped_or_3way_anyof() -> None:
    gemini = VertexGeminiConfig()
    checked_tools = (
        "test_proto_assembly",
        "commit_reconstruction",
        "test_sound_law",
        "test_rule_cascade",
        "summarize_correspondences",
    )
    for protocol in ("stored-hypothesis", "full-payload"):
        defs = {
            d.name: d.model_dump(mode="json")
            for d in default_tool_registry(inventory_protocol=protocol).definitions()
        }
        for tool_name in checked_tools:
            tool_def = defs[tool_name]
            decl = gemini._map_function(
                value=[
                    {
                        "type": "function",
                        "function": {
                            "name": tool_def["name"],
                            "description": tool_def["description"],
                            "parameters": json.loads(json.dumps(tool_def["parameters"])),
                        },
                    }
                ],
                optional_params={},
            )[0]["function_declarations"][0]
            violations = _walk_gemini_schema(decl["parameters"], path=tool_name)
            assert not violations, f"{protocol}/{tool_name}: {violations}"

        # SharedCorrespondenceClaim.conditioning is a nullable STRING on the wire.
        tpa_decl = gemini._map_function(
            value=[
                {
                    "type": "function",
                    "function": {
                        "name": defs["test_proto_assembly"]["name"],
                        "description": defs["test_proto_assembly"]["description"],
                        "parameters": json.loads(
                            json.dumps(defs["test_proto_assembly"]["parameters"])
                        ),
                    },
                }
            ],
            optional_params={},
        )[0]["function_declarations"][0]
        shared_cond = tpa_decl["parameters"]["properties"]["shared_claims"]["items"][
            "properties"
        ]["conditioning"]
        assert shared_cond["anyOf"][0]["type"].lower() == "string"
        assert shared_cond["anyOf"][0]["nullable"] is True
        if protocol == "stored-hypothesis":
            choice_cond = tpa_decl["parameters"]["properties"]["choices"]["items"][
                "properties"
            ]["conditioning"]
            assert choice_cond["anyOf"][0]["type"].lower() == "string"
            assert choice_cond["anyOf"][0]["nullable"] is True


def test_within_pattern_conditioned_merger_recovery_commits_same_pattern_twice() -> None:
    # Pattern k:tʃ occurs before 'i' (from *k), before 'e' (from *k), and before 'a' (from *tʃ).
    ctx = context(
        lex(
            "A",
            form("A", ("k", "i"), (("core", (0, 1)),), concept="c1"),
            form("A", ("k", "e"), (("core", (0, 1)),), concept="c2"),
            form("A", ("k", "a"), (("core", (0, 1)),), concept="c3"),
        ),
        lex(
            "B",
            form("B", ("tʃ", "i"), (("core", (0, 1)),), concept="c1"),
            form("B", ("tʃ", "e"), (("core", (0, 1)),), concept="c2"),
            form("B", ("tʃ", "a"), (("core", (0, 1)),), concept="c3"),
        ),
    )
    inv, _ = node_inventory(ctx, segmentation_overlay_id=None, alignment_overlay_id=None)
    kt_pat = next(p for p in inv.recurrence_patterns if p.segments == ("k", "tʃ"))
    vowel_pats = [p for p in inv.recurrence_patterns if p.segments[0] in {"i", "e", "a"}]

    shared_claims = [
        {
            "pattern_id": p.set_id,
            "member_set_ids": list(p.member_set_ids),
            "proto_segment": p.segments[0],
            "confidence": 0.95,
            "rationale": "vowel identity",
        }
        for p in vowel_pats
    ] + [
        {
            "pattern_id": kt_pat.set_id,
            "member_set_ids": list(kt_pat.member_set_ids),
            "proto_segment": "k",
            "confidence": 0.9,
            "conditioning": "_ {i, e}",
            "rationale": "*k palatalizes in B before front vowels",
            "directionality_rationale": "palatalization before i/e",
        },
        {
            "pattern_id": kt_pat.set_id,
            "member_set_ids": list(kt_pat.member_set_ids),
            "proto_segment": "tʃ",
            "confidence": 0.85,
            "conditioning": None,
            "rationale": "elsewhere reflex reflects *tʃ",
            "directionality_rationale": "unconditioned elsewhere *tʃ",
        },
    ]
    preview = _exec(
        ctx,
        "test_proto_assembly",
        "pv",
        detail="full",
        choices=[],
        shared_claims=shared_claims,
        residue_policy="drop",
    )
    assert preview.ok and preview.result["commit_ready"], preview.error
    by_concept = {
        c["concept_id"]: c["assembled_segments"] for c in preview.result["concepts"]
    }
    assert by_concept == {"c1": ["k", "i"], "c2": ["k", "e"], "c3": ["tʃ", "a"]}

    commit = _exec(
        ctx,
        "commit_reconstruction",
        "cm",
        node_id=ctx.node_id,
        hypothesis_id=preview.result["hypothesis_id"],
        anomalies=[],
        summary="within-pattern conditioned merger",
    )
    assert commit.ok, commit.error
    assert len(ctx.commit.approved_shared_claims) == len(shared_claims)
    kt_claims = [
        c for c in ctx.commit.approved_shared_claims if c.pattern_id == kt_pat.set_id
    ]
    assert {(c.conditioning, c.proto_segment) for c in kt_claims} == {
        ("_ {e, i}", "k"),
        (None, "tʃ"),
    }


def test_derive_branch_rules_disjunction_collapse_and_deletion_fallback() -> None:
    # Child P preserves p, t, k, ʔ; Child R (Rangoon-like) merges all 4 to ʔ;
    # Child D deletes *k -> Ø (None).
    commitments = (
        CorrespondenceCommitment(
            set_id="s-p", reflexes=("p", "ʔ", "p"), proto_segment="p", support=2, confidence=0.9
        ),
        CorrespondenceCommitment(
            set_id="s-t", reflexes=("t", "ʔ", "t"), proto_segment="t", support=2, confidence=0.9
        ),
        CorrespondenceCommitment(
            set_id="s-k", reflexes=("k", "ʔ", None), proto_segment="k", support=2, confidence=0.9
        ),
        CorrespondenceCommitment(
            set_id="s-q", reflexes=("ʔ", "ʔ", "ʔ"), proto_segment="ʔ", support=2, confidence=0.9
        ),
        CorrespondenceCommitment(
            set_id="s-tone",
            reflexes=("⁵⁵", "⁴", "⁵⁵"),
            proto_segment="⁵⁵",
            support=4,
            confidence=0.9,
            conditioning=parse_environment("{p, t, k, ʔ} _"),
        ),
    )
    derived = derive_branch_rules(commitments, ("P", "R", "D"))
    # For R, *⁵⁵ > ⁴ collapses the {p, t, k, ʔ} _ environment down to ʔ_.
    r_tone = next(
        r for r in derived.rules if r.source_child_ids == ("R",) and r.rule.target.tokens == ("⁴",)
    )
    assert r_tone.rule.source == "⁴ > ⁵⁵ / ʔ_"
    assert parse_rule(r_tone.rule.source).environment == parse_environment("ʔ _")

    # Add a child-level vowel/tone shift on P and D so all 3 emit a derived rule for s-tone;
    # D deleted *k -> Ø so D falls back into unconditioned_context_child_ids without crashing.
    commitments_p_shifts = commitments[:-1] + (
        CorrespondenceCommitment(
            set_id="s-tone",
            reflexes=("³³", "⁴", "³³"),
            proto_segment="⁵⁵",
            support=4,
            confidence=0.9,
            conditioning=parse_environment("{p, t, k, ʔ} _"),
        ),
    )
    derived_p = derive_branch_rules(commitments_p_shifts, ("P", "R", "D"))
    assert derived_p.unconditioned_context_child_ids == ("D",)
    p_rule = next(
        r for r in derived_p.rules if r.source_child_ids == ("P",) and r.rule.target.tokens == ("³³",)
    )
    r_rule = next(
        r for r in derived_p.rules if r.source_child_ids == ("R",) and r.rule.target.tokens == ("⁴",)
    )
    d_rule = next(
        r for r in derived_p.rules if r.source_child_ids == ("D",) and r.rule.target.tokens == ("³³",)
    )
    assert p_rule.rule.source == "³³ > ⁵⁵ / {k, p, t, ʔ}_"
    assert r_rule.rule.source == "⁴ > ⁵⁵ / ʔ_"
    assert d_rule.rule.source == "³³ > ⁵⁵"
    for item in derived_p.rules:
        assert parse_rule(item.rule.source).environment == item.rule.environment


def test_sound_law_and_rule_cascade_execute_disjunction_environment() -> None:
    parsed = parse_rule("k > tʃ / _ {i, e}")
    assert parsed.environment.right is not None
    assert parsed.environment.right.slots == (("e", "i"),)

    engine = RuleEngine()
    sample_forms = (
        form("A", ("k", "i"), (("core", (0, 1)),), concept="ci"),
        form("A", ("k", "e"), (("core", (0, 1)),), concept="ce"),
        form("A", ("k", "a"), (("core", (0, 1)),), concept="ca"),
    )
    report = engine.apply_rule(parsed, sample_forms)
    assert [r.output_segments for r in report.results] == [
        ("tʃ", "i"),
        ("tʃ", "e"),
        ("k", "a"),
    ]

    ctx = context(
        lex(
            "A",
            form("A", ("k", "i"), (("core", (0, 1)),), concept="ci"),
            form("A", ("k", "e"), (("core", (0, 1)),), concept="ce"),
            form("A", ("k", "a"), (("core", (0, 1)),), concept="ca"),
        ),
        lex(
            "B",
            form("B", ("tʃ", "i"), (("core", (0, 1)),), concept="ci"),
            form("B", ("tʃ", "e"), (("core", (0, 1)),), concept="ce"),
            form("B", ("k", "a"), (("core", (0, 1)),), concept="ca"),
        ),
    )
    law_res = _exec(
        ctx,
        "test_sound_law",
        "sl",
        dsl="k > tʃ / _ {i, e}",
        source_child_ids=["A"],
    )
    assert law_res.ok, law_res.error
    statuses = {
        r["form_id"]: (r["status"], r["output_segments"])
        for r in law_res.result["report"]["results"]
    }
    assert statuses["A:ci"] == ("applied", ["tʃ", "i"])
    assert statuses["A:ce"] == ("applied", ["tʃ", "e"])
    assert statuses["A:ca"] == ("context_mismatch", ["k", "a"])

    casc_res = _exec(
        ctx,
        "test_rule_cascade",
        "rc",
        detail="full",
        rules=[{"dsl": "k > tʃ / _ {i, e}", "source_child_ids": ["A"]}],
    )
    assert casc_res.ok, casc_res.error
    step_statuses = {
        r["form_id"]: (r["status"], r["output_segments"])
        for r in casc_res.result["reports"][0]["results"]
    }
    assert step_statuses["A:ci"] == ("applied", ["tʃ", "i"])
    assert step_statuses["A:ce"] == ("applied", ["tʃ", "e"])
    assert step_statuses["A:ca"] == ("context_mismatch", ["k", "a"])


# ---------------------------------------------------------------------------
# 3. Crisp Monotone Fixed-Point resolve_columns & SegmentRestoration Ordering
# ---------------------------------------------------------------------------


def test_resolve_columns_adjacent_two_step_conditioned_chain() -> None:
    # col 2 unconditioned -> 'a'; col 1 conditioned '_ a' -> 'i'; col 0 conditioned '_ i' -> 'p'.
    commitments = (
        CorrespondenceCommitment(
            set_id="c0",
            reflexes=("x", "y"),
            proto_segment="p",
            support=1,
            confidence=0.9,
            conditioning=parse_environment("_ i"),
        ),
        CorrespondenceCommitment(
            set_id="c1",
            reflexes=("u", "v"),
            proto_segment="i",
            support=1,
            confidence=0.9,
            conditioning=parse_environment("_ a"),
        ),
        CorrespondenceCommitment(
            set_id="c2",
            reflexes=("a", "a"),
            proto_segment="a",
            support=1,
            confidence=0.9,
        ),
    )
    plan = build_plan(("A", "B"), commitments, residue_policy=ResiduePolicy.DROP)
    rows = (("x", "u", "a"), ("y", "v", "a"))
    outcomes, stats = resolve_columns(rows, "chain", plan)
    assert not stats.cyclic_columns
    assert [o.resolution.proto_segment for o in outcomes] == ["p", "i", "a"]
    assert [o.resolution.resolved_by for o in outcomes] == [
        "conditioned_set",
        "conditioned_set",
        "set",
    ]


def test_crisp_fixed_point_preserves_lower_confidence_undecided_rival() -> None:
    # col 0 has BOTH:
    #   - high confidence (0.9) '# _' -> 'p' (crisp True on iter 1)
    #   - lower confidence (0.7) '_ i' -> 'b' (UNDECIDED on iter 1 because col 1 is conditioned '_ a' -> 'i')
    # col 0 MUST wait until iter 2 (not any_undecided), preserving 'b' in competing_choices,
    # ambiguous_columns, and BeamPolicy(soft_unequal_alternatives=True).
    ctx = AgentContext(
        node_id="P",
        child_lexicons=(
            lex("A", form("A", ("p", "i", "a"), (("core", (0, 1, 2)),), concept="w")),
            lex("B", form("B", ("f", "e", "a"), (("core", (0, 1, 2)),), concept="w")),
        ),
        aligner=LingPyAligner(),
        beam_policy=BeamPolicy(soft_unequal_alternatives=True),
    )
    inv, _ = node_inventory(ctx, segmentation_overlay_id=None, alignment_overlay_id=None)
    s0 = next(s for s in inv.sets if s.segments == ("p", "f"))
    s1 = next(s for s in inv.sets if s.segments == ("i", "e"))
    s2 = next(s for s in inv.sets if s.segments == ("a", "a"))

    commitments = (
        CorrespondenceCommitment(
            set_id=s0.set_id,
            reflexes=("p", "f"),
            proto_segment="p",
            support=1,
            confidence=0.9,
            conditioning=parse_environment("# _"),
        ),
        CorrespondenceCommitment(
            set_id=s0.set_id,
            reflexes=("p", "f"),
            proto_segment="b",
            support=1,
            confidence=0.7,
            conditioning=parse_environment("_ i"),
        ),
        CorrespondenceCommitment(
            set_id=s1.set_id,
            reflexes=("i", "e"),
            proto_segment="i",
            support=1,
            confidence=0.9,
            conditioning=parse_environment("_ a"),
        ),
        CorrespondenceCommitment(
            set_id=s2.set_id,
            reflexes=("a", "a"),
            proto_segment="a",
            support=1,
            confidence=0.9,
        ),
    )
    spec = ProtoInventorySpec(
        child_node_ids=("A", "B"),
        commitments=commitments,
        residue_policy=ResiduePolicy.DROP,
    )
    step, _ = assemble_node(ctx, spec, node_id="P", segmentation_overlay_id=None)
    col0 = step.assembly_reports[0].columns[0]
    assert col0.proto_segment == "p"
    assert len(col0.competing_choices) == 1
    assert col0.competing_choices[0].proto_segment == "b"
    assert col0.competing_choices[0].confidence == pytest.approx(0.7)
    candidate_segments = [c.segments for c in step.output_beam.distributions[0].candidates]
    assert ("p", "i", "a") in candidate_segments
    assert ("b", "i", "a") in candidate_segments

    pv = _exec(
        ctx,
        "test_proto_assembly",
        "pv-rival",
        detail="full",
        choices=[
            {
                "set_id": s0.set_id,
                "proto_segment": "p",
                "confidence": 0.9,
                "conditioning": "# _",
                "rationale": "initial *p",
            },
            {
                "set_id": s0.set_id,
                "proto_segment": "b",
                "confidence": 0.7,
                "conditioning": "_ i",
                "rationale": "lenited rival before *i",
            },
            {
                "set_id": s1.set_id,
                "proto_segment": "i",
                "confidence": 0.9,
                "conditioning": "_ a",
                "rationale": "vowel before *a",
            },
            {
                "set_id": s2.set_id,
                "proto_segment": "a",
                "confidence": 0.9,
                "rationale": "final *a",
            },
        ],
        residue_policy="drop",
    )
    assert pv.ok, pv.error
    ambig = pv.result["ambiguous_columns"]
    assert len(ambig) == 1
    assert ambig[0]["proto_segment"] == "p"
    assert len(ambig[0]["competing_choices"]) == 1
    assert ambig[0]["competing_choices"][0]["proto_segment"] == "b"


def test_mutual_cycle_breaks_deterministically_surfaces_diagnostics_and_rejects_split() -> None:
    # col 0 ('p':'f') requires '_ i' (col 1); col 1 ('i':'e') requires 'p _' (col 0).
    # Split partner ('p':'v') in another concept requires '_ a'.
    ctx = context(
        lex(
            "A",
            form("A", ("p", "i"), (("core", (0, 1)),), concept="cyc"),
            form("A", ("p", "a"), (("core", (0, 1)),), concept="other"),
        ),
        lex(
            "B",
            form("B", ("f", "e"), (("core", (0, 1)),), concept="cyc"),
            form("B", ("v", "a"), (("core", (0, 1)),), concept="other"),
        ),
    )
    inv, _ = node_inventory(ctx, segmentation_overlay_id=None, alignment_overlay_id=None)
    s_pf = next(s for s in inv.sets if s.segments == ("p", "f"))
    s_ie = next(s for s in inv.sets if s.segments == ("i", "e"))
    s_pv = next(s for s in inv.sets if s.segments == ("p", "v"))
    s_aa = next(s for s in inv.sets if s.segments == ("a", "a"))

    # 1. Without unconditioned fallback and without merges_with_set_id -> surfaces cyclic_columns in preview (summary & full).
    pv_cycle = _exec(
        ctx,
        "test_proto_assembly",
        "pv-cyc",
        detail="summary",
        choices=[
            {
                "set_id": s_pf.set_id,
                "proto_segment": "p",
                "confidence": 0.9,
                "conditioning": "_ i",
                "rationale": "depends on col 1",
            },
            {
                "set_id": s_ie.set_id,
                "proto_segment": "i",
                "confidence": 0.9,
                "conditioning": "p _",
                "rationale": "depends on col 0",
            },
            {
                "set_id": s_pv.set_id,
                "proto_segment": "p",
                "confidence": 0.9,
                "rationale": "other",
            },
            {
                "set_id": s_aa.set_id,
                "proto_segment": "a",
                "confidence": 0.9,
                "rationale": "a",
            },
        ],
        residue_policy="drop",
    )
    assert pv_cycle.ok, pv_cycle.error
    diags = pv_cycle.result["conditioned_claim_diagnostics"]
    assert diags is not None and len(diags) == 2
    by_target = {d["target_id"]: d for d in diags}
    assert by_target[s_pf.set_id]["cyclic_columns"] == [
        {"concept_id": "cyc", "column_index": 0},
        {"concept_id": "cyc", "column_index": 1},
    ]
    assert by_target[s_pf.set_id]["matched_columns"] == 0
    # Concept 'cyc' dropped both cyclic columns under residue_policy='drop'.
    assert by_target[s_ie.set_id]["cyclic_columns"] == [
        {"concept_id": "cyc", "column_index": 0},
        {"concept_id": "cyc", "column_index": 1},
    ]

    # 2. Claiming a complementary split over a deadlocked cycle must be rejected by _check_one_split.
    pv_split = _exec(
        ctx,
        "test_proto_assembly",
        "pv-split-cyc",
        choices=[
            {
                "set_id": s_pf.set_id,
                "proto_segment": "p",
                "confidence": 0.9,
                "conditioning": "_ i",
                "merges_with_set_id": s_pv.set_id,
                "rationale": "split left",
            },
            {
                "set_id": s_ie.set_id,
                "proto_segment": "i",
                "confidence": 0.9,
                "conditioning": "p _",
                "rationale": "depends on col 0",
            },
            {
                "set_id": s_pv.set_id,
                "proto_segment": "p",
                "confidence": 0.9,
                "conditioning": "_ a",
                "merges_with_set_id": s_pf.set_id,
                "rationale": "split right",
            },
            {
                "set_id": s_aa.set_id,
                "proto_segment": "a",
                "confidence": 0.9,
                "rationale": "a",
            },
        ],
        residue_policy="drop",
    )
    assert not pv_split.ok
    assert pv_split.error.code == "non-complementary-split"

    # 3. With an unconditioned fallback on the cyclic column, cycle-breaker uses fallback instead of dropping.
    plan = build_plan(
        ("A", "B"),
        (
            CorrespondenceCommitment(
                set_id=s_pf.set_id,
                reflexes=("p", "f"),
                proto_segment="p",
                support=1,
                confidence=0.9,
                conditioning=parse_environment("_ i"),
            ),
            CorrespondenceCommitment(
                set_id=s_pf.set_id,
                reflexes=("p", "f"),
                proto_segment="k",
                support=1,
                confidence=0.5,
                conditioning=None,
            ),
            CorrespondenceCommitment(
                set_id=s_ie.set_id,
                reflexes=("i", "e"),
                proto_segment="i",
                support=1,
                confidence=0.9,
                conditioning=parse_environment("p _"),
            ),
        ),
        residue_policy=ResiduePolicy.DROP,
    )
    outcomes, stats = resolve_columns((("p", "i"), ("f", "e")), "cyc", plan)
    assert stats.cyclic_columns == [("cyc", 0), ("cyc", 1)]
    assert outcomes[0].resolution.resolved_by == "set"
    assert outcomes[0].resolution.proto_segment == "k"
    assert outcomes[1].resolution.resolved_by == "residue_policy"


def test_outlier_protection_with_merges_and_explicit_elsewhere_branch() -> None:
    # S1 ('p':'f') merges with S2 ('p':'v') before '_ i' vs '_ a', PLUS has a loanword outlier
    # before 'u' covered by an explicit conditioning=None elsewhere branch on S1 -> 'f'.
    ctx = context(
        lex(
            "A",
            form("A", ("p", "i"), (("core", (0, 1)),), concept="c_i"),
            form("A", ("p", "a"), (("core", (0, 1)),), concept="c_a"),
            form("A", ("p", "u"), (("core", (0, 1)),), concept="c_outlier"),
        ),
        lex(
            "B",
            form("B", ("f", "i"), (("core", (0, 1)),), concept="c_i"),
            form("B", ("v", "a"), (("core", (0, 1)),), concept="c_a"),
            form("B", ("f", "u"), (("core", (0, 1)),), concept="c_outlier"),
        ),
    )
    inv, _ = node_inventory(ctx, segmentation_overlay_id=None, alignment_overlay_id=None)
    s_pf = next(s for s in inv.sets if s.segments == ("p", "f"))
    s_pv = next(s for s in inv.sets if s.segments == ("p", "v"))
    s_i = next(s for s in inv.sets if s.segments == ("i", "i"))
    s_a = next(s for s in inv.sets if s.segments == ("a", "a"))
    s_u = next(s for s in inv.sets if s.segments == ("u", "u"))

    pv = _exec(
        ctx,
        "test_proto_assembly",
        "pv-outlier",
        detail="full",
        choices=[
            {
                "set_id": s_pf.set_id,
                "proto_segment": "p",
                "confidence": 0.9,
                "conditioning": "_ i",
                "merges_with_set_id": s_pv.set_id,
                "rationale": "split before i",
            },
            {
                "set_id": s_pf.set_id,
                "proto_segment": "f",
                "confidence": 0.6,
                "conditioning": None,
                "rationale": "elsewhere loanword outlier",
                "directionality_rationale": "unconditioned elsewhere",
            },
            {
                "set_id": s_pv.set_id,
                "proto_segment": "p",
                "confidence": 0.9,
                "conditioning": "_ a",
                "merges_with_set_id": s_pf.set_id,
                "rationale": "split before a",
            },
            {"set_id": s_i.set_id, "proto_segment": "i", "confidence": 0.95, "rationale": "i"},
            {"set_id": s_a.set_id, "proto_segment": "a", "confidence": 0.95, "rationale": "a"},
            {"set_id": s_u.set_id, "proto_segment": "u", "confidence": 0.95, "rationale": "u"},
        ],
        residue_policy="drop",
    )
    assert pv.ok and pv.result["commit_ready"], pv.error
    by_concept = {c["concept_id"]: c["assembled_segments"] for c in pv.result["concepts"]}
    # Outlier keeps explicit elsewhere segment 'f' rather than being dropped by residue_policy='drop'.
    assert by_concept == {
        "c_i": ["p", "i"],
        "c_a": ["p", "a"],
        "c_outlier": ["f", "u"],
    }


def test_resolve_columns_executes_prior_to_segment_restoration() -> None:
    # Concept 'w' has aligned columns ('p':'f', 'a':'a').
    # A SegmentRestoration inserts 'i' at before_column_index=1 (between col 0 and col 1).
    # Because resolve_columns runs BEFORE _restorations_for, col 0's '_ i' check sees col 1 ('a'),
    # NOT the post-column restoration 'i' -> col 0 falls back to elsewhere 'k', and output is ('k', 'i', 'a').
    lex_a = lex("A", form("A", ("p", "a"), (("core", (0, 1)),), concept="w"))
    lex_b = lex("B", form("B", ("f", "a"), (("core", (0, 1)),), concept="w"))
    outgroup = lex("OG", form("OG", ("k", "i", "a"), (("core", (0, 1, 2)),), concept="w"))
    ctx = AgentContext(
        node_id="P",
        child_lexicons=(lex_a, lex_b),
        evidence=(
            NodeEvidence(
                node_id="OG",
                kind=EvidenceKind.OBSERVED,
                relation=EvidenceRelation.OUTGROUP,
                lexicon=outgroup,
            ),
        ),
        aligner=LingPyAligner(),
    )
    inv, _ = node_inventory(ctx, segmentation_overlay_id=None, alignment_overlay_id=None)
    s_pf = next(s for s in inv.sets if s.segments == ("p", "f"))
    s_aa = next(s for s in inv.sets if s.segments == ("a", "a"))

    spec = ProtoInventorySpec(
        child_node_ids=("A", "B"),
        commitments=(
            CorrespondenceCommitment(
                set_id=s_pf.set_id,
                reflexes=("p", "f"),
                proto_segment="p",
                support=1,
                confidence=0.9,
                conditioning=parse_environment("_ i"),
            ),
            CorrespondenceCommitment(
                set_id=s_pf.set_id,
                reflexes=("p", "f"),
                proto_segment="k",
                support=1,
                confidence=0.6,
                conditioning=None,
            ),
            CorrespondenceCommitment(
                set_id=s_aa.set_id,
                reflexes=("a", "a"),
                proto_segment="a",
                support=1,
                confidence=0.95,
            ),
        ),
        restorations=(
            SegmentRestoration(
                concept_id="w",
                before_column_index=1,
                unit_id="core",
                proto_segment="i",
                restored_from_node_ids=("OG",),
                directionality_rationale="outgroup attests medial *i",
            ),
        ),
        residue_policy=ResiduePolicy.DROP,
    )
    step, _ = assemble_node(ctx, spec, node_id="P", segmentation_overlay_id=None)
    assert step.output_beam.distributions[0].candidates[0].segments == ("k", "i", "a")
    assert step.assembly_reports[0].columns[0].proto_segment == "k"
    assert step.assembly_reports[0].columns[0].resolved_by == "set"


# ---------------------------------------------------------------------------
# 4. Survey-to-Assembly Neighbor Bridge (Synthetic + Real benchmarks/burmish.json)
# ---------------------------------------------------------------------------


def _synth_stop_coda_context() -> AgentContext:
    # 3 children (P1, P2, R): R merges *p, *t, *k, *ʔ -> ʔ; tone *⁵⁵ > ⁴ in R after {p, t, k, ʔ},
    # vs *⁵⁵ > ²² in R after sonorants {m, n}.
    forms_p1: list[LexicalForm] = []
    forms_p2: list[LexicalForm] = []
    forms_r: list[LexicalForm] = []
    items = (
        ("c_q1", "ʔ", "⁵⁵", "ʔ", "⁴"),
        ("c_q2", "ʔ", "⁵⁵", "ʔ", "⁴"),
        ("c_q3", "ʔ", "⁵⁵", "ʔ", "⁴"),
        ("c_q4", "ʔ", "⁵⁵", "ʔ", "⁴"),
        ("c_q5", "ʔ", "⁵⁵", "ʔ", "⁴"),
        ("c_q6", "ʔ", "⁵⁵", "ʔ", "⁴"),
        ("c_p1", "p", "⁵⁵", "ʔ", "⁴"),
        ("c_p2", "p", "⁵⁵", "ʔ", "⁴"),
        ("c_t1", "t", "⁵⁵", "ʔ", "⁴"),
        ("c_t2", "t", "⁵⁵", "ʔ", "⁴"),
        ("c_k1", "k", "⁵⁵", "ʔ", "⁴"),
        ("c_k2", "k", "⁵⁵", "ʔ", "⁴"),
        ("c_m1", "m", "⁵⁵", "m", "²²"),
        ("c_m2", "m", "⁵⁵", "m", "²²"),
        ("c_m3", "m", "⁵⁵", "m", "²²"),
        ("c_m4", "m", "⁵⁵", "m", "²²"),
        ("c_n1", "n", "⁵⁵", "n", "²²"),
        ("c_n2", "n", "⁵⁵", "n", "²²"),
    )
    for concept_id, coda_p, tone_p, coda_r, tone_r in items:
        unit = ((f"cog:{concept_id}", (0, 1, 2)),)
        forms_p1.append(form("P1", ("a", coda_p, tone_p), unit, concept=concept_id))
        forms_p2.append(form("P2", ("a", coda_p, tone_p), unit, concept=concept_id))
        forms_r.append(form("R", ("a", coda_r, tone_r), unit, concept=concept_id))
    return AgentContext(
        node_id="burmic_synth",
        child_lexicons=(
            LanguageLexicon(variety_id="P1", name="P1", forms=tuple(forms_p1)),
            LanguageLexicon(variety_id="P2", name="P2", forms=tuple(forms_p2)),
            LanguageLexicon(variety_id="R", name="R", forms=tuple(forms_r)),
        ),
        aligner=LingPyAligner(),
        report_extensions=frozenset({"context_association"}),
        held_out_share=0.0,
    )


def test_survey_neighbor_bridge_and_inventories_synthetic() -> None:
    assert "recommended_action" not in ContextAssociationPair.model_fields
    assert "recommended_action" not in NeighborTupleCount.model_fields

    ctx = _synth_stop_coda_context()
    page0 = summarize_correspondences(
        SummarizeCorrespondencesV2Args(
            reading="recurrence",
            include_outgroup=False,
            limit=20,
            offset=0,
        ),
        ctx,
        "p0",
    )
    assert page0.attested_inventories is not None
    assert [inv.node_id for inv in page0.attested_inventories] == ["P1", "P2", "R"]
    assert page0.union_attested_segments == tuple(
        sorted({"a", "k", "m", "n", "p", "t", "²²", "⁴", "⁵⁵", "ʔ"})
    )

    page1 = summarize_correspondences(
        SummarizeCorrespondencesV2Args(
            reading="recurrence",
            include_outgroup=False,
            limit=2,
            offset=2,
        ),
        ctx,
        "p1",
    )
    assert page1.attested_inventories is None
    assert page1.union_attested_segments is None

    pair = next(
        p
        for p in (page0.context_association_pairs or ())
        if set(p.segments) == {("⁵⁵", "⁵⁵", "²²"), ("⁵⁵", "⁵⁵", "⁴")}
    )
    assert pair.contributing_node_ids == ("P1", "P2", "R")
    checked_tone_id = next(
        sid for sid, segs in zip(pair.set_ids, pair.segments, strict=True) if segs == ("⁵⁵", "⁵⁵", "⁴")
    )
    tuples_for_checked = {
        nt.neighbors for nt in pair.top_neighbor_tuples if nt.set_id == checked_tone_id
    }
    assert {("ʔ", "ʔ", "ʔ"), ("p", "p", "ʔ"), ("t", "t", "ʔ"), ("k", "k", "ʔ")} <= tuples_for_checked

    # Preview 'ʔ _' -> missed_proto_neighbors reports p, t, k; '{p, t, k, ʔ} _' matches all 8.
    inv, _ = node_inventory(ctx, segmentation_overlay_id=None, alignment_overlay_id=None)
    by_seg = {p.segments: p for p in inv.recurrence_patterns}
    base_claims = [
        {
            "pattern_id": by_seg[segs].set_id,
            "member_set_ids": list(by_seg[segs].member_set_ids),
            "proto_segment": proto,
            "confidence": 0.9,
            "rationale": "coda",
        }
        for segs, proto in (
            (("ʔ", "ʔ", "ʔ"), "ʔ"),
            (("p", "p", "ʔ"), "p"),
            (("t", "t", "ʔ"), "t"),
            (("k", "k", "ʔ"), "k"),
            (("a", "a", "a"), "a"),
        )
    ]
    pv_narrow = _exec(
        ctx,
        "test_proto_assembly",
        "pv-narrow",
        detail="summary",
        choices=[],
        shared_claims=base_claims
        + [
            {
                "pattern_id": checked_tone_id,
                "member_set_ids": list(by_seg[("⁵⁵", "⁵⁵", "⁴")].member_set_ids),
                "proto_segment": "⁵⁵",
                "confidence": 0.9,
                "conditioning": "ʔ _",
                "rationale": "narrow guess",
            }
        ],
        residue_policy="drop",
    )
    assert pv_narrow.ok, pv_narrow.error
    diag_narrow = ConditionedClaimDiagnostic.model_validate_json(
        json.dumps(pv_narrow.result["conditioned_claim_diagnostics"][0])
    )
    assert diag_narrow.matched_columns == 6
    assert diag_narrow.total_pattern_columns == 12
    assert {m.proto_token for m in diag_narrow.missed_proto_neighbors} == {"p", "t", "k"}

    pv_wide = _exec(
        ctx,
        "test_proto_assembly",
        "pv-wide",
        detail="summary",
        choices=[],
        shared_claims=base_claims
        + [
            {
                "pattern_id": checked_tone_id,
                "member_set_ids": list(by_seg[("⁵⁵", "⁵⁵", "⁴")].member_set_ids),
                "proto_segment": "⁵⁵",
                "confidence": 0.9,
                "conditioning": "{p, t, k, ʔ} _",
                "rationale": "natural stop coda class",
            }
        ],
        residue_policy="drop",
    )
    assert pv_wide.ok, pv_wide.error
    diag_wide = ConditionedClaimDiagnostic.model_validate_json(
        json.dumps(pv_wide.result["conditioned_claim_diagnostics"][0])
    )
    assert diag_wide.conditioning == "{k, p, t, ʔ} _"
    assert diag_wide.matched_columns == 12
    assert diag_wide.total_pattern_columns == 12
    assert diag_wide.missed_proto_neighbors == ()

    # Unconditioned preview omits conditioned_claim_diagnostics completely.
    pv_uncond = _exec(
        ctx,
        "test_proto_assembly",
        "pv-uncond",
        detail="summary",
        choices=[],
        shared_claims=base_claims,
        residue_policy="drop",
    )
    assert pv_uncond.ok, pv_uncond.error
    assert "conditioned_claim_diagnostics" not in pv_uncond.result


def test_real_burmish_burmic_neighbor_bridge_and_missed_proto_neighbors() -> None:
    defn = load_definition(BURMISH_DEF_PATH)
    payload, _ = build_benchmark(defn, base_path=BURMISH_DEF_PATH.parent)
    ds = ingest_payload(payload)
    by_id = {lexicon.variety_id: lexicon for lexicon in ds.lexicons}
    children = (
        "hillburmish:AchangLongchuan",
        "hillburmish:Xiandao",
        "hillburmish:Rangoon",
    )
    ctx = AgentContext(
        node_id="burmic",
        child_lexicons=tuple(by_id[c] for c in children),
        aligner=LingPyAligner(),
        concepts=ds.concepts,
        report_extensions=frozenset({"context_association"}),
    )

    res0 = _exec(
        ctx,
        "summarize_correspondences",
        "burmic-0",
        reading="recurrence",
        include_outgroup=False,
        limit=50,
        offset=0,
    )
    assert res0.ok, res0.error
    assert [i["node_id"] for i in res0.result["attested_inventories"]] == list(children)
    assert len(res0.result["union_attested_segments"]) > 0

    res_off = _exec(
        ctx,
        "summarize_correspondences",
        "burmic-1",
        reading="recurrence",
        include_outgroup=False,
        limit=10,
        offset=10,
    )
    assert res_off.ok, res_off.error
    assert "attested_inventories" not in res_off.result
    assert "union_attested_segments" not in res_off.result

    pairs = [
        ContextAssociationPair.model_validate_json(json.dumps(p))
        for p in res0.result["context_association_pairs"]
    ]
    checked_pair = next(
        p
        for p in pairs
        if set(p.segments) == {("⁵⁵", "⁵⁵", "²²"), ("⁵⁵", "⁵⁵", "⁴")}
    )
    assert checked_pair.contributing_node_ids == children
    checked_id = next(
        sid
        for sid, segs in zip(checked_pair.set_ids, checked_pair.segments, strict=True)
        if segs == ("⁵⁵", "⁵⁵", "⁴")
    )
    tuples_checked = {
        nt.neighbors for nt in checked_pair.top_neighbor_tuples if nt.set_id == checked_id
    }
    assert ("ʔ", "ʔ", "ʔ") in tuples_checked
    assert ("p", "p", "ʔ") in tuples_checked

    partial_pair = next(
        p
        for p in pairs
        if set(p.segments) == {("⁵⁵", "⁵⁵", "²²"), (None, "⁵⁵", "⁴")}
    )
    assert partial_pair.contributing_node_ids == (
        "hillburmish:Xiandao",
        "hillburmish:Rangoon",
    )
    partial_id = next(
        sid
        for sid, segs in zip(partial_pair.set_ids, partial_pair.segments, strict=True)
        if segs == (None, "⁵⁵", "⁴")
    )
    tuples_partial = {
        nt.neighbors for nt in partial_pair.top_neighbor_tuples if nt.set_id == partial_id
    }
    assert (None, "ʔ", "ʔ") in tuples_partial
    assert (None, "p", "ʔ") in tuples_partial
    assert (None, "t", "ʔ") in tuples_partial

    # Gather all recurrence patterns at min_support=1 so stop-coda patterns are available.
    inv, _ = node_inventory(ctx, segmentation_overlay_id=None, alignment_overlay_id=None)
    by_seg = {p.segments: p for p in inv.recurrence_patterns}
    stop_claims = [
        {
            "pattern_id": by_seg[segs].set_id,
            "member_set_ids": list(by_seg[segs].member_set_ids),
            "proto_segment": proto,
            "confidence": 0.9,
            "rationale": "stop coda",
            "directionality_rationale": "attested in Achang/Xiandao",
        }
        for segs, proto in (
            (("ʔ", "ʔ", "ʔ"), "ʔ"),
            (("p", "p", "ʔ"), "p"),
            (("t", "t", "ʔ"), "t"),
            ((None, "ʔ", "ʔ"), "ʔ"),
            ((None, "p", "ʔ"), "p"),
            ((None, "t", "ʔ"), "t"),
        )
        if segs in by_seg
    ]

    # Previewing 'ʔ _' surfaces missed proto-neighbors ('p' and 't').
    pv_q = _exec(
        ctx,
        "test_proto_assembly",
        "burmic-q",
        detail="summary",
        choices=[],
        shared_claims=stop_claims
        + [
            {
                "pattern_id": checked_id,
                "member_set_ids": list(by_seg[("⁵⁵", "⁵⁵", "⁴")].member_set_ids),
                "proto_segment": "⁵⁵",
                "confidence": 0.9,
                "conditioning": "ʔ _",
                "rationale": "checked tone after glottal stop",
            },
            {
                "pattern_id": partial_id,
                "member_set_ids": list(by_seg[(None, "⁵⁵", "⁴")].member_set_ids),
                "proto_segment": "⁵⁵",
                "confidence": 0.9,
                "conditioning": "ʔ _",
                "rationale": "checked tone after glottal stop",
            },
        ],
        residue_policy="drop",
    )
    assert pv_q.ok, pv_q.error
    diags_q = {
        d["target_id"]: ConditionedClaimDiagnostic.model_validate_json(json.dumps(d))
        for d in pv_q.result["conditioned_claim_diagnostics"]
    }
    assert {m.proto_token for m in diags_q[checked_id].missed_proto_neighbors} >= {"p"}
    assert {m.proto_token for m in diags_q[partial_id].missed_proto_neighbors} >= {"p", "t"}

    # Widening to '{p, t, k, ʔ} _' matches all stop-coda columns (8/8 on checked_id).
    pv_all = _exec(
        ctx,
        "test_proto_assembly",
        "burmic-all",
        detail="summary",
        choices=[],
        shared_claims=stop_claims
        + [
            {
                "pattern_id": checked_id,
                "member_set_ids": list(by_seg[("⁵⁵", "⁵⁵", "⁴")].member_set_ids),
                "proto_segment": "⁵⁵",
                "confidence": 0.9,
                "conditioning": "{p, t, k, ʔ} _",
                "rationale": "checked tone after proto stop coda",
            },
            {
                "pattern_id": partial_id,
                "member_set_ids": list(by_seg[(None, "⁵⁵", "⁴")].member_set_ids),
                "proto_segment": "⁵⁵",
                "confidence": 0.9,
                "conditioning": "{p, t, k, ʔ} _",
                "rationale": "checked tone after proto stop coda",
            },
        ],
        residue_policy="drop",
    )
    assert pv_all.ok, pv_all.error
    diags_all = {
        d["target_id"]: ConditionedClaimDiagnostic.model_validate_json(json.dumps(d))
        for d in pv_all.result["conditioned_claim_diagnostics"]
    }
    assert diags_all[checked_id].matched_columns == 8
    assert diags_all[checked_id].total_pattern_columns == 8
    assert diags_all[checked_id].missed_proto_neighbors == ()
    assert diags_all[partial_id].matched_columns == 5
    assert diags_all[partial_id].total_pattern_columns == 5
    assert not (
        {"p", "t", "k", "ʔ"}
        & {m.proto_token for m in diags_all[partial_id].missed_proto_neighbors}
    )
