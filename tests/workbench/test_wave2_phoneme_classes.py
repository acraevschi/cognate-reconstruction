"""Wave 2 Part C tests: phoneme-class definitions, `--phoneme-class-mode off|model|file`,
deterministic `$CLASS_ID` desugaring, CLI `--resume` integrity, `PhonemeClassReviewHook`,
and Gemini wire schema compliance.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
    VertexGeminiConfig,
)
from pydantic import ValidationError

from cognate_reconstruction import cli
from cognate_reconstruction.agent.context import AgentContext
from cognate_reconstruction.agent.orchestrator import AgentOrchestrator
from cognate_reconstruction.agent.reconstructor import AgenticNodeReconstructor
from cognate_reconstruction.agent.schemas import (
    LLMMessage,
    LLMToolCall,
    LLMToolDefinition,
    MessageRole,
    NodeLexiconSummary,
    NodePromptPayload,
)
from cognate_reconstruction.agent.tools import default_tool_registry
from cognate_reconstruction.agent.tools.inventory_evidence import node_inventory
from cognate_reconstruction.agent.tools.proto_assembly import hypothesis_digest
from cognate_reconstruction.agent.trajectory import JsonlTrajectorySink
from cognate_reconstruction.alignment.lingpy_adapter import LingPyAligner
from cognate_reconstruction.rules.parser import parse_environment, parse_rule
from cognate_reconstruction.schemas.inventory import (
    CommittedProtoInventory,
    CorrespondenceCommitment,
    ProtoInventorySpec,
    ResiduePolicy,
    claim_key,
    conditioning_to_env,
)
from cognate_reconstruction.schemas.lexicon import LanguageLexicon, LexicalForm
from cognate_reconstruction.schemas.phoneme_classes import (
    PHONEME_CLASS_MODES,
    PhonemeClassDefinition,
    PhonemeClassFileSpec,
    PhonemeClassMode,
    PhonemeClassRegistry,
    PhonemeClassReviewHook,
    PhonemeEntrySpec,
    load_phoneme_classes_file,
    serialize_proposed_phoneme_classes,
)
from cognate_reconstruction.schemas.rules import RuleEnvironment
from cognate_reconstruction.traversal.beam import make_leaf_beam
from tests.workbench.test_evidence_contract import form, lex
from tests.workbench.test_resume_integrity import (
    _half_finished_checkpoint,
    _infer,
    _node_id,
)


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


def _stop_coda_context(*, phoneme_class_mode: str = "off", file_spec=None) -> AgentContext:
    """Two-child lexicon where `*⁵⁵ > ⁴` occurs after coda stops `{p, t, k, ʔ}` and `*²²` after vowels."""
    lex_a = lex(
        "A",
        form("A", ("a", "p", "⁵⁵"), (("core", (0, 1, 2)),), concept="c_p"),
        form("A", ("a", "t", "⁵⁵"), (("core", (0, 1, 2)),), concept="c_t"),
        form("A", ("a", "k", "⁵⁵"), (("core", (0, 1, 2)),), concept="c_k"),
        form("A", ("a", "ʔ", "⁵⁵"), (("core", (0, 1, 2)),), concept="c_q"),
        form("A", ("a", "i", "²²"), (("core", (0, 1, 2)),), concept="c_i"),
        form("A", ("a", "e", "²²"), (("core", (0, 1, 2)),), concept="c_e"),
    )
    lex_b = lex(
        "B",
        form("B", ("a", "ʔ", "⁴"), (("core", (0, 1, 2)),), concept="c_p"),
        form("B", ("a", "ʔ", "⁴"), (("core", (0, 1, 2)),), concept="c_t"),
        form("B", ("a", "ʔ", "⁴"), (("core", (0, 1, 2)),), concept="c_k"),
        form("B", ("a", "ʔ", "⁴"), (("core", (0, 1, 2)),), concept="c_q"),
        form("B", ("a", "i", "²²"), (("core", (0, 1, 2)),), concept="c_i"),
        form("B", ("a", "e", "²²"), (("core", (0, 1, 2)),), concept="c_e"),
    )
    return AgentContext(
        node_id="P",
        child_lexicons=(lex_a, lex_b),
        aligner=LingPyAligner(),
        phoneme_class_mode=phoneme_class_mode,
        file_phoneme_classes=file_spec,
    )


def _base_shared_claims(ctx: AgentContext) -> list[dict[str, Any]]:
    inv, _ = node_inventory(ctx, segmentation_overlay_id=None, alignment_overlay_id=None)
    claims: list[dict[str, Any]] = []
    for pat in inv.recurrence_patterns:
        if pat.segments == ("⁵⁵", "⁴"):
            continue
        proto = "p" if pat.segments == ("p", "ʔ") else (
            "t" if pat.segments == ("t", "ʔ") else (
                "k" if pat.segments == ("k", "ʔ") else pat.segments[0]
            )
        )
        claims.append(
            {
                "pattern_id": pat.set_id,
                "member_set_ids": list(pat.member_set_ids),
                "proto_segment": proto,
                "confidence": 0.95,
                "rationale": f"identity/merger for {pat.segments}",
                **(
                    {"directionality_rationale": "coda stop merger to glottal stop in B"}
                    if proto != pat.segments[1]
                    else {}
                ),
            }
        )
    return claims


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
# 1. Schema Validation, JSON/YAML File Loading, & Deterministic Desugaring
# ---------------------------------------------------------------------------


def test_phoneme_class_definition_validation_and_canonicalization() -> None:
    assert PHONEME_CLASS_MODES == ("off", "model", "file")
    assert tuple(m.value for m in PhonemeClassMode) == ("off", "model", "file")

    defn = PhonemeClassDefinition(
        class_id="STOP_CODA",
        features=("consonantal", "stop", "coda", "stop"),
        members=("ʔ", "t", "p", "k", "t"),
        scope_node_ids=("N2", "N1", "N2"),
        description="Oral and glottal coda stops",
    )
    assert defn.class_id == "STOP_CODA"
    assert defn.members == ("k", "p", "t", "ʔ")
    assert defn.features == ("consonantal", "stop", "coda")
    assert defn.scope_node_ids == ("N1", "N2")
    assert defn.description == "Oral and glottal coda stops"

    # Leading '$' or invalid class_id syntax must be rejected cleanly.
    with pytest.raises(ValidationError, match="leading '\\$'"):
        PhonemeClassDefinition(class_id="$STOP_CODA", members=("p", "t"))
    for bad_id in ("1STOP", "STOP-CODA", "STOP CODA", "STOP.CODA", "_", "STOP_", "STOP__CODA"):
        with pytest.raises(ValidationError, match="invalid class_id"):
            PhonemeClassDefinition(class_id=bad_id, members=("p",))

    # Reserved DSL chars, whitespace, and gap tokens rejected in members.
    for bad_member in ("p q", "p>", "p/q", "p_q", "#p", "{p}", "$p", "!p", "Ø", "∅"):
        with pytest.raises(ValidationError):
            PhonemeClassDefinition(class_id="BAD_MEM", members=(bad_member,))


def test_phoneme_class_file_spec_loads_json_and_yaml(tmp_path: Path) -> None:
    yaml = pytest.importorskip("yaml")
    payload = {
        "schema_version": "phoneme-classes-v1",
        "family_id": "burmish",
        "classes": [
            {
                "class_id": "STOP_CODA",
                "features": ["consonantal", "stop", "coda"],
                "members": ["ʔ", "t", "p", "k"],
                "description": "Proto coda stops",
            }
        ],
        "phonemes": [
            {
                "token": "i",
                "classes": ["FRONT_V"],
                "features": ["+syllabic", "+front"],
                "scope_node_ids": ["P"],
            },
            {
                "token": "e",
                "classes": ["FRONT_V"],
                "features": ["+syllabic", "+front"],
                "scope_node_ids": ["P"],
            },
        ],
    }

    json_path = tmp_path / "classes.json"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    yaml_path = tmp_path / "classes.yaml"
    yaml_path.write_text(yaml.safe_dump(payload, allow_unicode=True), encoding="utf-8")

    spec_json = load_phoneme_classes_file(json_path)
    spec_yaml = load_phoneme_classes_file(yaml_path)
    assert spec_json == spec_yaml

    resolved = spec_json.resolved_classes()
    assert [c.class_id for c in resolved] == ["FRONT_V", "STOP_CODA"]
    front_v, stop_coda = resolved
    assert front_v.members == ("e", "i")
    assert front_v.features == ("+syllabic", "+front")
    assert front_v.scope_node_ids == ("P",)
    assert stop_coda.members == ("k", "p", "t", "ʔ")
    assert stop_coda.features == ("consonantal", "stop", "coda")
    assert stop_coda.scope_node_ids == ()

    # Duplicate (class_id, scope_node_ids) is rejected cleanly.
    dup_path = tmp_path / "dup.json"
    dup_path.write_text(
        json.dumps(
            {
                "schema_version": "phoneme-classes-v1",
                "classes": [
                    {"class_id": "STOP_CODA", "members": ["p", "t"]},
                    {"class_id": "STOP_CODA", "members": ["k", "ʔ"]},
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate phoneme class definition"):
        load_phoneme_classes_file(dup_path)

    # PhonemeEntrySpec validates token and class IDs too.
    with pytest.raises(ValidationError):
        PhonemeEntrySpec(token="$BAD", classes=("STOP_CODA",))


def test_deterministic_desugaring_claim_key_and_hypothesis_digest_invariance() -> None:
    class_map = {"STOP_CODA": ("ʔ", "p", "t", "k")}

    env_class = parse_environment(
        "$STOP_CODA _",
        phoneme_classes=class_map,
        phoneme_class_mode="model",
    )
    env_explicit = parse_environment("{p, t, k, ʔ} _")
    assert env_class == env_explicit
    assert env_class.left is not None
    assert env_class.left.slots == (("k", "p", "t", "ʔ"),)
    assert env_class.to_dsl() == "{k, p, t, ʔ} _"

    env_union = parse_environment(
        "{$STOP_CODA, ŋ} _",
        phoneme_classes=class_map,
        phoneme_class_mode="model",
    )
    assert env_union.left is not None
    assert env_union.left.slots == (("k", "p", "t", "ŋ", "ʔ"),)
    assert env_union == parse_environment("{ŋ, p, t, k, ʔ} _")

    # Identical claim_key() between desugared $STOP_CODA _ and explicit {p, t, k, ʔ} _.
    c_class = CorrespondenceCommitment(
        set_id="s-tone",
        reflexes=("⁵⁵", "⁴"),
        proto_segment="⁵⁵",
        support=4,
        confidence=0.9,
        conditioning=conditioning_to_env(
            "$STOP_CODA _",
            phoneme_classes=class_map,
            phoneme_class_mode="model",
        ),
    )
    c_explicit = CorrespondenceCommitment(
        set_id="s-tone",
        reflexes=("⁵⁵", "⁴"),
        proto_segment="⁵⁵",
        support=4,
        confidence=0.9,
        conditioning=conditioning_to_env("{p, t, k, ʔ} _"),
    )
    assert claim_key(c_class) == claim_key(c_explicit)

    # ProtoInventorySpec preserves phoneme_classes and keeps hypothesis_digest invariant when ().
    spec_empty = ProtoInventorySpec(
        child_node_ids=("A", "B"),
        commitments=(c_explicit,),
        residue_policy=ResiduePolicy.DROP,
    )
    assert spec_empty.phoneme_classes == ()
    digest_without_key = hypothesis_digest(
        ProtoInventorySpec(
            child_node_ids=("A", "B"),
            commitments=(c_explicit,),
            residue_policy=ResiduePolicy.DROP,
            phoneme_classes=(),
        ),
        None,
    )
    assert digest_without_key == hypothesis_digest(spec_empty, None)

    stop_def = PhonemeClassDefinition(
        class_id="STOP_CODA",
        features=("stop", "coda"),
        members=("p", "t", "k", "ʔ"),
    )
    spec_with_class = ProtoInventorySpec(
        child_node_ids=("A", "B"),
        commitments=(c_class,),
        residue_policy=ResiduePolicy.DROP,
        phoneme_classes=(stop_def,),
    )
    assert spec_with_class.phoneme_classes == (stop_def,)
    assert hypothesis_digest(spec_with_class, None) != digest_without_key


def test_literal_glyph_collision_check_is_rejected() -> None:
    registry = PhonemeClassRegistry(
        (PhonemeClassDefinition(class_id="FOO", members=("p", "t")),)
    )
    with pytest.raises(ValueError, match=r"collide with literal attested glyph"):
        registry.validate_against_glyphs(["a", "$FOO", "p"])

    # Also rejected cleanly during test_proto_assembly in model mode.
    ctx = AgentContext(
        node_id="P",
        child_lexicons=(
            lex("A", form("A", ("$FOO", "a"), (("core", (0, 1)),))),
            lex("B", form("B", ("$FOO", "a"), (("core", (0, 1)),))),
        ),
        aligner=LingPyAligner(),
        phoneme_class_mode="model",
    )
    res = _exec(
        ctx,
        "test_proto_assembly",
        "collision",
        phoneme_classes=[{"class_id": "FOO", "members": ["p", "t"]}],
        choices=[],
        shared_claims=[],
        residue_policy="drop",
    )
    assert not res.ok
    assert res.error.code == "invalid-phoneme-class"
    assert "$FOO" in res.error.message


# ---------------------------------------------------------------------------
# 2. All Three `--phoneme-class-mode` Settings (`off`, `model`, `file`)
# ---------------------------------------------------------------------------


def test_mode_off_rejects_class_syntax_with_actionable_hint_and_allows_explicit() -> None:
    ctx = _stop_coda_context(phoneme_class_mode="off")
    inv, _ = node_inventory(ctx, segmentation_overlay_id=None, alignment_overlay_id=None)
    tone_pat = next(p for p in inv.recurrence_patterns if p.segments == ("⁵⁵", "⁴"))
    tone_set = next(s for s in inv.sets if s.segments == ("⁵⁵", "⁴"))
    base_claims = _base_shared_claims(ctx)

    # 1. Passing phoneme_classes in off mode -> phoneme-classes-disabled.
    err_defs = _exec(
        ctx,
        "test_proto_assembly",
        "off-defs",
        phoneme_classes=[{"class_id": "STOP_CODA", "members": ["p", "t", "k", "ʔ"]}],
        shared_claims=base_claims,
        residue_policy="drop",
    )
    assert not err_defs.ok
    assert err_defs.error.code == "phoneme-classes-disabled"
    assert "{p, t, k, ʔ}" in (err_defs.error.remediation or "")

    # 2. Using $STOP_CODA _ in shared_claims or choices -> phoneme-classes-disabled.
    err_shared = _exec(
        ctx,
        "test_proto_assembly",
        "off-shared",
        shared_claims=base_claims
        + [
            {
                "pattern_id": tone_pat.set_id,
                "member_set_ids": list(tone_pat.member_set_ids),
                "proto_segment": "⁵⁵",
                "confidence": 0.9,
                "conditioning": "$STOP_CODA _",
                "rationale": "tone after stop coda",
                "directionality_rationale": "checked tone lowering in B",
            }
        ],
        residue_policy="drop",
    )
    assert not err_shared.ok
    assert err_shared.error.code == "phoneme-classes-disabled"
    assert "--phoneme-class-mode" in (
        (err_shared.error.message or "") + (err_shared.error.remediation or "")
    )

    err_choice = _exec(
        ctx,
        "test_proto_assembly",
        "off-choice",
        choices=[
            {
                "set_id": tone_set.set_id,
                "proto_segment": "⁵⁵",
                "confidence": 0.9,
                "conditioning": "$STOP_CODA _",
                "rationale": "tone after stop coda",
            }
        ],
        residue_policy="drop",
    )
    assert not err_choice.ok
    assert err_choice.error.code == "phoneme-classes-disabled"

    # 3. $STOP_CODA in test_sound_law and test_rule_cascade -> phoneme-classes-disabled.
    err_law = _exec(
        ctx,
        "test_sound_law",
        "off-law",
        dsl="⁵⁵ > ⁴ / $STOP_CODA _",
        source_child_ids=["B"],
    )
    assert not err_law.ok
    assert err_law.error.code == "phoneme-classes-disabled"
    assert "explicit" in (err_law.error.remediation or "").lower()

    err_cascade = _exec(
        ctx,
        "test_rule_cascade",
        "off-cascade",
        rules=[{"dsl": "⁵⁵ > ⁴ / $STOP_CODA _", "source_child_ids": ["B"]}],
    )
    assert not err_cascade.ok
    assert err_cascade.error.code == "phoneme-classes-disabled"

    # 4. Explicit {p, t, k, ʔ} _ succeeds cleanly in off mode.
    ok_pv = _exec(
        ctx,
        "test_proto_assembly",
        "off-explicit",
        shared_claims=base_claims
        + [
            {
                "pattern_id": tone_pat.set_id,
                "member_set_ids": list(tone_pat.member_set_ids),
                "proto_segment": "⁵⁵",
                "confidence": 0.9,
                "conditioning": "{p, t, k, ʔ} _",
                "rationale": "tone after stop coda",
                "directionality_rationale": "checked tone lowering in B",
            }
        ],
        residue_policy="drop",
    )
    assert ok_pv.ok and ok_pv.result["commit_ready"], ok_pv.error
    assert ok_pv.result.get("active_phoneme_classes") is None


def test_mode_model_end_to_end_patching_rules_warnings_and_commit() -> None:
    ctx = _stop_coda_context(phoneme_class_mode="model")
    inv, _ = node_inventory(ctx, segmentation_overlay_id=None, alignment_overlay_id=None)
    tone_pat = next(p for p in inv.recurrence_patterns if p.segments == ("⁵⁵", "⁴"))
    a_pat = next(p for p in inv.recurrence_patterns if p.segments == ("a", "a"))
    base_claims = [c for c in _base_shared_claims(ctx) if c["pattern_id"] != a_pat.set_id]
    a_set = next(s for s in inv.sets if s.segments == ("a", "a"))

    # 1. Unknown $NO_SUCH_CLASS rejected cleanly with invalid-phoneme-class.
    bad_ref = _exec(
        ctx,
        "test_proto_assembly",
        "m-unknown",
        phoneme_classes=[
            {
                "class_id": "STOP_CODA",
                "features": ["consonantal", "stop", "coda"],
                "members": ["p", "t", "k", "ʔ"],
            }
        ],
        shared_claims=base_claims
        + [
            {
                "pattern_id": tone_pat.set_id,
                "member_set_ids": list(tone_pat.member_set_ids),
                "proto_segment": "⁵⁵",
                "confidence": 0.9,
                "conditioning": "$NO_SUCH_CLASS _",
                "rationale": "unknown class test",
                "directionality_rationale": "test",
            }
        ],
        residue_policy="drop",
    )
    assert not bad_ref.ok
    assert bad_ref.error.code == "invalid-phoneme-class"

    # 2. drop_phoneme_class_ids without base_hypothesis_id -> invalid-hypothesis-patch.
    bad_drop = _exec(
        ctx,
        "test_proto_assembly",
        "m-drop-nobase",
        drop_phoneme_class_ids=["STOP_CODA"],
        residue_policy="drop",
    )
    assert not bad_drop.ok
    assert bad_drop.error.code == "invalid-hypothesis-patch"

    # 3. Initial preview defines STOP_CODA (with an extra unattested glyph 'q' -> non-fatal warning)
    # and TEMP_CLASS, plus FRONT_V used in choices on a local set.
    pv1 = _exec(
        ctx,
        "test_proto_assembly",
        "m-pv1",
        detail="summary",
        phoneme_classes=[
            {
                "class_id": "STOP_CODA",
                "features": ["consonantal", "stop", "coda"],
                "members": ["p", "t", "k", "ʔ", "q"],
            },
            {
                "class_id": "FRONT_V",
                "features": ["+syllabic", "+front"],
                "members": ["i", "e"],
            },
            {
                "class_id": "TEMP_CLASS",
                "members": ["a"],
            },
        ],
        shared_claims=base_claims
        + [
            {
                "pattern_id": tone_pat.set_id,
                "member_set_ids": list(tone_pat.member_set_ids),
                "proto_segment": "⁵⁵",
                "confidence": 0.9,
                "conditioning": "$STOP_CODA _",
                "rationale": "checked tone *⁵⁵ after coda stop",
                "directionality_rationale": "checked tone lowering in B",
            }
        ],
        choices=[
            {
                "set_id": a_set.set_id,
                "proto_segment": "a",
                "confidence": 0.95,
                "conditioning": "_ $FRONT_V",
                "rationale": "a before front vowels",
            },
            {
                "set_id": a_set.set_id,
                "proto_segment": "a",
                "confidence": 0.95,
                "conditioning": None,
                "rationale": "a elsewhere",
            },
        ],
        residue_policy="drop",
    )
    assert pv1.ok and pv1.result["commit_ready"], pv1.error
    assert [c["class_id"] for c in pv1.result["active_phoneme_classes"]] == [
        "FRONT_V",
        "STOP_CODA",
        "TEMP_CLASS",
    ]
    assert pv1.result["phoneme_class_warnings"]
    assert "q" in pv1.result["phoneme_class_warnings"][0]

    # 4. Incremental patch across base_hypothesis_id: drop TEMP_CLASS, upsert STOP_CODA without 'q'.
    bad_drop_id = _exec(
        ctx,
        "test_proto_assembly",
        "m-bad-drop-id",
        base_hypothesis_id=pv1.result["hypothesis_id"],
        drop_phoneme_class_ids=["NONEXISTENT"],
    )
    assert not bad_drop_id.ok
    assert bad_drop_id.error.code == "invalid-phoneme-class"

    pv2 = _exec(
        ctx,
        "test_proto_assembly",
        "m-pv2",
        detail="full",
        base_hypothesis_id=pv1.result["hypothesis_id"],
        drop_phoneme_class_ids=["TEMP_CLASS"],
        drop_pattern_ids=[tone_pat.set_id],
        phoneme_classes=[
            {
                "class_id": "STOP_CODA",
                "features": ["consonantal", "stop", "coda"],
                "members": ["p", "t", "k", "ʔ"],
            }
        ],
        shared_claims=[
            {
                "pattern_id": tone_pat.set_id,
                "member_set_ids": list(tone_pat.member_set_ids),
                "proto_segment": "⁵⁵",
                "confidence": 0.9,
                "conditioning": "$STOP_CODA _",
                "rationale": "checked tone *⁵⁵ after coda stop",
                "directionality_rationale": "checked tone lowering in B",
            }
        ],
    )
    assert pv2.ok and pv2.result["commit_ready"], pv2.error
    assert [c["class_id"] for c in pv2.result["active_phoneme_classes"]] == [
        "FRONT_V",
        "STOP_CODA",
    ]
    assert pv2.result.get("phoneme_class_warnings") is None

    # 5. $STOP_CODA works in test_sound_law and test_rule_cascade once defined in model mode.
    law = _exec(
        ctx,
        "test_sound_law",
        "m-law",
        dsl="⁵⁵ > ⁴ / $STOP_CODA _",
        source_child_ids=["B"],
    )
    assert law.ok, law.error
    assert law.result["report"]["rule"]["environment"]["left"]["slots"] == [["k", "p", "t", "ʔ"]]

    cascade = _exec(
        ctx,
        "test_rule_cascade",
        "m-cascade",
        rules=[{"dsl": "⁵⁵ > ⁴ / $STOP_CODA _", "source_child_ids": ["B"]}],
    )
    assert cascade.ok, cascade.error

    # 6. Commit persists phoneme_classes on CommittedProtoInventory with canonical desugared conditioning.
    commit = _exec(
        ctx,
        "commit_reconstruction",
        "m-commit",
        node_id=ctx.node_id,
        hypothesis_id=pv2.result["hypothesis_id"],
        anomalies=[],
        summary="reconstructed checked tone with model phoneme classes",
    )
    assert commit.ok, commit.error
    committed = ctx.commit
    assert isinstance(committed, CommittedProtoInventory)
    assert [c.class_id for c in committed.phoneme_classes] == ["FRONT_V", "STOP_CODA"]
    assert committed.phoneme_classes[0].features == ("+syllabic", "+front")
    assert committed.phoneme_classes[1].members == ("k", "p", "t", "ʔ")
    tone_claim = next(c for c in committed.approved_shared_claims if c.pattern_id == tone_pat.set_id)
    assert tone_claim.conditioning == "{k, p, t, ʔ} _"


def test_mode_file_scoping_readonly_injection_and_locked_overwrites() -> None:
    file_spec = PhonemeClassFileSpec(
        family_id="test_family",
        classes=(
            PhonemeClassDefinition(
                class_id="STOP_CODA",
                features=("consonantal", "stop", "coda"),
                members=("p", "t", "k", "ʔ"),
            ),
            PhonemeClassDefinition(
                class_id="NODE_P_VOWELS",
                features=("+front",),
                members=("i", "e"),
                scope_node_ids=("P",),
            ),
            PhonemeClassDefinition(
                class_id="OTHER_NODE_ONLY",
                members=("a",),
                scope_node_ids=("OTHER_NODE",),
            ),
        ),
    )
    ctx_file = _stop_coda_context(phoneme_class_mode="file", file_spec=file_spec)
    ctx_off = _stop_coda_context(phoneme_class_mode="off")

    # 1. summarize_correspondences injects active_phoneme_classes on offset=0 in file mode only,
    # excluding out-of-scope OTHER_NODE_ONLY.
    sc0 = _exec(
        ctx_file,
        "summarize_correspondences",
        "sc-0",
        reading="recurrence",
        offset=0,
        limit=20,
    )
    assert sc0.ok, sc0.error
    assert [c["class_id"] for c in sc0.result["active_phoneme_classes"]] == [
        "NODE_P_VOWELS",
        "STOP_CODA",
    ]
    sc_offset = _exec(
        ctx_file,
        "summarize_correspondences",
        "sc-1",
        reading="recurrence",
        offset=1,
        limit=20,
    )
    assert sc_offset.ok and sc_offset.result.get("active_phoneme_classes") is None

    sc_off = _exec(
        ctx_off,
        "summarize_correspondences",
        "sc-off",
        reading="recurrence",
        offset=0,
        limit=20,
    )
    assert sc_off.ok and sc_off.result.get("active_phoneme_classes") is None

    # 2. NodePromptPayload carries phoneme_classes in file mode and omits them otherwise.
    payload_file = NodePromptPayload(
        node_id="P",
        active_children=(
            NodeLexiconSummary(node_id="A", name="A", form_count=6, concept_count=6),
            NodeLexiconSummary(node_id="B", name="B", form_count=6, concept_count=6),
        ),
        phoneme_classes=ctx_file.active_phoneme_class_registry().definitions,
    )
    assert [c["class_id"] for c in json.loads(payload_file.model_dump_json())["phoneme_classes"]] == [
        "NODE_P_VOWELS",
        "STOP_CODA",
    ]
    payload_default = NodePromptPayload(
        node_id="P",
        active_children=payload_file.active_children,
    )
    assert "phoneme_classes" not in json.loads(payload_default.model_dump_json())

    # 3. Immediate $CLASS_ID use in test_proto_assembly & test_sound_law without model redefinition.
    inv, _ = node_inventory(ctx_file, segmentation_overlay_id=None, alignment_overlay_id=None)
    tone_pat = next(p for p in inv.recurrence_patterns if p.segments == ("⁵⁵", "⁴"))
    pv_file = _exec(
        ctx_file,
        "test_proto_assembly",
        "f-pv",
        shared_claims=_base_shared_claims(ctx_file)
        + [
            {
                "pattern_id": tone_pat.set_id,
                "member_set_ids": list(tone_pat.member_set_ids),
                "proto_segment": "⁵⁵",
                "confidence": 0.9,
                "conditioning": "$STOP_CODA _",
                "rationale": "file class tone",
                "directionality_rationale": "checked tone lowering in B",
            }
        ],
        residue_policy="drop",
    )
    assert pv_file.ok and pv_file.result["commit_ready"], pv_file.error

    law_file = _exec(
        ctx_file,
        "test_sound_law",
        "f-law",
        dsl="⁵⁵ > ⁴ / $STOP_CODA _",
        source_child_ids=["B"],
    )
    assert law_file.ok, law_file.error

    # Out-of-scope class is rejected as invalid-phoneme-class.
    bad_scope = _exec(
        ctx_file,
        "test_sound_law",
        "f-bad-scope",
        dsl="⁵⁵ > ⁴ / $OTHER_NODE_ONLY _",
        source_child_ids=["B"],
    )
    assert not bad_scope.ok
    assert bad_scope.error.code == "invalid-phoneme-class"

    # 4. Model attempts to overwrite or drop classes in file mode -> phoneme-class-locked.
    locked_overwrite = _exec(
        ctx_file,
        "test_proto_assembly",
        "f-locked",
        phoneme_classes=[{"class_id": "STOP_CODA", "members": ["p", "t"]}],
        shared_claims=_base_shared_claims(ctx_file),
        residue_policy="drop",
    )
    assert not locked_overwrite.ok
    assert locked_overwrite.error.code == "phoneme-class-locked"

    locked_drop = _exec(
        ctx_file,
        "test_proto_assembly",
        "f-locked-drop",
        base_hypothesis_id=pv_file.result["hypothesis_id"],
        drop_phoneme_class_ids=["STOP_CODA"],
    )
    assert not locked_drop.ok
    assert locked_drop.error.code == "phoneme-class-locked"


# ---------------------------------------------------------------------------
# 3. CLI `--resume` Integrity, `PhonemeClassReviewHook`, & Gemini Wire Schemas
# ---------------------------------------------------------------------------


def test_cli_phoneme_class_digests_resume_tampering_and_strict_v1_invariance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    classes_path = tmp_path / "classes.json"
    classes_path.write_text(
        json.dumps(
            {
                "schema_version": "phoneme-classes-v1",
                "classes": [{"class_id": "STOP_CODA", "members": ["p", "t", "k", "ʔ"]}],
            }
        ),
        encoding="utf-8",
    )

    # Validation errors on mismatched --phoneme-class-mode / --phoneme-classes-file.
    with pytest.raises(ValueError, match="--phoneme-classes-file PATH is required"):
        cli._parse_phoneme_class_config(
            SimpleNamespace(phoneme_class_mode="file", phoneme_classes_file=None)
        )
    with pytest.raises(ValueError, match="only valid with --phoneme-class-mode=file"):
        cli._parse_phoneme_class_config(
            SimpleNamespace(phoneme_class_mode="model", phoneme_classes_file=str(classes_path))
        )

    # strict-v1 stays invariant and ignores phoneme class flags.
    strict_args_off = SimpleNamespace(
        inventory_protocol="stored-hypothesis",
        anchors=None,
        agent_instructions=None,
        phoneme_class_mode="off",
        phoneme_classes_file=None,
    )
    strict_args_model = SimpleNamespace(
        inventory_protocol="stored-hypothesis",
        anchors=None,
        agent_instructions=None,
        phoneme_class_mode="model",
        phoneme_classes_file=None,
    )
    d_strict_off = cli._behavioural_input_digests(strict_args_off, compatibility_policy="strict-v1")
    d_strict_model = cli._behavioural_input_digests(strict_args_model, compatibility_policy="strict-v1")
    assert "the phoneme class configuration" not in d_strict_off
    assert d_strict_off == d_strict_model

    # Operational policy: off uses ABSENT_COMPONENT_DIGEST; model and file produce distinct digests;
    # editing file content alters the digest.
    d_op_off = cli._behavioural_input_digests(strict_args_off, compatibility_policy="operational-retry-v1")
    d_op_model = cli._behavioural_input_digests(strict_args_model, compatibility_policy="operational-retry-v1")
    args_file = SimpleNamespace(
        inventory_protocol="stored-hypothesis",
        anchors=None,
        agent_instructions=None,
        phoneme_class_mode="file",
        phoneme_classes_file=str(classes_path),
    )
    d_op_file_v1 = cli._behavioural_input_digests(args_file, compatibility_policy="operational-retry-v1")
    assert d_op_off["the phoneme class configuration"] == cli.ABSENT_COMPONENT_DIGEST
    assert d_op_model["the phoneme class configuration"] != cli.ABSENT_COMPONENT_DIGEST
    assert d_op_file_v1["the phoneme class configuration"] != d_op_model["the phoneme class configuration"]

    classes_path.write_text(
        json.dumps(
            {
                "schema_version": "phoneme-classes-v1",
                "classes": [{"class_id": "STOP_CODA", "members": ["p", "t", "k"]}],
            }
        ),
        encoding="utf-8",
    )
    d_op_file_v2 = cli._behavioural_input_digests(args_file, compatibility_policy="operational-retry-v1")
    assert d_op_file_v2["the phoneme class configuration"] != d_op_file_v1["the phoneme class configuration"]

    # End-to-end CLI `infer --resume` catches mode tampering and file content tampering.
    _half_finished_checkpoint(tmp_path, monkeypatch)
    with pytest.raises(SystemExit) as caught_mode:
        _infer(tmp_path, monkeypatch, "--resume", "--phoneme-class-mode", "model")
    assert caught_mode.value.code == 2
    assert "the phoneme class configuration" in capsys.readouterr().err

    # Fresh checkpoint in file mode -> tamper file content -> --resume refuses.
    file_dir = tmp_path / "file_resume"
    file_dir.mkdir()
    file_classes = file_dir / "classes.json"
    file_classes.write_text(
        json.dumps(
            {
                "schema_version": "phoneme-classes-v1",
                "classes": [{"class_id": "STOP_CODA", "members": ["p", "t", "k", "ʔ"]}],
            }
        ),
        encoding="utf-8",
    )
    from tests.workbench.test_resume_integrity import (
        InterruptedFirstPassProvider,
        _prepare,
    )

    _prepare(file_dir)
    with pytest.raises(SystemExit):
        _infer(
            file_dir,
            monkeypatch,
            "--run-id",
            "run-file-tamper",
            "--fail-fast",
            "--phoneme-class-mode",
            "file",
            "--phoneme-classes-file",
            str(file_classes),
            provider=InterruptedFirstPassProvider(),
        )
    file_classes.write_text(
        json.dumps(
            {
                "schema_version": "phoneme-classes-v1",
                "classes": [{"class_id": "STOP_CODA", "members": ["p", "t", "k"]}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(SystemExit) as caught_file:
        _infer(
            file_dir,
            monkeypatch,
            "--resume",
            "--phoneme-class-mode",
            "file",
            "--phoneme-classes-file",
            str(file_classes),
        )
    assert caught_file.value.code == 2
    assert "the phoneme class configuration" in capsys.readouterr().err


def test_phoneme_class_review_hook_and_proposed_artifact_seam(tmp_path: Path) -> None:
    captured_calls: list[tuple[str, Path | None, tuple[str, ...]]] = []

    class RecordingReviewHook:
        def review_proposed_classes(
            self,
            *,
            node_id: str,
            proposed: PhonemeClassFileSpec,
            artifact_path: Path | None = None,
        ) -> PhonemeClassFileSpec:
            captured_calls.append(
                (node_id, artifact_path, tuple(c.class_id for c in proposed.classes))
            )
            # Annotate approved class with a reviewer note and return updated spec.
            updated = tuple(
                c.model_copy(update={"description": "Approved by human linguist"})
                for c in proposed.classes
            )
            return PhonemeClassFileSpec(classes=updated)

    hook = RecordingReviewHook()
    assert isinstance(hook, PhonemeClassReviewHook)

    # Also exercise NodePromptPayload file-mode injection in orchestrator and serialize helper.
    class ModelClassCommitProvider:
        model = "scripted/model-pclass"

        def __init__(self) -> None:
            self.turns = 0
            self.hypothesis_id: str | None = None

        def complete(
            self,
            messages: Sequence[LLMMessage],
            tools: Sequence[LLMToolDefinition],
            *,
            tool_choice: str = "auto",
            max_tokens_override: int | None = None,
        ) -> LLMMessage:
            assert tools
            node_id = _node_id(messages)
            self.turns += 1
            for message in messages:
                if (
                    message.role is MessageRole.TOOL
                    and message.name == "test_proto_assembly"
                    and message.content
                ):
                    body = json.loads(message.content)
                    if body["ok"]:
                        self.hypothesis_id = body["result"]["hypothesis_id"]
            if self.turns == 1:
                return LLMMessage(
                    role=MessageRole.ASSISTANT,
                    tool_calls=(
                        LLMToolCall(
                            call_id="sc",
                            name="summarize_correspondences",
                            arguments={"reading": "recurrence", "min_support": 1},
                        ),
                    ),
                )
            if self.turns == 2:
                ctx = _stop_coda_context(phoneme_class_mode="model")
                inv, _ = node_inventory(
                    ctx, segmentation_overlay_id=None, alignment_overlay_id=None
                )
                tone_pat = next(
                    p for p in inv.recurrence_patterns if p.segments == ("⁵⁵", "⁴")
                )
                return LLMMessage(
                    role=MessageRole.ASSISTANT,
                    tool_calls=(
                        LLMToolCall(
                            call_id="pv",
                            name="test_proto_assembly",
                            arguments={
                                "phoneme_classes": [
                                    {
                                        "class_id": "STOP_CODA",
                                        "features": ["consonantal", "stop", "coda"],
                                        "members": ["p", "t", "k", "ʔ"],
                                    }
                                ],
                                "shared_claims": _base_shared_claims(ctx)
                                + [
                                    {
                                        "pattern_id": tone_pat.set_id,
                                        "member_set_ids": list(tone_pat.member_set_ids),
                                        "proto_segment": "⁵⁵",
                                        "confidence": 0.9,
                                        "conditioning": "$STOP_CODA _",
                                        "rationale": "tone after stop coda",
                                        "directionality_rationale": "checked tone lowering in B",
                                    }
                                ],
                                "residue_policy": "drop",
                            },
                        ),
                    ),
                )
            return LLMMessage(
                role=MessageRole.ASSISTANT,
                tool_calls=(
                    LLMToolCall(
                        call_id="cm",
                        name="commit_reconstruction",
                        arguments={
                            "node_id": node_id,
                            "hypothesis_id": self.hypothesis_id,
                            "anomalies": [],
                            "summary": "commit with proposed phoneme classes",
                        },
                    ),
                ),
            )

    proposed_dir = tmp_path / "proposed_classes"
    orchestrator = AgentOrchestrator(
        ModelClassCommitProvider(),
        instructions="Commit inventory.",
        registry=default_tool_registry(inventory_protocol="stored-hypothesis"),
        trajectory_sink=JsonlTrajectorySink(tmp_path / "trajectories.jsonl"),
        run_id="run-pclass-hook",
        configuration_sha256="cfg-hook",
    )
    reconstructor = AgenticNodeReconstructor(
        orchestrator,
        fail_fast=True,
        phoneme_class_mode="model",
        phoneme_class_review_hook=hook,
        proposed_phoneme_classes_dir=proposed_dir,
    )
    base_ctx = _stop_coda_context(phoneme_class_mode="model")
    child_beams = tuple(
        make_leaf_beam(lexicon, beam_width=16) for lexicon in base_ctx.child_lexicons
    )
    reconstructor.reconstruct("PROTO_P", child_beams)

    expected_artifact = proposed_dir / "PROTO_P_proposed_phoneme_classes.json"
    assert expected_artifact.exists()
    loaded_proposed = load_phoneme_classes_file(expected_artifact)
    assert [c.class_id for c in loaded_proposed.classes] == ["STOP_CODA"]

    assert len(captured_calls) == 1
    assert captured_calls[0] == ("PROTO_P", expected_artifact, ("STOP_CODA",))

    trajectory_commit = reconstructor.trajectories[-1].committed_reconstruction
    assert isinstance(trajectory_commit, CommittedProtoInventory)
    assert trajectory_commit.phoneme_classes[0].description == "Approved by human linguist"

    # Direct serialize_proposed_phoneme_classes round-trip.
    extra_out = serialize_proposed_phoneme_classes(
        loaded_proposed, tmp_path / "nested" / "copy.json"
    )
    assert load_phoneme_classes_file(extra_out) == loaded_proposed

    # Verify orchestrator injects NodePromptPayload.phoneme_classes in file mode only.
    seen_prompts: list[str] = []

    class PromptInspectProvider:
        model = "scripted/inspect"

        def complete(self, messages, tools, **kwargs):
            seen_prompts.append(messages[1].content or "")
            return LLMMessage(
                role=MessageRole.ASSISTANT,
                tool_calls=(
                    LLMToolCall(
                        call_id="cm-id",
                        name="commit_reconstruction",
                        arguments={
                            "node_id": _node_id(messages),
                            "rules": [],
                            "anomalies": [],
                            "summary": "identity",
                        },
                    ),
                ),
            )

    file_spec = PhonemeClassFileSpec(
        classes=(
            PhonemeClassDefinition(
                class_id="STOP_CODA",
                members=("p", "t", "k", "ʔ"),
                scope_node_ids=("PROTO_P",),
            ),
            PhonemeClassDefinition(
                class_id="IGNORED_NODE",
                members=("a",),
                scope_node_ids=("OTHER_NODE",),
            ),
        )
    )
    file_reconstructor = AgenticNodeReconstructor(
        AgentOrchestrator(
            PromptInspectProvider(),
            instructions="Commit.",
            registry=default_tool_registry(inventory_protocol="stored-hypothesis"),
            trajectory_sink=JsonlTrajectorySink(tmp_path / "file_traj.jsonl"),
            run_id="run-file-prompt",
            configuration_sha256="cfg-file-prompt",
        ),
        fail_fast=True,
        phoneme_class_mode="file",
        phoneme_classes_spec=file_spec,
    )
    file_reconstructor.reconstruct("PROTO_P", child_beams)
    assert len(seen_prompts) == 1
    assert '"STOP_CODA"' in seen_prompts[0]
    assert '"IGNORED_NODE"' not in seen_prompts[0]


def test_gemini_wire_schemas_updated_tools_zero_blowups_untyped_or_missing_descriptions() -> None:
    gemini = VertexGeminiConfig()
    checked_tools = (
        "test_proto_assembly",
        "commit_reconstruction",
        "test_sound_law",
        "test_rule_cascade",
        "summarize_correspondences",
    )

    def check_raw_descriptions(schema: Any, path: str = "") -> list[str]:
        missing: list[str] = []
        if isinstance(schema, dict):
            props = schema.get("properties")
            if isinstance(props, dict):
                for prop_name, prop_schema in props.items():
                    prop_path = f"{path}.{prop_name}" if path else prop_name
                    if isinstance(prop_schema, dict) and not prop_schema.get("description"):
                        missing.append(prop_path)
                    missing.extend(check_raw_descriptions(prop_schema, prop_path))
            if "items" in schema:
                missing.extend(check_raw_descriptions(schema["items"], f"{path}[]"))
            for def_name, def_schema in (schema.get("$defs") or {}).items():
                missing.extend(check_raw_descriptions(def_schema, f"{path}.$defs.{def_name}"))
        return missing

    rejected_keys = {"$ref", "$defs", "additionalProperties", "exclusiveMinimum"}

    for protocol in ("stored-hypothesis", "full-payload"):
        defs = {
            d.name: d.model_dump(mode="json")
            for d in default_tool_registry(inventory_protocol=protocol).definitions()
        }
        for tool_name in checked_tools:
            tool_def = defs[tool_name]
            missing_desc = check_raw_descriptions(
                tool_def["parameters"], path=f"{protocol}/{tool_name}"
            )
            assert not missing_desc, f"{protocol}/{tool_name} missing descriptions: {missing_desc}"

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
            violations = _walk_gemini_schema(decl["parameters"], path=f"{protocol}/{tool_name}")
            assert not violations, f"{protocol}/{tool_name}: {violations}"
            assert set(tool_def["parameters"].get("properties", {})) == set(
                (decl.get("parameters") or {}).get("properties", {})
            )
            seen_keys: set[str] = set()

            def _collect_keys(obj: object) -> None:
                if isinstance(obj, dict):
                    seen_keys.update(map(str, obj))
                    for val in obj.values():
                        _collect_keys(val)
                elif isinstance(obj, list):
                    for val in obj:
                        _collect_keys(val)

            _collect_keys(decl)
            assert not (seen_keys & rejected_keys), (
                f"{protocol}/{tool_name} leaked OpenAPI-rejected keys: {seen_keys & rejected_keys}"
            )
