"""Stage 1 Wave 1A schema audit tests (1A #1, #5, #7, #11, #15, #17)."""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path

import pytest
from pydantic import ValidationError

from cognate_reconstruction.schemas.alignment import (
    CorrespondenceInventory,
    CorrespondenceSet,
)
from cognate_reconstruction.schemas.inventory import (
    CommitProtoInventoryArgs,
    CommittedProtoInventory,
    CorrespondenceCommitment,
    ProtoInventorySpec,
    ResidueDisposition,
    ResiduePolicy,
    SharedCorrespondenceClaim,
    tolerant_legacy_deserialization,
    validate_live_proto_segment,
)
from cognate_reconstruction.schemas.lexicon import LexicalForm
from cognate_reconstruction.schemas.phoneme_classes import (
    PhonemeClassDefinition,
    PhonemeClassRegistry,
    load_phoneme_classes_file,
)
from cognate_reconstruction.schemas.rules import (
    ContextExpression,
    ParsedSoundRule,
    RuleEnvironment,
    SegmentExpression,
)
from cognate_reconstruction.traversal.checkpoint import FamilyCheckpoint


def _find_banked_checkpoint(*relative_paths: str) -> Path | None:
    """Locate a read-only banked run checkpoint from either this worktree or the main repo."""
    repo_root = Path(__file__).resolve().parents[2]
    roots = [repo_root]
    # Also check the primary checkout when running inside a git worktree.
    git_file = repo_root / ".git"
    if git_file.is_file():
        text = git_file.read_text(encoding="utf-8").strip()
        if text.startswith("gitdir:"):
            gitdir = Path(text.removeprefix("gitdir:").strip())
            if not gitdir.is_absolute():
                gitdir = (repo_root / gitdir).resolve()
            # <main_repo>/.git/worktrees/<name> -> <main_repo>
            if gitdir.parent.name == "worktrees" and gitdir.parent.parent.name == ".git":
                roots.append(gitdir.parent.parent.parent)
    for root in roots:
        for relative_path in relative_paths:
            candidate = root / relative_path
            if candidate.is_file():
                return candidate
    return None


# ---------------------------------------------------------------------------
# 1A #1 & #5: proto_segment gap normalization, boundary ban, & legacy tolerance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("spelling", ("null", " null ", "None", "Ø", "∅", " Ø "))
def test_live_proto_segment_normalizes_gap_spellings_to_none(spelling: str) -> None:
    commitment = CorrespondenceCommitment(
        set_id="csu-gap",
        reflexes=("h", None),
        proto_segment=spelling,
        support=3,
        confidence=0.9,
    )
    assert commitment.proto_segment is None

    shared = SharedCorrespondenceClaim(
        pattern_id="csp-gap",
        proto_segment=spelling,
        confidence=0.9,
        rationale="epenthesis in one child",
    )
    assert shared.proto_segment is None

    disposition = ResidueDisposition(
        concept_id="c1",
        column_index=0,
        proto_segment=spelling,
        explanation="drop innovative segment",
    )
    assert disposition.proto_segment is None

    from_json = CorrespondenceCommitment.model_validate_json(
        json.dumps(
            {
                "set_id": "csu-gap",
                "reflexes": ["h", None],
                "proto_segment": spelling,
                "support": 3,
                "confidence": 0.9,
            }
        )
    )
    assert from_json.proto_segment is None


def test_live_proto_segment_preserves_lowercase_slashed_o_and_strips_whitespace() -> None:
    commitment = CorrespondenceCommitment(
        set_id="csu-vowel",
        reflexes=("ø", "o"),
        proto_segment=" ø ",
        support=2,
        confidence=0.85,
    )
    assert commitment.proto_segment == "ø"


@pytest.mark.parametrize("blank", ("", "   ", "\t\n"))
def test_live_proto_segment_rejects_empty_or_whitespace_strings(blank: str) -> None:
    with pytest.raises(ValidationError, match="proto_segment cannot be empty; use null for deletion"):
        CorrespondenceCommitment(
            set_id="csu-empty",
            reflexes=("a", None),
            proto_segment=blank,
            support=1,
            confidence=0.9,
        )
    with pytest.raises(ValidationError, match="proto_segment cannot be empty; use null for deletion"):
        SharedCorrespondenceClaim(
            pattern_id="csp-empty",
            proto_segment=blank,
            confidence=0.9,
            rationale="blank test",
        )
    with pytest.raises(ValidationError, match="proto_segment cannot be empty; use null for deletion"):
        ResidueDisposition(
            concept_id="c1",
            column_index=0,
            proto_segment=blank,
            explanation="blank test",
        )


@pytest.mark.parametrize("boundary", ("+", "-", " + ", " - "))
def test_live_proto_segment_forbids_morpheme_boundary_tokens(boundary: str) -> None:
    pattern = r"morpheme boundary tokens '\+' and '-' are structural separators"
    with pytest.raises(ValidationError, match=pattern):
        CorrespondenceCommitment(
            set_id="csu-bnd",
            reflexes=("+", None),
            proto_segment=boundary,
            support=4,
            confidence=0.9,
        )
    with pytest.raises(ValidationError, match=pattern):
        SharedCorrespondenceClaim(
            pattern_id="csp-bnd",
            proto_segment=boundary,
            confidence=0.9,
            rationale="boundary commitment attempt",
        )
    with pytest.raises(ValidationError, match=pattern):
        ResidueDisposition(
            concept_id="c1",
            column_index=0,
            proto_segment=boundary,
            explanation="boundary disposition attempt",
        )
    with pytest.raises(ValidationError, match=pattern):
        CorrespondenceCommitment.model_validate_json(
            json.dumps(
                {
                    "set_id": "csu-bnd",
                    "reflexes": ["+", "+"],
                    "proto_segment": boundary,
                    "support": 4,
                    "confidence": 0.9,
                }
            )
        )

    # Boundary reflexes remain valid when proto_segment is None (deletion/drop) or a phoneme.
    dropped = CorrespondenceCommitment(
        set_id="csu-bnd-drop",
        reflexes=("+", None),
        proto_segment=None,
        support=4,
        confidence=0.9,
    )
    assert dropped.reflexes == ("+", None)
    assert dropped.proto_segment is None


def test_validate_live_proto_segment_direct_helper() -> None:
    assert validate_live_proto_segment(None, None) is None
    assert validate_live_proto_segment("null", None) is None
    assert validate_live_proto_segment("Ø", None) is None
    assert validate_live_proto_segment("∅", None) is None
    assert validate_live_proto_segment(" p ", None) == "p"
    with pytest.raises(ValueError, match="proto_segment cannot be empty"):
        validate_live_proto_segment("   ", None)
    with pytest.raises(ValueError, match="morpheme boundary tokens"):
        validate_live_proto_segment("+", None)
    with tolerant_legacy_deserialization():
        assert validate_live_proto_segment("null", None) == "null"
        assert validate_live_proto_segment("+", None) == "+"


def test_legacy_tolerant_context_and_context_manager_preserve_historical_values() -> None:
    raw_null = {
        "set_id": "csu-legacy-null",
        "reflexes": ["h", None],
        "proto_segment": "null",
        "support": 2,
        "confidence": 0.8,
    }
    raw_plus = {
        "set_id": "csu-legacy-plus",
        "reflexes": ["+", None],
        "proto_segment": "+",
        "support": 5,
        "confidence": 0.9,
    }

    # 1. Explicit Pydantic validation context={"legacy_tolerant": True}
    c_null = CorrespondenceCommitment.model_validate(
        raw_null, context={"legacy_tolerant": True}
    )
    c_plus = CorrespondenceCommitment.model_validate_json(
        json.dumps(raw_plus), context={"legacy_tolerant": True}
    )
    assert c_null.proto_segment == "null"
    assert c_plus.proto_segment == "+"

    # 2. ContextVar context manager tolerant_legacy_deserialization()
    with tolerant_legacy_deserialization():
        c_null_cm = CorrespondenceCommitment.model_validate(raw_null)
        c_plus_cm = CorrespondenceCommitment.model_validate_json(json.dumps(raw_plus))
        shared_plus = SharedCorrespondenceClaim(
            pattern_id="csp-legacy",
            proto_segment="+",
            confidence=0.9,
            rationale="legacy B09 shared claim",
        )
    assert c_null_cm.proto_segment == "null"
    assert c_plus_cm.proto_segment == "+"
    assert shared_plus.proto_segment == "+"

    # Context manager resets cleanly (including after exceptions).
    with pytest.raises(RuntimeError):
        with tolerant_legacy_deserialization():
            raise RuntimeError("boom")
    with pytest.raises(ValidationError, match="morpheme boundary tokens"):
        CorrespondenceCommitment.model_validate(raw_plus)

    # 3. CommittedProtoInventory forwards legacy_tolerant into approved_shared_claims.
    legacy_committed_payload = {
        "evidence_contract_version": "units-v2",
        "evidence_revision": "rev-legacy",
        "approved_shared_claims": [
            {
                "pattern_id": "csp-legacy",
                "member_set_ids": ["csu-legacy-plus"],
                "proto_segment": "+",
                "confidence": 0.9,
                "rationale": "legacy shared claim",
            }
        ],
        "request": {
            "node_id": "P",
            "child_node_ids": ["A", "B"],
            "commitments": [
                {
                    "set_id": "csu-legacy-plus",
                    "reflexes": ["+", None],
                    "proto_segment": "+",
                    "support": 5,
                    "confidence": 0.9,
                    "rationale": "legacy shared claim",
                }
            ],
            "residue_policy": "drop",
            "summary": "legacy commit",
        },
        "proto_phonemes": ["+"],
    }
    committed_ctx = CommittedProtoInventory.model_validate_json(
        json.dumps(legacy_committed_payload),
        context={"legacy_tolerant": True},
    )
    assert committed_ctx.request.commitments[0].proto_segment == "+"
    assert committed_ctx.approved_shared_claims[0].proto_segment == "+"

    with tolerant_legacy_deserialization():
        committed_cm = CommittedProtoInventory.model_validate_json(
            json.dumps(legacy_committed_payload)
        )
    assert committed_cm.request.commitments[0].proto_segment == "+"
    assert committed_cm.approved_shared_claims[0].proto_segment == "+"


def test_banked_b09_polynesian_checkpoint_loads_with_legacy_tolerant() -> None:
    checkpoint_path = _find_banked_checkpoint(
        "runs/experiments/b09-polynesian-gemini-benchmark/checkpoint.json",
        "runs/experiments/b09-polynesian-gemini-benchmark/runs/polynesian-gemini/checkpoint.json",
    )
    if checkpoint_path is None:
        pytest.skip("banked B09 Polynesian checkpoint not available in this checkout")

    raw_text = checkpoint_path.read_text(encoding="utf-8")

    # Loads cleanly with explicit context={"legacy_tolerant": True}
    cp_ctx = FamilyCheckpoint.model_validate_json(
        raw_text, context={"legacy_tolerant": True}
    )
    nuclear = cp_ctx.steps_by_node["nuclear_polynesian"]
    assert any(
        "null" in cand.segments
        for dist in nuclear.output_beam.distributions
        for cand in dist.candidates
    )

    # Loads identically with tolerant_legacy_deserialization()
    with tolerant_legacy_deserialization():
        cp_cm = FamilyCheckpoint.model_validate_json(raw_text)
    assert cp_cm == cp_ctx

    # Also verify the sibling trajectory's CommittedProtoInventory preserves legacy "null".
    traj_path = checkpoint_path.with_name("trajectories.jsonl")
    if traj_path.is_file():
        nuclear_committed = None
        for line in traj_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("node_id") == "nuclear_polynesian" and record.get("committed_inventory"):
                nuclear_committed = record["committed_inventory"]
                break
        if nuclear_committed is not None:
            inv_ctx = CommittedProtoInventory.model_validate_json(
                json.dumps(nuclear_committed), context={"legacy_tolerant": True}
            )
            assert any(c.proto_segment == "null" for c in inv_ctx.request.commitments)
            with tolerant_legacy_deserialization():
                inv_cm = CommittedProtoInventory.model_validate_json(
                    json.dumps(nuclear_committed)
                )
            assert inv_cm == inv_ctx


def test_banked_b09_burmish_checkpoint_loads_with_legacy_tolerant() -> None:
    checkpoint_path = _find_banked_checkpoint(
        "runs/experiments/b09-burmish-gemini-benchmark/checkpoint.json",
        "runs/experiments/b09-burmish-gemini-benchmark/runs/burmish-gemini/checkpoint.json",
    )
    if checkpoint_path is None:
        pytest.skip("banked B09 Burmish checkpoint not available in this checkout")

    raw_text = checkpoint_path.read_text(encoding="utf-8")
    cp_ctx = FamilyCheckpoint.model_validate_json(
        raw_text, context={"legacy_tolerant": True}
    )
    maruic = cp_ctx.steps_by_node["maruic"]
    assert any(
        "+" in cand.segments
        for dist in maruic.output_beam.distributions
        for cand in dist.candidates
    )

    # Verify sibling trajectory's CommittedProtoInventory loads with legacy_tolerant
    # and fails live validation without it due to historical proto_segment="+".
    traj_path = checkpoint_path.with_name("trajectories.jsonl")
    if traj_path.is_file():
        maruic_committed = None
        for line in traj_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("node_id") == "maruic" and record.get("committed_inventory"):
                maruic_committed = record["committed_inventory"]
                break
        if maruic_committed is not None:
            raw_inv = json.dumps(maruic_committed)
            inv_ctx = CommittedProtoInventory.model_validate_json(
                raw_inv, context={"legacy_tolerant": True}
            )
            assert any(c.proto_segment == "+" for c in inv_ctx.request.commitments)
            with pytest.raises(ValidationError, match="morpheme boundary tokens"):
                CommittedProtoInventory.model_validate_json(raw_inv)


# ---------------------------------------------------------------------------
# 1A #7: CorrespondenceCommitment._deferred_conditioning round-trip serialization
# ---------------------------------------------------------------------------


def test_deferred_class_conditioning_survives_dict_and_json_roundtrip() -> None:
    commitment = CorrespondenceCommitment(
        set_id="csu-tone",
        reflexes=("⁵⁵", "⁴"),
        proto_segment="⁵⁵",
        support=4,
        confidence=0.9,
        conditioning="$STOP_CODA _",
        merges_with_set_id="csu-tone-elsewhere",
    )
    assert commitment.conditioning is None
    assert commitment._deferred_conditioning == "$STOP_CODA _"

    dumped_dict = commitment.model_dump()
    assert dumped_dict["conditioning"] == "$STOP_CODA _"

    dumped_json_dict = commitment.model_dump(mode="json")
    assert dumped_json_dict["conditioning"] == "$STOP_CODA _"

    dumped_exclude_none = commitment.model_dump(exclude_none=True)
    assert dumped_exclude_none["conditioning"] == "$STOP_CODA _"

    dumped_excluded = commitment.model_dump(exclude={"conditioning"})
    assert "conditioning" not in dumped_excluded

    reloaded_dict = CorrespondenceCommitment.model_validate(dumped_dict)
    assert reloaded_dict.conditioning is None
    assert reloaded_dict._deferred_conditioning == "$STOP_CODA _"

    reloaded_json = CorrespondenceCommitment.model_validate_json(
        commitment.model_dump_json()
    )
    assert reloaded_json.conditioning is None
    assert reloaded_json._deferred_conditioning == "$STOP_CODA _"

    # Re-validating an existing instance preserves _deferred_conditioning too.
    revalidated_instance = CorrespondenceCommitment.model_validate(commitment)
    assert revalidated_instance._deferred_conditioning == "$STOP_CODA _"

    # Nested inside ProtoInventorySpec JSON round-trip.
    spec = ProtoInventorySpec(
        child_node_ids=("A", "B"),
        commitments=(commitment,),
        residue_policy=ResiduePolicy.DROP,
    )
    reloaded_spec = ProtoInventorySpec.model_validate_json(spec.model_dump_json())
    assert reloaded_spec.commitments[0].conditioning is None
    assert reloaded_spec.commitments[0]._deferred_conditioning == "$STOP_CODA _"

    # Normal RuleEnvironment and None conditioning remain unchanged.
    normal = CorrespondenceCommitment(
        set_id="csu-normal",
        reflexes=("t", "s"),
        proto_segment="t",
        support=3,
        confidence=0.9,
        conditioning="_ {i, e}",
    )
    assert normal._deferred_conditioning is None
    assert isinstance(normal.conditioning, RuleEnvironment)
    normal_reloaded = CorrespondenceCommitment.model_validate_json(
        normal.model_dump_json()
    )
    assert normal_reloaded == normal
    assert normal_reloaded.conditioning is not None
    assert normal_reloaded.conditioning.to_dsl() == "_ {e, i}"

    unconditioned = CorrespondenceCommitment(
        set_id="csu-uncond",
        reflexes=("p", "p"),
        proto_segment="p",
        support=3,
        confidence=0.9,
    )
    assert unconditioned.model_dump(mode="json")["conditioning"] is None


# ---------------------------------------------------------------------------
# 1A #15: LexicalForm.segments Unicode NFC normalization
# ---------------------------------------------------------------------------


def test_lexical_form_segments_enforce_unicode_nfc() -> None:
    nfd_a_breve = "a\u0306"
    nfc_a_breve = unicodedata.normalize("NFC", nfd_a_breve)
    assert nfd_a_breve != nfc_a_breve

    form_nfd = LexicalForm(
        form_id="f-nfd",
        variety_id="lang-a",
        concept_id="c1",
        segments=(nfd_a_breve, "e\u0301", "k"),
    )
    form_nfc = LexicalForm(
        form_id="f-nfc",
        variety_id="lang-a",
        concept_id="c1",
        segments=(nfc_a_breve, "\u00e9", "k"),
    )
    assert form_nfd.segments == form_nfc.segments
    assert all(unicodedata.is_normalized("NFC", seg) for seg in form_nfd.segments)

    from_json = LexicalForm.model_validate_json(
        json.dumps(
            {
                "form_id": "f-json",
                "variety_id": "lang-a",
                "concept_id": "c1",
                "segments": [nfd_a_breve, "o\u0304"],
            }
        )
    )
    assert from_json.segments == (nfc_a_breve, "\u014d")


# ---------------------------------------------------------------------------
# 1A #17: CorrespondenceInventory.recurrence_patterns width validation
# ---------------------------------------------------------------------------


def test_correspondence_inventory_validates_recurrence_pattern_widths() -> None:
    valid_set = CorrespondenceSet(
        set_id="csu-1",
        segments=("p", "p", "f"),
        support=2,
        concept_count=2,
    )
    valid_pat = CorrespondenceSet(
        set_id="csp-1",
        segments=("p", "p", "f"),
        support=2,
        concept_count=2,
    )
    inv = CorrespondenceInventory(
        node_ids=("A", "B", "C"),
        alignment_count=2,
        sets=(valid_set,),
        recurrence_patterns=(valid_pat,),
    )
    assert len(inv.recurrence_patterns) == 1

    bad_short = CorrespondenceSet(
        set_id="csp-short",
        segments=("p", "p"),
        support=2,
        concept_count=2,
    )
    with pytest.raises(
        ValidationError, match="every recurrence pattern must have one segment per node"
    ):
        CorrespondenceInventory(
            node_ids=("A", "B", "C"),
            alignment_count=2,
            sets=(valid_set,),
            recurrence_patterns=(bad_short,),
        )

    bad_long = CorrespondenceSet(
        set_id="csp-long",
        segments=("p", "p", "f", "b"),
        support=2,
        concept_count=2,
    )
    with pytest.raises(
        ValidationError, match="every recurrence pattern must have one segment per node"
    ):
        CorrespondenceInventory(
            node_ids=("A", "B", "C"),
            alignment_count=2,
            recurrence_patterns=(bad_long,),
        )


# ---------------------------------------------------------------------------
# 1A #11: YAML 1.1 safety & PhonemeClassRegistry conflict rejection
# ---------------------------------------------------------------------------


def test_load_phoneme_classes_file_avoids_yaml_11_bool_date_and_number_coercion(
    tmp_path: Path,
) -> None:
    yaml = pytest.importorskip("yaml")
    yaml_text = """\
schema_version: phoneme-classes-v1
family_id: 2026-11-27
classes:
  - class_id: YAML_EDGE_TOKENS
    features:
      - yes
      - no
      - on
      - off
    members:
      - n
      - y
      - no
      - on
      - off
      - 55
      - 21
    description: null
phonemes:
  - token: no
    classes:
      - EXTRA_TOKENS
    features:
      - 2026-01-15
"""
    path = tmp_path / "edge.yaml"
    path.write_text(yaml_text, encoding="utf-8")

    spec = load_phoneme_classes_file(path)
    assert spec.family_id == "2026-11-27"
    assert len(spec.classes) == 1
    cls_def = spec.classes[0]
    assert cls_def.description is None
    assert cls_def.members == ("21", "55", "n", "no", "off", "on", "y")
    assert cls_def.features == ("yes", "no", "on", "off")
    assert spec.phonemes[0].token == "no"
    assert spec.phonemes[0].features == ("2026-01-15",)

    # Global yaml.safe_load must remain untouched.
    assert yaml.safe_load("true") is True
    assert yaml.safe_load("123") == 123


def test_phoneme_class_registry_rejects_conflicting_overlapping_definitions() -> None:
    global_v = PhonemeClassDefinition(class_id="V", members=("a", "i"))
    node_p_v = PhonemeClassDefinition(
        class_id="V", members=("a", "e"), scope_node_ids=("P",)
    )
    with pytest.raises(ValueError, match="conflicting phoneme class definitions"):
        PhonemeClassRegistry((global_v, node_p_v), node_id="P", child_ids=("A", "B"))

    child_a_c = PhonemeClassDefinition(
        class_id="STOP", members=("p", "t"), scope_node_ids=("A",)
    )
    child_b_c = PhonemeClassDefinition(
        class_id="STOP", members=("k", "ʔ"), scope_node_ids=("B",)
    )
    with pytest.raises(ValueError, match="conflicting phoneme class definitions"):
        PhonemeClassRegistry((child_a_c, child_b_c), node_id="P", child_ids=("A", "B"))

    # Two unscoped conflicting definitions also fail.
    with pytest.raises(ValueError, match="conflicting phoneme class definitions"):
        PhonemeClassRegistry(
            (
                PhonemeClassDefinition(class_id="V", members=("a", "i")),
                PhonemeClassDefinition(class_id="V", members=("e", "o")),
            )
        )

    # Disjoint inactive scope does not conflict.
    child_other_c = PhonemeClassDefinition(
        class_id="STOP", members=("k", "ʔ"), scope_node_ids=("OTHER",)
    )
    reg_disjoint = PhonemeClassRegistry(
        (child_a_c, child_other_c), node_id="P", child_ids=("A", "B")
    )
    assert reg_disjoint.as_parser_map() == {"STOP": ("p", "t")}

    # Identical members across overlapping scopes do not conflict.
    child_b_same = PhonemeClassDefinition(
        class_id="STOP", members=("t", "p"), scope_node_ids=("B",)
    )
    reg_same = PhonemeClassRegistry(
        (child_a_c, child_b_same), node_id="P", child_ids=("A", "B")
    )
    assert reg_same.as_parser_map() == {"STOP": ("p", "t")}


# ---------------------------------------------------------------------------
# 1A #11: SegmentExpression, ContextExpression, & ParsedSoundRule DSL guards
# ---------------------------------------------------------------------------


def test_segment_expression_rejects_stray_dsl_syntax_and_gap_tokens() -> None:
    # Valid literal tokens, boundaries, and empty deletion replacement pass.
    assert SegmentExpression(tokens=()).tokens == ()
    assert SegmentExpression(tokens=("tʃ", "kʷ", "ʔ", "⁵⁵", "ø", "+", "-")).tokens == (
        "tʃ",
        "kʷ",
        "ʔ",
        "⁵⁵",
        "ø",
        "+",
        "-",
    )

    for bad in (
        "#",
        "_",
        "a#b",
        "a_b",
        "a>b",
        "a/b",
        "{p",
        "p}",
        "p,t",
        "!a",
        "$STOP",
        "Ø",
        "∅",
        "a b",
    ):
        with pytest.raises(ValidationError):
            SegmentExpression(tokens=(bad,))


def test_context_expression_rejects_stray_dsl_syntax_and_gap_tokens() -> None:
    valid = ContextExpression(slots=(("p", "t"), ("+",)))
    assert valid.slots == (("p", "t"), ("+",))

    for bad in ("#", "_", "Ø", "∅", "a>b", "{p", "p}", "p,t", "!a", "$V", "a b"):
        with pytest.raises(ValidationError):
            ContextExpression(slots=((bad,),))


def test_parsed_sound_rule_forbids_boundaries_even_with_empty_boundary_set() -> None:
    with pytest.raises(ValidationError, match="morphological boundaries"):
        ParsedSoundRule(
            rule_id="r1",
            source="+ > a",
            target=SegmentExpression(tokens=("+",), morphological_boundary_tokens=frozenset()),
            replacement=SegmentExpression(tokens=("a",)),
            environment=RuleEnvironment(),
        )
    with pytest.raises(ValidationError, match="rules may not insert morphological boundaries"):
        ParsedSoundRule(
            rule_id="r2",
            source="a > -",
            target=SegmentExpression(tokens=("a",)),
            replacement=SegmentExpression(
                tokens=("-",), morphological_boundary_tokens=frozenset()
            ),
            environment=RuleEnvironment(),
        )
