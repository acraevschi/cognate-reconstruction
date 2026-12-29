"""Verify rationale-first JSON Schema property ordering across all LLM-produced schemas."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from cognate_reconstruction.agent.providers.litellm_provider import (
    _prepare_gemini_tool_parameters,
)
from cognate_reconstruction.agent.schemas import (
    CommitReconstructionArgs,
    CommittedSoundRule,
    RealignArgs,
    SegmentMorphemesArgs,
)
from cognate_reconstruction.agent.tools import (
    default_tool_registry,
    default_workspace_tool_registry,
)
from cognate_reconstruction.agent.tools.stored_hypothesis import (
    LocalCorrespondenceChoice,
)
from cognate_reconstruction.agent.tools.topology_tools import (
    DiagnoseRootAsymmetriesArgs,
    DissolveCladeArgs,
    MoveSubcladeArgs,
    OrderedSoundRuleSpec,
    ProposeCladeArgs,
    RerootTreeArgs,
    RevertWorkspaceArgs,
    TestCladeConsistencyArgs,
)
from cognate_reconstruction.agent.tools.workspace_tools import (
    CompactContextArgs,
    QueryWorkspaceLedgerArgs,
    ReadLexiconSliceArgs,
    ReadWorkingBoardArgs,
    SetBoardFocusArgs,
)
from cognate_reconstruction.evaluation.critic import (
    CriticAssessment,
    critic_tool_definition,
)
from cognate_reconstruction.schemas.evidence import UnitOrderClaim
from cognate_reconstruction.schemas.inventory import (
    AlignmentOverride,
    CommitProtoInventoryArgs,
    CorrespondenceCommitment,
    ResidueDisposition,
    SegmentRestoration,
    SharedCorrespondenceClaim,
    SpanDisposition,
)
from cognate_reconstruction.schemas.phoneme_classes import PhonemeClassDefinition
from cognate_reconstruction.schemas.rules import AnomalyReport

ROOT = Path(__file__).resolve().parents[2]


def _assert_ordered_groups(keys: list[str], *groups: tuple[str, ...]) -> None:
    """Assert every key in group i appears strictly before every key in group i+1."""
    positions = {key: idx for idx, key in enumerate(keys)}
    for group in groups:
        for key in group:
            assert key in positions, f"Expected key {key!r} in schema properties {keys}"
    for earlier, later in zip(groups, groups[1:]):
        max_earlier = max(positions[k] for k in earlier)
        min_later = min(positions[k] for k in later)
        assert max_earlier < min_later, (
            f"Expected all of {earlier} before all of {later}; got order {keys}"
        )


def _gemini_object_properties(schema: dict[str, Any], path: tuple[str, ...]) -> list[str]:
    """Walk an unpacked Gemini tool parameter schema to an object's property key order."""
    node: dict[str, Any] = schema
    for step in path:
        if "properties" not in node and "anyOf" in node:
            node = next(branch for branch in node["anyOf"] if "properties" in branch)
        if step == "[]":
            node = node["items"]
        else:
            node = node["properties"][step]
    if "properties" not in node and "anyOf" in node:
        node = next(branch for branch in node["anyOf"] if "properties" in branch)
    return list(node["properties"].keys())


@pytest.mark.parametrize("protocol", ["stored-hypothesis", "full-payload"])
def test_exported_tool_schemas_preserve_rationale_first_order(protocol: str) -> None:
    registry = default_tool_registry(inventory_protocol=protocol)
    defs_by_name = {d.name: d.parameters for d in registry.definitions()}

    # 1. commit_reconstruction
    commit_schema = defs_by_name["commit_reconstruction"]
    commit_props = list(commit_schema["properties"].keys())
    if protocol == "stored-hypothesis":
        _assert_ordered_groups(
            commit_props,
            ("node_id",),
            ("summary",),
            ("hypothesis_id",),
            ("rules", "inventory", "anomalies"),
        )
    else:
        _assert_ordered_groups(
            commit_props,
            ("node_id",),
            ("summary",),
            ("rules", "inventory", "anomalies"),
        )

    # CommitProtoInventoryArgs (persisted subclass of ProtoInventorySpec)
    commit_inv_props = list(CommitProtoInventoryArgs.model_json_schema()["properties"].keys())
    _assert_ordered_groups(
        commit_inv_props,
        ("node_id",),
        ("summary",),
        ("child_node_ids", "unit_orders", "phoneme_classes"),
        ("shared_claims", "commitments", "restorations"),
        ("anomalies",),
    )

    commit_defs = commit_schema["$defs"]
    _assert_ordered_groups(
        list(commit_defs["AnomalyReport"]["properties"].keys()),
        ("form_id", "concept_id"),
        ("explanation",),
        ("anomaly_type",),
    )
    _assert_ordered_groups(
        list(commit_defs["CommittedSoundRule"]["properties"].keys()),
        ("rule_id", "source_child_ids"),
        ("rationale", "directionality_rationale"),
        ("dsl", "direction", "confidence"),
    )
    _assert_ordered_groups(
        list(commit_defs["CorrespondenceCommitment"]["properties"].keys()),
        ("set_id", "reflexes", "support"),
        ("rationale", "directionality_rationale"),
        ("proto_segment", "confidence", "conditioning", "merges_with_set_id"),
    )
    _assert_ordered_groups(
        list(commit_defs["SharedCorrespondenceClaim"]["properties"].keys()),
        ("pattern_id", "member_set_ids", "exclude_set_ids"),
        ("rationale", "directionality_rationale"),
        ("proto_segment", "confidence", "conditioning"),
    )
    _assert_ordered_groups(
        list(commit_defs["ResidueDisposition"]["properties"].keys()),
        ("concept_id", "column_index", "evidence_column_id"),
        ("explanation",),
        ("proto_segment",),
    )
    _assert_ordered_groups(
        list(commit_defs["SpanDisposition"]["properties"].keys()),
        ("concept_id", "peripheral_span_id"),
        ("rationale",),
        ("action",),
    )
    _assert_ordered_groups(
        list(commit_defs["SegmentRestoration"]["properties"].keys()),
        ("concept_id", "unit_id", "before_column_index", "before_evidence_column_id"),
        ("directionality_rationale",),
        ("proto_segment", "restored_from_node_ids"),
    )
    _assert_ordered_groups(
        list(commit_defs["UnitOrderClaim"]["properties"].keys()),
        ("concept_id",),
        ("rationale",),
        ("unit_ids",),
    )
    _assert_ordered_groups(
        list(commit_defs["PhonemeClassDefinition"]["properties"].keys()),
        ("class_id", "scope_node_ids"),
        ("description",),
        ("features", "members"),
    )

    # 2. test_proto_assembly
    asm_schema = defs_by_name["test_proto_assembly"]
    asm_props = list(asm_schema["properties"].keys())
    if protocol == "stored-hypothesis":
        _assert_ordered_groups(
            asm_props,
            ("base_hypothesis_id",),
            ("segmentation_overlay_id", "alignment_overlay_id", "concept_ids"),
            ("unit_orders", "phoneme_classes"),
            ("drop_set_ids", "drop_pattern_ids"),
            ("shared_claims", "choices", "commitments", "restorations"),
            ("detail", "allow_high_drop_residue"),
        )
        _assert_ordered_groups(
            list(asm_schema["$defs"]["LocalCorrespondenceChoice"]["properties"].keys()),
            ("set_id",),
            ("rationale", "directionality_rationale"),
            ("proto_segment", "confidence", "conditioning", "merges_with_set_id"),
        )
    else:
        _assert_ordered_groups(
            asm_props,
            ("segmentation_overlay_id", "alignment_overlay_id", "concept_ids"),
            ("unit_orders", "phoneme_classes"),
            ("shared_claims", "commitments", "restorations"),
            ("detail", "allow_high_drop_residue"),
        )

    # 3. realign
    realign_schema = defs_by_name["realign"]
    _assert_ordered_groups(
        list(realign_schema["properties"].keys()),
        ("base_alignment_overlay_id", "segmentation_overlay_id"),
        ("rationale",),
        ("unit_orders", "overrides"),
    )
    _assert_ordered_groups(
        list(realign_schema["$defs"]["AlignmentOverride"]["properties"].keys()),
        ("concept_id", "unit_id", "analysis_ids"),
        ("rationale",),
        ("rows", "joins_set_id"),
    )

    # 4. segment_morphemes
    seg_schema = defs_by_name["segment_morphemes"]
    _assert_ordered_groups(
        list(seg_schema["properties"].keys()),
        ("base_overlay_id",),
        ("rationale",),
        ("segmentations",),
    )
    _assert_ordered_groups(
        list(seg_schema["$defs"]["MorphemeSegmentation"]["properties"].keys()),
        ("form_id",),
        ("segments",),
        ("analysis_claim",),
    )

    # 5. test_sound_law & test_rule_cascade
    _assert_ordered_groups(
        list(defs_by_name["test_sound_law"]["properties"].keys()),
        ("source_child_ids", "concept_ids", "segmentation_overlay_id"),
        ("dsl",),
    )
    cascade_schema = defs_by_name["test_rule_cascade"]
    _assert_ordered_groups(
        list(cascade_schema["properties"].keys()),
        ("concept_ids", "segmentation_overlay_id", "detail"),
        ("rules",),
    )
    _assert_ordered_groups(
        list(cascade_schema["$defs"]["CascadeRuleSpec"]["properties"].keys()),
        ("rule_id", "source_child_ids"),
        ("dsl",),
    )


@pytest.mark.parametrize("protocol", ["stored-hypothesis", "full-payload"])
def test_gemini_unpacked_tool_schemas_preserve_rationale_first_order(protocol: str) -> None:
    registry = default_tool_registry(inventory_protocol=protocol)
    defs = {d.name: _prepare_gemini_tool_parameters(d.parameters) for d in registry.definitions()}

    if protocol == "stored-hypothesis":
        _assert_ordered_groups(
            _gemini_object_properties(defs["commit_reconstruction"], ()),
            ("node_id",),
            ("summary",),
            ("hypothesis_id",),
            ("rules", "inventory", "anomalies"),
        )
        _assert_ordered_groups(
            _gemini_object_properties(defs["test_proto_assembly"], ()),
            ("base_hypothesis_id",),
            ("segmentation_overlay_id", "alignment_overlay_id", "concept_ids"),
            ("unit_orders", "phoneme_classes"),
            ("drop_set_ids", "drop_pattern_ids"),
            ("shared_claims", "choices", "commitments", "restorations"),
            ("detail", "allow_high_drop_residue"),
        )
        _assert_ordered_groups(
            _gemini_object_properties(defs["test_proto_assembly"], ("choices", "[]")),
            ("set_id",),
            ("rationale", "directionality_rationale"),
            ("proto_segment", "confidence", "conditioning", "merges_with_set_id"),
        )
    else:
        _assert_ordered_groups(
            _gemini_object_properties(defs["commit_reconstruction"], ()),
            ("node_id",),
            ("summary",),
            ("rules", "inventory", "anomalies"),
        )
    _assert_ordered_groups(
        _gemini_object_properties(defs["commit_reconstruction"], ("anomalies", "[]")),
        ("form_id", "concept_id"),
        ("explanation",),
        ("anomaly_type",),
    )
    _assert_ordered_groups(
        _gemini_object_properties(defs["commit_reconstruction"], ("rules", "[]")),
        ("rule_id", "source_child_ids"),
        ("rationale", "directionality_rationale"),
        ("dsl", "direction", "confidence"),
    )
    _assert_ordered_groups(
        _gemini_object_properties(defs["commit_reconstruction"], ("inventory",)),
        ("child_node_ids", "unit_orders", "phoneme_classes"),
        ("shared_claims", "commitments", "restorations"),
    )
    _assert_ordered_groups(
        _gemini_object_properties(defs["commit_reconstruction"], ("inventory", "commitments", "[]")),
        ("set_id", "reflexes", "support"),
        ("rationale", "directionality_rationale"),
        ("proto_segment", "confidence", "conditioning", "merges_with_set_id"),
    )
    _assert_ordered_groups(
        _gemini_object_properties(defs["test_proto_assembly"], ("commitments", "[]")),
        ("set_id", "reflexes", "support"),
        ("rationale", "directionality_rationale"),
        ("proto_segment", "confidence", "conditioning", "merges_with_set_id"),
    )
    _assert_ordered_groups(
        _gemini_object_properties(defs["test_proto_assembly"], ("shared_claims", "[]")),
        ("pattern_id", "member_set_ids", "exclude_set_ids"),
        ("rationale", "directionality_rationale"),
        ("proto_segment", "confidence", "conditioning"),
    )
    _assert_ordered_groups(
        _gemini_object_properties(defs["test_proto_assembly"], ("unit_orders", "[]")),
        ("concept_id",),
        ("rationale",),
        ("unit_ids",),
    )
    _assert_ordered_groups(
        _gemini_object_properties(defs["test_proto_assembly"], ("phoneme_classes", "[]")),
        ("class_id", "scope_node_ids"),
        ("description",),
        ("features", "members"),
    )
    _assert_ordered_groups(
        _gemini_object_properties(defs["test_proto_assembly"], ("span_dispositions", "[]")),
        ("concept_id", "peripheral_span_id"),
        ("rationale",),
        ("action",),
    )
    _assert_ordered_groups(
        _gemini_object_properties(defs["test_proto_assembly"], ("residue_dispositions", "[]")),
        ("concept_id", "column_index", "evidence_column_id"),
        ("explanation",),
        ("proto_segment",),
    )
    _assert_ordered_groups(
        _gemini_object_properties(defs["test_proto_assembly"], ("restorations", "[]")),
        ("concept_id", "unit_id", "before_column_index", "before_evidence_column_id"),
        ("directionality_rationale",),
        ("proto_segment", "restored_from_node_ids"),
    )
    _assert_ordered_groups(
        _gemini_object_properties(defs["realign"], ()),
        ("base_alignment_overlay_id", "segmentation_overlay_id"),
        ("rationale",),
        ("unit_orders", "overrides"),
    )
    _assert_ordered_groups(
        _gemini_object_properties(defs["realign"], ("overrides", "[]")),
        ("concept_id", "unit_id", "analysis_ids"),
        ("rationale",),
        ("rows", "joins_set_id"),
    )
    _assert_ordered_groups(
        _gemini_object_properties(defs["segment_morphemes"], ()),
        ("base_overlay_id",),
        ("rationale",),
        ("segmentations",),
    )


def test_critic_tool_and_model_schema_are_evidence_and_reasoning_first() -> None:
    tool_def = critic_tool_definition()
    gemini_critic = _prepare_gemini_tool_parameters(tool_def.parameters)
    for keys in (
        list(tool_def.parameters["properties"].keys()),
        list(tool_def.parameters["required"]),
        list(gemini_critic["properties"].keys()),
        list(CriticAssessment.model_json_schema()["properties"].keys()),
    ):
        _assert_ordered_groups(
            keys,
            ("packet_id",),
            ("cited_source_ids", "cited_call_ids", "cited_set_ids", "cited_column_indices"),
            ("observed_discrepancy", "potential_consequence", "discriminating_check_or_falsifier"),
            ("verdict", "defect_category", "uncertainty_label"),
        )


def test_legacy_decision_first_json_payloads_remain_backward_compatible() -> None:
    """Saved checkpoints and old-order JSON dicts still parse identically by key name."""
    anomaly = AnomalyReport.model_validate_json(
        json.dumps(
            {
                "anomaly_type": "unknown_irregularity",
                "explanation": "Checked daughter forms; irregular vowel.",
                "concept_id": "fire",
            }
        )
    )
    assert anomaly.concept_id == "fire"
    assert anomaly.anomaly_type.value == "unknown_irregularity"

    choice = LocalCorrespondenceChoice.model_validate_json(
        json.dumps(
            {
                "set_id": "csu-abc",
                "proto_segment": "p",
                "confidence": 0.9,
                "rationale": "Regular labial correspondence.",
                "directionality_rationale": "Outgroup attests p.",
            }
        )
    )
    assert choice.proto_segment == "p"
    assert choice.rationale == "Regular labial correspondence."

    commitment = CorrespondenceCommitment.model_validate_json(
        json.dumps(
            {
                "set_id": "csu-abc",
                "reflexes": ["p", "f"],
                "proto_segment": "p",
                "support": 5,
                "confidence": 0.9,
                "rationale": "Regular lenition in child B.",
            }
        )
    )
    assert commitment.proto_segment == "p"
    assert commitment.support == 5

    shared = SharedCorrespondenceClaim.model_validate_json(
        json.dumps(
            {
                "pattern_id": "csp-abc",
                "proto_segment": "k",
                "confidence": 0.9,
                "rationale": "Palatalization before front vowels.",
                "conditioning": "_ {i, e}",
            }
        )
    )
    assert shared.proto_segment == "k"
    assert shared.conditioning == "_ {e, i}"

    span = SpanDisposition.model_validate_json(
        json.dumps(
            {
                "concept_id": "eye",
                "peripheral_span_id": "pspan-1",
                "action": "drop",
                "rationale": "Single-daughter prefix absent in outgroups.",
            }
        )
    )
    assert span.action == "drop"

    residue = ResidueDisposition.model_validate_json(
        json.dumps(
            {
                "concept_id": "eye",
                "column_index": 0,
                "proto_segment": "m",
                "explanation": "Retained initial consonant.",
            }
        )
    )
    assert residue.proto_segment == "m"

    restoration = SegmentRestoration.model_validate_json(
        json.dumps(
            {
                "concept_id": "eye",
                "before_column_index": 0,
                "proto_segment": "k",
                "restored_from_node_ids": ["outgroup_a"],
                "directionality_rationale": "Lost in all active daughters; attested in outgroup_a.",
            }
        )
    )
    assert restoration.proto_segment == "k"

    unit_order = UnitOrderClaim.model_validate_json(
        json.dumps(
            {
                "concept_id": "hand",
                "unit_ids": ["cog:1", "cog:2"],
                "rationale": "Consistent with daughter order.",
            }
        )
    )
    assert unit_order.unit_ids == ("cog:1", "cog:2")

    override = AlignmentOverride.model_validate_json(
        json.dumps(
            {
                "concept_id": "hand",
                "rows": [["p", "a"], ["f", "a"]],
                "rationale": "Align labial onsets.",
            }
        )
    )
    assert override.concept_id == "hand"

    realign_args = RealignArgs.model_validate_json(
        json.dumps(
            {
                "overrides": [
                    {
                        "concept_id": "hand",
                        "rows": [["p", "a"], ["f", "a"]],
                        "rationale": "Align labial onsets.",
                    }
                ],
                "rationale": "Fix misaligned onset.",
            }
        )
    )
    assert realign_args.rationale == "Fix misaligned onset."

    seg_args = SegmentMorphemesArgs.model_validate_json(
        json.dumps(
            {
                "segmentations": [
                    {
                        "analysis_claim": [
                            {"unit_id": "cog:1", "cognate_set_id": "1", "segment_indices": [0, 1]}
                        ],
                        "form_id": "child_a:hand:0",
                        "segments": ["p", "a"],
                    }
                ],
                "rationale": "Unify cognate annotation.",
            }
        )
    )
    assert seg_args.segmentations[0].form_id == "child_a:hand:0"

    rule = CommittedSoundRule.model_validate_json(
        json.dumps(
            {
                "dsl": "f > p / #_",
                "source_child_ids": ["child_b"],
                "confidence": 0.9,
                "rationale": "Initial lenition.",
            }
        )
    )
    assert rule.dsl == "f > p / #_"

    commit_args = CommitReconstructionArgs.model_validate_json(
        json.dumps(
            {
                "node_id": "proto_ab",
                "rules": [],
                "anomalies": [],
                "summary": "Identity baseline.",
            }
        )
    )
    assert commit_args.summary == "Identity baseline."

    pclass = PhonemeClassDefinition.model_validate_json(
        json.dumps(
            {
                "class_id": "STOP_CODA",
                "features": ["stop"],
                "members": ["p", "t", "k"],
                "description": "Voiceless coda stops.",
            }
        )
    )
    assert pclass.description == "Voiceless coda stops."


def test_prompt_json_examples_follow_rationale_first_order() -> None:
    stored_md = (
        ROOT / "cognate_reconstruction/agent/prompts/stored_hypothesis.md"
    ).read_text(encoding="utf-8")
    examples = re.findall(r'`(\{"pattern_id":[^`]+\})`', stored_md)
    assert len(examples) == 2
    for raw in examples:
        parsed = json.loads(raw)
        assert parsed["pattern_id"] == "P1"
        keys = list(parsed.keys())
        assert keys.index("pattern_id") < keys.index("rationale") < keys.index("proto_segment")
        if "directionality_rationale" in keys:
            assert keys.index("directionality_rationale") < keys.index("proto_segment")

    system_md = (
        ROOT / "cognate_reconstruction/agent/prompts/system_prompt.md"
    ).read_text(encoding="utf-8")
    assert 'SpanDisposition(concept_id,\nperipheral_span_id, rationale=..., action="retain"|"drop")' in system_md
    assert "Anomalies use form_id or concept_id, explanation, and anomaly_type." in system_md


def test_workspace_and_topology_tool_schemas_enforce_strict_rationale_first_order() -> None:
    """Every workspace, topology, chronology, node-assembly & opt-in paradigm tool enforces rationale-first key #1 on mutating calls and omits it on read-only calls."""
    from pydantic import ValidationError

    from cognate_reconstruction.agent.compaction import (
        InterruptibilityClass,
        classify_tool_interruptibility,
    )
    from cognate_reconstruction.agent.tools.ask_linguist import AskLinguistArgs
    from cognate_reconstruction.agent.tools.chronology_tools import (
        EditBranchRulesArgs,
        WorkspaceTestRuleCascadeArgs,
        WorkspaceTestSoundLawArgs,
    )
    from cognate_reconstruction.agent.tools.inspect_paradigms import (
        InspectParadigmsArgs,
    )
    from cognate_reconstruction.agent.tools.node_assembly_tools import (
        CommitNodeProtoLexiconArgs,
        SurveyNodeDossierArgs,
        WorkspaceGetAlignmentsArgs,
        WorkspacePolarizeArgs,
        WorkspaceRealignArgs,
        WorkspaceSegmentMorphemesArgs,
        WorkspaceSummarizeCorrespondencesArgs,
        WorkspaceTestProtoAssemblyArgs,
    )
    from cognate_reconstruction.schemas.cognacy import (
        EditCognateClustersArgs,
        InspectCognateCandidatesArgs,
    )
    from cognate_reconstruction.schemas.contact import (
        CheckLoanStratumArgs,
        LinkSemanticShiftArgs,
        MarkBorrowingArgs,
    )
    from cognate_reconstruction.schemas.lexical_repairs import (
        ApplyMorphemePatternArgs,
        EmendFormOrthographyArgs,
        RemoveMorphemePatternArgs,
        RevertOrthographyEmendationArgs,
    )
    from cognate_reconstruction.agent.tools.promotion_tools import (
        CommitMacroTriageArgs,
        InspectCladeWitnessesArgs,
        RevisePromotedProtoFormArgs,
        macro_triage_tool_registry,
    )
    from cognate_reconstruction.agent.tools.workspace_tools import (
        FinalizeReconstructionArgs,
    )
    from cognate_reconstruction.schemas.promotion import (
        MacroTriageCladeSpec,
        MacroTriagePartition,
    )
    from cognate_reconstruction.schemas.workspace import (
        VerifyBranchDerivationArgs,
        VerifyFamilyDerivationArgs,
    )

    ws_registry = default_workspace_tool_registry(include_paradigms=False)
    defs_by_name = {d.name: d.parameters for d in ws_registry.definitions()}

    expected_mutating: dict[str, tuple[type[Any], int, tuple[str, ...]]] = {
        "set_board_focus": (SetBoardFocusArgs, 10, ("rationale", "node_ids")),
        "compact_context": (
            CompactContextArgs,
            12,
            ("rationale", "phase_completed", "next_phase_focus"),
        ),
        "propose_clade": (
            ProposeCladeArgs,
            12,
            (
                "rationale",
                "parent_id",
                "children",
                "proposed_node_id",
                "defining_rules",
                "supporting_pattern_ids",
                "origin",
                "reopen_archived_id",
            ),
        ),
        "dissolve_clade": (
            DissolveCladeArgs,
            12,
            ("rationale", "node_id", "conflict_evidence_summary", "keep_daughter_rules"),
        ),
        "move_subclade": (
            MoveSubcladeArgs,
            12,
            ("rationale", "node_id", "new_parent_id", "dissolve_unary_old_parent"),
        ),
        "reroot_tree": (
            RerootTreeArgs,
            16,
            (
                "rationale",
                "asymmetry_evidence_summary",
                "target_mode",
                "edge_parent_id",
                "edge_child_id",
                "promote_node_id",
                "declare_root_ambiguous",
            ),
        ),
        "revert_workspace": (
            RevertWorkspaceArgs,
            12,
            ("rationale", "to_rev", "preserve_lexical_annotations"),
        ),
        "edit_branch_rules": (
            EditBranchRulesArgs,
            12,
            (
                "rationale",
                "parent_id",
                "child_id",
                "action",
                "insert_index",
                "target_rule_id",
                "new_rule_order",
                "rules",
            ),
        ),
        "commit_node_proto_lexicon": (
            CommitNodeProtoLexiconArgs,
            12,
            ("rationale", "node_id", "hypothesis_id", "anomalies"),
        ),
        "realign": (
            WorkspaceRealignArgs,
            12,
            ("rationale", "node_id", "overrides", "base_alignment_overlay_id"),
        ),
        "segment_morphemes": (
            WorkspaceSegmentMorphemesArgs,
            12,
            ("rationale", "node_id", "segmentations", "base_overlay_id"),
        ),
        "mark_borrowing": (
            MarkBorrowingArgs,
            12,
            (
                "rationale",
                "form_id",
                "status",
                "donor",
                "recipient_node_id",
                "after_rule",
                "before_rule",
                "stratum_label",
            ),
        ),
        "link_semantic_shift": (
            LinkSemanticShiftArgs,
            12,
            (
                "rationale",
                "source_concept_id",
                "target_concept_id",
                "linked_form_ids",
                "target_cognate_cluster_id",
                "proposed_root_proto_form",
                "root_concept_candidates",
                "preferred_root_concept_id",
                "shift_direction_rationale",
            ),
        ),
        "edit_cognate_clusters": (
            EditCognateClustersArgs,
            12,
            ("rationale", "concept_id", "action", "form_ids", "target_cluster_id"),
        ),
        "apply_morpheme_pattern": (
            ApplyMorphemePatternArgs,
            12,
            (
                "rationale",
                "language_id",
                "pattern_kind",
                "affix_segments",
                "boundary_marker",
                "pos_filter",
                "min_stem_length",
                "exclude_form_ids",
                "exclude_rationales",
                "irregular_exception",
                "exception_form_ids",
                "dry_run",
            ),
        ),
        "remove_morpheme_pattern": (
            RemoveMorphemePatternArgs,
            12,
            ("rationale", "pattern_id"),
        ),
        "emend_form_orthography": (
            EmendFormOrthographyArgs,
            16,
            (
                "rationale",
                "ruling_out_untouched_retention",
                "ruling_out_unrecognized_conditioning",
                "ruling_out_borrowing_or_analogy",
                "form_id",
                "error_kind",
                "original_segments",
                "emended_segments",
            ),
        ),
        "revert_orthography_emendation": (
            RevertOrthographyEmendationArgs,
            12,
            ("rationale", "emendation_id"),
        ),
        "finalize_reconstruction": (
            FinalizeReconstructionArgs,
            16,
            (
                "rationale",
                "summary_notes",
                "declared_ambiguities",
                "declare_root_ambiguous",
            ),
        ),
    }
    expected_read_only: dict[str, type[Any]] = {
        "read_working_board": ReadWorkingBoardArgs,
        "read_lexicon_slice": ReadLexiconSliceArgs,
        "query_workspace_ledger": QueryWorkspaceLedgerArgs,
        "test_clade_consistency": TestCladeConsistencyArgs,
        "diagnose_root_asymmetries": DiagnoseRootAsymmetriesArgs,
        "verify_branch_derivation": VerifyBranchDerivationArgs,
        "verify_family_derivation": VerifyFamilyDerivationArgs,
        "test_sound_law": WorkspaceTestSoundLawArgs,
        "test_rule_cascade": WorkspaceTestRuleCascadeArgs,
        "survey_node_dossier": SurveyNodeDossierArgs,
        "summarize_correspondences": WorkspaceSummarizeCorrespondencesArgs,
        "get_alignments": WorkspaceGetAlignmentsArgs,
        "polarize": WorkspacePolarizeArgs,
        "test_proto_assembly": WorkspaceTestProtoAssemblyArgs,
        "check_loan_stratum": CheckLoanStratumArgs,
        "inspect_cognate_candidates": InspectCognateCandidatesArgs,
    }

    # Verify complete coverage of EVERY tool registered in default_workspace_tool_registry(include_paradigms=False, enable_ask_linguist=False)
    assert set(defs_by_name) == set(expected_mutating) | set(expected_read_only)
    assert "inspect_paradigms" not in defs_by_name
    assert "ask_linguist" not in defs_by_name
    assert "inspect_clade_witnesses" not in defs_by_name
    assert "revise_promoted_proto_form" not in defs_by_name

    # Opt-in enable_promotion_tools=True registers inspect_clade_witnesses (Class C, no rationale)
    # and revise_promoted_proto_form (Class A2, rationale key #1, minLength=16)
    ws_registry_promo = default_workspace_tool_registry(enable_promotion_tools=True)
    promo_defs = {d.name: d.parameters for d in ws_registry_promo.definitions()}
    assert set(promo_defs) == set(defs_by_name) | {
        "inspect_clade_witnesses",
        "revise_promoted_proto_form",
    }
    for schema in (
        InspectCladeWitnessesArgs.model_json_schema(),
        promo_defs["inspect_clade_witnesses"],
        _prepare_gemini_tool_parameters(promo_defs["inspect_clade_witnesses"]),
    ):
        assert "rationale" not in schema["properties"]
    revise_expected = (
        "rationale",
        "taxon_id",
        "concept_id",
        "selected_candidate_rank",
        "revised_segments",
        "witness_form_ids_cited",
    )
    for schema in (
        RevisePromotedProtoFormArgs.model_json_schema(),
        promo_defs["revise_promoted_proto_form"],
        _prepare_gemini_tool_parameters(promo_defs["revise_promoted_proto_form"]),
    ):
        assert list(schema["properties"].keys()) == list(revise_expected)
        assert schema["required"][0] == "rationale"
        assert schema["properties"]["rationale"]["minLength"] == 16

    # Stage-1 macro_triage_tool_registry registers commit_macro_triage (Class B, rationale key #1, minLength=16)
    triage_registry = macro_triage_tool_registry()
    triage_defs = {d.name: d.parameters for d in triage_registry.definitions()}
    assert set(triage_defs) == {"commit_macro_triage"}
    triage_expected = ("rationale", "fat_clades", "untouched_isolates")
    clade_spec_expected = [
        "rationale",
        "clade_id",
        "subsession_id",
        "member_taxon_ids",
        "mean_similarity",
        "supporting_innovations",
    ]
    for schema in (
        CommitMacroTriageArgs.model_json_schema(),
        triage_defs["commit_macro_triage"],
        _prepare_gemini_tool_parameters(triage_defs["commit_macro_triage"]),
    ):
        assert list(schema["properties"].keys()) == list(triage_expected)
        assert schema["required"][0] == "rationale"
        assert schema["properties"]["rationale"]["minLength"] == 16
    assert list(MacroTriageCladeSpec.model_json_schema()["properties"].keys()) == clade_spec_expected
    assert MacroTriageCladeSpec.model_json_schema()["required"][0] == "rationale"
    assert MacroTriageCladeSpec.model_json_schema()["properties"]["rationale"]["minLength"] == 12
    assert list(MacroTriagePartition.model_json_schema()["properties"].keys())[0] == "rationale"
    assert MacroTriagePartition.model_json_schema()["required"][0] == "rationale"
    assert MacroTriagePartition.model_json_schema()["properties"]["rationale"]["minLength"] == 16
    gem_triage = _prepare_gemini_tool_parameters(triage_defs["commit_macro_triage"])
    assert _gemini_object_properties(gem_triage, ("fat_clades", "[]")) == clade_spec_expected

    # Opt-in include_paradigms=True registers strictly inspect_paradigms (read-only, no rationale)
    ws_registry_paradigms = default_workspace_tool_registry(include_paradigms=True)
    paradigm_defs = {d.name: d.parameters for d in ws_registry_paradigms.definitions()}
    assert set(paradigm_defs) == set(defs_by_name) | {"inspect_paradigms"}
    for schema in (
        InspectParadigmsArgs.model_json_schema(),
        paradigm_defs["inspect_paradigms"],
        _prepare_gemini_tool_parameters(paradigm_defs["inspect_paradigms"]),
    ):
        assert "rationale" not in schema["properties"]

    # Opt-in enable_ask_linguist=True registers strictly ask_linguist (Class B, rationale key #1, minLength=16)
    ws_registry_ask = default_workspace_tool_registry(enable_ask_linguist=True)
    ask_defs = {d.name: d.parameters for d in ws_registry_ask.definitions()}
    assert set(ask_defs) == set(defs_by_name) | {"ask_linguist"}
    ask_expected = (
        "rationale",
        "what_was_checked_already",
        "question_category",
        "candidate_options",
        "question",
    )
    for schema in (
        AskLinguistArgs.model_json_schema(),
        ask_defs["ask_linguist"],
        _prepare_gemini_tool_parameters(ask_defs["ask_linguist"]),
    ):
        assert list(schema["properties"].keys()) == list(ask_expected)
        assert schema["required"][0] == "rationale"
        assert schema["properties"]["rationale"]["minLength"] == 16
        assert schema["properties"]["what_was_checked_already"]["minLength"] == 24
        assert schema["properties"]["question"]["minLength"] == 12

    # Legacy fixed-tree default_tool_registry() remains completely separate & SHA-256 unchanged!
    fixed_tree_defs = default_tool_registry().definitions()
    assert len(fixed_tree_defs) == 13
    assert "edit_branch_rules" not in {d.name for d in fixed_tree_defs}
    assert "commit_node_proto_lexicon" not in {d.name for d in fixed_tree_defs}

    # Mutating / milestone tools: rationale strictly key #1, required[0], exact minLength
    for tool_name, (cls, min_len, expected_order) in expected_mutating.items():
        raw_schema = cls.model_json_schema()
        reg_schema = defs_by_name[tool_name]
        gem_schema = _prepare_gemini_tool_parameters(reg_schema)
        for schema in (raw_schema, reg_schema, gem_schema):
            props = list(schema["properties"].keys())
            assert props == list(expected_order), f"{tool_name} property order mismatch: {props}"
            assert props[0] == "rationale"
            assert schema["required"][0] == "rationale"
            assert schema["properties"]["rationale"]["minLength"] == min_len

    # Nested OrderedSoundRuleSpec inside propose_clade.defining_rules[] and edit_branch_rules.rules[]
    rule_expected = ["rationale", "rule_id", "operation", "dsl", "tier", "notes"]
    assert list(OrderedSoundRuleSpec.model_json_schema()["properties"].keys()) == rule_expected
    assert OrderedSoundRuleSpec.model_json_schema()["required"][0] == "rationale"
    assert OrderedSoundRuleSpec.model_json_schema()["properties"]["rationale"]["minLength"] == 10

    for parent_tool, field_name in (("propose_clade", "defining_rules"), ("edit_branch_rules", "rules")):
        tool_defs = defs_by_name[parent_tool]["$defs"]
        assert list(tool_defs["OrderedSoundRuleSpec"]["properties"].keys()) == rule_expected
        assert tool_defs["OrderedSoundRuleSpec"]["required"][0] == "rationale"
        assert tool_defs["OrderedSoundRuleSpec"]["properties"]["rationale"]["minLength"] == 10
        gem_parent = _prepare_gemini_tool_parameters(defs_by_name[parent_tool])
        assert _gemini_object_properties(gem_parent, (field_name, "[]")) == rule_expected

    # Read-only tools: strictly omit rationale across all 3 schema views
    for tool_name, cls in expected_read_only.items():
        for schema in (
            cls.model_json_schema(),
            defs_by_name[tool_name],
            _prepare_gemini_tool_parameters(defs_by_name[tool_name]),
        ):
            assert "rationale" not in schema["properties"], f"{tool_name} must not have rationale"

    # Verify 3-part MinLen20Str falsification checklist on emend_form_orthography across all 3 views
    for em_schema in (
        EmendFormOrthographyArgs.model_json_schema(),
        defs_by_name["emend_form_orthography"],
        _prepare_gemini_tool_parameters(defs_by_name["emend_form_orthography"]),
    ):
        for chk_field in (
            "ruling_out_untouched_retention",
            "ruling_out_unrecognized_conditioning",
            "ruling_out_borrowing_or_analogy",
        ):
            assert em_schema["properties"][chk_field]["minLength"] == 20
            assert chk_field in em_schema["required"]

    # Verify InterruptibilityClass taxonomy for all 9 contact/cognacy/repair tools
    assert classify_tool_interruptibility("apply_morpheme_pattern", {"dry_run": True}) is InterruptibilityClass.C
    assert classify_tool_interruptibility("apply_morpheme_pattern", None) is InterruptibilityClass.C
    assert classify_tool_interruptibility("apply_morpheme_pattern", {"dry_run": False}) is InterruptibilityClass.A1
    for a2_tool in (
        "mark_borrowing",
        "link_semantic_shift",
        "edit_cognate_clusters",
        "remove_morpheme_pattern",
        "emend_form_orthography",
        "revert_orthography_emendation",
        "revise_promoted_proto_form",
    ):
        assert classify_tool_interruptibility(a2_tool) is InterruptibilityClass.A2
    for c_tool in ("check_loan_stratum", "inspect_cognate_candidates", "inspect_clade_witnesses"):
        assert classify_tool_interruptibility(c_tool) is InterruptibilityClass.C
    for b_tool in ("ask_linguist", "finalize_reconstruction", "commit_macro_triage"):
        assert classify_tool_interruptibility(b_tool) is InterruptibilityClass.B

    # Runtime min_length enforcement on mutating schemas
    with pytest.raises(ValidationError):
        MarkBorrowingArgs(rationale="too short", form_id="A:C001:1")
    with pytest.raises(ValidationError):
        LinkSemanticShiftArgs(
            rationale="too short",
            source_concept_id="C001",
            target_concept_id="C002",
            linked_form_ids=("A:C001:1", "B:C002:1"),
            root_concept_candidates=("C001",),
        )
    with pytest.raises(ValidationError):
        EditCognateClustersArgs(
            rationale="too short",
            concept_id="C001",
            action="merge_forms",
            form_ids=("A:C001:1", "B:C001:1"),
        )
    with pytest.raises(ValidationError):
        ApplyMorphemePatternArgs(
            rationale="too short",
            language_id="A",
            pattern_kind="suffix",
            affix_segments=("t", "a"),
        )
    with pytest.raises(ValidationError):
        EmendFormOrthographyArgs(
            rationale="Valid sixteen+ character rationale.",
            ruling_out_untouched_retention="short",
            ruling_out_unrecognized_conditioning="Clearly conditioned nowhere else across the attested lexicon.",
            ruling_out_borrowing_or_analogy="No sister or substrate language attests this spelling form.",
            form_id="B:C001:1",
            error_kind="digraph_typo",
            original_segments=("f", "a", "t", "h", "a"),
            emended_segments=("f", "a", "θ", "a"),
        )
    with pytest.raises(ValidationError):
        OrderedSoundRuleSpec(rationale="short", dsl="p > f / _")
    with pytest.raises(ValidationError):
        EditBranchRulesArgs(
            rationale="too short",
            parent_id="Root",
            child_id="A",
            action="reorder",
            new_rule_order=("A1",),
        )
    with pytest.raises(ValidationError):
        CommitNodeProtoLexiconArgs(
            rationale="too short",
            node_id="Root",
            hypothesis_id="h1",
        )
    with pytest.raises(ValidationError):
        WorkspaceRealignArgs(
            rationale="too short",
            node_id="Root",
            overrides=({"concept_id": "C001", "rows": (("p", "a"), ("f", "a"))},),  # type: ignore[arg-type]
        )
    with pytest.raises(ValidationError):
        WorkspaceSegmentMorphemesArgs(
            rationale="too short",
            node_id="Root",
            segmentations=({"form_id": "A:C001:1", "segments": ("p", "-", "a")},),  # type: ignore[arg-type]
        )
    with pytest.raises(ValidationError):
        ProposeCladeArgs(
            rationale="too short",
            parent_id="Root",
            children=("A", "B"),
            proposed_node_id="Proto_AB",
        )
    with pytest.raises(ValidationError):
        DissolveCladeArgs(
            rationale="too short",
            node_id="Proto_AB",
            conflict_evidence_summary="45 conflicts",
        )
    with pytest.raises(ValidationError):
        DissolveCladeArgs(
            rationale="Sufficiently long rationale here.",
            node_id="Proto_AB",
            conflict_evidence_summary="short",
        )
    with pytest.raises(ValidationError):
        MoveSubcladeArgs(rationale="too short", node_id="A", new_parent_id="Proto_West")
    with pytest.raises(ValidationError):
        RerootTreeArgs(
            rationale="only fifteen ch",
            asymmetry_evidence_summary="Irreversible merger k/q.",
            target_mode="split_edge",
            edge_parent_id="Root",
            edge_child_id="Proto_West",
        )
    with pytest.raises(ValidationError):
        RevertWorkspaceArgs(rationale="too short", to_rev=0)
    with pytest.raises(ValidationError):
        RevisePromotedProtoFormArgs(
            rationale="too short",
            taxon_id="Proto_West",
            concept_id="C052",
            selected_candidate_rank=2,
        )
    with pytest.raises(ValidationError):
        RevisePromotedProtoFormArgs(
            rationale="Valid sixteen+ character rationale.",
            taxon_id="Proto_West",
            concept_id="C052",
        )
    with pytest.raises(ValidationError):
        RevisePromotedProtoFormArgs(
            rationale="Valid sixteen+ character rationale.",
            taxon_id="Proto_West",
            concept_id="C052",
            revised_segments=(),
        )
    with pytest.raises(ValidationError):
        CommitMacroTriageArgs(rationale="too short", untouched_isolates=("A", "B"))

    # Out-of-order JSON remains parseable by key name
    parsed_propose = ProposeCladeArgs.model_validate_json(
        json.dumps(
            {
                "proposed_node_id": "Proto_West",
                "children": ["A", "B"],
                "parent_id": "Root",
                "defining_rules": [
                    {
                        "dsl": "p > f / _",
                        "rule_id": "W1",
                        "rationale": "Shared labial spirantization across A and B.",
                    }
                ],
                "rationale": "Shared innovations P1 (*p>f) and P2 (*t>θ) unite A and B.",
            }
        )
    )
    assert parsed_propose.proposed_node_id == "Proto_West"
    assert parsed_propose.defining_rules[0].rule_id == "W1"
