"""Comprehensive tests for FamilyWorkspace, Two-Tier WorkingBoard, pre-spill compaction, payload diet, and v4.0 checkpoints."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
from pydantic import Field, ValidationError

from cognate_reconstruction import cli
from cognate_reconstruction.agent.compaction import (
    DEFAULT_CLOUD_COMPACTION_WATERMARK_TOKENS,
    LOCAL_QWEN_WATERMARK_TOKENS,
    CompactionNotebook,
    InterruptibilityClass,
    ToolBptTracker,
    apply_deterministic_emergency_trim,
    classify_tool_interruptibility,
    compute_compaction_thresholds,
)
from cognate_reconstruction.agent.context import AgentContext
from cognate_reconstruction.agent.family_orchestrator import (
    DEFAULT_FAMILY_MAX_TOOL_CALLS,
    DEFAULT_FAMILY_MAX_TURNS,
    DEFAULT_FAMILY_SYSTEM_INSTRUCTIONS,
    FamilySessionOrchestrator,
    resolve_family_session_budgets,
)
from cognate_reconstruction.agent.orchestrator import AgentLoopLimitError
from cognate_reconstruction.agent.provider_config import (
    HarnessProviderConfig,
    extract_harness_config,
    load_provider_options,
    load_provider_options_and_harness,
)
from cognate_reconstruction.agent.providers.errors import (
    ProviderError,
    ProviderFailureKind,
    ProviderFailureMetadata,
)
from cognate_reconstruction.agent.providers.litellm_provider import (
    LiteLLMProvider,
    ReasoningHistory,
    _prepare_gemini_tool_parameters,
)
from cognate_reconstruction.agent.schemas import (
    LLMMessage,
    LLMToolCall,
    LLMToolDefinition,
    MessageRole,
    ProviderResponse,
    ProviderResponseMetadata,
    ProviderUsage,
)
from cognate_reconstruction.agent.tools import default_tool_registry
from cognate_reconstruction.agent.tools.registry import ToolRegistry, ToolSpec
from cognate_reconstruction.agent.tools.workspace_tools import (
    CompactContextArgs,
    QueryWorkspaceLedgerArgs,
    ReadLexiconSliceArgs,
    ReadWorkingBoardArgs,
    SetBoardFocusArgs,
    default_workspace_tool_registry,
    register_workspace_tools,
)
from cognate_reconstruction.alignment.lingpy_adapter import LingPyAligner
from cognate_reconstruction.alignment.short_ids import (
    WorkspaceIdAllocator,
    WorkspaceIdCounters,
    format_archived_clade_id,
    format_borrowing_id,
    format_branch_rule_id,
    format_cognate_cluster_id,
    format_morpheme_pattern_id,
    format_orthography_emendation_id,
    format_promoted_revision_id,
    format_semantic_shift_id,
    is_archived_clade_id,
    is_borrowing_id,
    is_branch_rule_id,
    is_cognate_cluster_id,
    is_morpheme_pattern_id,
    is_orthography_emendation_id,
    is_promoted_revision_id,
    is_semantic_shift_id,
    validate_branch_rule_id,
)
from cognate_reconstruction.schemas.common import NonEmptyStr, WorkbenchModel
from cognate_reconstruction.schemas.ingestion import TreeArtifact, TreeOrigin, WorkbenchPayload
from cognate_reconstruction.schemas.lexicon import LanguageLexicon, LexicalForm
from cognate_reconstruction.schemas.wordlist_input import (
    InitialPromptPriors,
    InputForm,
    PartialStructuredPriors,
    TaxonSpec,
    WordlistInput,
)
from cognate_reconstruction.schemas.workspace import (
    ArchivedCladeRecord,
    BorrowingAnnotation,
    CognateClusterState,
    HumanInterventionMessage,
    MorphemePatternRule,
    NodeProtoLexiconState,
    OrderedSoundRule,
    OrthographyEmendation,
    PromotedProtoRevision,
    SemanticShiftLink,
    TreeNodeState,
    VerifyBranchDerivationArgs,
    VerifyFamilyDerivationArgs,
    WorkspaceEvent,
    filter_derivation_entries_exception_first,
)
from cognate_reconstruction.traversal.checkpoint import (
    CHECKPOINT_SCHEMA_VERSION,
    CHECKPOINT_SCHEMA_VERSION_V3,
    CHECKPOINT_SCHEMA_VERSION_V4,
    CheckpointStore,
    FamilyCheckpoint,
)
from cognate_reconstruction.workspace import (
    FamilyWorkspace,
    WorkingBoardRenderer,
    estimate_board_tokens,
)
from tools import real_family_benchmark_probe as probe_mod


def _make_wordlist_input(
    *,
    dataset_id: str = "abcd_blind",
    n_concepts: int = 12,
    include_promoted: bool = False,
    partial_priors: PartialStructuredPriors | None = None,
    prompt_priors: InitialPromptPriors | None = None,
) -> WordlistInput:
    taxa: list[TaxonSpec] = [
        TaxonSpec(taxon_id="A", origin="attested"),
        TaxonSpec(taxon_id="B", origin="attested"),
        TaxonSpec(taxon_id="C", origin="attested"),
        TaxonSpec(taxon_id="D", origin="attested"),
    ]
    if include_promoted:
        taxa.append(
            TaxonSpec(
                taxon_id="Proto_South",
                origin="llm_reconstructed",
                subsession_id="s2",
                member_leaf_ids=("S1", "S2", "S3"),
                subsession_checkpoint_ref="runs/s2/checkpoint.json",
                promoted_inventory=("p", "t", "k", "a", "i"),
            )
        )
    concepts = tuple(f"C{idx:03d}" for idx in range(1, n_concepts + 1))
    forms: list[InputForm] = []
    for cid in concepts:
        forms.extend(
            [
                InputForm(form_id=f"A:{cid}:1", taxon_id="A", concept_id=cid, segments=("f", "a", "ð")),
                InputForm(form_id=f"B:{cid}:1", taxon_id="B", concept_id=cid, segments=("f", "a", "θ", "a")),
                InputForm(form_id=f"C:{cid}:1", taxon_id="C", concept_id=cid, segments=("p", "a", "s", "a")),
                InputForm(form_id=f"D:{cid}:1", taxon_id="D", concept_id=cid, segments=("p", "a", "s", "a")),
            ]
        )
        if include_promoted:
            forms.append(
                InputForm(
                    form_id=f"Proto_South:{cid}:k1",
                    taxon_id="Proto_South",
                    concept_id=cid,
                    segments=("p", "a", "t", "a"),
                    origin="llm_reconstructed",
                    candidate_rank=1,
                    confidence=0.88,
                    ambiguous_slots={1: ("a", "o")},
                    witness_role="primary_proto",
                    witness_support_count=3,
                )
            )
    return WordlistInput(
        dataset_id=dataset_id,
        taxa=tuple(taxa),
        concept_ids=concepts,
        forms=tuple(forms),
        partial_priors=partial_priors,
        prompt_priors=prompt_priors,
    )


def _response(
    *,
    content: str | None = None,
    tool_calls: Sequence[LLMToolCall] = (),
    input_tokens: int | None = None,
    output_tokens: int = 120,
    finish_reason: str = "stop",
    cost_usd: float = 0.01,
) -> ProviderResponse:
    usage = ProviderUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=(input_tokens + output_tokens) if input_tokens is not None else output_tokens,
        cost_usd=cost_usd,
    )
    return ProviderResponse(
        message=LLMMessage(
            role=MessageRole.ASSISTANT,
            content=content,
            tool_calls=tuple(tool_calls),
        ),
        metadata=ProviderResponseMetadata(
            provider_id="scripted",
            model_id="scripted/test-model",
            finish_reason=finish_reason,
            usage=usage,
        ),
    )


# =============================================================================
# 1. Workspace Rev Snapshots, Copy-on-Write, Compact IDs & Invariants
# =============================================================================


def test_workspace_rev_snapshots_and_copy_on_write() -> None:
    # 1a. Extended compact IDs & custom branch rule ID validation
    alloc = WorkspaceIdAllocator()
    assert alloc.next_branch_rule_id() == "r1"
    assert alloc.next_borrowing_id() == "b1"
    assert alloc.next_semantic_shift_id() == "s1"
    assert alloc.next_morpheme_pattern_id() == "mp1"
    assert alloc.next_orthography_emendation_id() == "e1"
    assert alloc.next_promoted_revision_id() == "pr1"
    assert alloc.next_archived_clade_id() == "arch1"
    assert alloc.next_cognate_cluster_id() == "cg1"
    assert format_branch_rule_id(3) == "r3" and is_branch_rule_id("r3")
    assert is_branch_rule_id("W1") and is_branch_rule_id("E1") and is_branch_rule_id("A1")
    assert validate_branch_rule_id("ProtoW_1") == "ProtoW_1"
    for bad_rule in ("", "1W", "A:1", "TooLongRuleID123", "W-1"):
        assert not is_branch_rule_id(bad_rule)
        with pytest.raises(ValueError):
            validate_branch_rule_id(bad_rule)
    assert is_borrowing_id(format_borrowing_id(2))
    assert is_semantic_shift_id(format_semantic_shift_id(2))
    assert is_morpheme_pattern_id(format_morpheme_pattern_id(2))
    assert is_orthography_emendation_id(format_orthography_emendation_id(2))
    assert is_promoted_revision_id(format_promoted_revision_id(2))
    assert is_archived_clade_id(format_archived_clade_id(2))
    assert is_cognate_cluster_id(format_cognate_cluster_id(2))
    counters = alloc.snapshot()
    reloaded = WorkspaceIdAllocator(WorkspaceIdCounters.model_validate_json(counters.model_dump_json()))
    assert reloaded.next_borrowing_id() == "b2"

    # 1b. TreeNodeState strictly forbids branch_length
    with pytest.raises(ValidationError):
        TreeNodeState(  # type: ignore[call-arg]
            node_id="A",
            parent_id="Root",
            is_leaf=True,
            created_at_rev=0,
            branch_length=0.42,
        )

    # 1c. Zero-prior flat polytomy start at rev=0 (origin="initial_polytomy")
    wl = _make_wordlist_input(include_promoted=True)
    events: list[WorkspaceEvent] = []
    ws = FamilyWorkspace(wl, event_listener=events.append)
    assert ws.rev == 0
    snap0 = ws.get_snapshot(0)
    assert snap0.nodes["Root"].origin == "initial_polytomy"
    assert snap0.nodes["Root"].children == ("A", "B", "C", "D", "Proto_South")
    assert all(snap0.nodes[t].origin == "initial_polytomy" for t in wl.taxon_ids)

    # 1d. PartialStructuredPriors strips branch lengths & tags human_steered
    priors = PartialStructuredPriors(
        initial_tree_newick="((A:0.12,B:0.08)Proto_West:0.35,C:0.5,D:0.4);",
        known_loan_form_ids=frozenset({"A:C001:1"}),
    )
    ws_prior = FamilyWorkspace(_make_wordlist_input(partial_priors=priors))
    assert ws_prior.current_snapshot.nodes["Root"].origin == "human_steered"
    assert ws_prior.current_snapshot.nodes["Proto_West"].origin == "human_steered"
    assert ws_prior.current_snapshot.nodes["Proto_West"].children == ("A", "B")
    assert "A:C001:1" in ws_prior.current_snapshot.borrowings

    # 1e. Atomic commits, copy-on-write sharing, compact board_delta & journal roundtrip
    def _add_borrowing(snap, allocator):
        b_id = allocator.next_borrowing_id()
        next_b = dict(snap.borrowings)
        next_b["A:C002:1"] = BorrowingAnnotation(
            borrowing_id=b_id,
            form_id="A:C002:1",
            taxon_id="A",
            concept_id="C002",
            status="borrowed",
            donor="?",
            rationale="Violates regular labial shift p > f.",
            created_at_rev=snap.rev + 1,
            updated_at_rev=snap.rev + 1,
        )
        return {"borrowings": next_b}

    res1 = ws.commit_mutation("mark_borrowing", "Quarantine A:C002:1 pending donor resolution.", _add_borrowing)
    assert res1.rev == 1
    assert res1.status == "committed"
    assert res1.board_delta.from_rev == 0 and res1.board_delta.to_rev == 1
    assert res1.board_delta.changed_fields == ("borrowings",)
    assert len(events) == 1 and events[0].kind == "workspace_mutated"

    snap1 = ws.get_snapshot(1)
    # Copy-on-write: unchanged collections share exact references with rev=0!
    assert snap1.nodes is snap0.nodes
    assert snap1.branch_rules is snap0.branch_rules
    assert snap1.borrowings is not snap0.borrowings
    assert "A:C002:1" not in snap0.borrowings

    # Atomic rollback on epistemic guard violation (emending llm_reconstructed form!)
    def _bad_emend_promoted(snap, allocator):
        e_id = allocator.next_orthography_emendation_id()
        next_em = dict(snap.orthography_emendations)
        next_em["Proto_South:C001:k1"] = OrthographyEmendation(
            emendation_id=e_id,
            form_id="Proto_South:C001:k1",
            taxon_id="Proto_South",
            concept_id="C001",
            error_kind="digraph_typo",
            original_segments=("p", "a", "t", "a"),
            emended_segments=("f", "a", "t", "a"),
            rationale="Invalid attempt to emend promoted clade form.",
            ruling_out_untouched_retention="Placeholder check for test failure path.",
            ruling_out_unrecognized_conditioning="Placeholder check for test failure path.",
            ruling_out_borrowing_or_analogy="Placeholder check for test failure path.",
        )
        return {"orthography_emendations": next_em}

    with pytest.raises(ValueError, match="origin='attested'"):
        ws.commit_mutation("emend_form_orthography", "Should fail epistemic guard.", _bad_emend_promoted)
    assert ws.rev == 1
    assert ws.id_counters().orthography_emendation == 0

    # Valid commit rev=2 updating focus
    res2 = ws.set_board_focus("Inspect language A loanwords closely.", ("A",))
    assert res2.rev == 2
    assert ws.get_snapshot(2).borrowings is snap1.borrowings

    # Lossless checkpoint export -> reconstruction of ALL rev=0..2 snapshots
    latest, deltas, exported_counters = ws.export_checkpoint_state()
    rebuilt = FamilyWorkspace.from_checkpoint_state(
        wl,
        latest_snapshot=latest,
        delta_journal=deltas,
        id_counters=exported_counters,
    )
    assert rebuilt.rev == 2
    assert rebuilt.get_snapshot(0) == snap0
    assert rebuilt.get_snapshot(1) == snap1
    assert rebuilt.get_snapshot(2) == ws.get_snapshot(2)
    assert rebuilt.id_counters() == ws.id_counters()


# =============================================================================
# 2. Two-Tier WorkingBoard Hard Cap <= 3,500 Tokens
# =============================================================================


def test_working_board_two_tier_hard_cap_3500_tokens() -> None:
    wl = _make_wordlist_input(n_concepts=60, include_promoted=True)
    ws = FamilyWorkspace(wl)

    # Seed dense ledgers across all categories to stress Tier B far beyond 3,500 tokens!
    def _populate_dense(snap, alloc):
        nodes = dict(snap.nodes)
        nodes["Proto_West"] = TreeNodeState(
            node_id="Proto_West",
            rationale="Shared labial & dental shifts.",
            parent_id="Root",
            children=("A", "B"),
            is_leaf=False,
            defining_rule_ids=("W1", "W2"),
            created_at_rev=1,
            origin="agent_proposed",
        )
        nodes["Root"] = snap.nodes["Root"].model_copy(
            update={"children": ("Proto_West", "C", "D", "Proto_South")}
        )
        nodes["A"] = snap.nodes["A"].model_copy(update={"parent_id": "Proto_West"})
        nodes["B"] = snap.nodes["B"].model_copy(update={"parent_id": "Proto_West"})

        branch_rules = {
            "Root->Proto_West": tuple(
                OrderedSoundRule(
                    rule_id=f"W{i}",
                    dsl=f"p{i} > f{i} / V _ V",
                    rationale=f"Shared West rule {i}",
                    created_at_rev=1,
                )
                for i in range(1, 25)
            ),
            "Proto_West->A": tuple(
                OrderedSoundRule(
                    rule_id=f"A{i}",
                    dsl=f"t{i} > d{i} / V _ V",
                    rationale=f"Daughter A rule {i}",
                    created_at_rev=1,
                )
                for i in range(1, 25)
            ),
            "Proto_West->B": (),
            "Root->C": tuple(
                OrderedSoundRule(
                    rule_id=f"C{i}",
                    dsl=f"k{i} > ʃ{i} / _ i",
                    rationale=f"Off-focus C rule {i}",
                    created_at_rev=1,
                )
                for i in range(1, 10)
            ),
            "Root->D": (),
            "Root->Proto_South": (),
        }

        borrowings: dict[str, BorrowingAnnotation] = {}
        for i in range(1, 45):
            cid = f"C{i:03d}"
            fid = f"A:{cid}:1"
            borrowings[fid] = BorrowingAnnotation(
                borrowing_id=alloc.next_borrowing_id(),
                form_id=fid,
                taxon_id="A",
                concept_id=cid,
                status="borrowed",
                donor="?" if i <= 10 else "C",
                stratum_label=f"contact_stratum_{i:02d}_detailed_label",
                rationale=f"Detailed loan justification for concept {cid}.",
                created_at_rev=1,
                updated_at_rev=1,
            )

        archived = tuple(
            ArchivedCladeRecord(
                archive_id=alloc.next_archived_clade_id(),
                dissolved_node_id=f"Proto_Bad_{i}",
                member_children=("A", "C"),
                proposed_at_rev=1,
                dissolved_at_rev=2,
                original_rationale="Salient parallel palatalization.",
                conflict_evidence_summary=(
                    f"Conflict #{i}: 45 witnesses across P1 (*p>f) + P2 (*t>θ/*t>s) refute Proto_Bad_{i} "
                    "with extensive cross-branch homoplasy evidence."
                ),
                dissolution_rationale="Dissolved after consistency audit.",
            )
            for i in range(1, 16)
        )

        diagnostics = tuple(
            f"Advisory #{i}: check counterbleeding interaction on Proto_West->A for rule pair A{i}/A{i+1}"
            for i in range(1, 12)
        )
        reverts = tuple(
            f"Reverted rev {i + 2} -> rev {i}: abandoned erroneous clade grouping #{i}"
            for i in range(1, 9)
        )
        proto_lexicons = {
            "Proto_West": NodeProtoLexiconState(
                node_id="Proto_West",
                hypothesis_id="h1",
                committed_at_rev=1,
                reconstructed_concept_count=55,
                total_target_concepts=60,
                unaccounted_column_rate=0.02,
                forward_exact_match_rate=0.94,
                status="verified",
            )
        }
        return {
            "nodes": nodes,
            "active_focus_node_ids": ("Proto_West", "A"),
            "branch_rules": branch_rules,
            "borrowings": borrowings,
            "archived_clades": archived,
            "open_diagnostics": diagnostics,
            "reverted_history_notes": reverts,
            "node_proto_lexicons": proto_lexicons,
        }

    ws.commit_mutation("seed_stress", "Populate dense workspace ledgers for board cap check.", _populate_dense)
    board = ws.render_working_board(context_tokens_used=180_000, compaction_count=1)

    # Hard cap <= 3,500 tokens (~14 KB)
    assert board.board_token_estimate <= 3_500
    assert estimate_board_tokens(board) <= 3_500
    assert len(board.model_dump_json().encode("utf-8")) <= 14_000

    # Tier A is 100% intact (NEVER trimmed!) with provenance badges
    rollup_ids = {r.node_id for r in board.node_rollups}
    assert rollup_ids == {"Root", "Proto_West", "A", "B", "C", "D", "Proto_South"}
    assert "[ATTESTED]" in board.topology_ascii
    assert "[LLM-RECON s2 | 3 lgs]" in board.topology_ascii
    assert "Root" in board.polytomy_nodes
    assert board.total_archived_clades == 15
    assert board.total_unresolved_donors == 10

    # Tier B caps & deterministic overflow_hints pointing to query_workspace_ledger
    assert len(board.focused_open_diagnostics) <= 5
    assert len(board.focused_archived_clade_tombstones) <= 10
    assert len(board.reverted_history_notes) <= 5
    assert board.overflow_hints
    assert any("query_workspace_ledger" in hint for hint in board.overflow_hints)


# =============================================================================
# 3. Workspace Tools: Rationale-First Ordering, Ledger Queries & Voluntary Compaction
# =============================================================================


def test_set_board_focus_query_ledger_and_voluntary_compact_context() -> None:
    registry = default_workspace_tool_registry()
    defs_by_name = {d.name: d.parameters for d in registry.definitions()}

    # Strict rationale-first key #1 and enforced minLength on mutating/milestone workspace tools
    for tool_name, cls, expected_min_len in (
        ("set_board_focus", SetBoardFocusArgs, 10),
        ("compact_context", CompactContextArgs, 12),
    ):
        raw_schema = cls.model_json_schema()
        reg_schema = defs_by_name[tool_name]
        gem_schema = _prepare_gemini_tool_parameters(reg_schema)
        for schema in (raw_schema, reg_schema, gem_schema):
            props = list(schema["properties"].keys())
            assert props[0] == "rationale", f"{tool_name} must place rationale first: {props}"
            assert schema["required"][0] == "rationale"
            assert schema["properties"]["rationale"]["minLength"] == expected_min_len
    with pytest.raises(ValidationError):
        SetBoardFocusArgs(rationale="too short", node_ids=("A",))
    with pytest.raises(ValidationError):
        CompactContextArgs(rationale="too short!!")

    # Strict omission of rationale on read-only workspace tools
    for tool_name, cls in (
        ("read_working_board", ReadWorkingBoardArgs),
        ("read_lexicon_slice", ReadLexiconSliceArgs),
        ("query_workspace_ledger", QueryWorkspaceLedgerArgs),
    ):
        for schema in (
            cls.model_json_schema(),
            defs_by_name[tool_name],
            _prepare_gemini_tool_parameters(defs_by_name[tool_name]),
        ):
            assert "rationale" not in schema["properties"]

    # Populate all 9 ledger kinds and test query_workspace_ledger pagination + filtering
    wl = _make_wordlist_input(include_promoted=True)
    ws = FamilyWorkspace(wl)

    def _seed_all_ledgers(snap, alloc):
        b1 = BorrowingAnnotation(
            borrowing_id=alloc.next_borrowing_id(),
            form_id="A:C001:1",
            taxon_id="A",
            concept_id="C001",
            status="borrowed",
            donor="?",
            rationale="Unresolved donor loan.",
        )
        b2 = BorrowingAnnotation(
            borrowing_id=alloc.next_borrowing_id(),
            form_id="C:C002:1",
            taxon_id="C",
            concept_id="C002",
            status="borrowed",
            donor="A",
            rationale="Resolved donor loan.",
        )
        shift = SemanticShiftLink(
            shift_id=alloc.next_semantic_shift_id(),
            source_concept_id="C001",
            target_concept_id="C002",
            linked_form_ids=("A:C001:1", "B:C002:1"),
            root_concept_candidates=("C001", "C002"),
            preferred_root_concept_id=None,
            rationale="Regular sound match across fire/warm.",
        )
        mp = MorphemePatternRule(
            pattern_id=alloc.next_morpheme_pattern_id(),
            language_id="A",
            pattern_kind="suffix",
            affix_segments=("t", "a"),
            affected_form_ids=("A:C001:1", "A:C002:1", "A:C003:1"),
            rationale="Verbal suffix across A.",
        )
        em = OrthographyEmendation(
            emendation_id=alloc.next_orthography_emendation_id(),
            form_id="B:C003:1",
            taxon_id="B",
            concept_id="C003",
            error_kind="digraph_typo",
            original_segments=("f", "a", "θ", "a"),
            emended_segments=("f", "a", "t", "a"),
            rationale="Verified OCR glitch in source.",
            ruling_out_untouched_retention="No sister language retains this sequence.",
            ruling_out_unrecognized_conditioning="Environment matches regular medial reflexes.",
            ruling_out_borrowing_or_analogy="No plausible donor or analogical paradigm exists.",
        )
        pr = PromotedProtoRevision(
            revision_id=alloc.next_promoted_revision_id(),
            taxon_id="Proto_South",
            concept_id="C001",
            original_segments=("p", "a", "t", "a"),
            revised_segments=("p", "o", "t", "a"),
            selected_candidate_rank=2,
            witness_form_ids_cited=("C:C001:1",),
            rationale="Sister clades polarize ambiguous vowel slot.",
            revised_at_rev=1,
        )
        arch = ArchivedCladeRecord(
            archive_id=alloc.next_archived_clade_id(),
            dissolved_node_id="Proto_AC",
            member_children=("A", "C"),
            proposed_at_rev=0,
            dissolved_at_rev=1,
            original_rationale="Shared palatalization.",
            conflict_evidence_summary="45 conflicts across P1+P2.",
            dissolution_rationale="Homoplasy.",
        )
        cg = CognateClusterState(
            cluster_id=alloc.next_cognate_cluster_id(),
            concept_id="C001",
            form_ids=("A:C001:1", "B:C001:1"),
            rationale="Cognate pair.",
        )
        rules = dict(snap.branch_rules)
        rules["Root->A"] = (
            OrderedSoundRule(rule_id="A1", dsl="p > f / _", rationale="Lenition."),
        )
        return {
            "branch_rules": rules,
            "borrowings": {"A:C001:1": b1, "C:C002:1": b2},
            "semantic_shifts": (shift,),
            "morpheme_patterns": (mp,),
            "orthography_emendations": {"B:C003:1": em},
            "promoted_proto_revisions": {"Proto_South:C001": pr},
            "archived_clades": (arch,),
            "cognate_clusters": {cg.cluster_id: cg},
            "reverted_history_notes": ("Reverted rev 3 -> rev 1: test breadcrumb",),
        }

    ws.commit_mutation("seed", "Seed all 9 workspace ledgers.", _seed_all_ledgers)

    # set_board_focus
    focus_res = registry.execute(
        LLMToolCall(
            call_id="f1",
            name="set_board_focus",
            arguments={"rationale": "Focus on language A to inspect borrowings.", "node_ids": ["A"]},
        ),
        ws,  # type: ignore[arg-type]
    )
    assert focus_res.ok, focus_res.error
    assert focus_res.result["active_focus_node_ids"] == ["A"]
    assert "board_delta" in focus_res.result
    assert "node_rollups" not in focus_res.result  # Never dumps full WorkingBoard!

    # read_working_board
    board_res = registry.execute(
        LLMToolCall(call_id="b1", name="read_working_board", arguments={}),
        ws,  # type: ignore[arg-type]
    )
    assert board_res.ok and board_res.result["active_focus_node_ids"] == ["A"]

    # query_workspace_ledger across all 9 kinds
    for kind in (
        "branch_rules",
        "borrowings",
        "semantic_shifts",
        "morpheme_patterns",
        "orthography_emendations",
        "promoted_proto_revisions",
        "archived_clades",
        "cognate_clusters",
        "reverted_history_notes",
    ):
        qres = registry.execute(
            LLMToolCall(
                call_id=f"q-{kind}",
                name="query_workspace_ledger",
                arguments={"kind": kind, "limit": 1, "offset": 0},
            ),
            ws,  # type: ignore[arg-type]
        )
        assert qres.ok, f"kind={kind}: {qres.error}"
        assert qres.result["total_count"] >= 1
        assert len(qres.result["items"]) == 1

    # unresolved_only=True on borrowings returns strictly donor == "?"
    unres_q = registry.execute(
        LLMToolCall(
            call_id="q-unres",
            name="query_workspace_ledger",
            arguments={"kind": "borrowings", "unresolved_only": True},
        ),
        ws,  # type: ignore[arg-type]
    )
    assert unres_q.ok
    assert [item["form_id"] for item in unres_q.result["items"]] == ["A:C001:1"]

    # Voluntary compact_context anti-thrash guard + clean execution inside FamilySessionOrchestrator
    calls_seen: list[str] = []

    class _VoluntaryProvider:
        model = "scripted/voluntary"
        normal_turns = 0

        def complete(self, messages, tools, *, tool_choice="auto", **kwargs):
            calls_seen.append(tool_choice)
            if any("[COMPACTION_REQUEST" in (m.content or "") for m in messages):
                assert tool_choice == "auto"
                return _response(
                    content=json.dumps(
                        {
                            "rev": ws.rev,
                            "active_hypotheses_in_flight": ["Proto_West draft settled"],
                            "ruled_out_ideas": ["Proto_AC rejected"],
                            "open_concept_puzzles": ["C001 loan stratum"],
                            "immediate_next_steps": ["Inspect language C"],
                        }
                    ),
                    input_tokens=40_000,
                )
            self.normal_turns += 1
            turn = self.normal_turns
            if turn == 1:
                # Below min_compaction_floor (120k) and no phase_completed -> MUST reject!
                return _response(
                    tool_calls=(
                        LLMToolCall(
                            call_id="cc-reject",
                            name="compact_context",
                            arguments={"rationale": "Try compacting early without phase milestone."},
                        ),
                    ),
                    input_tokens=30_000,
                )
            if turn == 2:
                # Explicit phase_completed + next_phase_focus -> accepted & compacts!
                return _response(
                    tool_calls=(
                        LLMToolCall(
                            call_id="cc-ok",
                            name="compact_context",
                            arguments={
                                "rationale": "Completed initial Proto_West survey and shifting focus to C.",
                                "phase_completed": "Proto_West initial phase completed",
                                "next_phase_focus": ["C"],
                            },
                        ),
                    ),
                    input_tokens=35_000,
                )
            return _response(content="Session paused cleanly after voluntary compaction.", input_tokens=15_000)

    orch = FamilySessionOrchestrator(_VoluntaryProvider(), ws)
    res = orch.run()
    assert res.compaction_telemetry.voluntary_compaction_count == 1
    assert res.working_board.active_focus_node_ids == ("C",)
    assert len(res.prompt_messages) == 5  # 4 post-compaction + final assistant text
    # Verify first rejected anti-thrash call appears in audit
    audit_tool_results = [
        json.loads(m.content)
        for m in res.audit_messages
        if m.role is MessageRole.TOOL and m.tool_call_id == "cc-reject"
    ]
    assert len(audit_tool_results) == 1
    assert audit_tool_results[0]["ok"] is False
    assert audit_tool_results[0]["error"]["code"] == "compaction-anti-thrash"


# =============================================================================
# 4. 4-Class Interruptibility, Mixed-Batch Prefix-Drain & Suffix Deferral
# =============================================================================


def test_4class_interruptibility_mixed_batch_prefix_drain_and_suffix_deferral() -> None:
    # Verify 4-class taxonomy across all §8.5 categories
    assert classify_tool_interruptibility("commit_node_proto_lexicon") is InterruptibilityClass.A1
    assert classify_tool_interruptibility("set_board_focus") is InterruptibilityClass.A1
    assert classify_tool_interruptibility("dissolve_clade") is InterruptibilityClass.A1
    assert classify_tool_interruptibility("revert_workspace") is InterruptibilityClass.A1
    assert classify_tool_interruptibility("compact_context") is InterruptibilityClass.A1
    assert classify_tool_interruptibility("apply_morpheme_pattern", {"dry_run": False}) is InterruptibilityClass.A1
    assert classify_tool_interruptibility("apply_morpheme_pattern", {"dry_run": True}) is InterruptibilityClass.C
    assert classify_tool_interruptibility("apply_morpheme_pattern", {}) is InterruptibilityClass.C
    assert classify_tool_interruptibility("propose_clade") is InterruptibilityClass.A2
    assert classify_tool_interruptibility("edit_branch_rules") is InterruptibilityClass.A2
    assert classify_tool_interruptibility("mark_borrowing") is InterruptibilityClass.A2
    assert classify_tool_interruptibility("emend_form_orthography") is InterruptibilityClass.A2
    assert classify_tool_interruptibility("revise_promoted_proto_form") is InterruptibilityClass.A2
    assert classify_tool_interruptibility("finalize_reconstruction") is InterruptibilityClass.B
    assert classify_tool_interruptibility("ask_linguist") is InterruptibilityClass.B
    assert classify_tool_interruptibility("survey_node_dossier") is InterruptibilityClass.C
    assert classify_tool_interruptibility("verify_family_derivation") is InterruptibilityClass.C
    assert classify_tool_interruptibility("test_proto_assembly") is InterruptibilityClass.C
    assert classify_tool_interruptibility("read_working_board") is InterruptibilityClass.C
    assert classify_tool_interruptibility("read_lexicon_slice") is InterruptibilityClass.C
    assert classify_tool_interruptibility("query_workspace_ledger") is InterruptibilityClass.C

    # Build a test registry with A2 (mark_borrowing), bulky C (verify_branch_derivation), and B (finalize_reconstruction)
    wl = _make_wordlist_input()
    ws = FamilyWorkspace(wl)
    reg = register_workspace_tools(ToolRegistry())
    exec_log: list[str] = []

    class _DummyMarkBorrowingArgs(WorkbenchModel):
        rationale: NonEmptyStr
        form_id: NonEmptyStr

    class _DummyBulkyReadArgs(WorkbenchModel):
        tag: NonEmptyStr
        size_bytes: int = Field(default=35_000, ge=1)

    class _DummyFinalizeArgs(WorkbenchModel):
        rationale: NonEmptyStr
        accept: bool = True

    class _DummyResult(WorkbenchModel):
        ok_note: str
        payload: str = ""
        accepted: bool = True

    def _handle_mark_borrowing(args, ctx, call_id):
        exec_log.append(f"mark_borrowing:{call_id}")
        a = _DummyMarkBorrowingArgs.model_validate(args)
        form = ctx.workspace.forms_by_id[a.form_id]

        def _mut(snap, alloc):
            nxt = dict(snap.borrowings)
            nxt[a.form_id] = BorrowingAnnotation(
                borrowing_id=alloc.next_borrowing_id(),
                form_id=a.form_id,
                taxon_id=form.taxon_id,
                concept_id=form.concept_id,
                status="borrowed",
                donor="?",
                rationale=a.rationale,
            )
            return {"borrowings": nxt}

        commit = ctx.workspace.commit_mutation("mark_borrowing", a.rationale, _mut)
        return _DummyResult(ok_note=f"rev={commit.rev}")

    def _handle_bulky_read(args, ctx, call_id):
        exec_log.append(f"verify_branch_derivation:{call_id}")
        a = _DummyBulkyReadArgs.model_validate(args)
        return _DummyResult(ok_note=a.tag, payload="θ" * (a.size_bytes // 2))

    def _handle_finalize(args, ctx, call_id):
        exec_log.append(f"finalize_reconstruction:{call_id}")
        a = _DummyFinalizeArgs.model_validate(args)
        return _DummyResult(ok_note="finalized", accepted=a.accept)

    reg.register(ToolSpec("mark_borrowing", "Mark borrowing (A2)", _DummyMarkBorrowingArgs, _handle_mark_borrowing))
    reg.register(ToolSpec("verify_branch_derivation", "Bulky verifier (C)", _DummyBulkyReadArgs, _handle_bulky_read))
    reg.register(ToolSpec("finalize_reconstruction", "Finalize (B)", _DummyFinalizeArgs, _handle_finalize))

    # Mixed batch at 376,000 tok: [A2(prefix), C1(18k bytes), C2(25k bytes), A2(trailing)]
    # Leading A2 drains FIRST (rev=0->1); C1+C2 crosses 388k -> ENTIRE suffix [C1, C2, A2_trailing] defers together!
    # A2_trailing MUST NOT execute before Phase A compaction!
    pre_compaction_exec_snapshot: list[str] = []

    class _MixedBatchProvider:
        model = "scripted/mixed-batch"
        turn = 0

        def complete(self, messages, tools, *, tool_choice="auto", **kwargs):
            if any("[COMPACTION_REQUEST" in (m.content or "") for m in messages):
                pre_compaction_exec_snapshot.extend(exec_log)
                # At Phase A: prefix A2 executed (rev=1), C1+C2 shadow-measured, trailing A2 NOT YET executed!
                assert ws.rev == 1
                return _response(
                    content=json.dumps(
                        {
                            "rev": ws.rev,
                            "active_hypotheses_in_flight": ["Prefix loan quarantined"],
                            "ruled_out_ideas": [],
                            "open_concept_puzzles": ["Check branch derivation"],
                            "immediate_next_steps": ["Inspect auto-delivered derivation and finalize"],
                        }
                    ),
                    input_tokens=377_000,
                )
            self.turn += 1
            if self.turn == 1:
                return _response(
                    tool_calls=(
                        LLMToolCall(
                            call_id="c-a2-prefix",
                            name="mark_borrowing",
                            arguments={"rationale": "Prefix A2 loan quarantine.", "form_id": "A:C001:1"},
                        ),
                        LLMToolCall(
                            call_id="c-read-1",
                            name="verify_branch_derivation",
                            arguments={"tag": "page1", "size_bytes": 20_000},
                        ),
                        LLMToolCall(
                            call_id="c-read-2",
                            name="verify_branch_derivation",
                            arguments={"tag": "page2", "size_bytes": 30_000},
                        ),
                        LLMToolCall(
                            call_id="c-a2-trailing",
                            name="mark_borrowing",
                            arguments={"rationale": "Trailing A2 loan quarantine.", "form_id": "A:C002:1"},
                        ),
                    ),
                    input_tokens=376_000,
                )
            # Turn 2: after compaction, Msg 3 auto-delivered [c-read-1, c-read-2, c-a2-trailing] in order!
            assert len(messages) == 4
            assert "c-read-1" in (messages[3].content or "")
            assert "c-read-2" in (messages[3].content or "")
            assert "c-a2-trailing" in (messages[3].content or "")
            assert ws.rev == 2  # trailing A2 ran cleanly in Phase B!
            return _response(
                tool_calls=(
                    LLMToolCall(
                        call_id="c-fin",
                        name="finalize_reconstruction",
                        arguments={"rationale": "All checks verified.", "accept": True},
                    ),
                ),
                input_tokens=395_000,  # Class B finalize MUST run even above 390.5k with 0 extra compactions!
            )

    orch = FamilySessionOrchestrator(_MixedBatchProvider(), ws, registry=reg)
    res = orch.run()
    assert res.finalized is True
    assert res.final_rev == 2
    assert res.compaction_telemetry.prespill_compaction_count == 1
    assert res.compaction_telemetry.emergency_compaction_count == 0
    # Prefix A2 ran before Phase A; trailing A2 did NOT run before Phase A; C1/C2 were NOT recomputed!
    assert "mark_borrowing:c-a2-prefix" in pre_compaction_exec_snapshot
    assert "mark_borrowing:c-a2-trailing" not in pre_compaction_exec_snapshot
    assert exec_log.count("verify_branch_derivation:c-read-1") == 1
    assert exec_log.count("verify_branch_derivation:c-read-2") == 1
    assert exec_log.index("mark_borrowing:c-a2-prefix") < exec_log.index("mark_borrowing:c-a2-trailing")


# =============================================================================
# 5. Shadow-Measure, Online tool_bpt EMA, 388k Pre-Spill & 330k Soft Cutpoints
# =============================================================================


def test_shadow_measure_tool_bpt_prespill_388k_and_330k_soft_cutpoints() -> None:
    # 5a. Parameterized thresholds from C
    t400 = compute_compaction_thresholds(DEFAULT_CLOUD_COMPACTION_WATERMARK_TOKENS)
    assert t400.ceiling_tokens == 400_000
    assert t400.min_compaction_floor == 120_000
    assert t400.opportunistic_soft_watermark == 330_000
    assert t400.hard_reserve_watermark == 388_000
    assert t400.emergency_stop_watermark == 390_500
    assert t400.deterministic_emergency_trim_guard == 394_000
    assert t400.deterministic_emergency_trim_target == 392_000

    t96 = compute_compaction_thresholds(LOCAL_QWEN_WATERMARK_TOKENS)
    assert t96.min_compaction_floor == 28_800
    assert t96.opportunistic_soft_watermark == 79_200
    assert t96.hard_reserve_watermark == 84_000
    assert t96.emergency_stop_watermark == 86_500
    assert t96.deterministic_emergency_trim_guard == 90_000

    # 5b. Online tool_bpt EMA strictly clamped in [1.8, 2.8] (default 2.5)
    tracker = ToolBptTracker()
    assert tracker.tool_bpt == 2.5
    # Heavy multi-byte IPA JSON (~1.4 bytes/token -> clamped at 1.8)
    for _ in range(10):
        tracker.update(delta_tool_bytes=14_000, delta_input_tokens=10_000)
    assert 1.8 <= tracker.tool_bpt < 2.0
    # Sparse ASCII JSON (~5.0 bytes/token -> clamped at 2.8)
    for _ in range(20):
        tracker.update(delta_tool_bytes=50_000, delta_input_tokens=10_000)
    assert 2.6 < tracker.tool_bpt <= 2.8

    # 5c. Zero false compactions on tiny Class C at 376k, Cutpoint 2 Pre-Spill at 376k+22k,
    #     and Cutpoint 1 Soft Zone at 350k (fires ONLY on clean Class A1, NOT Class A2!)
    wl = _make_wordlist_input()
    ws = FamilyWorkspace(wl)
    reg = register_workspace_tools(ToolRegistry())
    c_calls: list[str] = []

    class _SurveyArgs(WorkbenchModel):
        size_bytes: int = Field(ge=1)

    class _SurveyRes(WorkbenchModel):
        data: str

    def _survey(args, ctx, call_id):
        c_calls.append(call_id)
        a = _SurveyArgs.model_validate(args)
        return _SurveyRes(data="x" * a.size_bytes)

    class _A2EditArgs(WorkbenchModel):
        rationale: NonEmptyStr

    def _a2_edit(args, ctx, call_id):
        a = _A2EditArgs.model_validate(args)
        ctx.workspace.commit_mutation(
            "edit_branch_rules",
            a.rationale,
            lambda snap, _alloc: {
                "branch_rules": {
                    **snap.branch_rules,
                    "Root->A": (OrderedSoundRule(rule_id="A1", dsl="p > f / _", rationale=a.rationale),),
                }
            },
        )
        return _SurveyRes(data="ok")

    reg.register(ToolSpec("survey_node_dossier", "Class C survey", _SurveyArgs, _survey))
    reg.register(ToolSpec("edit_branch_rules", "Class A2 edit", _A2EditArgs, _a2_edit))

    class _CutpointProvider:
        model = "scripted/cutpoints"
        step = 0

        def complete(self, messages, tools, *, tool_choice="auto", **kwargs):
            if any("[COMPACTION_REQUEST" in (m.content or "") for m in messages):
                return _response(
                    content=json.dumps(
                        {
                            "rev": ws.rev,
                            "active_hypotheses_in_flight": ["Testing cutpoints"],
                            "ruled_out_ideas": [],
                            "open_concept_puzzles": [],
                            "immediate_next_steps": ["Continue"],
                        }
                    ),
                    input_tokens=360_000,
                )
            self.step += 1
            if self.step == 1:
                # 350k + Class A2 incremental edit -> MUST NOT trigger Soft-Zone Cutpoint 1!
                return _response(
                    tool_calls=(
                        LLMToolCall(
                            call_id="a2-no-soft",
                            name="edit_branch_rules",
                            arguments={"rationale": "Incremental A2 rule edit in Soft Zone."},
                        ),
                    ),
                    input_tokens=350_000,
                )
            if self.step == 2:
                # 376k + tiny Class C (~150 tok) -> 376,150 <= 388k -> ZERO false compaction!
                return _response(
                    tool_calls=(
                        LLMToolCall(
                            call_id="c-tiny",
                            name="survey_node_dossier",
                            arguments={"size_bytes": 200},
                        ),
                    ),
                    input_tokens=376_000,
                )
            if self.step == 3:
                # 376k + bulky 55,000-byte Class C (~22,000 tok) -> 398,000 > 388k -> Cutpoint 2 Pre-Spill!
                return _response(
                    tool_calls=(
                        LLMToolCall(
                            call_id="c-bulky",
                            name="survey_node_dossier",
                            arguments={"size_bytes": 55_000},
                        ),
                    ),
                    input_tokens=376_000,
                )
            if self.step == 4:
                # Now at 350k + clean Class A1 milestone (set_board_focus) -> Cutpoint 1 Soft Zone fires!
                return _response(
                    tool_calls=(
                        LLMToolCall(
                            call_id="a1-soft",
                            name="set_board_focus",
                            arguments={"rationale": "Shift focus cleanly to B at milestone.", "node_ids": ["B"]},
                        ),
                    ),
                    input_tokens=350_000,
                )
            return _response(content="Done testing cutpoints.", input_tokens=18_000)

    orch = FamilySessionOrchestrator(_CutpointProvider(), ws, registry=reg)
    res = orch.run()
    assert res.compaction_telemetry.prespill_compaction_count == 1
    assert res.compaction_telemetry.soft_compaction_count == 1
    assert res.compaction_telemetry.total_compactions == 2
    assert c_calls == ["c-tiny", "c-bulky"]  # c-bulky executed ONCE (shadow-measured then auto-delivered!)

    # 5d. Deterministic emergency trim guard (>= 394,000) stubs oldest heavy TOOL message via orchestrator helper
    heavy_msgs = [
        LLMMessage(role=MessageRole.SYSTEM, content="sys"),
        LLMMessage(role=MessageRole.USER, content="wordlist"),
        LLMMessage(
            role=MessageRole.ASSISTANT,
            tool_calls=(LLMToolCall(call_id="old-1", name="get_alignments", arguments={"concept_ids": ["C001"]}),),
        ),
        LLMMessage(
            role=MessageRole.TOOL,
            tool_call_id="old-1",
            name="get_alignments",
            content=json.dumps({"ok": True, "result": {"huge": "a" * 30_000}}),
        ),
        LLMMessage(role=MessageRole.ASSISTANT, content="working"),
        LLMMessage(role=MessageRole.USER, content="next"),
    ]
    stubbed, saved_tok = apply_deterministic_emergency_trim(
        heavy_msgs,
        current_tokens=396_000,
        thresholds=t400,
        tool_bpt=2.5,
        tool_call_args_by_id={"old-1": {"concept_ids": ["C001"]}},
    )
    assert stubbed == 1
    assert 396_000 - saved_tok < t400.deterministic_emergency_trim_target
    parsed_stub = json.loads(heavy_msgs[3].content or "{}")
    assert parsed_stub["compacted"] is True
    assert parsed_stub["compaction_kind"] == "deterministic_emergency_trim"


# =============================================================================
# 6. KV-Cache tool_choice="none" Handshake, 4-Message ~18k Reset & Wire Safety
# =============================================================================


def test_kv_cache_tool_choice_none_handshake_and_4msg_18k_reset() -> None:
    wl = _make_wordlist_input(n_concepts=30)
    ws = FamilyWorkspace(wl)
    reg = default_workspace_tool_registry()

    # CompactionNotebook rejects verbatim WorkingBoard dumps and > 3,000 tokens
    with pytest.raises(ValidationError, match="WorkingBoard"):
        CompactionNotebook(
            rev=0,
            active_hypotheses_in_flight=('Copied "node_rollups": [...] table',),
            immediate_next_steps=("Next",),
        )
    with pytest.raises(ValidationError, match="3000"):
        CompactionNotebook(
            rev=0,
            active_hypotheses_in_flight=("x" * 10_000,),
            immediate_next_steps=("Next",),
        )

    observed_requests: list[dict[str, Any]] = []

    class _KvCacheProvider:
        model = "scripted/kv-cache"
        phase_a_attempts = 0
        normal_turns = 0

        def complete(self, messages, tools, *, tool_choice="auto", **kwargs):
            observed_requests.append(
                {
                    "messages": list(messages),
                    "tool_names": [t.name for t in tools],
                    "tool_choice": tool_choice,
                }
            )
            if any("[COMPACTION_REQUEST" in (m.content or "") for m in messages):
                self.phase_a_attempts += 1
                if self.phase_a_attempts == 1:
                    # Attempt 0 uses KV-cache-safe tool_choice="auto"; emit a stray tool call
                    # without notebook text to verify escalation to attempt 1 tool_choice="none".
                    return _response(
                        tool_calls=(
                            LLMToolCall(
                                call_id="stray-phase-a",
                                name="read_working_board",
                                arguments={},
                            ),
                        ),
                        input_tokens=389_000,
                    )
                if tool_choice == "none":
                    # Simulate backend HTTP 400 rejecting tool_choice="none" -> must gracefully fall back to "auto"!
                    raise ProviderError(
                        "tool_choice='none' rejected",
                        metadata=ProviderFailureMetadata(
                            kind=ProviderFailureKind.AUTH,
                            http_status=400,
                            structured_code="invalid_argument",
                            retryable=False,
                            response_state="rejected",
                        ),
                    )
                return _response(
                    content=json.dumps(
                        {
                            "rev": ws.rev,
                            "active_hypotheses_in_flight": ["Testing Proto_West labial shift"],
                            "ruled_out_ideas": ["Proto_AC homoplasy"],
                            "open_concept_puzzles": ["C012 vocalism"],
                            "immediate_next_steps": ["Use refreshed WorkingBoard in Msg 3"],
                        }
                    ),
                    input_tokens=389_000,
                )
            self.normal_turns += 1
            if self.normal_turns == 1:
                # At 387,500 tok, read_working_board (~2k tok) breaches 388k -> deferred & deduplicated!
                return _response(
                    tool_calls=(
                        LLMToolCall(
                            call_id="rwb-1",
                            name="read_working_board",
                            arguments={},
                        ),
                    ),
                    input_tokens=387_500,
                )
            return _response(content="Ready after crisp 4-message reset.", input_tokens=16_500)

    orch = FamilySessionOrchestrator(_KvCacheProvider(), ws, registry=reg)
    res = orch.run()
    assert res.compaction_telemetry.prespill_compaction_count == 1

    # Verify IDENTICAL tools=definitions across normal turn and Phase A (KV-cache safe!)
    expected_tools = [d.name for d in reg.definitions()]
    assert all(req["tool_names"] == expected_tools for req in observed_requests)
    # Phase A uses KV-cache-safe tool_choice="auto" on attempt 0, escalates to "none" on stray tool call,
    # and falls back cleanly to "auto" when the backend rejects "none" with HTTP 400.
    assert observed_requests[1]["tool_choice"] == "auto"
    assert observed_requests[2]["tool_choice"] == "none"
    assert observed_requests[3]["tool_choice"] == "auto"

    # Phase A closed deferred rwb-1 with ~35-tok stub without touching Msg 0..1
    # and attached [COMPACTION_REQUEST] onto the trailing TOOL message (zero new USER messages!)
    phase_a_msgs = observed_requests[1]["messages"]
    assert phase_a_msgs[0].role is MessageRole.SYSTEM
    assert phase_a_msgs[1].role is MessageRole.USER
    assert sum(1 for m in phase_a_msgs if m.role is MessageRole.USER) == 1
    stub_msg = next(m for m in phase_a_msgs if m.role is MessageRole.TOOL and m.tool_call_id == "rwb-1")
    stub_json_part, sep, _compact_part = (stub_msg.content or "").partition("\n\n[COMPACTION_REQUEST")
    assert sep == "\n\n[COMPACTION_REQUEST"
    stub_payload = json.loads(stub_json_part)
    assert stub_payload["deferred_for_compaction"] is True
    assert len(stub_json_part.encode("utf-8")) < 260
    # Lossless audit log still preserves the pure unmutated deferred stub JSON
    audit_stub = next(m for m in res.audit_messages if m.role is MessageRole.TOOL and m.tool_call_id == "rwb-1")
    assert json.loads(audit_stub.content or "{}")["deferred_for_compaction"] is True
    assert len((audit_stub.content or "").encode("utf-8")) < 260

    # Post-compaction Turn 2 saw EXACTLY 4 strictly alternating messages: SYSTEM -> USER -> ASSISTANT -> USER
    post_reset_msgs = observed_requests[4]["messages"]
    assert [m.role for m in post_reset_msgs] == [
        MessageRole.SYSTEM,
        MessageRole.USER,
        MessageRole.ASSISTANT,
        MessageRole.USER,
    ]
    assert post_reset_msgs[2].tool_calls == ()
    msg3_text = post_reset_msgs[3].content or ""
    assert "### (1) WorkingBoard [rev=0]" in msg3_text
    assert "### (2) ActiveRuntimeHandles" in msg3_text
    assert "### (3) Verbatim HumanInterventionsLog" in msg3_text
    assert "### (4) [AUTO_DELIVERED_QUEUED_TOOL_RESULTS]" in msg3_text
    # read_working_board deduplicated to a 1-line pointer rather than duplicating 3.5k tok!
    assert '"status":"pointer_to_board"' in msg3_text
    assert msg3_text.count('"node_rollups"') == 1

    # Total 4-message post-compaction base stays well under 18,000 tokens
    post_reset_est = len(
        json.dumps([m.model_dump(mode="json") for m in post_reset_msgs], separators=(",", ":")).encode("utf-8")
    ) // 3
    assert post_reset_est <= 18_000

    # messages.audit retained 100% raw uncompacted history (more messages than prompt!)
    assert len(res.audit_messages) > len(res.prompt_messages)

    # Wire safety across Gemini 3, Gemma 4 ReasoningHistory, Anthropic, and OpenAI
    for model_name, rh in (
        ("gemini/gemini-3-flash-preview", None),
        ("openai/gemma-4-27b", ReasoningHistory(budget_tokens=1024)),
        ("anthropic/claude-sonnet-4-5", None),
        ("openai/gpt-5", None),
    ):
        provider = LiteLLMProvider(model_name, reasoning_history=rh)
        wire = provider._messages_payload(post_reset_msgs)
        assert [m["role"] for m in wire] == ["system", "user", "assistant", "user"]
        assert "tool_calls" not in wire[2]
        assert "reasoning_content" not in wire[2]


# =============================================================================
# 7. Human-Reply Shield, Verbatim Log & Mid-Compaction HITL Race Guard
# =============================================================================


def test_human_reply_shield_verbatim_log_and_mid_compaction_hitl_cancel() -> None:
    # 7a. 1-Turn Human-Reply Shield suppresses Soft-Zone compaction on responsive turn, then preserves verbatim!
    wl = _make_wordlist_input()
    ws = FamilyWorkspace(wl)
    reg = default_workspace_tool_registry()
    queued_hitl: list[HumanInterventionMessage] = [
        HumanInterventionMessage(
            intervention_id="hitl1",
            timestamp_utc="2026-12-18T16:00:00Z",
            source="cli_live",
            text="Check P1 and P2 carefully: (A, C) looks like parallel palatalization, NOT a clade.",
        )
    ]

    def _drain_once() -> list[HumanInterventionMessage]:
        out = list(queued_hitl)
        queued_hitl.clear()
        return out

    seen_after_compaction: list[str] = []

    class _ShieldProvider:
        model = "scripted/shield"
        step = 0

        def complete(self, messages, tools, *, tool_choice="auto", **kwargs):
            if any("[COMPACTION_REQUEST" in (m.content or "") for m in messages):
                return _response(
                    content=json.dumps(
                        {
                            "rev": ws.rev,
                            "active_hypotheses_in_flight": ["Following linguist hint on P1/P2"],
                            "ruled_out_ideas": [],
                            "open_concept_puzzles": [],
                            "immediate_next_steps": ["Inspect B next"],
                        }
                    ),
                    input_tokens=352_000,
                )
            self.step += 1
            if self.step == 1:
                # Turn 1 has [HUMAN_LINGUIST_INTERVENTION id=hitl1] at 350k -> responsive A1 MUST NOT Soft-Zone compact!
                assert any("Check P1 and P2 carefully" in (m.content or "") for m in messages)
                return _response(
                    tool_calls=(
                        LLMToolCall(
                            call_id="shield-a1-1",
                            name="set_board_focus",
                            arguments={"rationale": "Respond to human note by focusing A and C.", "node_ids": ["A", "C"]},
                        ),
                    ),
                    input_tokens=350_000,
                )
            if self.step == 2:
                # Shield prevented Soft-Zone on Turn 1, so messages were NOT compacted yet (> 4 messages)!
                assert len(messages) > 4
                # Now on Turn 2, shield is cleared -> clean Class A1 triggers Soft-Zone Cutpoint 1!
                return _response(
                    tool_calls=(
                        LLMToolCall(
                            call_id="shield-a1-2",
                            name="set_board_focus",
                            arguments={"rationale": "Shift focus to B now that A/C checked.", "node_ids": ["B"]},
                        ),
                    ),
                    input_tokens=352_000,
                )
            # Turn 3: after Soft-Zone compaction, hitl1 MUST appear VERBATIM in Section (3) of Msg 3!
            assert len(messages) == 4
            seen_after_compaction.append(messages[3].content or "")
            return _response(content="Verified verbatim human intervention after compaction.", input_tokens=15_000)

    orch = FamilySessionOrchestrator(_ShieldProvider(), ws, registry=reg, hitl_drain_fn=_drain_once)
    res = orch.run()
    assert res.compaction_telemetry.soft_compaction_count == 1
    assert len(seen_after_compaction) == 1
    assert (
        "Check P1 and P2 carefully: (A, C) looks like parallel palatalization, NOT a clade."
        in seen_after_compaction[0]
    )

    # 7b. Mid-Compaction HITL Race Guard:
    #     Human intervenes DURING Phase A -> deferred mutating call CANCELLED, read-only call STILL delivered!
    ws2 = FamilyWorkspace(_make_wordlist_input())
    reg2 = register_workspace_tools(ToolRegistry())
    mid_queue: list[HumanInterventionMessage] = []
    mut_executed: list[str] = []

    class _BulkyCArgs(WorkbenchModel):
        size_bytes: int = 55_000

    class _MutA2Args(WorkbenchModel):
        rationale: NonEmptyStr

    class _Out(WorkbenchModel):
        val: str

    reg2.register(
        ToolSpec(
            "verify_family_derivation",
            "Bulky Class C",
            _BulkyCArgs,
            lambda a, c, cid: _Out(val="z" * _BulkyCArgs.model_validate(a).size_bytes),
        )
    )
    reg2.register(
        ToolSpec(
            "propose_clade",
            "Mutating Class A2",
            _MutA2Args,
            lambda a, c, cid: (mut_executed.append(cid) or _Out(val="mutated")),
        )
    )

    captured_msg3: list[str] = []

    class _MidHitlProvider:
        model = "scripted/mid-hitl"
        turn = 0

        def complete(self, messages, tools, *, tool_choice="auto", **kwargs):
            if any("[COMPACTION_REQUEST" in (m.content or "") for m in messages):
                # Simulate human pressing Pause+Inject MID-COMPACTION while Phase A is running!
                mid_queue.append(
                    HumanInterventionMessage(
                        intervention_id="hitl2",
                        timestamp_utc="2026-12-18T16:05:00Z",
                        source="cli_live",
                        text="STOP! Do NOT propose that clade yet; inspect loans in A first.",
                    )
                )
                return _response(
                    content=json.dumps(
                        {
                            "rev": ws2.rev,
                            "active_hypotheses_in_flight": ["Waiting for derivation"],
                            "ruled_out_ideas": [],
                            "open_concept_puzzles": [],
                            "immediate_next_steps": ["Review results"],
                        }
                    ),
                    input_tokens=377_000,
                )
            self.turn += 1
            if self.turn == 1:
                return _response(
                    tool_calls=(
                        LLMToolCall(
                            call_id="c-bulky-read",
                            name="verify_family_derivation",
                            arguments={"size_bytes": 55_000},
                        ),
                        LLMToolCall(
                            call_id="m-deferred-mut",
                            name="propose_clade",
                            arguments={"rationale": "Tentative clade after derivation."},
                        ),
                    ),
                    input_tokens=376_000,
                )
            captured_msg3.append(messages[3].content or "")
            return _response(content="Respected mid-compaction HITL cancellation.", input_tokens=20_000)

    def _drain_mid() -> list[HumanInterventionMessage]:
        out = list(mid_queue)
        mid_queue.clear()
        return out

    orch2 = FamilySessionOrchestrator(_MidHitlProvider(), ws2, registry=reg2, hitl_drain_fn=_drain_mid)
    res2 = orch2.run()
    assert res2.compaction_telemetry.prespill_compaction_count == 1
    # Deferred mutating call was CANCELLED (NEVER executed!), while read-only Class C result WAS delivered!
    assert mut_executed == []
    assert len(captured_msg3) == 1
    msg3 = captured_msg3[0]
    assert "STOP! Do NOT propose that clade yet; inspect loans in A first." in msg3
    assert '"call_id":"c-bulky-read"' in msg3 and '"status":"delivered"' in msg3
    assert '"call_id":"m-deferred-mut"' in msg3
    assert '"status":"cancelled_due_to_mid_compaction_human_intervention"' in msg3


# =============================================================================
# 8. Delta & Exception-First Payload Defaults + Provider _harness Guard
# =============================================================================


def test_delta_and_exception_first_payload_defaults(tmp_path: Path) -> None:
    # 8a. test_proto_assembly defaults to detail="delta_and_residuals" when base_hypothesis_id is passed
    lex_a = LanguageLexicon(
        variety_id="A",
        name="Lang A",
        forms=(
            LexicalForm(form_id="A:c1", variety_id="A", concept_id="c1", segments=("p", "a")),
            LexicalForm(form_id="A:c2", variety_id="A", concept_id="c2", segments=("p", "i")),
            LexicalForm(form_id="A:c3", variety_id="A", concept_id="c3", segments=("k", "a")),
            LexicalForm(form_id="A:c4", variety_id="A", concept_id="c4", segments=("m", "u")),
            LexicalForm(form_id="A:c5", variety_id="A", concept_id="c5", segments=("n", "a")),
        ),
    )
    lex_b = LanguageLexicon(
        variety_id="B",
        name="Lang B",
        forms=(
            LexicalForm(form_id="B:c1", variety_id="B", concept_id="c1", segments=("f", "a")),
            LexicalForm(form_id="B:c2", variety_id="B", concept_id="c2", segments=("f", "i")),
            LexicalForm(form_id="B:c3", variety_id="B", concept_id="c3", segments=("k", "a")),
            LexicalForm(form_id="B:c4", variety_id="B", concept_id="c4", segments=("m", "u")),
            LexicalForm(form_id="B:c5", variety_id="B", concept_id="c5", segments=("n", "a")),
        ),
    )
    ctx = AgentContext(node_id="PROTO", child_lexicons=(lex_a, lex_b), aligner=LingPyAligner())
    reg = default_tool_registry(inventory_protocol="stored-hypothesis")

    survey = reg.execute(
        LLMToolCall(
            call_id="s1",
            name="summarize_correspondences",
            arguments={"reading": "local", "min_support": 1, "limit": 50},
        ),
        ctx,
    )
    assert survey.ok
    sets = survey.result["sets"]
    # Initial draft (base_hypothesis_id=None) keeps backward-compatible detail="summary" (no delta_summary)
    non_pf = [
        {
            "set_id": s["set_id"],
            "proto_segment": s["segments"][0],
            "confidence": 0.95,
            "rationale": "Identity match.",
        }
        for s in sets
        if s["segments"] != ["p", "f"]
    ]
    base_res = reg.execute(
        LLMToolCall(
            call_id="asm-base",
            name="test_proto_assembly",
            arguments={
                "choices": non_pf,
                "residue_policy": "retain_from_witness",
                "residue_witness_child_id": "A",
            },
        ),
        ctx,
    )
    assert base_res.ok, base_res.error
    assert "delta_summary" not in base_res.result
    assert len(base_res.result["concepts"]) == 5
    h1 = base_res.result["hypothesis_id"]

    # Incremental patch with base_hypothesis_id and omitted detail -> defaults to delta_and_residuals!
    pf_choices = [
        {
            "set_id": s["set_id"],
            "proto_segment": "p",
            "confidence": 0.9,
            "rationale": "Lenition p > f in B.",
            "directionality_rationale": "Voiceless stop lenition is natural.",
        }
        for s in sets
        if s["segments"] == ["p", "f"]
    ]
    delta_res = reg.execute(
        LLMToolCall(
            call_id="asm-delta",
            name="test_proto_assembly",
            arguments={"base_hypothesis_id": h1, "choices": pf_choices},
        ),
        ctx,
    )
    assert delta_res.ok, delta_res.error
    ds = delta_res.result["delta_summary"]
    assert ds["detail_mode"] == "delta_and_residuals"
    assert ds["base_hypothesis_id"] == h1
    assert set(ds["changed_concept_ids"]) == {"c1", "c2"}
    assert ds["unchanged_passing_omitted_count"] == 3
    assert {c["concept_id"] for c in delta_res.result["concepts"]} == {"c1", "c2"}

    # Explicit detail="summary" on base_hypothesis_id still returns all 5 concepts
    explicit_sum = reg.execute(
        LLMToolCall(
            call_id="asm-sum",
            name="test_proto_assembly",
            arguments={"base_hypothesis_id": h1, "choices": pf_choices, "detail": "summary"},
        ),
        ctx,
    )
    assert explicit_sum.ok
    assert "delta_summary" not in explicit_sum.result
    assert len(explicit_sum.result["concepts"]) == 5
    assert len(json.dumps(delta_res.result)) < len(json.dumps(explicit_sum.result))

    # Stored validation handle remains 100% commit-ready!
    commit = reg.execute(
        LLMToolCall(
            call_id="commit-1",
            name="commit_reconstruction",
            arguments={
                "node_id": "PROTO",
                "summary": "Committed delta-patched hypothesis.",
                "hypothesis_id": delta_res.result["hypothesis_id"],
                "anomalies": [],
            },
        ),
        ctx,
    )
    assert commit.ok, commit.error

    # 8b. Exception-first derivation payload defaults (failures_only=True, include_passing=False, no rationale)
    branch_args = VerifyBranchDerivationArgs(parent_id="Root", child_id="A")
    family_args = VerifyFamilyDerivationArgs()
    assert branch_args.failures_only is True and branch_args.include_passing is False
    assert branch_args.effective_failures_only is True
    assert family_args.failures_only is True and family_args.include_passing is False
    assert "rationale" not in VerifyBranchDerivationArgs.model_json_schema()["properties"]
    assert "rationale" not in VerifyFamilyDerivationArgs.model_json_schema()["properties"]

    entries = [
        {"concept_id": f"C{i:03d}", "exact_match": i != 7, "observed": "fað", "predicted": "fað" if i != 7 else "faθ"}
        for i in range(1, 21)
    ]
    compact_derivation = filter_derivation_entries_exception_first(entries)
    assert compact_derivation["exact_match_count"] == 19
    assert compact_derivation["failure_count"] == 1
    assert compact_derivation["omitted_passing_count"] == 19
    assert "passing" not in compact_derivation
    assert [r["concept_id"] for r in compact_derivation["residuals"]] == ["C007"]

    full_derivation = filter_derivation_entries_exception_first(entries, include_passing=True)
    assert full_derivation["failures_only"] is False
    assert len(full_derivation["passing"]) == 19

    # 8c. Provider _harness stripping & ceiling safety checks (C <= 0.80*W, C+max_tokens <= 0.90*W)
    cfg_path = tmp_path / "provider.json"
    cfg_path.write_text(
        json.dumps(
            {
                "max_tokens": 49_152,
                "_harness": {
                    "context_window_tokens": 1_000_000,
                    "default_compaction_watermark_tokens": 400_000,
                },
            }
        ),
        encoding="utf-8",
    )
    stripped, harness = load_provider_options_and_harness(cfg_path)
    assert "_harness" not in stripped
    assert stripped == {"max_tokens": 49_152}
    assert harness == HarnessProviderConfig(
        context_window_tokens=1_000_000,
        default_compaction_watermark_tokens=400_000,
    )
    assert "_harness" not in load_provider_options(cfg_path)

    # LiteLLMProvider also strips _harness defensively if passed directly
    captured_kwargs: dict[str, Any] = {}

    def _fake_completion(**kwargs):
        captured_kwargs.update(kwargs)
        return {
            "choices": [{"finish_reason": "stop", "message": {"content": "ok", "tool_calls": []}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
        }

    prov = LiteLLMProvider(
        "openai/test-model",
        completion_kwargs={
            "max_tokens": 16_384,
            "_harness": {
                "context_window_tokens": 128_000,
                "default_compaction_watermark_tokens": 96_000,
            },
        },
        completion_fn=_fake_completion,
    )
    assert "_harness" not in prov.completion_kwargs
    prov.complete([LLMMessage(role=MessageRole.USER, content="hi")], ())
    assert "_harness" not in captured_kwargs

    # Reject C > 0.80 * context_window_tokens and C + max_tokens > 0.90 * context_window_tokens
    with pytest.raises(ValueError, match="80%"):
        extract_harness_config(
            {
                "max_tokens": 8_192,
                "_harness": {
                    "context_window_tokens": 100_000,
                    "default_compaction_watermark_tokens": 85_000,
                },
            }
        )
    with pytest.raises(ValueError, match="90%"):
        extract_harness_config(
            {
                "max_tokens": 16_000,
                "_harness": {
                    "context_window_tokens": 100_000,
                    "default_compaction_watermark_tokens": 78_000,
                },
            }
        )


# =============================================================================
# 9. Resume Legacy v3 256k -> 400k & FamilyCheckpoint v4.0 Workspace Resume
# =============================================================================


def test_resume_v3_256k_to_400k_and_v4_workspace_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert CHECKPOINT_SCHEMA_VERSION == CHECKPOINT_SCHEMA_VERSION_V4 == "4.0"
    assert cli.COMPACTION_COMPONENT in cli.ADVISORY_CONFIGURATION_COMPONENTS

    # 9a. Unified family session budget resolution vs fixed-tree preservation
    assert resolve_family_session_budgets() == (DEFAULT_FAMILY_MAX_TURNS, DEFAULT_FAMILY_MAX_TOOL_CALLS)
    assert resolve_family_session_budgets(max_total_cost_usd=5.0) == (None, 320)
    assert resolve_family_session_budgets(max_run_seconds=1800.0) == (None, 320)
    assert resolve_family_session_budgets(max_turns="none", max_turns_explicit=True, max_tool_calls="0", max_tool_calls_explicit=True) == (None, None)

    fixed_args = cli._parser().parse_args(["infer", "--input", "x.json", "--model", "m", "--no-preflight"])
    assert fixed_args.mode == "fixed-tree"
    assert fixed_args.max_turns == 24
    assert fixed_args.max_tool_calls == 64

    # 9b. Resume legacy v3.0 (256,000) fixed-tree checkpoint cleanly at 400,000 via --resume-compaction-watermark-tokens!
    payload = WorkbenchPayload(
        newick="((A,B)AB,C)ROOT;",
        lexicons=(
            LanguageLexicon(variety_id="A", name="A", forms=(LexicalForm(form_id="A:1", variety_id="A", concept_id="one", segments=("p", "a")),)),
            LanguageLexicon(variety_id="B", name="B", forms=(LexicalForm(form_id="B:1", variety_id="B", concept_id="one", segments=("p", "a")),)),
            LanguageLexicon(variety_id="C", name="C", forms=(LexicalForm(form_id="C:1", variety_id="C", concept_id="one", segments=("p", "a")),)),
        ),
    )
    in_path = tmp_path / "tiny.payload.json"
    in_path.write_text(payload.model_dump_json(indent=2), encoding="utf-8")
    ckpt_path = tmp_path / "checkpoint.json"
    out_path = tmp_path / "result.json"
    traj_path = tmp_path / "trajectories.jsonl"
    events_path = tmp_path / "events.jsonl"

    def _fake_fixed_tree_complete(self, messages, tools, **kwargs):
        user_text = messages[1].content or ""
        node_id = "AB" if '"node_id": "AB"' in user_text else "ROOT"
        if len(messages) == 2:
            call = LLMToolCall(
                call_id=f"asm-{node_id}",
                name="test_proto_assembly",
                arguments={"choices": [], "residue_policy": "drop"},
            )
        else:
            prev = json.loads(messages[-1].content or "{}")
            call = LLMToolCall(
                call_id=f"com-{node_id}",
                name="commit_reconstruction",
                arguments={
                    "node_id": node_id,
                    "summary": f"Identity commit for {node_id}.",
                    "hypothesis_id": prev["result"]["hypothesis_id"],
                    "anomalies": [],
                },
            )
        return _response(tool_calls=(call,), input_tokens=1_200)

    monkeypatch.setattr(LiteLLMProvider, "complete", _fake_fixed_tree_complete)

    # Stage 1: stop after AB at 256,000 and rewrite checkpoint schema_version="3.0" without compaction_watermark_tokens in operational_settings (true legacy v3!)
    cli.main(
        [
            "infer",
            "--input", str(in_path),
            "--model", "openai/test-model",
            "--no-preflight",
            "--compaction-watermark-tokens", "256000",
            "--stop-after-node", "AB",
            "--checkpoint", str(ckpt_path),
            "--output", str(out_path),
            "--trajectories", str(traj_path),
            "--events", str(events_path),
            "--quiet",
        ]
    )
    raw_ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
    raw_ckpt["schema_version"] = CHECKPOINT_SCHEMA_VERSION_V3
    raw_ckpt["operational_settings"].pop("compaction_watermark_tokens", None)
    raw_ckpt["configuration_components"].pop(cli.COMPACTION_COMPONENT, None)
    ckpt_path.write_text(json.dumps(raw_ckpt, indent=2), encoding="utf-8")
    orig_sha = raw_ckpt["configuration_sha256"]

    # Stage 2: --resume legacy v3 256k checkpoint at 400k!
    cli.main(
        [
            "infer",
            "--input", str(in_path),
            "--model", "openai/test-model",
            "--no-preflight",
            "--compaction-watermark-tokens", "256000",
            "--resume-compaction-watermark-tokens", "400000",
            "--resume",
            "--checkpoint", str(ckpt_path),
            "--output", str(out_path),
            "--trajectories", str(traj_path),
            "--events", str(events_path),
            "--quiet",
        ]
    )
    assert out_path.exists()
    summary = json.loads((tmp_path / "run_summary.json").read_text(encoding="utf-8"))
    assert summary["configuration_sha256"] == orig_sha
    assert summary["compaction_watermark_tokens"] == 400_000
    assert summary["compaction"]["compaction_watermark_tokens"] == 400_000
    event_lines = [json.loads(line) for line in events_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert any(
        ev.get("kind") == "resume_settings_changed"
        and ev.get("details", {}).get("component") == cli.COMPACTION_COMPONENT
        and ev.get("details", {}).get("current_compaction_watermark_tokens") == 400_000
        for ev in event_lines
    )

    # Probe helper forwards --resume-compaction-watermark-tokens cleanly
    assert probe_mod.DEFAULT_CLOUD_COMPACTION_WATERMARK_TOKENS == 400_000
    probe_args = probe_mod._build_parser().parse_args(
        ["run-stage2-resume", "--resume-compaction-watermark-tokens", "400000", "--dry-run"]
    )
    assert probe_args.resume_compaction_watermark_tokens == 400_000

    # 9c. FamilyCheckpoint v4.0 blind-workspace full roundtrip & CLI --mode blind-workspace --resume!
    wl_path = tmp_path / "wordlist.json"
    wl_obj = _make_wordlist_input(
        prompt_priors=InitialPromptPriors(free_text="Check whether A and B share *p > f.")
    )
    wl_path.write_text(wl_obj.model_dump_json(indent=2), encoding="utf-8")
    ws_ckpt_path = tmp_path / "ws_checkpoint.json"
    ws_out_path = tmp_path / "ws_result.json"

    ws_calls = {"count": 0, "resumed": False, "resumed_calls": 0}

    def _fake_blind_complete(self, messages, tools, *, tool_choice="auto", **kwargs):
        ws_calls["count"] += 1
        if not ws_calls["resumed"]:
            if ws_calls["count"] == 1:
                return _response(
                    tool_calls=(
                        LLMToolCall(
                            call_id="ws-focus-1",
                            name="set_board_focus",
                            arguments={"rationale": "Focus on language A to inspect reflexes.", "node_ids": ["A"]},
                        ),
                    ),
                    input_tokens=4_000,
                )
            # End first run after Turn 1's tool call (exhausting require_explicit_finalize retries) so we can test --resume from rev=1!
            return _response(content="Pausing after rev=1.", input_tokens=4_500)
        ws_calls["resumed_calls"] += 1
        if ws_calls["resumed_calls"] == 1:
            # Resumed session: verify prior conversation + rev=1 focus survived!
            return _response(
                tool_calls=(
                    LLMToolCall(
                        call_id="ws-focus-2",
                        name="set_board_focus",
                        arguments={"rationale": "Now focus on B after resuming v4.0 checkpoint.", "node_ids": ["B"]},
                    ),
                ),
                input_tokens=5_000,
            )
        return _response(content="Completed resumed v4.0 session.", input_tokens=5_500)

    monkeypatch.setattr(LiteLLMProvider, "complete", _fake_blind_complete)

    cli.main(
        [
            "infer",
            "--mode", "blind-workspace",
            "--input", str(wl_path),
            "--model", "openai/test-model",
            "--no-preflight",
            "--max-total-cost-usd", "5.0",
            "--checkpoint", str(ws_ckpt_path),
            "--output", str(ws_out_path),
            "--quiet",
        ]
    )
    loaded_v4 = CheckpointStore(ws_ckpt_path).load()
    assert loaded_v4.schema_version == "4.0"
    assert loaded_v4.workspace_session is not None
    assert loaded_v4.workspace_session.latest_snapshot.rev == 1
    assert loaded_v4.workspace_session.active_focus_node_ids == ("A",)
    assert len(loaded_v4.workspace_session.delta_journal) == 1
    assert len(loaded_v4.workspace_session.prompt_messages) > 2
    assert len(loaded_v4.workspace_session.audit_messages) >= len(loaded_v4.workspace_session.prompt_messages)
    ws_summary1 = json.loads((tmp_path / "run_summary.json").read_text(encoding="utf-8"))
    assert ws_summary1["effective_limits"]["max_turns"] is None  # auto-None when cost cap supplied!
    assert ws_summary1["compaction_watermark_tokens"] == 400_000

    # Resume the exact v4.0 checkpoint and advance rev=1 -> rev=2!
    ws_calls["resumed"] = True
    cli.main(
        [
            "infer",
            "--mode", "blind-workspace",
            "--input", str(wl_path),
            "--model", "openai/test-model",
            "--no-preflight",
            "--max-total-cost-usd", "5.0",
            "--resume",
            "--checkpoint", str(ws_ckpt_path),
            "--output", str(ws_out_path),
            "--quiet",
        ]
    )
    loaded_v4_after = CheckpointStore(ws_ckpt_path).load()
    assert loaded_v4_after.workspace_session is not None
    assert loaded_v4_after.workspace_session.latest_snapshot.rev == 2
    assert loaded_v4_after.workspace_session.active_focus_node_ids == ("B",)
    # All historical snapshots rev=0, 1, 2 reconstruct losslessly from v4.0 checkpoint!
    rehydrated_ws = FamilyWorkspace.from_checkpoint_state(
        loaded_v4_after.workspace_session.wordlist_input,
        latest_snapshot=loaded_v4_after.workspace_session.latest_snapshot,
        delta_journal=loaded_v4_after.workspace_session.delta_journal,
        id_counters=loaded_v4_after.workspace_session.id_counters,
    )
    assert rehydrated_ws.get_snapshot(0).active_focus_node_ids == ("Root",)
    assert rehydrated_ws.get_snapshot(1).active_focus_node_ids == ("A",)
    assert rehydrated_ws.get_snapshot(2).active_focus_node_ids == ("B",)


# =============================================================================
# 10. Hard Invariant: Zero Turn-Countdown or Wrap-Up Pressure Nudges
# =============================================================================


def test_no_turn_countdown_nudges() -> None:
    forbidden_patterns = (
        r"turns?\s+(?:left|remaining)",
        r"final\s+turn",
        r"last\s+turn",
        r"running\s+out\s+of\s+turns",
        r"wrap\s+up\s+now",
        r"commit\s+immediately\s+before\s+turn",
        r"turn\s+\d+\s+of\s+\d+",
    )
    combined_re = re.compile("|".join(forbidden_patterns), re.IGNORECASE)

    # 1. Static check on default instructions and orchestrator/compaction modules
    assert not combined_re.search(DEFAULT_FAMILY_SYSTEM_INSTRUCTIONS)
    root = Path(__file__).resolve().parents[2]
    for rel_path in (
        "cognate_reconstruction/agent/family_orchestrator.py",
        "cognate_reconstruction/agent/compaction.py",
    ):
        source = (root / rel_path).read_text(encoding="utf-8")
        assert not combined_re.search(source), f"Countdown/pressure text found in {rel_path}"

    # 2. Dynamic check: run all the way up to max_turns=4 and inspect EVERY message sent to provider
    wl = _make_wordlist_input()
    ws = FamilyWorkspace(wl)
    seen_all_messages: list[LLMMessage] = []

    class _LoopingProvider:
        model = "scripted/countdown-check"
        n = 0

        def complete(self, messages, tools, *, tool_choice="auto", **kwargs):
            seen_all_messages.extend(messages)
            self.n += 1
            target = ("A", "B", "C", "D")[(self.n - 1) % 4]
            return _response(
                tool_calls=(
                    LLMToolCall(
                        call_id=f"focus-{self.n}",
                        name="set_board_focus",
                        arguments={"rationale": f"Inspect taxon {target} systematically.", "node_ids": [target]},
                    ),
                ),
                input_tokens=4_000 + self.n * 200,
            )

    orch = FamilySessionOrchestrator(
        _LoopingProvider(),
        ws,
        max_turns=4,
        max_turns_explicit=True,
    )
    with pytest.raises(AgentLoopLimitError):
        orch.run()

    assert len(seen_all_messages) > 0
    for msg in seen_all_messages:
        if msg.content:
            assert not combined_re.search(msg.content), (
                f"Unexpected turn-countdown nudge injected into message: {msg.content!r}"
            )


def test_phase_a_stray_tool_fallback_grace_band_emergency_stop_and_bulky_finalize_reject() -> None:
    """Verify Cutpoint 3 emergency stop, [388k, 390.5k) grace band, bulky finalize rejection, and Phase-A fallback."""
    wl = _make_wordlist_input()
    ws = FamilyWorkspace(wl)
    reg = register_workspace_tools(ToolRegistry())
    exec_events: list[str] = []

    class _FinArgs(WorkbenchModel):
        rationale: NonEmptyStr
        bulky_reject: bool = False

    class _FinRes(WorkbenchModel):
        accepted: bool
        report: str

    def _fin(args, ctx, call_id):
        exec_events.append(f"finalize:{call_id}")
        a = _FinArgs.model_validate(args)
        if a.bulky_reject:
            return _FinRes(accepted=False, report="R07-defect:" + ("x" * 20_000))
        return _FinRes(accepted=True, report="ok")

    reg.register(ToolSpec("finalize_reconstruction", "Finalize (B)", _FinArgs, _fin))

    class _EdgeProvider:
        model = "scripted/edges"
        turn = 0
        compaction_attempts = 0

        def complete(self, messages, tools, *, tool_choice="auto", **kwargs):
            if any("[COMPACTION_REQUEST" in (m.content or "") for m in messages):
                self.compaction_attempts += 1
                if self.compaction_attempts == 1:
                    # Attempt 0 (tool_choice="auto") emits a stray tool call -> escalates to "none" retry!
                    assert tool_choice == "auto"
                    return _response(
                        tool_calls=(
                            LLMToolCall(call_id="stray-1", name="read_working_board", arguments={}),
                        ),
                        input_tokens=389_000,
                    )
                if self.compaction_attempts == 2:
                    # Attempt 1 (tool_choice="none") truncates -> triggers deterministic Python fallback notebook!
                    assert tool_choice == "none"
                    return _response(content='{"rev": 0', finish_reason="length", input_tokens=389_500)
                return _response(
                    content=json.dumps(
                        {
                            "rev": ws.rev,
                            "active_hypotheses_in_flight": ["Recovered cleanly"],
                            "ruled_out_ideas": [],
                            "open_concept_puzzles": [],
                            "immediate_next_steps": ["Finalize"],
                        }
                    ),
                    input_tokens=386_000,
                )

            self.turn += 1
            if self.turn == 1:
                # Inside [388k, 390.5k) Atomic Commit Grace Band -> Class A1 commit lands BEFORE compaction!
                return _response(
                    tool_calls=(
                        LLMToolCall(
                            call_id="grace-a1",
                            name="set_board_focus",
                            arguments={"rationale": "Grace-band focus commit must land.", "node_ids": ["A"]},
                        ),
                    ),
                    input_tokens=389_000,
                )
            if self.turn == 2:
                # Above 390,500 Emergency Stop -> pre-empts Class A1 via Cutpoint 3 (emergency_compaction_count)!
                return _response(
                    tool_calls=(
                        LLMToolCall(
                            call_id="emerg-a1",
                            name="set_board_focus",
                            arguments={"rationale": "Emergency-stopped focus commit.", "node_ids": ["B"]},
                        ),
                    ),
                    input_tokens=391_500,
                )
            if self.turn == 3:
                # Bulky Class B finalize_reconstruction rejection pushing > 388k -> spills via Cutpoint 2!
                return _response(
                    tool_calls=(
                        LLMToolCall(
                            call_id="fin-reject",
                            name="finalize_reconstruction",
                            arguments={"rationale": "Attempt finalize with bulky R07 rejection.", "bulky_reject": True},
                        ),
                    ),
                    input_tokens=385_000,
                )
            # Turn 4: accept finalize!
            assert "R07-defect:" in (messages[3].content or "")
            return _response(
                tool_calls=(
                    LLMToolCall(
                        call_id="fin-accept",
                        name="finalize_reconstruction",
                        arguments={"rationale": "All defects resolved.", "bulky_reject": False},
                    ),
                ),
                input_tokens=20_000,
            )

    orch = FamilySessionOrchestrator(_EdgeProvider(), ws, registry=reg)
    res = orch.run()
    assert res.finalized is True
    assert res.final_rev == 2
    assert res.compaction_telemetry.soft_compaction_count == 1
    assert res.compaction_telemetry.emergency_compaction_count == 1
    assert res.compaction_telemetry.prespill_compaction_count == 1
    # First compaction fell back cleanly to deterministic Python notebook after stray call + truncation!
    assert "deterministic fallback" in res.compaction_notebooks[0].immediate_next_steps[0]
    assert exec_events == ["finalize:fin-reject", "finalize:fin-accept"]

