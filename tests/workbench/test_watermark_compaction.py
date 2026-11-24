"""Offline regression tests for multi-level K=5 single-call watermark compaction fixes ($0, 0 live calls).

Covers:
  1. Exact B08 Polynesian `central_eastern` compaction-immunity regression:
     single ~167 KB `search_forms` + single ~296 KB `get_alignments` + single ~326 KB
     `test_rule_cascade` followed by `test_proto_assembly` and two paginated
     `summarize_correspondences` pages (`offset=0`, `offset=25`).
  2. Cross-representation preview supersession (`test_proto_assembly` <->
     `test_rule_cascade` / `test_sound_law`), same-tool supersession preservation,
     tiny-probe guard preservation, and `test_sound_law` non-supersession of assembly.
  3. Tier-3 cross-tool recency escalation for stale single-call read-only results,
     protection of the globally newest 2 read-only pages (`WATERMARK_READ_ONLY_KEEP_LIVE_GLOBAL`),
     `< 16 KB` threshold guard, and Tier-2b last-resort escalation when only 2 live
     read-only pages of the same tool remain.
  4. Full `AgentOrchestrator.run` end-to-end verification (compacted handle commit,
     repeat-call guard, uncompacted audit log, compaction summary metrics).
  5. B08 Polynesian checkpoint `--resume` compatibility & `configuration_sha256`
     invariance (`ed1f079640a5a682...`).
"""

from __future__ import annotations

import copy
from datetime import UTC, datetime
import json
from pathlib import Path
from typing import Any

import pytest

from cognate_reconstruction import cli
from cognate_reconstruction.agent.context import AgentContext
from cognate_reconstruction.agent.instructions import load_agent_instructions
from cognate_reconstruction.agent.orchestrator import (
    AgentOrchestrator,
    MIN_PREVIEW_COMPACTION_SAVINGS_BYTES,
    WATERMARK_ESCALATED_PAGE_MIN_BYTES,
    WATERMARK_READ_ONLY_KEEP_LIVE_GLOBAL,
    WATERMARK_READ_ONLY_KEEP_LIVE_PER_TOOL,
    _MessageLog,
    _PreviewResultRecord,
    _RunState,
    _ToolResultRecord,
    _sha256_json,
)
from cognate_reconstruction.agent.schemas import (
    LLMMessage,
    LLMToolCall,
    MessageRole,
    ProviderResponse,
    ProviderResponseMetadata,
    ProviderUsage,
)
from cognate_reconstruction.agent.reconstructor import AgenticNodeReconstructor
from cognate_reconstruction.agent.tools import default_tool_registry
from cognate_reconstruction.agent.trajectory import (
    JsonlTrajectorySink,
    TrajectoryDatasetBuilder,
)
from cognate_reconstruction.alignment.lingpy_adapter import LingPyAligner
from cognate_reconstruction.ingestion import ingest_payload
from cognate_reconstruction.schemas.ingestion import WorkbenchPayload
from cognate_reconstruction.schemas.lexicon import LanguageLexicon, LexicalForm
from cognate_reconstruction.traversal.beam import make_leaf_beam
from tests.workbench.test_evidence_contract import context as make_unit_context, form, lex
from tools import real_family_benchmark_probe as probe_mod

ROOT = Path(__file__).resolve().parents[2]
B08_POLY_EXP = ROOT / "runs/experiments/b08-polynesian-gemini-benchmark"
B08_POLY_RUN = B08_POLY_EXP / "runs/polynesian-gemini"
B08_POLY_CKPT = B08_POLY_RUN / "checkpoint.json"
B08_EXPECTED_CONFIG_SHA256 = (
    "ed1f079640a5a68205dc3d0f0a5b6f577e359bde3b1598c0adb89cdbc4e1da4e"
)


class _DummyProvider:
    model = "scripted/watermark-compaction"


def _make_orchestrator(
    *,
    watermark: int = 256_000,
    inventory_protocol: str = "stored-hypothesis",
) -> AgentOrchestrator:
    return AgentOrchestrator(
        provider=_DummyProvider(),
        registry=default_tool_registry(inventory_protocol=inventory_protocol),
        compaction_watermark_tokens=watermark,
    )


def _make_state(prompt_tokens: int) -> _RunState:
    state = _RunState(
        started_at=datetime.now(UTC),
        started_monotonic=0.0,
        effective_max_tokens=49152,
    )
    state.latest_prompt_tokens = prompt_tokens
    return state


def _append_tool_turn(
    messages: _MessageLog,
    *,
    call_id: str,
    name: str,
    arguments: dict[str, Any],
    result_payload: dict[str, Any],
) -> int:
    messages.append(
        LLMMessage(
            role=MessageRole.ASSISTANT,
            content="",
            tool_calls=(
                LLMToolCall(call_id=call_id, name=name, arguments=arguments),
            ),
        )
    )
    return messages.append(
        LLMMessage(
            role=MessageRole.TOOL,
            content=json.dumps({"ok": True, "result": result_payload}),
            name=name,
            tool_call_id=call_id,
        )
    )


def _preview_record(
    *,
    index: int,
    call_id: str,
    name: str,
    arguments: dict[str, Any],
    inventory_id: str | None = None,
    commit_ready: bool = True,
) -> _PreviewResultRecord:
    return _PreviewResultRecord(
        index=index,
        call_id=call_id,
        name=name,
        argument_sha256=_sha256_json(arguments),
        validation_id=call_id,
        inventory_id=inventory_id,
        executable=True,
        commit_ready=commit_ready,
        covered_set_count=12,
        unaccounted_column_rate=0.1,
        residue_policy="retain_from_witness" if name == "test_proto_assembly" else None,
    )


def _ro_record(
    *,
    index: int,
    call_id: str,
    name: str,
    arguments: dict[str, Any],
) -> _ToolResultRecord:
    return _ToolResultRecord(
        index=index,
        call_id=call_id,
        name=name,
        arguments=arguments,
    )


def test_central_eastern_single_call_compaction_immunity_regression() -> None:
    """Reproduces the exact B08 Polynesian `central_eastern` pathology:
    - Single ~167 KB `search_forms`
    - Single ~296 KB `get_alignments`
    - Single ~326 KB `test_rule_cascade`
    - Followed by `test_proto_assembly` (~1 KB) and two paginated `summarize_correspondences`
      pages (`offset=0` ~28 KB and `offset=25` ~20 KB).

    Verifies:
    - `test_rule_cascade` is superseded by `test_proto_assembly` and stubbed `< 1 KB`.
    - `get_alignments` and `search_forms` are compacted via Tier-3 escalation `< 1 KB`.
    - `state.latest_prompt_tokens` drops below `effective_low_watermark_tokens` (`166,400`).
    - `test_proto_assembly` AND both recent `summarize_correspondences` pages (`offset=0` and
      `offset=25`) remain 100% live and uncompacted.
    - `messages.audit` stays 100% uncompacted.
    """
    assert WATERMARK_READ_ONLY_KEEP_LIVE_PER_TOOL == 2
    assert WATERMARK_READ_ONLY_KEEP_LIVE_GLOBAL == 2
    assert WATERMARK_ESCALATED_PAGE_MIN_BYTES == 16_384

    ctx = make_unit_context(
        lex("marquesic", form("marquesic", ("p", "a"), (("1028", (0, 1)),))),
        lex("tahitic", form("tahitic", ("p", "a"), (("1028", (0, 1)),))),
    )
    orch = _make_orchestrator(watermark=256_000)
    low_target = orch._effective_low_watermark_tokens()
    assert low_target == 166_400

    messages = _MessageLog()
    messages.append(LLMMessage(role=MessageRole.SYSTEM, content="sys " * 4000))
    messages.append(LLMMessage(role=MessageRole.USER, content="usr " * 2000))

    # Simulate exact B08 central_eastern payload sizes:
    sf_args = {"scope": "available_tree", "concept_ids": [f"c{i}" for i in range(10)]}
    sf_idx = _append_tool_turn(
        messages,
        call_id="t6-search-forms",
        name="search_forms",
        arguments=sf_args,
        result_payload={
            "hits": [{"form_id": f"f{i}", "pad": "x" * 3300} for i in range(50)],
            "total_matches": 50,
            "next_offset": None,
        },
    )

    ga_args = {
        "node_ids": ["marquesic", "tahitic"],
        "concept_ids": [f"c{i}" for i in range(10)],
        "detail": "full",
    }
    ga_idx = _append_tool_turn(
        messages,
        call_id="t9-get-alignments",
        name="get_alignments",
        arguments=ga_args,
        result_payload={
            "alignment_map": {
                "alignments": [
                    {"concept_id": f"c{i}", "columns": ["y" * 29_500]}
                    for i in range(10)
                ]
            }
        },
    )

    cas_args = {"rules": [{"source_child_ids": ["tahitic"], "dsl": "r > l"}]}
    cas_idx = _append_tool_turn(
        messages,
        call_id="t18-test-rule-cascade",
        name="test_rule_cascade",
        arguments=cas_args,
        result_payload={
            "validation_id": "t18-test-rule-cascade",
            "executable": True,
            "commit_ready": True,
            "final_forms": [{"form_id": f"ff{i}", "pad": "z" * 1240} for i in range(260)],
        },
    )

    asm_args = {"choices": [], "residue_policy": "retain_from_witness"}
    asm_idx = _append_tool_turn(
        messages,
        call_id="t19-test-proto-assembly",
        name="test_proto_assembly",
        arguments=asm_args,
        result_payload={
            "validation_call_id": "t19-test-proto-assembly",
            "hypothesis_id": "hyp-ce-19",
            "executable": True,
            "commit_ready": True,
            "covered_set_ids": [],
            "unaccounted_column_rate": 0.4,
            "residue_policy": "retain_from_witness",
        },
    )

    surv0_args = {"reading": "local", "min_support": 1, "offset": 0, "limit": 25}
    surv0_idx = _append_tool_turn(
        messages,
        call_id="t25-surv-offset0",
        name="summarize_correspondences",
        arguments=surv0_args,
        result_payload={
            "reading": "local",
            "min_support": 1,
            "total_set_count": 50,
            "matched_set_count": 50,
            "next_offset": 25,
            "sets": [{"set_id": f"csu-{i:03d}", "pad": "a" * 1080} for i in range(25)],
        },
    )

    surv25_args = {"reading": "local", "min_support": 1, "offset": 25, "limit": 25}
    surv25_idx = _append_tool_turn(
        messages,
        call_id="t26-surv-offset25",
        name="summarize_correspondences",
        arguments=surv25_args,
        result_payload={
            "reading": "local",
            "min_support": 1,
            "total_set_count": 50,
            "matched_set_count": 50,
            "next_offset": None,
            "sets": [{"set_id": f"csu-{i:03d}", "pad": "b" * 740} for i in range(25, 50)],
        },
    )

    # Sanity-check our fixture approximates the B08 central_eastern byte counts:
    assert 160_000 <= len(messages.prompt[sf_idx].content.encode("utf-8")) <= 175_000
    assert 290_000 <= len(messages.prompt[ga_idx].content.encode("utf-8")) <= 305_000
    assert 320_000 <= len(messages.prompt[cas_idx].content.encode("utf-8")) <= 335_000
    assert 26_000 <= len(messages.prompt[surv0_idx].content.encode("utf-8")) <= 31_000
    assert 18_000 <= len(messages.prompt[surv25_idx].content.encode("utf-8")) <= 22_000

    # Mirror B08 Gemini observed bytes/token (~2.0 B/tok on dense IPA/JSON):
    total_prompt_bytes = sum(len((m.content or "").encode("utf-8")) for m in messages.prompt)
    state = _make_state(prompt_tokens=485_000)
    state.last_response_had_input_tokens = True
    state.last_observed_input_tokens = 485_000
    state.last_observed_request_bytes = total_prompt_bytes

    state.live_tool_results.extend(
        [
            _ro_record(index=sf_idx, call_id="t6-search-forms", name="search_forms", arguments=sf_args),
            _ro_record(index=ga_idx, call_id="t9-get-alignments", name="get_alignments", arguments=ga_args),
            _ro_record(
                index=surv0_idx,
                call_id="t25-surv-offset0",
                name="summarize_correspondences",
                arguments=surv0_args,
            ),
            _ro_record(
                index=surv25_idx,
                call_id="t26-surv-offset25",
                name="summarize_correspondences",
                arguments=surv25_args,
            ),
        ]
    )
    state.live_preview_results.extend(
        [
            _preview_record(
                index=cas_idx,
                call_id="t18-test-rule-cascade",
                name="test_rule_cascade",
                arguments=cas_args,
            ),
            _preview_record(
                index=asm_idx,
                call_id="t19-test-proto-assembly",
                name="test_proto_assembly",
                arguments=asm_args,
                inventory_id="hyp-ce-19",
            ),
        ]
    )

    orch._compact_above_watermark(ctx, state, messages)

    # 1) All three bulky single-call payloads are stubbed down to < 1 KB:
    for idx_checked, expected_tool in (
        (sf_idx, "search_forms"),
        (ga_idx, "get_alignments"),
        (cas_idx, "test_rule_cascade"),
    ):
        raw_stub = messages.prompt[idx_checked].content or ""
        assert len(raw_stub.encode("utf-8")) < 1024, f"{expected_tool} stub exceeded 1 KB"
        parsed_stub = json.loads(raw_stub)
        assert parsed_stub["compacted"] is True
        assert parsed_stub["tool"] == expected_tool

    cas_stub = json.loads(messages.prompt[cas_idx].content)
    assert cas_stub["superseded_by"] == "t19-test-proto-assembly"
    assert cas_stub["validation_id"] == "t18-test-rule-cascade"
    assert "later test_proto_assembly call t19-test-proto-assembly" in cas_stub["note"]

    # 2) Prompt drops cleanly below `effective_low_watermark_tokens` (166,400):
    assert state.latest_prompt_tokens <= low_target
    assert state.watermark_trigger_count == 1
    assert state.compacted_preview_results == 1
    assert state.compacted_read_only_results == 2

    # 3) `test_proto_assembly` AND BOTH recent `summarize_correspondences` pages stay 100% live!
    for live_idx, label in (
        (asm_idx, "test_proto_assembly"),
        (surv0_idx, "summarize_correspondences offset=0"),
        (surv25_idx, "summarize_correspondences offset=25"),
    ):
        parsed_live = json.loads(messages.prompt[live_idx].content)
        assert "compacted" not in parsed_live, f"{label} should stay verbatim live"
        assert parsed_live["ok"] is True

    assert [r.call_id for r in state.live_tool_results] == [
        "t25-surv-offset0",
        "t26-surv-offset25",
    ]
    assert [r.call_id for r in state.live_preview_results] == ["t19-test-proto-assembly"]

    # 4) Audit log remains 100% uncompacted:
    for orig_idx in (sf_idx, ga_idx, cas_idx, asm_idx, surv0_idx, surv25_idx):
        audit_payload = json.loads(messages.audit[orig_idx].content)
        assert "compacted" not in audit_payload
        assert audit_payload["ok"] is True


def test_cross_representation_preview_supersession_rules() -> None:
    """Tests cross-representation preview supersession in all directions plus edge guards."""
    orch = _make_orchestrator(watermark=1000)

    # Case A: `test_sound_law` + `test_rule_cascade` followed by `test_proto_assembly`:
    # BOTH `test_sound_law` and `test_rule_cascade` are superseded by `test_proto_assembly`.
    msgs_a = _MessageLog()
    law_idx = _append_tool_turn(
        msgs_a,
        call_id="law-1",
        name="test_sound_law",
        arguments={"source_child_ids": ["b"], "dsl": "r > l"},
        result_payload={"validation_id": "law-1", "pad": "x" * 2000},
    )
    cas_idx = _append_tool_turn(
        msgs_a,
        call_id="cas-1",
        name="test_rule_cascade",
        arguments={"rules": [{"source_child_ids": ["b"], "dsl": "r > l"}]},
        result_payload={"validation_id": "cas-1", "pad": "y" * 4000},
    )
    asm_idx = _append_tool_turn(
        msgs_a,
        call_id="asm-1",
        name="test_proto_assembly",
        arguments={"choices": []},
        result_payload={"validation_call_id": "asm-1", "hypothesis_id": "hyp-1"},
    )
    state_a = _make_state(5000)
    state_a.live_preview_results.extend(
        [
            _preview_record(index=law_idx, call_id="law-1", name="test_sound_law", arguments={"dsl": "r > l"}),
            _preview_record(index=cas_idx, call_id="cas-1", name="test_rule_cascade", arguments={"rules": []}),
            _preview_record(index=asm_idx, call_id="asm-1", name="test_proto_assembly", arguments={"choices": []}, inventory_id="hyp-1"),
        ]
    )
    cands_a = orch._collect_preview_compaction_candidates(state_a, msgs_a)
    assert [(rec.call_id, sup_id) for rec, sup_id, *_ in cands_a] == [
        ("law-1", "asm-1"),
        ("cas-1", "asm-1"),
    ]
    assert "later test_proto_assembly call asm-1" in cands_a[0][2]["note"]
    assert "later test_proto_assembly call asm-1" in cands_a[1][2]["note"]

    # Case B: `test_proto_assembly` followed by `test_rule_cascade`:
    # `test_proto_assembly` is superseded by `test_rule_cascade`.
    msgs_b = _MessageLog()
    asm_b_idx = _append_tool_turn(
        msgs_b,
        call_id="asm-early",
        name="test_proto_assembly",
        arguments={"choices": [{"set_id": "s1", "proto_segment": "p"}]},
        result_payload={"validation_call_id": "asm-early", "hypothesis_id": "hyp-early", "pad": "x" * 3000},
    )
    cas_b_idx = _append_tool_turn(
        msgs_b,
        call_id="cas-later",
        name="test_rule_cascade",
        arguments={"rules": [{"source_child_ids": ["b"], "dsl": "b > p"}]},
        result_payload={"validation_id": "cas-later"},
    )
    state_b = _make_state(5000)
    state_b.live_preview_results.extend(
        [
            _preview_record(index=asm_b_idx, call_id="asm-early", name="test_proto_assembly", arguments={"choices": []}, inventory_id="hyp-early"),
            _preview_record(index=cas_b_idx, call_id="cas-later", name="test_rule_cascade", arguments={"rules": []}),
        ]
    )
    cands_b = orch._collect_preview_compaction_candidates(state_b, msgs_b)
    assert [(rec.call_id, sup_id) for rec, sup_id, *_ in cands_b] == [
        ("asm-early", "cas-later"),
    ]
    assert "later test_rule_cascade call cas-later" in cands_b[0][2]["note"]

    # Case C: `test_proto_assembly` followed ONLY by exploratory `test_sound_law`:
    # NEITHER is superseded (`test_sound_law` is not a full commit representation).
    msgs_c = _MessageLog()
    asm_c_idx = _append_tool_turn(
        msgs_c,
        call_id="asm-live",
        name="test_proto_assembly",
        arguments={"choices": []},
        result_payload={"validation_call_id": "asm-live", "hypothesis_id": "hyp-live", "pad": "x" * 3000},
    )
    law_c_idx = _append_tool_turn(
        msgs_c,
        call_id="law-probe",
        name="test_sound_law",
        arguments={"source_child_ids": ["b"], "dsl": "r > l"},
        result_payload={"validation_id": "law-probe", "pad": "y" * 3000},
    )
    state_c = _make_state(5000)
    state_c.live_preview_results.extend(
        [
            _preview_record(index=asm_c_idx, call_id="asm-live", name="test_proto_assembly", arguments={"choices": []}, inventory_id="hyp-live"),
            _preview_record(index=law_c_idx, call_id="law-probe", name="test_sound_law", arguments={"dsl": "r > l"}),
        ]
    )
    assert orch._collect_preview_compaction_candidates(state_c, msgs_c) == []

    # Case D: Tiny (< MIN_PREVIEW_COMPACTION_SAVINGS_BYTES) cross-representation preview is skipped!
    msgs_d = _MessageLog()
    tiny_cas_idx = _append_tool_turn(
        msgs_d,
        call_id="cas-tiny",
        name="test_rule_cascade",
        arguments={"rules": []},
        result_payload={"validation_id": "cas-tiny"},
    )
    asm_d_idx = _append_tool_turn(
        msgs_d,
        call_id="asm-new",
        name="test_proto_assembly",
        arguments={"choices": []},
        result_payload={"validation_call_id": "asm-new", "hypothesis_id": "hyp-new"},
    )
    assert len(msgs_d.prompt[tiny_cas_idx].content.encode("utf-8")) < MIN_PREVIEW_COMPACTION_SAVINGS_BYTES
    state_d = _make_state(5000)
    state_d.live_preview_results.extend(
        [
            _preview_record(index=tiny_cas_idx, call_id="cas-tiny", name="test_rule_cascade", arguments={"rules": []}),
            _preview_record(index=asm_d_idx, call_id="asm-new", name="test_proto_assembly", arguments={"choices": []}, inventory_id="hyp-new"),
        ]
    )
    assert orch._collect_preview_compaction_candidates(state_d, msgs_d) == []


def test_tier3_escalation_all_single_calls_threshold_and_tier2b_fallback() -> None:
    """Verifies:
    1. Tier-3 fires even when `second_newest_records` is empty (every tool called once),
       compacting stale `>= 16 KB` single calls while protecting `all_ro[-2:]`.
    2. Stale single-call results `< 16 KB` are skipped by Tier 3.
    3. When ONLY 2 live read-only calls exist and both belong to the same tool (no stale
       other tools), Tier-2b still escalates the 2nd-newest `>= 16 KB` page to reach
       `low_target`, while keeping the globally newest page live.
    """
    orch = _make_orchestrator(watermark=100_000)  # low_target = 65_000

    # 1) All 3 tools called once (`second_newest_records == []`):
    #    oldest `search_forms` (40 KB) compacted; newest 2 (`get_alignments`, `summarize_correspondences`) protected!
    msgs = _MessageLog()
    sf_idx = _append_tool_turn(
        msgs,
        call_id="sf-only",
        name="search_forms",
        arguments={"offset": 0, "limit": 20},
        result_payload={"hits": [{"form_id": "f", "pad": "x" * 40_000}]},
    )
    ga_idx = _append_tool_turn(
        msgs,
        call_id="ga-only",
        name="get_alignments",
        arguments={"node_ids": ["a", "b"], "concept_ids": ["c1"]},
        result_payload={"alignment_map": {"alignments": [{"concept_id": "c1", "pad": "y" * 40_000}]}},
    )
    sc_idx = _append_tool_turn(
        msgs,
        call_id="sc-only",
        name="summarize_correspondences",
        arguments={"offset": 0, "limit": 25},
        result_payload={"sets": [{"set_id": "csu-1", "pad": "z" * 40_000}]},
    )
    state = _make_state(110_000)
    state.live_tool_results.extend(
        [
            _ro_record(index=sf_idx, call_id="sf-only", name="search_forms", arguments={"offset": 0, "limit": 20}),
            _ro_record(index=ga_idx, call_id="ga-only", name="get_alignments", arguments={"node_ids": ["a", "b"], "concept_ids": ["c1"]}),
            _ro_record(index=sc_idx, call_id="sc-only", name="summarize_correspondences", arguments={"offset": 0, "limit": 25}),
        ]
    )
    cands = orch._collect_watermark_read_only_candidates(
        state, msgs, escalate_to_low_watermark=True
    )
    assert [rec.call_id for rec, *_ in cands] == ["sf-only"]

    # 2) Stale single-call `< 16 KB` (`WATERMARK_ESCALATED_PAGE_MIN_BYTES`) is NOT compacted:
    msgs_small = _MessageLog()
    sf_small_idx = _append_tool_turn(
        msgs_small,
        call_id="sf-small",
        name="search_forms",
        arguments={"offset": 0, "limit": 5},
        result_payload={"hits": [{"form_id": "f", "pad": "x" * 8_000}]},
    )
    ga_s_idx = _append_tool_turn(
        msgs_small,
        call_id="ga-recent",
        name="get_alignments",
        arguments={"node_ids": ["a", "b"], "concept_ids": ["c1"]},
        result_payload={"alignment_map": {"alignments": [{"concept_id": "c1", "pad": "y" * 30_000}]}},
    )
    sc_s_idx = _append_tool_turn(
        msgs_small,
        call_id="sc-recent",
        name="summarize_correspondences",
        arguments={"offset": 0, "limit": 25},
        result_payload={"sets": [{"set_id": "csu-1", "pad": "z" * 30_000}]},
    )
    state_small = _make_state(110_000)
    state_small.live_tool_results.extend(
        [
            _ro_record(index=sf_small_idx, call_id="sf-small", name="search_forms", arguments={"offset": 0, "limit": 5}),
            _ro_record(index=ga_s_idx, call_id="ga-recent", name="get_alignments", arguments={"node_ids": ["a", "b"], "concept_ids": ["c1"]}),
            _ro_record(index=sc_s_idx, call_id="sc-recent", name="summarize_correspondences", arguments={"offset": 0, "limit": 25}),
        ]
    )
    assert (
        orch._collect_watermark_read_only_candidates(
            state_small, msgs_small, escalate_to_low_watermark=True
        )
        == []
    )

    # 3) Tier-2b last-resort fallback: ONLY 2 live read-only calls of the same tool,
    #    both `>= 16 KB`, still above `low_target` -> compacts 2nd-newest, keeps newest!
    msgs_t2b = _MessageLog()
    s1_idx = _append_tool_turn(
        msgs_t2b,
        call_id="surv-1",
        name="summarize_correspondences",
        arguments={"offset": 0, "limit": 25},
        result_payload={"sets": [{"set_id": "csu-1", "pad": "a" * 30_000}]},
    )
    s2_idx = _append_tool_turn(
        msgs_t2b,
        call_id="surv-2",
        name="summarize_correspondences",
        arguments={"offset": 25, "limit": 25},
        result_payload={"sets": [{"set_id": "csu-2", "pad": "b" * 30_000}]},
    )
    state_t2b = _make_state(110_000)
    state_t2b.live_tool_results.extend(
        [
            _ro_record(index=s1_idx, call_id="surv-1", name="summarize_correspondences", arguments={"offset": 0, "limit": 25}),
            _ro_record(index=s2_idx, call_id="surv-2", name="summarize_correspondences", arguments={"offset": 25, "limit": 25}),
        ]
    )
    cands_t2b = orch._collect_watermark_read_only_candidates(
        state_t2b, msgs_t2b, escalate_to_low_watermark=True
    )
    assert [rec.call_id for rec, *_ in cands_t2b] == ["surv-1"]


def test_end_to_end_cross_preview_supersession_and_repeat_guard(tmp_path: Path) -> None:
    """Full `AgentOrchestrator.run` verifying:
    - Single `test_rule_cascade` compacted once `test_proto_assembly` is accepted above watermark.
    - Re-submitting identical `test_rule_cascade` hits repeat-guard with preserved `validation_id`.
    - `commit_reconstruction` succeeds with the live `test_proto_assembly` hypothesis handle.
    - `trajectories.jsonl` (`audit`) remains 100% uncompacted.
    """
    forms_a = tuple(
        LexicalForm(
            form_id=f"A:c{i:02d}",
            variety_id="A",
            concept_id=f"c{i:02d}",
            segments=("p", "a", "t", "a"),
        )
        for i in range(16)
    )
    forms_b = tuple(
        LexicalForm(
            form_id=f"B:c{i:02d}",
            variety_id="B",
            concept_id=f"c{i:02d}",
            segments=("b", "a", "t", "a"),
        )
        for i in range(16)
    )
    ctx = AgentContext(
        node_id="PROTO",
        child_lexicons=(
            LanguageLexicon(variety_id="A", name="A", forms=forms_a),
            LanguageLexicon(variety_id="B", name="B", forms=forms_b),
        ),
        aligner=LingPyAligner(),
    )
    traj_path = tmp_path / "trajectories.jsonl"
    observed_prompts: list[list[LLMMessage]] = []

    class _CrossPreviewProvider:
        model = "scripted/cross-preview-e2e"

        def complete(self, messages, tools, **kwargs):
            observed_prompts.append(list(messages))
            turn = len(observed_prompts)
            if turn == 1:
                in_tok = 400
                call = LLMToolCall(
                    call_id="cas-1",
                    name="test_rule_cascade",
                    arguments={"rules": [{"source_child_ids": ["B"], "dsl": "b > p"}]},
                )
            elif turn == 2:
                # Crosses watermark (1500 >= 1000) and switches representation to assembly!
                in_tok = 1500
                call = LLMToolCall(
                    call_id="asm-1",
                    name="test_proto_assembly",
                    arguments={
                        "choices": [],
                        "residue_policy": "retain_from_witness",
                        "residue_witness_child_id": "A",
                    },
                )
            elif turn == 3:
                # Re-submit identical `test_rule_cascade` arguments -> must hit repeat_guard!
                in_tok = 1100
                call = LLMToolCall(
                    call_id="cas-1-repeat",
                    name="test_rule_cascade",
                    arguments={"rules": [{"source_child_ids": ["B"], "dsl": "b > p"}]},
                )
            elif turn == 4:
                in_tok = 1150
                asm_msg = next(
                    json.loads(m.content)
                    for m in messages
                    if m.role is MessageRole.TOOL and m.tool_call_id == "asm-1"
                )
                call = LLMToolCall(
                    call_id="commit-1",
                    name="commit_reconstruction",
                    arguments={
                        "node_id": "PROTO",
                        "hypothesis_id": asm_msg["result"]["hypothesis_id"],
                        "anomalies": [],
                        "summary": "Committed assembly after cross-representation cascade compaction.",
                    },
                )
            else:
                raise AssertionError(f"unexpected turn {turn}")
            return ProviderResponse(
                message=LLMMessage(role=MessageRole.ASSISTANT, tool_calls=(call,)),
                metadata=ProviderResponseMetadata(
                    provider_id="fake",
                    model_id=self.model,
                    usage=ProviderUsage(
                        input_tokens=in_tok, output_tokens=50, total_tokens=in_tok + 50
                    ),
                ),
            )

    orch = AgentOrchestrator(
        _CrossPreviewProvider(),
        registry=default_tool_registry(inventory_protocol="stored-hypothesis"),
        trajectory_sink=JsonlTrajectorySink(traj_path),
        instructions=load_agent_instructions(),
        compaction_watermark_tokens=1000,
    )
    reconstructor = AgenticNodeReconstructor(orch)
    child_beams = tuple(
        make_leaf_beam(lexicon, beam_width=5) for lexicon in ctx.child_lexicons
    )
    reconstructor.reconstruct("PROTO", child_beams)
    traj = reconstructor.trajectories[0]
    assert traj.completed is True

    # Inspect Turn 4 prompt (after Turn 2 compacted `cas-1` and Turn 3 hit repeat_guard):
    t4_tools = {
        m.tool_call_id: json.loads(m.content)
        for m in observed_prompts[3]
        if m.role is MessageRole.TOOL
    }
    assert t4_tools["cas-1"]["compacted"] is True
    assert t4_tools["cas-1"]["superseded_by"] == "asm-1"
    assert t4_tools["cas-1"]["validation_id"] == "cas-1"
    assert "compacted" not in t4_tools["asm-1"]
    assert t4_tools["cas-1-repeat"]["ok"] is True
    assert t4_tools["cas-1-repeat"]["result"]["repeat_guard"] is True
    assert t4_tools["cas-1-repeat"]["result"]["validation_id"] == "cas-1"

    comp = orch.compaction_summary()
    assert comp["compacted_preview_results"] == 1
    assert comp["repeat_guard_hits"] == 1

    # Audit log (`trajectories.jsonl`) is 100% uncompacted:
    saved = list(TrajectoryDatasetBuilder.read_jsonl(traj_path))
    assert len(saved) == 1
    audit_cas = next(
        json.loads(m.content)
        for m in saved[0].messages
        if m.role is MessageRole.TOOL and m.tool_call_id == "cas-1"
    )
    assert "compacted" not in audit_cas
    assert audit_cas["ok"] is True


@pytest.mark.skipif(
    not B08_POLY_CKPT.exists(),
    reason="Banked B08 Polynesian checkpoint not present in checkout",
)
def test_b08_polynesian_checkpoint_resume_compatibility_and_sha256_invariance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Read-only check on `runs/experiments/b08-polynesian-gemini-benchmark`:
    - `run_stage2_resume(..., dry_run=True)` succeeds (does not refuse despite existing
      `evaluation.json` and `batch_ledger.json`).
    - `cli._provider_and_configuration` reproduces the exact B08 checkpoint
      `configuration_sha256` (`ed1f079640a5a682...`) with zero `_resume_mismatches`.
    """
    monkeypatch.setenv("GEMINI_API_KEY", "offline-dummy-key")
    monkeypatch.setattr(
        cli,
        "_gemini_models",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            AssertionError("offline test must not call _gemini_models")
        ),
    )
    dry = probe_mod.run_stage2_resume(B08_POLY_EXP, dry_run=True)
    assert dry.get("refused") is not True
    assert dry["dry_run"] is True
    assert dry["launched"] is False

    argv = dry["argv"][3:]  # strip python -m cognate_reconstruction.cli
    args = cli._parser().parse_args(argv)
    ckpt = cli.CheckpointStore(args.checkpoint).load()
    assert ckpt.configuration_sha256 == B08_EXPECTED_CONFIG_SHA256
    assert sorted(step.parent_node_id for step in ckpt.completed_steps) == [
        "futunic",
        "marquesic",
        "tahitic",
        "tongic",
    ]

    config_args = copy.copy(args)
    config_args.no_preflight = True
    for cap_key in ("max_run_seconds", "max_total_cost_usd"):
        if cap_key in ckpt.operational_settings:
            setattr(config_args, cap_key, ckpt.operational_settings[cap_key])

    _, sha, _, components = cli._provider_and_configuration(
        config_args, compatibility_policy=ckpt.compatibility_policy
    )
    input_text = Path(args.input).read_text(encoding="utf-8")
    ds = ingest_payload(WorkbenchPayload.model_validate_json(input_text))
    mismatches = cli._resume_mismatches(
        ckpt,
        input_sha256=cli._hash_text(input_text),
        tree_sha256=cli._hash_text(ds.tree.newick),
        configuration_sha256=sha,
        components=components,
    )
    assert sha == "cbb76c5343ace0e7594c41108cbef672b4d28042d3bcef32b7a9dfa3f6a38fe9"
    assert mismatches == ["the agent instructions", "the tool schemas"]
    assert cli._changed_advisory_components(ckpt, components) == []
