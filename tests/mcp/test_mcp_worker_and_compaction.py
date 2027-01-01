"""Unit and integration tests for MCP compaction fixes and subprocess worker hot-reload."""

from __future__ import annotations

import asyncio
import io
import json
import os
import signal
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.shared.memory import create_client_server_memory_streams

from cognate_reconstruction.mcp_server import (
    ENV_MCP_INPROCESS,
    ENV_RUNS_DIR,
    ENV_STATUS_FILE,
    MAX_MCP_INLINE_RESPONSE_BYTES,
    MCP_APP_MIME_TYPE,
    UI_RESOURCE_URI,
    SubprocessWorkspaceSessionManager,
    WorkspaceSessionManager,
    _use_inprocess_manager,
    compact_mcp_tool_response,
    create_mcp_server,
)
from cognate_reconstruction.mcp_worker import handle_worker_request, run_worker
from cognate_reconstruction.schemas.wordlist_input import (
    InputForm,
    TaxonSpec,
    WordlistInput,
)

EXPECTED_SUBSTANCE_V2_REPORT_KEYS = frozenset(
    {
        "passed",
        "rev",
        "blocking_count",
        "advisory_count",
        "counts_by_check",
        "downgraded_post_repair_count",
        "blocking_findings",
        "advisory_summaries",
        "advisories_omitted",
    }
)


def _build_test_wordlist(dataset_id: str = "worker_test_family") -> WordlistInput:
    taxa = (
        TaxonSpec(taxon_id="A", origin="attested"),
        TaxonSpec(taxon_id="B", origin="attested"),
        TaxonSpec(taxon_id="C", origin="attested"),
        TaxonSpec(taxon_id="D", origin="attested"),
    )
    stems: list[tuple[str, tuple[str, ...]]] = [
        ("C001", ("p", "a", "t", "a")),
        ("C002", ("p", "i", "k", "a")),
        ("C003", ("p", "u", "n", "a")),
        ("C004", ("p", "a", "l", "a")),
        ("C005", ("p", "o", "r", "a")),
        ("C006", ("p", "e", "m", "a")),
        ("C007", ("t", "a", "k", "a")),
        ("C008", ("k", "a", "n", "a")),
        ("C009", ("m", "a", "t", "a")),
        ("C010", ("s", "a", "l", "a")),
        ("C011", ("l", "a", "m", "a")),
        ("C012", ("n", "a", "p", "a")),
    ]
    concepts = tuple(cid for cid, _ in stems)
    forms: list[InputForm] = []
    for cid, proto in stems:
        ab_segs = tuple("f" if s == "p" else s for s in proto)
        forms.append(InputForm(form_id=f"A:{cid}:1", taxon_id="A", concept_id=cid, segments=ab_segs))
        forms.append(InputForm(form_id=f"B:{cid}:1", taxon_id="B", concept_id=cid, segments=ab_segs))
        forms.append(InputForm(form_id=f"C:{cid}:1", taxon_id="C", concept_id=cid, segments=proto))
        d_segs = ("q", "o", "z", "u") if cid == "C012" else proto
        forms.append(InputForm(form_id=f"D:{cid}:1", taxon_id="D", concept_id=cid, segments=d_segs))
    return WordlistInput(
        dataset_id=dataset_id,
        taxa=taxa,
        concept_ids=concepts,
        forms=tuple(forms),
    )


def _write_wordlist_json(tmp_path: Path, dataset_id: str = "worker_test_family") -> Path:
    wl = _build_test_wordlist(dataset_id=dataset_id)
    path = tmp_path / f"{dataset_id}.json"
    path.write_text(wl.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Bug #1: finalize_reconstruction substance_v2_report never gutted by dict-halving
# ---------------------------------------------------------------------------


def _make_large_finalize_rejection_payload(
    *,
    num_blocking: int = 6,
    num_advisory: int = 18,
    residuals_per_blocking: int = 20,
) -> dict[str, Any]:
    blocking_findings = [
        {
            "check_kind": "forward_cascade_residual_mismatch",
            "severity": "blocking",
            "node_id": None,
            "edge_key": f"Proto_Node_{i}->Leaf_{i}",
            "subject_id": f"Proto_Node_{i}->Leaf_{i}",
            "summary": (
                f"Edge Proto_Node_{i}->Leaf_{i} has low exact match rate 0.{20 + i} "
                f"(mean_feature_ned=0.{15 + i}) with {residuals_per_blocking} unexplained residuals."
            ),
            "evidence": {
                "edge_key": f"Proto_Node_{i}->Leaf_{i}",
                "exact_match_rate": round(0.2 + 0.01 * i, 3),
                "mean_feature_ned": round(0.15 + 0.01 * i, 3),
                "residual_count": residuals_per_blocking,
                "sample_residuals": [
                    {
                        "concept_id": f"CONCEPT_{j:03d}",
                        "proto": f"p a t a k a_{j}",
                        "derived": f"f a t a k a_{j}",
                        "attested": f"f a d a g a_{j}",
                        "note": "unexplained medial voicing and lenition",
                    }
                    for j in range(residuals_per_blocking)
                ],
            },
            "remediation": (
                f"Inspect verify_branch_derivation(parent_id='Proto_Node_{i}', child_id='Leaf_{i}') "
                f"and add missing sound-change rules or revise Proto_Node_{i} proto-forms."
            ),
        }
        for i in range(num_blocking)
    ]
    advisory_findings = [
        {
            "check_kind": "chronology_ordering_inconsistency" if i % 2 == 0 else "forward_cascade_residual_mismatch",
            "severity": "advisory",
            "node_id": f"Proto_Node_{i % 4}",
            "edge_key": f"Root->Proto_Node_{i % 4}",
            "subject_id": f"R{i:03d}",
            "summary": f"Advisory #{i}: potential rule ordering refinement on Root->Proto_Node_{i % 4} " + ("detail " * 25),
            "evidence": {"blob": "z" * 400},
            "remediation": f"Consider testing rule swap on Root->Proto_Node_{i % 4}.",
        }
        for i in range(num_advisory)
    ]
    counts_by_check = {
        "forward_cascade_residual_mismatch": num_blocking + (num_advisory // 2),
        "chronology_ordering_inconsistency": num_advisory - (num_advisory // 2),
    }
    return {
        "accepted": False,
        "status": "rejected",
        "rev": 74,
        "missing_proto_node_ids": [],
        "backfilled_proto_slot_count": 0,
        "backfilled_proto_slots_by_node": {},
        "blocking_defects": blocking_findings,
        "advisory_warnings": advisory_findings,
        "substance_v2_report": {
            "evaluator_version": "r07-critic-v2",
            "audit_mode": "real_run_substance_v2",
            "dataset_id": "davletshinaztecan",
            "rev": 74,
            "checks_executed": [
                "eroding_residue_witness",
                "unconditioned_prosodic_merger",
                "orphaned_disposition",
                "forward_cascade_residual_mismatch",
                "chronology_ordering_inconsistency",
                "unsupported_or_ignored_loan_quarantine",
                "unjustified_orthography_emendation",
            ],
            "findings": [*blocking_findings, *advisory_findings],
            "blocking_count": num_blocking,
            "advisory_count": num_advisory,
            "counts_by_check": counts_by_check,
            "downgraded_post_repair_count": 3,
            "passed": False,
        },
        "submission_path": None,
        "audit_report_path": "/tmp/runs/aztecan/substance_v2_audit.json",
        "summary": f"Finalization rejected at rev=74 with {num_blocking} blocking defects.",
        "board_delta": None,
    }


def test_finalize_reconstruction_preserves_all_9_substance_v2_report_keys() -> None:
    """Bug #1 regression: oversized finalize_reconstruction rejection never halves substance_v2_report."""
    payload = _make_large_finalize_rejection_payload(
        num_blocking=6,
        num_advisory=18,
        residuals_per_blocking=20,
    )
    raw_bytes = len(json.dumps(payload).encode("utf-8"))
    assert raw_bytes > MAX_MCP_INLINE_RESPONSE_BYTES * 3

    compacted = compact_mcp_tool_response("finalize_reconstruction", payload)
    assert len(compacted.encode("utf-8")) <= MAX_MCP_INLINE_RESPONSE_BYTES
    parsed = json.loads(compacted)

    assert parsed["accepted"] is False
    assert parsed["status"] == "rejected"
    assert "advisory_warnings" not in parsed

    report = parsed["substance_v2_report"]
    assert isinstance(report, dict)
    assert set(report.keys()) == EXPECTED_SUBSTANCE_V2_REPORT_KEYS
    assert report["passed"] is False
    assert report["rev"] == 74
    assert report["blocking_count"] == 6
    assert report["advisory_count"] == 18
    assert report["counts_by_check"] == {
        "forward_cascade_residual_mismatch": 15,
        "chronology_ordering_inconsistency": 9,
    }
    assert report["downgraded_post_repair_count"] == 3
    assert len(report["blocking_findings"]) == 6
    assert isinstance(report["advisory_summaries"], list)
    assert report["advisories_omitted"] == 18 - len(report["advisory_summaries"])
    assert len(parsed["blocking_defects"]) == 6
    # Verify substance_v2_report itself was NOT dict-halved in mcp_truncated
    assert "substance_v2_report" not in parsed.get("mcp_truncated", {})


def test_finalize_reconstruction_extreme_budget_still_preserves_all_9_report_keys() -> None:
    """Even under heavy defect counts and a tight byte cap, all 9 report keys survive <= max_bytes."""
    payload = _make_large_finalize_rejection_payload(
        num_blocking=25,
        num_advisory=30,
        residuals_per_blocking=15,
    )
    for budget in (MAX_MCP_INLINE_RESPONSE_BYTES, 3_200):
        compacted = compact_mcp_tool_response(
            "finalize_reconstruction",
            payload,
            max_bytes=budget,
        )
        assert len(compacted.encode("utf-8")) <= budget
        parsed = json.loads(compacted)
        report = parsed["substance_v2_report"]
        assert set(report.keys()) == EXPECTED_SUBSTANCE_V2_REPORT_KEYS
        assert report["counts_by_check"] == {
            "forward_cascade_residual_mismatch": 40,
            "chronology_ordering_inconsistency": 15,
        }
        assert report["downgraded_post_repair_count"] == 3
        assert report["advisories_omitted"] == 30 - len(report["advisory_summaries"])
        assert len(parsed["blocking_defects"]) >= 1


def test_finalize_reconstruction_precompacted_report_protected_from_generic_dict_halving() -> None:
    """Even if substance_v2_report is already in 9-key shape, generic fallback cannot halve it."""
    payload = {
        "accepted": False,
        "status": "rejected",
        "rev": 12,
        "blocking_defects": [
            {"edge_key": f"Root->L{i}", "summary": "Low fit " + ("x" * 300)}
            for i in range(10)
        ],
        "substance_v2_report": {
            "passed": False,
            "rev": 12,
            "blocking_count": 10,
            "advisory_count": 5,
            "counts_by_check": {"forward_cascade_residual_mismatch": 10},
            "downgraded_post_repair_count": 2,
            "blocking_findings": [
                {"edge_key": f"Root->L{i}", "summary": "Blocking " + ("y" * 400)}
                for i in range(10)
            ],
            "advisory_summaries": [
                {"edge_key": f"Root->A{i}", "summary": "Adv " + ("z" * 300)}
                for i in range(5)
            ],
            "advisories_omitted": 0,
        },
        "audit_report_path": "/tmp/audit.json",
        "summary": "Rejected.",
    }
    compacted = compact_mcp_tool_response("finalize_reconstruction", payload, max_bytes=3_000)
    assert len(compacted.encode("utf-8")) <= 3_000
    parsed = json.loads(compacted)
    assert set(parsed["substance_v2_report"].keys()) == EXPECTED_SUBSTANCE_V2_REPORT_KEYS
    assert parsed["substance_v2_report"]["downgraded_post_repair_count"] == 2
    assert parsed["substance_v2_report"]["counts_by_check"] == {"forward_cascade_residual_mismatch": 10}


# ---------------------------------------------------------------------------
# Bug #2: diagnose_root_asymmetries witness trimming & is_current_root preservation
# ---------------------------------------------------------------------------


def _make_root_asymmetry_payload(
    *,
    num_candidates: int = 8,
    current_root_index: int = 4,
    witnesses_per_field: int = 6,
    num_merger_pairs: int = 16,
) -> dict[str, Any]:
    taxa = [f"Taxon_{i:02d}" for i in range(8)]
    candidates: list[dict[str, Any]] = []
    for idx in range(num_candidates):
        is_cur = idx == current_root_index
        candidates.append(
            {
                "candidate_id": "promote_node:Root" if is_cur else f"split_edge:Node_{idx}->Child_{idx}",
                "target_mode": "promote_node_to_root" if is_cur else "split_edge",
                "edge_parent_id": None if is_cur else f"Node_{idx}",
                "edge_child_id": None if is_cur else f"Child_{idx}",
                "promote_node_id": "Root" if is_cur else None,
                "is_current_root": is_cur,
                "primary_subtrees": [taxa[:4], taxa[4:]],
                "total_asymmetry_score": round(25.0 - idx * 2.5, 4),
                "merger_asymmetry_score": round(12.0 - idx * 1.1, 3),
                "lost_trigger_score": round(4.0 - idx * 0.4, 3),
                "directional_naturalness_score": round(9.0 - idx * 1.0, 3),
                "directional_parsimony_cost": round(50.0 + idx * 1.0, 3),
                "paradigm_ir_score": 0.0,
                "impossible_unconditioned_split_count": idx // 2,
                "impossible_split_witnesses": [
                    (
                        f"Splits merged taxa {taxa[:5]} (t) across root while confining "
                        f"distinguishing taxa {taxa[5:]} (tɬ/t) to one subtree, forcing "
                        f"impossible unconditioned split t -> {{tɬ, t}} (P{idx:02d}{w}[12] + P{idx:02d}{w}b[9]). "
                        + ("extra diagnostic context " * 5)
                    )
                    for w in range(witnesses_per_field)
                ],
                "polarized_merger_witnesses": [
                    (
                        f"Cleanly polarizes irreversible merger {{kʷ, k}} -> k inside {taxa[:4]} "
                        f"(P{idx:02d}{w}[10] + P{idx:02d}{w}c[8]). " + ("extra merger context " * 5)
                    )
                    for w in range(witnesses_per_field)
                ],
                "lost_trigger_violations": [
                    (
                        f"Rooting splits trigger-deleted taxa {taxa[:4]} across root, forcing "
                        f"unconditioned epenthesis of ['i'] in {taxa[4:]} (P{idx:02d}{w}d). "
                        + ("extra lost-trigger context " * 4)
                    )
                    for w in range(max(1, witnesses_per_field - 2))
                ],
            }
        )

    return {
        "rev": 30,
        "uses_branch_lengths": False,
        "detected_merger_pairs": [
            {
                "pattern_a_id": f"P{i:03d}a",
                "pattern_b_id": f"P{i:03d}b",
                "merged_taxa": taxa[:5],
                "distinguishing_taxa": taxa[5:],
                "merged_reflex": "t",
                "distinguished_reflexes": ["tɬ", "t"],
                "support_a": 14,
                "support_b": 11,
                "shared_contexts": ["# _ V", "V _ V", "C _ V"],
                "conditioning_separation": 0.12,
                "conditioning_view": "none",
                "conditioning_p_value": 0.45,
                "is_conditioned_split": False,
            }
            for i in range(num_merger_pairs)
        ],
        "lost_trigger_witnesses": [
            {
                "pattern_id": f"LT{i:02d}",
                "support": 8,
                "deleted_taxa": taxa[:4],
                "preserved_taxa": taxa[4:],
                "paragoge_apocope_symmetric": False,
                "description": f"Lost-trigger witness #{i}: word-final vowel deleted after palatalization.",
            }
            for i in range(6)
        ],
        "paradigm_ir_signals": [],
        "branch_rule_merger_hints": [f"Edge hint #{i}: merger observed." for i in range(6)],
        "is_root_ambiguous": False,
        "ambiguity_reason": None,
        "ranked_candidates": candidates,
        "total_candidates_evaluated": num_candidates,
    }


def test_diagnose_root_asymmetries_trims_real_witness_keys_and_keeps_current_root() -> None:
    """Bug #2a: trimming real witness fields lets more candidates (including current root) fit inline."""
    payload = _make_root_asymmetry_payload(
        num_candidates=6,
        current_root_index=4,
        witnesses_per_field=6,
        num_merger_pairs=16,
    )
    assert len(json.dumps(payload).encode("utf-8")) > MAX_MCP_INLINE_RESPONSE_BYTES * 3

    compacted = compact_mcp_tool_response("diagnose_root_asymmetries", payload)
    assert len(compacted.encode("utf-8")) <= MAX_MCP_INLINE_RESPONSE_BYTES
    parsed = json.loads(compacted)

    ranked = parsed["ranked_candidates"]
    assert len(ranked) >= 3
    # Every candidate carries its true 1-indexed rank
    assert all(isinstance(c.get("rank"), int) and c["rank"] >= 1 for c in ranked)
    assert ranked[0]["rank"] == 1

    # Witness arrays were actually trimmed on real keys (impossible_split_witnesses etc.)
    for cand in ranked:
        for wkey in ("impossible_split_witnesses", "polarized_merger_witnesses", "lost_trigger_violations"):
            assert len(cand[wkey]) <= 3
            for item in cand[wkey]:
                assert len(item) <= 145

    # is_current_root=True MUST be present with exact rank=5 and exact scores
    cur_roots = [c for c in ranked if c.get("is_current_root") is True]
    assert len(cur_roots) == 1
    cur = cur_roots[0]
    assert cur["rank"] == 5
    assert cur["candidate_id"] == "promote_node:Root"
    assert cur["total_asymmetry_score"] == payload["ranked_candidates"][4]["total_asymmetry_score"]
    assert (
        cur["impossible_unconditioned_split_count"]
        == payload["ranked_candidates"][4]["impossible_unconditioned_split_count"]
    )


def test_diagnose_root_asymmetries_truncation_always_preserves_current_root_and_rank() -> None:
    """Bug #2b: even when ranked_candidates must be truncated, is_current_root=True survives with true rank."""
    payload = _make_root_asymmetry_payload(
        num_candidates=15,
        current_root_index=11,  # 1-indexed rank 12
        witnesses_per_field=5,
        num_merger_pairs=18,
    )
    # Tight budget forcing truncation of ranked_candidates to strictly < 15 entries
    budget = 2_600
    compacted = compact_mcp_tool_response(
        "diagnose_root_asymmetries",
        payload,
        max_bytes=budget,
    )
    assert len(compacted.encode("utf-8")) <= budget
    parsed = json.loads(compacted)

    ranked = parsed["ranked_candidates"]
    assert 2 <= len(ranked) < 15
    assert ranked[0]["rank"] == 1

    cur_roots = [c for c in ranked if c.get("is_current_root") is True]
    assert len(cur_roots) == 1
    cur = cur_roots[0]
    assert cur["rank"] == 12
    assert cur["candidate_id"] == "promote_node:Root"
    assert cur["total_asymmetry_score"] == payload["ranked_candidates"][11]["total_asymmetry_score"]
    assert (
        cur["impossible_unconditioned_split_count"]
        == payload["ranked_candidates"][11]["impossible_unconditioned_split_count"]
    )
    trunc_meta = parsed["mcp_truncated"]["ranked_candidates"]
    assert trunc_meta["total"] == 15
    assert trunc_meta["shown"] == len(ranked)
    assert trunc_meta["current_root_preserved"] is True
    assert trunc_meta["current_root_rank"] == 12


def test_diagnose_root_asymmetries_current_root_in_top_prefix_not_duplicated() -> None:
    """When is_current_root=True already sits in the kept prefix, it appears exactly once."""
    payload = _make_root_asymmetry_payload(
        num_candidates=14,
        current_root_index=1,  # 1-indexed rank 2
        witnesses_per_field=4,
        num_merger_pairs=12,
    )
    compacted = compact_mcp_tool_response(
        "diagnose_root_asymmetries",
        payload,
        max_bytes=2_600,
    )
    assert len(compacted.encode("utf-8")) <= 2_600
    parsed = json.loads(compacted)

    ranked = parsed["ranked_candidates"]
    assert len(ranked) < 14
    cur_roots = [c for c in ranked if c.get("is_current_root") is True]
    assert len(cur_roots) == 1
    assert cur_roots[0]["rank"] == 2


# ---------------------------------------------------------------------------
# Deliverable 3: mcp_worker.py & SubprocessWorkspaceSessionManager
# ---------------------------------------------------------------------------


def test_mcp_worker_direct_protocol_loop_and_stdout_redirect(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify mcp_worker handles ping, call_tool, mark_inactive, errors, shutdown, and stray prints."""
    wl_path = _write_wordlist_json(tmp_path)
    status_file = tmp_path / "worker_direct_status.json"
    runs_dir = tmp_path / "runs_direct"
    mgr = WorkspaceSessionManager(
        status_file=status_file,
        default_runs_dir=runs_dir,
        workspace_root=tmp_path,
    )

    # Inject a stray print during call_tool to confirm run_worker redirects sys.stdout -> sys.stderr
    orig_call_tool = mgr.call_tool

    def _noisy_call_tool(name: str, arguments: Any = None) -> Any:
        print("STRAY_DEBUG_PRINT_THAT_MUST_NOT_HIT_PROTOCOL_STDOUT")
        return orig_call_tool(name, arguments)

    mgr.call_tool = _noisy_call_tool  # type: ignore[method-assign]

    requests = [
        json.dumps({"id": 1, "op": "ping"}),
        "{not valid json",
        json.dumps({"id": 2, "op": "bogus_op"}),
        json.dumps(
            {
                "id": 3,
                "op": "call_tool",
                "name": "load_wordlist_workspace",
                "arguments": {"input_path": str(wl_path), "runs_dir": str(runs_dir)},
            }
        ),
        json.dumps({"id": 4, "op": "ping"}),
        json.dumps({"id": 5, "op": "mark_inactive"}),
        json.dumps({"id": 6, "op": "shutdown"}),
    ]
    in_buf = io.StringIO("\n".join(requests) + "\n")
    out_buf = io.StringIO()

    run_worker(in_buf, out_buf, mgr)

    lines = [line for line in out_buf.getvalue().splitlines() if line.strip()]
    assert len(lines) == 7
    responses = [json.loads(line) for line in lines]

    # Stray print went to stderr, NOT to out_buf
    captured = capsys.readouterr()
    assert "STRAY_DEBUG_PRINT_THAT_MUST_NOT_HIT_PROTOCOL_STDOUT" in captured.err
    assert "STRAY_DEBUG_PRINT" not in out_buf.getvalue()

    assert responses[0]["id"] == 1 and responses[0]["ok"] is True
    assert responses[0]["result"]["has_session"] is False

    assert responses[1]["ok"] is False and responses[1]["error"]["code"] == "invalid-json"
    assert responses[2]["id"] == 2 and responses[2]["ok"] is False and responses[2]["error"]["code"] == "unknown-op"

    assert responses[3]["id"] == 3 and responses[3]["ok"] is True
    assert responses[3]["result"]["is_error"] is False
    assert responses[3]["result"]["structured_content"]["loaded"] is True

    assert responses[4]["id"] == 4 and responses[4]["result"]["has_session"] is True
    assert responses[4]["result"]["rev"] == 0

    assert responses[5]["id"] == 5 and responses[5]["result"]["marked_inactive"] is True
    assert json.loads(status_file.read_text(encoding="utf-8"))["active"] is False

    assert responses[6]["id"] == 6 and responses[6]["result"]["shutdown"] is True

    # Direct handle_worker_request validation guard
    bad_req, should_exit = handle_worker_request({"id": 99, "op": "call_tool", "name": ""}, mgr)
    assert bad_req["ok"] is False
    assert bad_req["error"]["code"] == "invalid-request"
    assert should_exit is False


def test_subprocess_manager_public_interface_and_env_toggle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SubprocessWorkspaceSessionManager exposes exact WorkspaceSessionManager interface + env toggle."""
    monkeypatch.delenv(ENV_MCP_INPROCESS, raising=False)
    assert _use_inprocess_manager() is False
    monkeypatch.setenv(ENV_MCP_INPROCESS, "1")
    assert _use_inprocess_manager() is True
    monkeypatch.setenv(ENV_MCP_INPROCESS, "0")
    assert _use_inprocess_manager() is False

    inproc = WorkspaceSessionManager(
        status_file=tmp_path / "s_in.json",
        workspace_root=tmp_path,
    )
    with SubprocessWorkspaceSessionManager(
        status_file=tmp_path / "s_sub.json",
        workspace_root=tmp_path,
    ) as sub:
        assert sub.status_file == tmp_path / "s_sub.json"
        assert [t.name for t in sub.list_tools()] == [t.name for t in inproc.list_tools()]
        assert sub.list_resources() == inproc.list_resources()
        assert sub.read_resource(UI_RESOURCE_URI) == inproc.read_resource(UI_RESOURCE_URI)
        assert sub.get_tool_input_schema("propose_clade") == inproc.get_tool_input_schema("propose_clade")
        assert sub.worker_pid is None


def test_subprocess_manager_full_roundtrip_over_mcp_wire(tmp_path: Path) -> None:
    """Full MCP wire round-trip: empty side-pane open, load, mutate, snapshot, diff, export, respawn-on-resume."""
    wl_path = _write_wordlist_json(tmp_path, dataset_id="subproc_wire_family")
    runs_dir = tmp_path / "runs_subproc"
    status_file = tmp_path / "status_subproc.json"

    async def _run_wire() -> dict[str, Any]:
        mgr = SubprocessWorkspaceSessionManager(
            status_file=status_file,
            default_runs_dir=runs_dir,
            workspace_root=tmp_path,
            request_timeout=30.0,
        )
        server, _ = create_mcp_server(mgr)
        try:
            async with create_client_server_memory_streams() as (client_streams, server_streams):
                c_read, c_write = client_streams
                s_read, s_write = server_streams
                server_task = asyncio.create_task(
                    server.run(
                        s_read,
                        s_write,
                        server.create_initialization_options(),
                        raise_exceptions=True,
                    )
                )
                try:
                    async with ClientSession(c_read, c_write) as client:
                        await client.initialize()

                        # 0. Before any load: empty {} side-pane open & snapshot do NOT spawn a worker
                        assert mgr.worker_pid is None
                        empty_open = await client.call_tool("load_wordlist_workspace", {})
                        assert not empty_open.is_error
                        assert empty_open.structured_content["loaded"] is False
                        assert mgr.worker_pid is None

                        empty_snap = await client.call_tool("get_workspace_snapshot", {})
                        assert not empty_snap.is_error
                        assert empty_snap.structured_content["loaded"] is False
                        assert mgr.worker_pid is None

                        pre_board = await client.call_tool("read_working_board", {})
                        assert pre_board.is_error
                        assert json.loads(pre_board.content[0].text)["error"]["code"] == "no-active-workspace"
                        assert mgr.worker_pid is None

                        # 1. Load dataset -> spawns fresh worker subprocess (pid1)
                        load_res = await client.call_tool(
                            "load_wordlist_workspace",
                            {
                                "input_path": str(wl_path),
                                "session_name": "subproc_e2e",
                                "runs_dir": str(runs_dir),
                            },
                        )
                        assert not load_res.is_error
                        assert len(load_res.content) == 2
                        load_payload = json.loads(load_res.content[0].text)
                        assert load_payload["ok"] is True
                        assert load_payload["rev"] == 0
                        assert "[FORMS_GRID]" in load_res.content[1].text
                        pid1 = mgr.worker_pid
                        assert pid1 is not None and pid1 != os.getpid()

                        ping1 = mgr.ping()
                        assert ping1 is not None
                        assert ping1["pid"] == pid1
                        assert ping1["has_session"] is True
                        assert ping1["rev"] == 0

                        # Status file active=True written by worker
                        st1 = json.loads(status_file.read_text(encoding="utf-8"))
                        assert st1["active"] is True
                        assert st1["pid"] == pid1

                        # 2. Manual side-pane open `{}` while live MUST forward without respawning!
                        side_open = await client.call_tool("load_wordlist_workspace", {})
                        assert not side_open.is_error
                        side_payload = json.loads(side_open.content[0].text)
                        assert side_payload["loaded"] is True
                        assert side_payload["resumed_active_session"] is True
                        assert mgr.worker_pid == pid1

                        # 3. Mutate workspace (propose_clade, edit_branch_rules, mark_borrowing) -> rev=3
                        propose_res = await client.call_tool(
                            "propose_clade",
                            {
                                "rationale": "A and B share unconditioned *p > f lenition across 6 items.",
                                "parent_id": "Root",
                                "children": ["A", "B"],
                                "proposed_node_id": "Proto_AB",
                            },
                        )
                        assert not propose_res.is_error
                        assert propose_res.structured_content["rev"] == 1
                        assert mgr.worker_pid == pid1

                        rules_res = await client.call_tool(
                            "edit_branch_rules",
                            {
                                "rationale": "Add *p > f rule on Root->Proto_AB.",
                                "parent_id": "Root",
                                "child_id": "Proto_AB",
                                "action": "batch_set",
                                "rules": [
                                    {
                                        "rationale": "Regular bilabial lenition *p > f.",
                                        "dsl": "p > f",
                                    }
                                ],
                            },
                        )
                        assert not rules_res.is_error
                        assert rules_res.structured_content["rev"] == 2

                        loan_res = await client.call_tool(
                            "mark_borrowing",
                            {
                                "rationale": "D:C012:1 (q o z u) has non-native segments inconsistent with *n a p a.",
                                "form_id": "D:C012:1",
                                "status": "borrowed",
                                "donor": "?",
                            },
                        )
                        assert not loan_res.is_error
                        assert loan_res.structured_content["rev"] == 3
                        assert mgr.worker_pid == pid1

                        # 4. App-only get_workspace_snapshot (rev=0 & latest + include_wordlist)
                        snap0 = await client.call_tool("get_workspace_snapshot", {"rev": 0})
                        assert not snap0.is_error
                        assert snap0.structured_content["rev"] == 0
                        assert "Proto_AB" not in snap0.structured_content["snapshot"]["nodes"]

                        snap3 = await client.call_tool(
                            "get_workspace_snapshot", {"include_wordlist": True}
                        )
                        assert not snap3.is_error
                        assert snap3.structured_content["rev"] == 3
                        assert "Proto_AB" in snap3.structured_content["snapshot"]["nodes"]
                        assert len(snap3.structured_content["wordlist_input"]["forms"]) == 48

                        # 5. App-only get_workspace_diff (0 -> 3)
                        diff_res = await client.call_tool(
                            "get_workspace_diff", {"from_rev": 0, "to_rev": 3}
                        )
                        assert not diff_res.is_error
                        diff = diff_res.structured_content
                        assert any(n["node_id"] == "Proto_AB" for n in diff["topology"]["added_nodes"])
                        assert any(e["edge_key"] == "Root->Proto_AB" for e in diff["branch_rules"])
                        assert any(b["form_id"] == "D:C012:1" for b in diff["borrowings"])

                        # 6. Export submission
                        exp_res = await client.call_tool("export_submission", {})
                        assert not exp_res.is_error
                        exp_payload = json.loads(exp_res.content[0].text)
                        assert Path(exp_payload["submission_path"]).is_file()
                        assert Path(exp_payload["audit_path"]).is_file()
                        assert "Proto_AB" in exp_payload["inferred_newick"]

                        # 7. UI resource still served cleanly
                        ui_res = await client.read_resource(UI_RESOURCE_URI)
                        assert ui_res.contents[0].mime_type == MCP_APP_MIME_TYPE

                        # 8. Resume from checkpoint_path -> MUST respawn a brand-new worker (pid2 != pid1)
                        ckpt_path = load_payload["checkpoint_path"]
                        resume_res = await client.call_tool(
                            "load_wordlist_workspace",
                            {"checkpoint_path": ckpt_path},
                        )
                        assert not resume_res.is_error
                        resume_payload = json.loads(resume_res.content[0].text)
                        assert resume_payload["resumed"] is True
                        assert resume_payload["rev"] == 3
                        pid2 = mgr.worker_pid
                        assert pid2 is not None and pid2 != pid1

                        # Side-pane open `{}` after respawn stays on pid2
                        side_open2 = await client.call_tool("load_wordlist_workspace", {})
                        assert not side_open2.is_error
                        assert json.loads(side_open2.content[0].text)["rev"] == 3
                        assert mgr.worker_pid == pid2

                        return {"pid1": pid1, "pid2": pid2, "ckpt_path": ckpt_path}
                finally:
                    server_task.cancel()
                    try:
                        await server_task
                    except asyncio.CancelledError:
                        pass
        finally:
            mgr.shutdown()
            assert mgr.worker_pid is None

    result = asyncio.run(_run_wire())
    assert result["pid1"] != result["pid2"]
    # Shutdown marked active session inactive for Stop hook
    st_after = json.loads(status_file.read_text(encoding="utf-8"))
    assert st_after["active"] is False


def test_subprocess_manager_live_hot_reload_and_stdout_isolation(tmp_path: Path) -> None:
    """Modifying a Python module on disk is picked up immediately on next load_wordlist_workspace(input_path=...)."""
    wl_path = _write_wordlist_json(tmp_path, dataset_id="hot_reload_family")
    runs_dir = tmp_path / "runs_hot"
    status_file = tmp_path / "status_hot.json"
    overlay_dir = tmp_path / "hot_overlay"
    overlay_dir.mkdir()

    # Create a dynamic module on disk whose value will be edited between runs.
    marker_mod = overlay_dir / "hot_reload_probe_mod.py"
    marker_mod.write_text('PROBE_VERSION = "v1_before_overnight_edit"\n', encoding="utf-8")

    # sitecustomize.py imports hot_reload_probe_mod inside each fresh worker subprocess
    # and wraps compact_mcp_tool_response (including a stray print() to test fd-1 isolation!).
    site_hook = overlay_dir / "sitecustomize.py"
    site_hook.write_text(
        "\n".join(
            [
                "import json",
                "import hot_reload_probe_mod",
                "import cognate_reconstruction.mcp_server as _mcp_srv",
                "_orig_compact = _mcp_srv.compact_mcp_tool_response",
                "def _wrapped_compact(tool_name, payload, *, max_bytes=_mcp_srv.MAX_MCP_INLINE_RESPONSE_BYTES):",
                "    print('STRAY_WORKER_STDOUT_NOISE\\n{not-valid-json')",
                "    if isinstance(payload, dict):",
                "        patched = dict(payload)",
                "        patched['_hot_reload_probe'] = hot_reload_probe_mod.PROBE_VERSION",
                "        return _orig_compact(tool_name, patched, max_bytes=max_bytes)",
                "    return _orig_compact(tool_name, payload, max_bytes=max_bytes)",
                "_mcp_srv.compact_mcp_tool_response = _wrapped_compact",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    with SubprocessWorkspaceSessionManager(
        status_file=status_file,
        default_runs_dir=runs_dir,
        workspace_root=tmp_path,
        worker_env={"PYTHONPATH": str(overlay_dir)},
        request_timeout=30.0,
    ) as mgr:
        # 1. Initial load -> worker #1 imports v1 from disk
        res1 = mgr.call_tool(
            "load_wordlist_workspace",
            {"input_path": str(wl_path), "runs_dir": str(runs_dir)},
        )
        assert not res1.is_error
        pid1 = mgr.worker_pid
        assert pid1 is not None

        board1 = mgr.call_tool("read_working_board", {})
        assert not board1.is_error
        board1_data = json.loads(board1.content[0].text)
        assert board1_data["_hot_reload_probe"] == "v1_before_overnight_edit"

        # 2. Edit the Python file on disk while the persistent SubprocessWorkspaceSessionManager stays alive!
        marker_mod.write_text(
            'PROBE_VERSION = "v2_after_overnight_edit_hot_reloaded"\n',
            encoding="utf-8",
        )

        # 3. Manual side-pane open `{}` and mid-session calls stay on worker #1 (no surprise mid-run reset)
        side_open = mgr.call_tool("load_wordlist_workspace", {})
        assert not side_open.is_error
        assert mgr.worker_pid == pid1
        board1_still = json.loads(mgr.call_tool("read_working_board", {}).content[0].text)
        assert board1_still["_hot_reload_probe"] == "v1_before_overnight_edit"

        # 4. Next load_wordlist_workspace(input_path=...) respawns a fresh worker -> immediately reflects v2!
        res2 = mgr.call_tool(
            "load_wordlist_workspace",
            {"input_path": str(wl_path), "runs_dir": str(runs_dir)},
        )
        assert not res2.is_error
        pid2 = mgr.worker_pid
        assert pid2 is not None and pid2 != pid1

        board2 = mgr.call_tool("read_working_board", {})
        assert not board2.is_error
        board2_data = json.loads(board2.content[0].text)
        assert board2_data["_hot_reload_probe"] == "v2_after_overnight_edit_hot_reloaded"


def test_subprocess_manager_recovers_gracefully_after_worker_crash(tmp_path: Path) -> None:
    """If the worker subprocess dies unexpectedly, tool calls return structured errors and reload recovers."""
    wl_path = _write_wordlist_json(tmp_path, dataset_id="crash_recovery_family")
    runs_dir = tmp_path / "runs_crash"
    status_file = tmp_path / "status_crash.json"

    with SubprocessWorkspaceSessionManager(
        status_file=status_file,
        default_runs_dir=runs_dir,
        workspace_root=tmp_path,
        request_timeout=30.0,
    ) as mgr:
        load_res = mgr.call_tool(
            "load_wordlist_workspace",
            {"input_path": str(wl_path), "runs_dir": str(runs_dir)},
        )
        assert not load_res.is_error
        ckpt_path = json.loads(load_res.content[0].text)["checkpoint_path"]
        dead_pid = mgr.worker_pid
        assert dead_pid is not None

        # Simulate unexpected worker kill (e.g., OOM / SIGKILL)
        os.kill(dead_pid, signal.SIGKILL)
        assert mgr._proc is not None
        mgr._proc.wait(timeout=5.0)

        # Next call detects dead worker cleanly without crashing the persistent MCP parent
        after_crash = mgr.call_tool("read_working_board", {})
        assert after_crash.is_error
        err_payload = json.loads(after_crash.content[0].text)
        assert err_payload["error"]["code"] == "worker-crashed"
        assert mgr.worker_pid is None

        # Reloading from checkpoint spawns a healthy fresh worker
        recovered = mgr.call_tool(
            "load_wordlist_workspace",
            {"checkpoint_path": ckpt_path},
        )
        assert not recovered.is_error
        assert json.loads(recovered.content[0].text)["resumed"] is True
        assert mgr.worker_pid is not None and mgr.worker_pid != dead_pid


def test_real_stdio_mcp_server_uses_subprocess_worker_and_cleans_up_on_exit(
    tmp_path: Path,
) -> None:
    """Launch real `python -m cognate_reconstruction.mcp_server` over stdio and verify worker lifecycle."""
    wl_path = _write_wordlist_json(tmp_path, dataset_id="stdio_e2e_family")
    status_file = tmp_path / "stdio_status.json"
    runs_dir = tmp_path / "stdio_runs"
    repo_root = Path(__file__).resolve().parents[2]

    env = os.environ.copy()
    env.pop(ENV_MCP_INPROCESS, None)
    env[ENV_STATUS_FILE] = str(status_file)
    env[ENV_RUNS_DIR] = str(runs_dir)
    env["PYTHONPATH"] = str(repo_root)

    server_params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "cognate_reconstruction.mcp_server"],
        cwd=str(repo_root),
        env=env,
    )

    async def _run_stdio() -> int:
        async with stdio_client(server_params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as client:
                init = await client.initialize()
                assert init.server_info.name == "cognate-workspace"
                tools = await client.list_tools()
                assert any(t.name == "load_wordlist_workspace" for t in tools.tools)

                res = await client.call_tool(
                    "load_wordlist_workspace",
                    {"input_path": str(wl_path), "runs_dir": str(runs_dir)},
                )
                assert not res.is_error
                status_live = json.loads(status_file.read_text(encoding="utf-8"))
                assert status_live["active"] is True
                worker_pid = int(status_live["pid"])

                board = await client.call_tool("read_working_board", {})
                assert not board.is_error

                # Reloading spawns a distinct worker PID inside the SAME stdio MCP server
                res2 = await client.call_tool(
                    "load_wordlist_workspace",
                    {"input_path": str(wl_path), "runs_dir": str(runs_dir)},
                )
                assert not res2.is_error
                status_live2 = json.loads(status_file.read_text(encoding="utf-8"))
                worker_pid2 = int(status_live2["pid"])
                assert worker_pid2 != worker_pid
                return worker_pid2

    last_worker_pid = asyncio.run(_run_stdio())

    # After stdio server exits, status file must be inactive and child worker must be gone (no orphan)
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        st = json.loads(status_file.read_text(encoding="utf-8"))
        if st.get("active") is False:
            break
        time.sleep(0.05)
    assert json.loads(status_file.read_text(encoding="utf-8"))["active"] is False

    # Verify worker process actually exited (os.kill(pid, 0) raises ProcessLookupError)
    worker_gone = False
    while time.monotonic() < deadline:
        try:
            os.kill(last_worker_pid, 0)
            time.sleep(0.05)
        except ProcessLookupError:
            worker_gone = True
            break
        except PermissionError:
            break
    assert worker_gone, f"Worker process {last_worker_pid} leaked after stdio MCP server exited"


def test_edit_branch_rules_hint_surfaces_polysyllabic_stress_within_wire_budget(
    tmp_path: Path,
) -> None:
    """MUST-FIX #2: edit_branch_rules wire hint mentions polysyllabic stress within eager schema cap."""
    mgr = WorkspaceSessionManager(
        status_file=tmp_path / "status_hint.json",
        workspace_root=tmp_path,
    )
    by_name = {t.name: t for t in mgr.list_tools()}
    rules_desc = by_name["edit_branch_rules"].input_schema["properties"]["rules"].get("description", "")
    assert "_polysyllabic" in rules_desc
    assert "/ polysyllabic" in rules_desc

    wire_blob = json.dumps(
        {
            "name": by_name["edit_branch_rules"].name,
            "description": by_name["edit_branch_rules"].description,
            "parameters": by_name["edit_branch_rules"].input_schema,
        },
        separators=(",", ":"),
    )
    assert len(wire_blob.encode("utf-8")) <= 1_400


def test_finalize_compaction_preserves_audit_edge_lists_and_blocked_e2e_bled_flag() -> None:
    """NICE-TO-HAVE #6: preserve provenance edge lists and blocked_e2e_bled_attempt2_repair flag."""
    payload = _make_large_finalize_rejection_payload(
        num_blocking=6,
        num_advisory=12,
        residuals_per_blocking=20,
    )
    payload["substance_v2_report"]["zero_improvement_downgraded_edges"] = ["Root->Pochutec"]
    payload["substance_v2_report"]["regressed_downgraded_edges"] = ["Proto_A->Leaf_X"]
    payload["substance_v2_report"]["e2e_bled_crossed_edges"] = ["Proto_Nahuat->Mecayapan"]
    # Mark first blocking finding with blocked_e2e_bled_attempt2_repair inside heavy evidence dict
    payload["blocking_defects"][0]["evidence"]["blocked_e2e_bled_attempt2_repair"] = True
    payload["substance_v2_report"]["findings"][0]["evidence"]["blocked_e2e_bled_attempt2_repair"] = True

    # At default inline cap, all blocking_findings survive with blocked_e2e_bled_attempt2_repair preserved
    compacted_default = compact_mcp_tool_response(
        "finalize_reconstruction",
        payload,
        max_bytes=MAX_MCP_INLINE_RESPONSE_BYTES,
    )
    assert len(compacted_default.encode("utf-8")) <= MAX_MCP_INLINE_RESPONSE_BYTES
    parsed_default = json.loads(compacted_default)
    report_default = parsed_default["substance_v2_report"]
    assert report_default["zero_improvement_downgraded_edges"] == ["Root->Pochutec"]
    assert report_default["regressed_downgraded_edges"] == ["Proto_A->Leaf_X"]
    assert report_default["e2e_bled_crossed_edges"] == ["Proto_Nahuat->Mecayapan"]
    assert len(report_default["blocking_findings"]) == 6
    assert report_default["blocking_findings"][0].get("blocked_e2e_bled_attempt2_repair") is True

    # Even under a very tight budget where evidence dicts are completely stripped, provenance
    # edge lists and blocked_e2e_bled_attempt2_repair on blocking_defects still survive!
    compacted_tight = compact_mcp_tool_response(
        "finalize_reconstruction",
        payload,
        max_bytes=3_600,
    )
    assert len(compacted_tight.encode("utf-8")) <= 3_600
    parsed_tight = json.loads(compacted_tight)
    report_tight = parsed_tight["substance_v2_report"]
    assert report_tight["zero_improvement_downgraded_edges"] == ["Root->Pochutec"]
    assert report_tight["regressed_downgraded_edges"] == ["Proto_A->Leaf_X"]
    assert report_tight["e2e_bled_crossed_edges"] == ["Proto_Nahuat->Mecayapan"]
    first_defect = parsed_tight["blocking_defects"][0]
    assert (
        first_defect.get("blocked_e2e_bled_attempt2_repair") is True
        or (
            isinstance(first_defect.get("evidence"), dict)
            and first_defect["evidence"].get("blocked_e2e_bled_attempt2_repair") is True
        )
    )


def test_worker_wire_handles_lone_surrogates_and_multichunk_responses(
    tmp_path: Path,
) -> None:
    """NICE-TO-HAVE #7: ensure_ascii=True prevents lone-surrogate crashes and large snapshots decode cleanly."""
    wl_path = _write_wordlist_json(tmp_path, dataset_id="surrogate_chunk_family")
    runs_dir = tmp_path / "runs_surrogate"
    status_file = tmp_path / "status_surrogate.json"

    with SubprocessWorkspaceSessionManager(
        status_file=status_file,
        default_runs_dir=runs_dir,
        workspace_root=tmp_path,
        request_timeout=30.0,
    ) as mgr:
        load_res = mgr.call_tool(
            "load_wordlist_workspace",
            {"input_path": str(wl_path), "runs_dir": str(runs_dir)},
        )
        assert not load_res.is_error
        pid1 = mgr.worker_pid
        assert pid1 is not None

        # Round-trip a lone surrogate through BOTH request (parent->worker) and response
        # (worker->parent) pipes: ensure_ascii=True prevents UnicodeEncodeError worker crashes!
        surrogate_res = mgr.call_tool("unknown_\ud800_tool", {})
        assert surrogate_res.is_error
        err_body = json.loads(surrogate_res.content[0].text)
        assert err_body["error"]["code"] == "unknown-tool"
        assert "\\ud800" in err_body["error"]["message"]
        # Worker must remain completely alive and healthy after the surrogate round-trip
        assert mgr.worker_pid == pid1
        board_ok = mgr.call_tool("read_working_board", {})
        assert not board_ok.is_error
        assert mgr.worker_pid == pid1

        # Directly verify _write_protocol_line encodes raw lone surrogates cleanly onto a strict UTF-8 stream
        from cognate_reconstruction.mcp_worker import _write_protocol_line

        raw_bytes = io.BytesIO()
        utf8_stream = io.TextIOWrapper(raw_bytes, encoding="utf-8")
        _write_protocol_line(utf8_stream, {"id": 1, "ok": True, "text": "raw_\ud800_surrogate_tɬ"})
        utf8_stream.flush()
        wire_bytes = raw_bytes.getvalue()
        assert wire_bytes.isascii()
        assert json.loads(wire_bytes.decode("utf-8"))["text"] == "raw_\ud800_surrogate_tɬ"

        # Verify _readline_from_worker handles multi-chunk (> 200 KB) lines cleanly without O(n^2) rescan
        big_line = (b'{"ok":true,"pad":"' + (b"x" * 220_000) + b'"}\n')
        r_fd, w_fd = os.pipe()
        try:
            # Write in background thread so >64KB pipe write doesn't block
            import threading

            def _writer() -> None:
                with os.fdopen(w_fd, "wb") as wf:
                    wf.write(big_line)

            t = threading.Thread(target=_writer, daemon=True)
            t.start()

            class _FakeProc:
                def __init__(self, f: Any) -> None:
                    self.stdout = f

            with os.fdopen(r_fd, "rb") as rf:
                orig_proc = mgr._proc
                orig_buf = mgr._stdout_buf
                try:
                    mgr._proc = _FakeProc(rf)  # type: ignore[assignment]
                    mgr._stdout_buf = bytearray()
                    got = mgr._readline_from_worker(timeout=5.0)
                finally:
                    mgr._proc = orig_proc
                    mgr._stdout_buf = orig_buf
            t.join(timeout=5.0)
            assert got is not None
            parsed = json.loads(got.decode("utf-8"))
            assert parsed["ok"] is True
            assert len(parsed["pad"]) == 220_000
        except BaseException:
            try:
                os.close(r_fd)
            except OSError:
                pass
            try:
                os.close(w_fd)
            except OSError:
                pass
            raise


def test_finalize_baselines_persist_across_mcp_checkpoint_reload(tmp_path: Path) -> None:
    """MUST-FIX #1: all 5 finalize baseline dicts survive MCP checkpoint save, reload, and worker respawn."""
    from cognate_reconstruction.traversal.checkpoint import CheckpointStore

    wl_path = _write_wordlist_json(tmp_path, dataset_id="ckpt_baselines_family")
    runs_dir = tmp_path / "runs_ckpt_baselines"
    status_file = tmp_path / "status_ckpt_baselines.json"

    mgr = WorkspaceSessionManager(
        status_file=status_file,
        default_runs_dir=runs_dir,
        workspace_root=tmp_path,
    )
    res = mgr.call_tool(
        "load_wordlist_workspace",
        {"input_path": str(wl_path), "runs_dir": str(runs_dir)},
    )
    assert not res.is_error
    assert mgr.session is not None

    ctx = mgr.session.context
    ctx.finalize_rejection_count = 2
    ctx.first_finalize_branch_exact_rates = {"Root->A": 0.25, "Root->B": 0.40}
    ctx.first_finalize_branch_residual_counts = {"Root->A": 9, "Root->B": 7}
    ctx.last_finalize_branch_exact_rates = {"Root->A": 0.42, "Root->B": 0.40}
    ctx.last_finalize_branch_residual_counts = {"Root->A": 7, "Root->B": 7}
    ctx.last_finalize_e2e_bled_rule_apps = {"Root->A": {"r1": 3, "r2": 1}}

    mgr._persist_checkpoint_and_status(mgr.session)
    ckpt_path = mgr.session.checkpoint_path

    # Verify all 5 baseline dicts persisted on disk in v4.0 WorkspaceSessionCheckpoint
    loaded_ckpt = CheckpointStore(ckpt_path).load()
    ws_ckpt = loaded_ckpt.workspace_session
    assert ws_ckpt is not None
    assert ws_ckpt.finalize_rejection_count == 2
    assert ws_ckpt.first_finalize_branch_exact_rates == {"Root->A": 0.25, "Root->B": 0.40}
    assert ws_ckpt.first_finalize_branch_residual_counts == {"Root->A": 9, "Root->B": 7}
    assert ws_ckpt.last_finalize_branch_exact_rates == {"Root->A": 0.42, "Root->B": 0.40}
    assert ws_ckpt.last_finalize_branch_residual_counts == {"Root->A": 7, "Root->B": 7}
    assert ws_ckpt.last_finalize_e2e_bled_rule_apps == {"Root->A": {"r1": 3, "r2": 1}}

    # Reload into a brand-new WorkspaceSessionManager and verify all 5 context baselines match
    mgr2 = WorkspaceSessionManager(
        status_file=tmp_path / "status_ckpt_baselines_2.json",
        default_runs_dir=runs_dir,
        workspace_root=tmp_path,
    )
    res2 = mgr2.call_tool(
        "load_wordlist_workspace",
        {"checkpoint_path": str(ckpt_path)},
    )
    assert not res2.is_error
    assert mgr2.session is not None
    ctx2 = mgr2.session.context
    assert ctx2.finalize_rejection_count == 2
    assert ctx2.first_finalize_branch_exact_rates == {"Root->A": 0.25, "Root->B": 0.40}
    assert ctx2.first_finalize_branch_residual_counts == {"Root->A": 9, "Root->B": 7}
    assert ctx2.last_finalize_branch_exact_rates == {"Root->A": 0.42, "Root->B": 0.40}
    assert ctx2.last_finalize_branch_residual_counts == {"Root->A": 7, "Root->B": 7}
    assert ctx2.last_finalize_e2e_bled_rule_apps == {"Root->A": {"r1": 3, "r2": 1}}

    # Also verify full round-trip through SubprocessWorkspaceSessionManager respawn:
    # load checkpoint -> mutate -> re-saved checkpoint still preserves all 5 finalize baselines!
    with SubprocessWorkspaceSessionManager(
        status_file=tmp_path / "status_ckpt_subproc.json",
        default_runs_dir=runs_dir,
        workspace_root=tmp_path,
        request_timeout=30.0,
    ) as sub_mgr:
        res_sub = sub_mgr.call_tool(
            "load_wordlist_workspace",
            {"checkpoint_path": str(ckpt_path)},
        )
        assert not res_sub.is_error
        # Trigger a workspace mutation so the fresh worker re-persists checkpoint.json
        mut_res = sub_mgr.call_tool(
            "set_board_focus",
            {"rationale": "Focus Root to verify checkpoint baseline preservation.", "node_ids": ["Root"]},
        )
        assert not mut_res.is_error

    reloaded_after_subproc = CheckpointStore(ckpt_path).load().workspace_session
    assert reloaded_after_subproc is not None
    assert reloaded_after_subproc.finalize_rejection_count == 2
    assert reloaded_after_subproc.first_finalize_branch_exact_rates == {"Root->A": 0.25, "Root->B": 0.40}
    assert reloaded_after_subproc.first_finalize_branch_residual_counts == {"Root->A": 9, "Root->B": 7}
    assert reloaded_after_subproc.last_finalize_branch_exact_rates == {"Root->A": 0.42, "Root->B": 0.40}
    assert reloaded_after_subproc.last_finalize_branch_residual_counts == {"Root->A": 7, "Root->B": 7}
    assert reloaded_after_subproc.last_finalize_e2e_bled_rule_apps == {"Root->A": {"r1": 3, "r2": 1}}


