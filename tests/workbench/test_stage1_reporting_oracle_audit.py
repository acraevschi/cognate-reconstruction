"""Stage 1 Wave 1C audit tests (1A #18, #19 & Branch 2b)."""

from __future__ import annotations

import importlib.util
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest

from cognate_reconstruction.agent.schemas import (
    CommitReconstructionArgs,
    CommittedReconstruction,
    CommittedSoundRule,
    LLMMessage,
    LLMToolCall,
    LLMToolDefinition,
    MessageRole,
    NodeLexiconSummary,
    NodePromptPayload,
)
from cognate_reconstruction.agent.trajectory import AgentNodeMetrics, AgentTrajectory
from cognate_reconstruction.inspect_run import RunArtifacts, build_report, render_text
from cognate_reconstruction.schemas.historical import (
    HistoricalFormBinding,
    HistoricalFormRole,
)
from cognate_reconstruction.schemas.ingestion import WorkbenchPayload
from cognate_reconstruction.schemas.inventory import (
    CommitProtoInventoryArgs,
    CommittedProtoInventory,
    CorrespondenceCommitment,
    ResiduePolicy,
    derive_set_id,
)
from cognate_reconstruction.schemas.lexicon import (
    CognateMembership,
    CognateMembershipInterpretation,
    CognateMembershipProvenance,
    CognateMembershipScope,
    LanguageLexicon,
    LexicalForm,
)
from cognate_reconstruction.schemas.synthetic import (
    SyntheticBranchCascade,
    SyntheticFamilyDefinition,
    SyntheticNoise,
    SyntheticProtoForm,
)
from cognate_reconstruction.schemas.beam import (
    ConceptCandidateDistribution,
    NodeBeamState,
    ReconstructionCandidate,
)
from cognate_reconstruction.schemas.traversal import (
    ReconstructionDiagnostics,
    ReconstructionStep,
)
from cognate_reconstruction.synthesis.generator import _perturb, generate_family
from cognate_reconstruction.synthesis.scoring import (
    CommittedBranchRule,
    score_run,
)
from cognate_reconstruction.visualize_run import (
    digest_arguments,
    digest_result,
    render_page,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_tool_module(name: str, filename: str):
    tools = str(REPO_ROOT / "tools")
    if tools not in sys.path:
        sys.path.insert(0, tools)
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "tools" / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _make_trajectory(
    *,
    trajectory_id: str,
    node_id: str,
    completed: bool,
    tool_calls: int,
    failed_calls: int,
    protocol_failures: int,
    error_codes: dict[str, int] | None = None,
    duration_seconds: float = 5.0,
    committed_count: int = 1,
    inventory: bool = False,
) -> AgentTrajectory:
    now = datetime.now(UTC)
    if not completed:
        commit = None
        step = None
    elif inventory:
        children = ("A", "B")
        c = CorrespondenceCommitment(
            set_id=derive_set_id(
                ("p", "b"),
                children,
                segmentation_overlay_id=None,
                alignment_overlay_id=None,
            ),
            reflexes=("p", "b"),
            proto_segment="p",
            support=2,
            confidence=0.9,
            rationale="B lenited *p > b.",
            directionality_rationale="A retains *p.",
        )
        commit = CommittedProtoInventory(
            request=CommitProtoInventoryArgs(
                node_id=node_id,
                child_node_ids=children,
                commitments=(c,),
                residue_policy=ResiduePolicy.DROP,
                summary="Inventory reconstruction.",
            ),
            proto_phonemes=("p",),
        )
        step = ReconstructionStep(
            parent_node_id=node_id,
            child_node_ids=children,
            input_beams=(),
            output_beam=NodeBeamState(
                node_id=node_id,
                beam_width=1,
                distributions=(
                    ConceptCandidateDistribution(
                        concept_id="c1",
                        candidates=(
                            ReconstructionCandidate(
                                candidate_id=f"{node_id}:c1",
                                segments=("p", "a"),
                                probability=1.0,
                                log_score=0.0,
                                derivations=(),
                            ),
                        ),
                    ),
                ),
            ),
            diagnostics=ReconstructionDiagnostics(
                rule_count=0,
                rule_complexity_cost=0,
                rule_results_evaluated=0,
                successful_applications=0,
                target_absent=0,
                context_mismatches=0,
                anchor_mismatches=0,
                rule_coverage=0.0,
                committed_set_count=committed_count,
                proto_phoneme_count=1,
                assembled_column_count=2,
                unaccounted_column_count=0,
                unaccounted_column_rate=0.0,
                cross_branch_assembly_rate=0.0,
                anomaly_count=0,
                anomaly_rate=0.0,
                identity_reconstruction=False,
            ),
        )
    else:
        commit = CommittedReconstruction(
            request=CommitReconstructionArgs(
                node_id=node_id,
                rules=(
                    CommittedSoundRule(
                        dsl="b > p",
                        source_child_ids=("B",),
                        confidence=0.9,
                        rationale="B lenited *p > b.",
                        directionality_rationale="A retains *p.",
                    ),
                ),
                anomalies=(),
                summary="Rule reconstruction.",
            ),
            parsed_rules=(),
        )
        step = ReconstructionStep(
            parent_node_id=node_id,
            child_node_ids=("A", "B"),
            input_beams=(),
            output_beam=NodeBeamState(
                node_id=node_id,
                beam_width=1,
                distributions=(
                    ConceptCandidateDistribution(
                        concept_id="c1",
                        candidates=(
                            ReconstructionCandidate(
                                candidate_id=f"{node_id}:c1",
                                segments=("p", "a"),
                                probability=1.0,
                                log_score=0.0,
                                derivations=(),
                            ),
                        ),
                    ),
                ),
            ),
            diagnostics=ReconstructionDiagnostics(
                rule_count=committed_count,
                rule_complexity_cost=2,
                rule_results_evaluated=2,
                successful_applications=1,
                target_absent=0,
                context_mismatches=0,
                anchor_mismatches=0,
                rule_coverage=0.5,
                anomaly_count=0,
                anomaly_rate=0.0,
                identity_reconstruction=False,
            ),
        )
    return AgentTrajectory(
        trajectory_id=trajectory_id,
        schema_version="3.0",
        run_id="run:audit",
        configuration_sha256="0" * 64,
        node_id=node_id,
        provider_adapter="ScriptedProvider",
        instruction_sha256="1" * 64,
        tool_schema_sha256="2" * 64,
        payload_schema_sha256="3" * 64,
        trajectory_schema_sha256="4" * 64,
        initial_payload=NodePromptPayload(
            node_id=node_id,
            active_children=(
                NodeLexiconSummary(node_id="A", name="A", form_count=1, concept_count=1),
                NodeLexiconSummary(node_id="B", name="B", form_count=1, concept_count=1),
            ),
        ),
        tool_definitions=(
            LLMToolDefinition(
                name="commit_reconstruction",
                description="commit",
                parameters={"type": "object"},
            ),
        ),
        messages=(LLMMessage(role=MessageRole.SYSTEM, content="system"),),
        metrics=AgentNodeMetrics(
            started_at=now,
            finished_at=now,
            duration_seconds=duration_seconds,
            turn_count=2,
            provider_attempts=2,
            retry_count=0,
            tool_call_count=tool_calls,
            failed_tool_call_count=failed_calls,
            protocol_failure_count=protocol_failures,
            tool_failures_by_type=error_codes or {},
            inspection_tool_calls=1,
            sound_law_tests=0,
            cascade_tests=0,
            assembly_tests=1 if inventory else 0,
            committed_rule_count=committed_count if completed else 0,
            committed_anomaly_count=0,
            committed_without_inspection=False,
            identity_without_testing=False,
        ),
        committed_reconstruction=commit,
        reconstruction_step=step,
        completed=completed,
        failure=None if completed else "aborted attempt",
    )


# ---------------------------------------------------------------------------
# 1. inspect_run: deduplicated pooling + accurate inventory label
# ---------------------------------------------------------------------------


def test_inspect_run_computes_family_summary_over_current_nodes_only(tmp_path: Path) -> None:
    stale_attempt = _make_trajectory(
        trajectory_id="traj:stale",
        node_id="PROTO",
        completed=False,
        tool_calls=99,
        failed_calls=50,
        protocol_failures=40,
        error_codes={"stale-error": 50},
        duration_seconds=120.0,
        committed_count=0,
        inventory=True,
    )
    active_attempt = _make_trajectory(
        trajectory_id="traj:active",
        node_id="PROTO",
        completed=True,
        tool_calls=4,
        failed_calls=1,
        protocol_failures=1,
        error_codes={"minor-error": 1},
        duration_seconds=3.5,
        committed_count=7,
        inventory=True,
    )
    artifacts = RunArtifacts(
        run_dir=tmp_path,
        result={
            "status": "completed",
            "internal_nodes": [],
            "lifecycle_summary": {"active_trajectory_ids": ["traj:active"]},
        },
        trajectories=(stale_attempt, active_attempt),
        events=(),
        notes=(),
    )
    report = build_report(artifacts)
    family = dict(report.family)
    assert family["nodes"] == "1 attempted, 1 completed, 0 failed"
    assert family["high quality"] == "1 of 1 (workflow filter, not a linguistic grade)"
    assert family["tool calls"] == "4 total, 1 rejected (1 protocol, 0 exploratory)"
    assert family["error codes"] == "minor-error x1"
    assert family["duration"] == "3.5s of model-loop time"
    # Inventory commitments must not be mislabeled as "committed rules".
    assert "committed rules" not in family
    assert family["committed sets"] == "7"
    text = render_text(report)
    assert "committed sets" in text


def test_inspect_run_distinguishes_rule_and_mixed_commit_labels(tmp_path: Path) -> None:
    rule_traj = _make_trajectory(
        trajectory_id="traj:rule",
        node_id="SUB",
        completed=True,
        tool_calls=3,
        failed_calls=0,
        protocol_failures=0,
        committed_count=2,
        inventory=False,
    )
    inv_traj = _make_trajectory(
        trajectory_id="traj:inv",
        node_id="PROTO",
        completed=True,
        tool_calls=3,
        failed_calls=0,
        protocol_failures=0,
        committed_count=5,
        inventory=True,
    )
    rule_only = build_report(
        RunArtifacts(
            run_dir=tmp_path,
            result={"internal_nodes": []},
            trajectories=(rule_traj,),
            events=(),
            notes=(),
        )
    )
    assert dict(rule_only.family)["committed rules"] == "2"

    mixed = build_report(
        RunArtifacts(
            run_dir=tmp_path,
            result={"internal_nodes": []},
            trajectories=(rule_traj, inv_traj),
            events=(),
            notes=(),
        )
    )
    assert dict(mixed.family)["committed sets / rules"] == "7"


# ---------------------------------------------------------------------------
# 2. visualize_run: XSS escaping, single-pass template, stored-hypothesis digests
# ---------------------------------------------------------------------------


def test_visualize_run_escapes_title_single_quotes_and_template_tokens() -> None:
    evil_run_dir = "</title><script>alert('xss')</script>%%SCRIPT%%"
    state = {
        "run_dir": evil_run_dir,
        "generated_at": "2026-11-27T00:00:00Z",
        "phase_order": ["survey", "inspect", "test", "commit", "other"],
        "tree": {"children": {}, "order": [], "roots": []},
        "nodes": {
            "n'\"<1>": {
                "node_id": "n'\"<1>",
                "status": "committed",
                "turns": [
                    {
                        "index": 1,
                        "text": "%%SCRIPT%% %%STATE%% %%LIVE%% %%POLL%% </script><script>x</script>",
                        "calls": [],
                    }
                ],
                "ribbon": [],
                "counters": {},
                "flags": [],
            }
        },
        "header": [],
        "family": [],
        "notes": [],
        "active_nodes": [],
    }
    page = render_page(state, live=True, poll_ms=1500)

    # Title is escaped so </title> cannot break out into HTML/script.
    title_open = page.index("<title>")
    title_close = page.index("</title>")
    title_body = page[title_open + len("<title>") : title_close]
    assert "<script>" not in title_body
    assert "&lt;/title&gt;&lt;script&gt;alert(&#x27;xss&#x27;)&lt;/script&gt;" in title_body

    # esc() in the embedded script escapes single quotes for single-quoted HTML attributes.
    assert ".replace(/'/g, \"&#x27;\")" in page

    # Single-pass substitution prevents literal %%SCRIPT%% etc. inside state JSON
    # from being expanded into JS source inside window.__STATE__.
    state_prefix = "window.__STATE__ = "
    state_start = page.index(state_prefix) + len(state_prefix)
    state_end = page.index(";\nwindow.__LIVE__ = ", state_start)
    raw_state_json = page[state_start:state_end]
    assert "const PHASE_LABEL" not in raw_state_json
    parsed_state = json.loads(raw_state_json.replace("<\\/", "</"))
    assert parsed_state["nodes"]["n'\"<1>"]["turns"][0]["text"].startswith("%%SCRIPT%%")
    assert "<\\/script>" in raw_state_json
    assert "window.__LIVE__ = true; window.__POLL_MS__ = 1500;" in page


def test_visualize_run_digests_stored_hypothesis_previews_and_commits() -> None:
    preview_args = {
        "choices": [
            {"set_id": "csu-1", "proto_segment": "p", "confidence": 0.9, "rationale": "r1"},
            {"set_id": "csu-2", "proto_segment": "t", "confidence": 0.9, "rationale": "r2"},
        ],
        "shared_claims": [
            {"pattern_id": "csp-1", "proto_segment": "k", "confidence": 0.9, "rationale": "r3"}
        ],
        "residue_policy": "drop",
    }
    preview_digest = digest_arguments("test_proto_assembly", preview_args)
    assert "2 choice(s)" in preview_digest
    assert "1 shared claim(s)" in preview_digest
    assert "0 commitment(s)" not in preview_digest

    patch_digest = digest_arguments(
        "test_proto_assembly",
        {
            "base_hypothesis_id": "hyp-3",
            "drop_set_ids": ["csu-old"],
            "choices": [{"set_id": "csu-new", "proto_segment": "m", "confidence": 0.9}],
        },
    )
    assert "patch hyp-3" in patch_digest
    assert "1 choice(s)" in patch_digest
    assert "1 drop set(s)" in patch_digest

    commit_digest = digest_arguments(
        "commit_reconstruction",
        {
            "node_id": "PROTO",
            "hypothesis_id": "hyp-4",
            "summary": "Proto labial retention with dorsal lenition.",
            "anomalies": [],
        },
    )
    assert "hypothesis hyp-4" in commit_digest
    assert "Proto labial retention" in commit_digest

    inv_commit_digest = digest_arguments(
        "commit_reconstruction",
        {
            "node_id": "PROTO",
            "inventory": {
                "child_node_ids": ["A", "B"],
                "commitments": [{"set_id": "csu-1"}],
                "shared_claims": [{"pattern_id": "csp-1"}],
                "residue_policy": "drop",
            },
            "summary": "Full inventory commit.",
        },
    )
    assert "1 commitment(s)" in inv_commit_digest
    assert "1 shared claim(s)" in inv_commit_digest
    assert "Full inventory commit." in inv_commit_digest

    assert "hypothesis hyp-4" in digest_result(
        "test_proto_assembly",
        {"hypothesis_id": "hyp-4", "assembled_concept_count": 12, "unaccounted_column_rate": 0.0},
    )
    assert "concepts assembled 12" in digest_result(
        "commit_reconstruction",
        {"status": "committed", "assembly": {"assembled_concept_count": 12, "unaccounted_column_rate": 0.0}},
    )


# ---------------------------------------------------------------------------
# 3. tools/oracle_ceiling.py: env-token topo-order, order invariance, CV fallbacks, no '+'
# ---------------------------------------------------------------------------


def test_oracle_ceiling_orders_rules_before_bleeding_their_environment_tokens() -> None:
    oc = _load_tool_module("oracle_ceiling", "oracle_ceiling.py")
    # Alphabetically 'k' < 'u'. Without env-token dependencies, k > ʔ runs first
    # and bleeds u > o / _k (turning 'u k' into 'u ʔ' instead of gold 'o ʔ').
    forms = {
        "c1": ("u", "k"),
        "c2": ("u", "p"),
        "c3": ("k", "a"),
    }
    gold = {
        "c1": ("o", "ʔ"),
        "c2": ("u", "p"),
        "c3": ("ʔ", "a"),
    }
    rules = oc.build_contextual_rules("child", forms, gold)
    produced = oc._apply(rules, forms)
    assert produced["c1"] == ("o", "ʔ")
    assert produced["c2"] == ("u", "p")
    assert produced["c3"] == ("ʔ", "a")


def test_oracle_ceiling_scopes_env_edges_to_attested_matches_and_prevents_false_cycles() -> None:
    oc = _load_tool_module("oracle_ceiling", "oracle_ceiling.py")
    # Two conditioned rules reference each other's source symbols as bare tokens
    # (u > o / _k and k > t / #_p), but k > t / #_p NEVER fires at the 'k'
    # neighbor of 'u k' (which is not word-initial before 'p'), nor does u > o / _k
    # fire next to '# k p'. Bare-symbol deps would create a false 2-cycle and drop both.
    forms = {
        "c1": ("u", "k"),
        "c2": ("u", "a"),
        "c3": ("k", "p"),
        "c4": ("k", "a"),
    }
    gold = {
        "c1": ("o", "k"),
        "c2": ("u", "a"),
        "c3": ("t", "p"),
        "c4": ("k", "a"),
    }
    rules, dropped, *_ = oc._build_contextual_rules_full(
        "child", forms, gold, cycle_breaking="drop"
    )
    assert dropped == ()
    produced = oc._apply(rules, forms)
    assert produced == gold


def test_oracle_ceiling_prevents_attested_context_feeding_and_preserves_fallback_cycle_telemetry() -> None:
    oc = _load_tool_module("oracle_ceiling", "oracle_ceiling.py")
    # Context feeding prevention: k > ʔ turns 'u k' into 'u ʔ'. If k > ʔ runs
    # before u > o / _ʔ, it falsely feeds u > o / _ʔ and turns 'u k' into 'o ʔ'
    # instead of gold 'u ʔ'. Ordering u > o / _ʔ before k > ʔ gets all 4 exact.
    forms = {
        "c1": ("u", "k"),
        "c2": ("u", "ʔ"),
        "c3": ("u", "p"),
        "c4": ("k", "a"),
    }
    gold = {
        "c1": ("u", "ʔ"),
        "c2": ("o", "ʔ"),
        "c3": ("u", "p"),
        "c4": ("ʔ", "a"),
    }
    rules = oc.build_contextual_rules("child", forms, gold, cycle_breaking="drop")
    assert oc._apply(rules, forms) == gold

    # SCC-only drop: p > b / _i and b > p / _i form a true 2-cycle (aligned
    # without gaps because p/b share SCA stop class), while acyclic k > t is
    # preserved in drop mode!
    fb_forms2 = {
        "w1": ("p", "i"),
        "w2": ("p", "a"),
        "w3": ("b", "i"),
        "w4": ("b", "a"),
        "w5": ("k", "a"),
        "w6": ("k", "u"),
    }
    fb_gold2 = {
        "w1": ("b", "i"),
        "w2": ("p", "a"),
        "w3": ("p", "i"),
        "w4": ("b", "a"),
        "w5": ("t", "a"),
        "w6": ("t", "u"),
    }
    ctx_rules2, ctx_dropped2, *_ = oc._build_contextual_rules_full(
        "child", fb_forms2, fb_gold2, cycle_breaking="drop"
    )
    assert set(ctx_dropped2) == {"b", "p"}
    assert any(r.rule.target.tokens == ("k",) for r in ctx_rules2)

    # Fallback cycle telemetry preservation: force contextual to drop cyclic
    # rules ({b, p}) while scoring strictly below context_free, and verify
    # fell_back is True AND ctx_dropped sources are preserved (not overwritten
    # with cf_dropped=()).
    fb_forms3 = {
        "w1": ("p", "i"),
        "w2": ("p", "a"),
        "w3": ("b", "i"),
        "w4": ("b", "a"),
        "w5": ("k", "m"),
        "w6": ("k", "a"),
        "w7": ("k", "u"),
    }
    fb_gold3 = {
        "w1": ("b", "i"),
        "w2": ("p", "a"),
        "w3": ("p", "i"),
        "w4": ("b", "a"),
        "w5": ("g", "m"),
        "w6": ("k", "a"),
        "w7": ("k", "u"),
    }
    # gold_alternatives grades w5 against ('k', 'm') only (single entry so ctx_gold
    # still sees fb_gold3['w5'] = ('g', 'm')), making cf exact=5 > ctx exact=4.
    fb_alts3 = {
        "w1": (("b", "i"),),
        "w2": (("p", "a"),),
        "w3": (("p", "i"),),
        "w4": (("b", "a"),),
        "w5": (("k", "m"),),
        "w6": (("k", "a"),),
        "w7": (("k", "u"),),
    }
    _, fell_back3, dropped3, *_ = oc._branch_rules_full(
        "child", fb_forms3, fb_gold3, fb_alts3, "contextual", cycle_breaking="drop"
    )
    assert fell_back3 is True
    assert set(dropped3) == {"b", "p"}


def test_oracle_ceiling_is_invariant_to_gold_form_order() -> None:
    oc = _load_tool_module("oracle_ceiling", "oracle_ceiling.py")
    payload = WorkbenchPayload(
        lexicons=(
            LanguageLexicon(
                variety_id="A",
                name="A",
                forms=(
                    LexicalForm(form_id="A:c1", variety_id="A", concept_id="c1", segments=("p", "a"), cognate_set_id="s1"),
                    LexicalForm(form_id="A:c2", variety_id="A", concept_id="c2", segments=("p", "i"), cognate_set_id="s2"),
                    LexicalForm(form_id="A:c3", variety_id="A", concept_id="c3", segments=("t", "a"), cognate_set_id="s3"),
                    LexicalForm(form_id="A:c4", variety_id="A", concept_id="c4", segments=("k", "u"), cognate_set_id="s4"),
                ),
            ),
            LanguageLexicon(
                variety_id="B",
                name="B",
                forms=(
                    LexicalForm(form_id="B:c1", variety_id="B", concept_id="c1", segments=("b", "a"), cognate_set_id="s1"),
                    LexicalForm(form_id="B:c2", variety_id="B", concept_id="c2", segments=("b", "i"), cognate_set_id="s2"),
                    LexicalForm(form_id="B:c3", variety_id="B", concept_id="c3", segments=("t", "a"), cognate_set_id="s3"),
                    LexicalForm(form_id="B:c4", variety_id="B", concept_id="c4", segments=("k", "u"), cognate_set_id="s4"),
                ),
            ),
        ),
        newick="(A,B)PROTO;",
        historical_form_bindings=(
            HistoricalFormBinding(
                node_id="PROTO",
                role=HistoricalFormRole.TARGET,
                source_variety_id="gold_proto",
                forms=(
                    LexicalForm(form_id="G:c1:1", variety_id="PROTO", concept_id="c1", segments=("p", "a")),
                    LexicalForm(form_id="G:c1:2", variety_id="PROTO", concept_id="c1", segments=("b", "a")),
                    LexicalForm(form_id="G:c2:1", variety_id="PROTO", concept_id="c2", segments=("p", "i")),
                    LexicalForm(form_id="G:c2:2", variety_id="PROTO", concept_id="c2", segments=("b", "i")),
                    LexicalForm(form_id="G:c3", variety_id="PROTO", concept_id="c3", segments=("t", "a")),
                    LexicalForm(form_id="G:c4", variety_id="PROTO", concept_id="c4", segments=("k", "u")),
                ),
            ),
        ),
    )
    reversed_payload = payload.model_copy(
        update={
            "historical_form_bindings": tuple(
                b.model_copy(update={"forms": tuple(reversed(b.forms))})
                for b in payload.historical_form_bindings
            ),
        }
    )
    for oracle in ("context_free", "contextual", "assembly"):
        m1 = oc.measure(payload, 5, oracle=oracle)
        m2 = oc.measure(reversed_payload, 5, oracle=oracle)
        assert m1 == m2
    for oracle in ("context_free", "contextual"):
        cv1 = oc.measure_cv(payload, oracle=oracle, cv_folds=2)
        cv2 = oc.measure_cv(reversed_payload, oracle=oracle, cv_folds=2)
        assert cv1 == cv2


def test_oracle_ceiling_cv_counts_cycle_dropped_fallbacks() -> None:
    oc = _load_tool_module("oracle_ceiling", "oracle_ceiling.py")
    # Build a 4-concept family where `p` and `b` swap in branch A (p > b and b > p),
    # forcing greedy cycle-breaking to drop one of them in CV training and causing
    # test-fold tokens of the dropped source to fall back to identity.
    payload = WorkbenchPayload(
        lexicons=(
            LanguageLexicon(
                variety_id="A",
                name="A",
                forms=(
                    LexicalForm(form_id="A:c1", variety_id="A", concept_id="c1", segments=("p", "a"), cognate_set_id="s1"),
                    LexicalForm(form_id="A:c2", variety_id="A", concept_id="c2", segments=("p", "i"), cognate_set_id="s2"),
                    LexicalForm(form_id="A:c3", variety_id="A", concept_id="c3", segments=("b", "a"), cognate_set_id="s3"),
                    LexicalForm(form_id="A:c4", variety_id="A", concept_id="c4", segments=("b", "i"), cognate_set_id="s4"),
                ),
            ),
            LanguageLexicon(
                variety_id="B",
                name="B",
                forms=(
                    LexicalForm(form_id="B:c1", variety_id="B", concept_id="c1", segments=("b", "a"), cognate_set_id="s1"),
                    LexicalForm(form_id="B:c2", variety_id="B", concept_id="c2", segments=("b", "i"), cognate_set_id="s2"),
                    LexicalForm(form_id="B:c3", variety_id="B", concept_id="c3", segments=("p", "a"), cognate_set_id="s3"),
                    LexicalForm(form_id="B:c4", variety_id="B", concept_id="c4", segments=("p", "i"), cognate_set_id="s4"),
                ),
            ),
        ),
        newick="(A,B)PROTO;",
        historical_form_bindings=(
            HistoricalFormBinding(
                node_id="PROTO",
                role=HistoricalFormRole.TARGET,
                source_variety_id="gold_proto",
                forms=(
                    LexicalForm(form_id="G:c1", variety_id="PROTO", concept_id="c1", segments=("b", "a")),
                    LexicalForm(form_id="G:c2", variety_id="PROTO", concept_id="c2", segments=("b", "i")),
                    LexicalForm(form_id="G:c3", variety_id="PROTO", concept_id="c3", segments=("p", "a")),
                    LexicalForm(form_id="G:c4", variety_id="PROTO", concept_id="c4", segments=("p", "i")),
                ),
            ),
        ),
    )
    cv = oc.measure_cv(payload, oracle="context_free", cv_folds=2, cycle_breaking="greedy")
    assert cv["dropped_cycle_sources_total"] > 0
    assert cv["cycle_dropped_fallback_count"] > 0
    assert cv["total_fallback_count"] == (
        cv["identity_fallback_count"] + cv["cycle_dropped_fallback_count"]
    )


def test_oracle_ceiling_assembly_never_commits_boundary_proto_segments() -> None:
    oc = _load_tool_module("oracle_ceiling", "oracle_ceiling.py")
    payload = WorkbenchPayload(
        lexicons=(
            LanguageLexicon(
                variety_id="A",
                name="A",
                forms=(
                    LexicalForm(form_id="A:c1", variety_id="A", concept_id="c1", segments=("p", "a", "+", "t", "u")),
                    LexicalForm(form_id="A:c2", variety_id="A", concept_id="c2", segments=("k", "a", "-", "m", "i")),
                ),
            ),
            LanguageLexicon(
                variety_id="B",
                name="B",
                forms=(
                    LexicalForm(form_id="B:c1", variety_id="B", concept_id="c1", segments=("b", "a", "+", "t", "u")),
                    LexicalForm(form_id="B:c2", variety_id="B", concept_id="c2", segments=("k", "a", "-", "m", "i")),
                ),
            ),
        ),
        newick="(A,B)PROTO;",
        historical_form_bindings=(
            HistoricalFormBinding(
                node_id="PROTO",
                role=HistoricalFormRole.TARGET,
                source_variety_id="gold_proto",
                forms=(
                    LexicalForm(form_id="G:c1", variety_id="PROTO", concept_id="c1", segments=("p", "a", "+", "t", "u")),
                    LexicalForm(form_id="G:c2", variety_id="PROTO", concept_id="c2", segments=("k", "a", "-", "m", "i")),
                ),
            ),
        ),
    )
    # Previously raised Pydantic ValidationError at build_commitments for proto_segment='+' / '-'.
    res = oc.measure(payload, 5, oracle="assembly")
    assert res.evaluated == 2
    assert res.commitments_written is not None


# ---------------------------------------------------------------------------
# 4. tools/assembly_ceiling.py: --boundaries strip symmetry on gold forms
# ---------------------------------------------------------------------------


def test_assembly_ceiling_boundaries_strip_strips_gold_symmetrically() -> None:
    ac = _load_tool_module("assembly_ceiling", "assembly_ceiling.py")
    payload = WorkbenchPayload(
        lexicons=(
            LanguageLexicon(
                variety_id="A",
                name="A",
                forms=(
                    LexicalForm(form_id="A:c1", variety_id="A", concept_id="c1", segments=("p", "a", "+", "t", "u")),
                    LexicalForm(form_id="A:c2", variety_id="A", concept_id="c2", segments=("k", "i", "+", "m", "a")),
                ),
            ),
            LanguageLexicon(
                variety_id="B",
                name="B",
                forms=(
                    LexicalForm(form_id="B:c1", variety_id="B", concept_id="c1", segments=("p", "a", "+", "t", "u")),
                    LexicalForm(form_id="B:c2", variety_id="B", concept_id="c2", segments=("k", "i", "+", "m", "a")),
                ),
            ),
        ),
        newick="(A,B)PROTO;",
        historical_form_bindings=(
            HistoricalFormBinding(
                node_id="PROTO",
                role=HistoricalFormRole.TARGET,
                source_variety_id="gold_proto",
                forms=(
                    LexicalForm(form_id="G:c1", variety_id="PROTO", concept_id="c1", segments=("p", "a", "+", "t", "u")),
                    LexicalForm(form_id="G:c2", variety_id="PROTO", concept_id="c2", segments=("k", "i", "+", "m", "a")),
                ),
            ),
        ),
    )
    included = ac.measure(payload, boundaries="include")
    stripped = ac.measure(payload, boundaries="strip")
    assert included["flat_reachable"] == 2
    assert included["node_local_reachable"] == 2
    assert stripped["flat_reachable"] == 2
    assert stripped["node_local_reachable"] == 2


# ---------------------------------------------------------------------------
# 5. synthesis/generator.py & synthesis/scoring.py
# ---------------------------------------------------------------------------


def test_synthesis_perturb_never_mutates_boundaries_and_updates_loan_swap_cognacy() -> None:
    # 1. Irregular forms must never overwrite '+' or '-' boundaries.
    bnd_def = SyntheticFamilyDefinition(
        name="bnd_synth",
        description="boundary mutation check",
        newick="(A,B)PROTO;",
        proto_lexicon=(
            SyntheticProtoForm(concept_id="c1", gloss="g1", segments=("p", "+", "a")),
            SyntheticProtoForm(concept_id="c2", gloss="g2", segments=("t", "-", "u")),
        ),
        branches=(
            SyntheticBranchCascade(node_id="A", rules=()),
            SyntheticBranchCascade(node_id="B", rules=()),
        ),
        noise=SyntheticNoise(seed=7, irregular_forms=20),
    )
    built = generate_family(bnd_def)
    for lexicon in built.payload.lexicons:
        for form in lexicon.forms:
            if form.concept_id == "c1":
                assert form.segments[1] == "+"
            if form.concept_id == "c2":
                assert form.segments[1] == "-"

    # 2. Loans update cognate_set_id (and clear stale cognate_memberships),
    # and swaps swap cognate_set_id / cognate_memberships alongside segments.
    def make_membership(form_id: str, cog_id: str, seg_len: int) -> tuple[CognateMembership, ...]:
        return (
            CognateMembership(
                membership_id=f"{form_id}:m0",
                cognate_set_id=cog_id,
                scope=CognateMembershipScope.WHOLE_FORM,
                interpretation=CognateMembershipInterpretation.ASSERTED,
                segment_indices=(),
                provenance=CognateMembershipProvenance(
                    source_table="CognateTable",
                    source_row=1,
                    source_cognateset_id=cog_id,
                    source_reference="test",
                ),
            ),
        )

    loan_def = SyntheticFamilyDefinition(
        name="loan_swap",
        description="loan cognacy check",
        newick="(A,B)PROTO;",
        proto_lexicon=(
            SyntheticProtoForm(concept_id="c1", gloss="g1", segments=("p", "a")),
            SyntheticProtoForm(concept_id="c2", gloss="g2", segments=("t", "u", "k")),
        ),
        branches=(),
        noise=SyntheticNoise(
            seed=11, irregular_forms=0, loans=1, semantic_mismatches=0
        ),
    )
    leaf_forms = {
        "A": [
            LexicalForm(
                form_id="A:c1",
                variety_id="A",
                concept_id="c1",
                segments=("p", "a"),
                cognate_set_id="loan_swap:c1",
                cognate_memberships=make_membership("A:c1", "loan_swap:c1", 2),
            ),
            LexicalForm(
                form_id="A:c2",
                variety_id="A",
                concept_id="c2",
                segments=("t", "u", "k"),
                cognate_set_id="loan_swap:c2",
                cognate_memberships=make_membership("A:c2", "loan_swap:c2", 3),
            ),
        ],
        "B": [
            LexicalForm(
                form_id="B:c1",
                variety_id="B",
                concept_id="c1",
                segments=("b", "a", "n"),
                cognate_set_id="loan_swap:c1",
                cognate_memberships=make_membership("B:c1", "loan_swap:c1", 3),
            ),
            LexicalForm(
                form_id="B:c2",
                variety_id="B",
                concept_id="c2",
                segments=("d", "u", "g", "i"),
                cognate_set_id="loan_swap:c2",
                cognate_memberships=make_membership("B:c2", "loan_swap:c2", 4),
            ),
        ],
    }
    loan_records = _perturb(loan_def, leaf_forms)
    assert len(loan_records) == 1
    rec = loan_records[0]
    loaned = next(f for f in leaf_forms[rec.node_id] if f.concept_id == rec.concept_id)
    assert loaned.cognate_set_id != f"loan_swap:{rec.concept_id}"
    assert loaned.cognate_set_id == f"loan:loan_swap:{rec.node_id}:{rec.concept_id}"
    assert loaned.cognate_memberships == ()

    # Now test swap updating cognate_set_id and cognate_memberships consistently.
    swap_def = SyntheticFamilyDefinition(
        name="loan_swap",
        description="swap cognacy check",
        newick="(A,B)PROTO;",
        proto_lexicon=(
            SyntheticProtoForm(concept_id="c1", gloss="g1", segments=("p", "a")),
            SyntheticProtoForm(concept_id="c2", gloss="g2", segments=("t", "u", "k")),
        ),
        branches=(),
        noise=SyntheticNoise(
            seed=3, irregular_forms=0, loans=0, semantic_mismatches=1
        ),
    )
    swap_forms = {
        "A": [
            LexicalForm(
                form_id="A:c1",
                variety_id="A",
                concept_id="c1",
                segments=("p", "a"),
                cognate_set_id="loan_swap:c1",
                cognate_memberships=make_membership("A:c1", "loan_swap:c1", 2),
            ),
            LexicalForm(
                form_id="A:c2",
                variety_id="A",
                concept_id="c2",
                segments=("t", "u", "k"),
                cognate_set_id="loan_swap:c2",
                cognate_memberships=make_membership("A:c2", "loan_swap:c2", 3),
            ),
        ],
    }
    swap_records = _perturb(swap_def, swap_forms)
    assert len(swap_records) == 1
    f_c1, f_c2 = swap_forms["A"]
    assert f_c1.segments == ("t", "u", "k")
    assert f_c1.cognate_set_id == "loan_swap:c2"
    assert f_c1.cognate_memberships[0].cognate_set_id == "loan_swap:c2"
    assert f_c2.segments == ("p", "a")
    assert f_c2.cognate_set_id == "loan_swap:c1"
    assert f_c2.cognate_memberships[0].cognate_set_id == "loan_swap:c1"


def test_synthesis_scoring_respects_rule_order_and_ignores_failed_parent_recovery() -> None:
    # Chain shift family: proto *a > b, *b > c on child A; inverse is (b > a, c > b)
    # Wait: forward (*a -> b, then *b -> c? No: *b > c first, *a > b second!).
    # Forward: b > c, then a > b -> proto (a, b) becomes child (b, c).
    # True inverse: b > a, then c > b -> child (b, c) recovers (a, b).
    # Reversed inverse: c > b, then b > a -> child (b, c) becomes (a, a)!
    defn = SyntheticFamilyDefinition(
        name="chain_test",
        description="chain shift scoring check",
        newick="((A,B)INNER,C)PROTO;",
        proto_lexicon=(
            SyntheticProtoForm(concept_id="c1", gloss="g1", segments=("a", "p")),
            SyntheticProtoForm(concept_id="c2", gloss="g2", segments=("b", "t")),
        ),
        branches=(
            SyntheticBranchCascade(node_id="A", rules=("b > c", "a > b")),
        ),
    )
    key = generate_family(defn).answer_key

    right_order = score_run(
        key,
        (),
        branch_rules=(
            (
                CommittedBranchRule("INNER", "A", "b > a", 1.0, "chain"),
                CommittedBranchRule("INNER", "A", "c > b", 1.0, "chain"),
            ),
            ("INNER", "PROTO"),
            (),
        ),
    )
    right_a = next(b for b in right_order.branches if b.node_id == "A")
    assert right_a.precision == 1.0
    assert right_a.recall == 1.0
    assert right_a.functional_recovery_rate == 1.0

    wrong_order = score_run(
        key,
        (),
        branch_rules=(
            (
                CommittedBranchRule("INNER", "A", "c > b", 1.0, "chain"),
                CommittedBranchRule("INNER", "A", "b > a", 1.0, "chain"),
            ),
            ("INNER", "PROTO"),
            (),
        ),
    )
    wrong_a = next(b for b in wrong_order.branches if b.node_id == "A")
    assert wrong_a.precision == 0.5
    assert wrong_a.recall == 0.5
    assert wrong_a.functional_recovery_rate == 0.5

    # Failed/fallback parent node INNER must NOT be credited with identity recovery on B.
    failed_inner = _make_trajectory(
        trajectory_id="traj:failed_inner",
        node_id="INNER",
        completed=False,
        tool_calls=1,
        failed_calls=1,
        protocol_failures=1,
    )
    failed_score = score_run(key, (failed_inner,))
    assert "INNER" in failed_score.failed_nodes
    branch_b = next(b for b in failed_score.branches if b.node_id == "B")
    branch_a = next(b for b in failed_score.branches if b.node_id == "A")
    assert branch_b.functional_recovery_rate is None
    assert branch_a.functional_recovery_rate is None
