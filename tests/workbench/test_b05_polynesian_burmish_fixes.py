"""Offline verification suite for B05 Polynesian & Burmish scaling/accuracy fixes ($0, 0 live calls).

Covers:
  - Historical `stored-hypothesis` (v1) SHA-256 digest invariance (`0b9d91cf…` instructions,
    `947d7bb1…` tool schemas) and `B06` stage support in `real_family_benchmark_probe.py`.
  - B05-1: `SetOutgroupProfile.witnesses` stripping (`witnesses == ()`, `OutgroupReflex`
    100% preserved, `polarize` witnesses intact), `SummarizeCorrespondencesV2Args`
    (`limit=25, le=50`, `exclude_singleton_boundaries=True`), `tahitic` Turn 13 byte
    reduction (`517,345 B -> ~64 KB` at `limit=50` / `< 40 KB` at default `limit=25` in v2),
    and `tongic` `('ʔ', None)` preservation.
  - B05-2: Below-watermark prefix-cache protection (`_compact_superseded_results` deferred),
    hysteresis escalation (`keep_live = 2 -> 1` on `>= 16 KB` pages toward `0.65 * watermark`),
    large-prefix `< 32 KB` thrash guard (`deferred_compaction_count`), and simulated `< 96k`
    prompt-token curve across all 4 `B04` Polynesian nodes under `watermark=80,000`.
  - B05-3: `excessive-unaccounted-residue-drop` commit-readiness guard on `drop` (`> 5%`
    unaccounted columns or completely erased concepts), sticky `retain_from_witness`
    reversion warning, scoped `concept_ids` full-node check, `allow_high_drop_residue=True`
    escape hatch, and real `B04` `futunic` / `marquesic` replay.
  - B05-4: Exempting unanimous identity retentions (`all(r == proto_segment)`) from
    retroactive `missing-directionality-rationale` while keeping `inventory_contrast_reductions`
    and innovating merger/deletion rationale checks intact; real `B04` `tongic`, `marquesic`,
    and `proto_burmish` replay.
  - B05-5: Crediting `summarize_correspondences.outgroup_reflexes` in `critic.py`
    (`audit_run_directory`: `B04` Polynesian `32 -> 1`, `B04` Burmish `96 -> 27`), while
    preserving detection on unprofiled unanimous sets and unattested outgroup citations.
"""

from __future__ import annotations

from datetime import UTC, datetime
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from cognate_reconstruction.agent.context import AgentContext
from cognate_reconstruction.agent.instructions import load_agent_instructions
from cognate_reconstruction.agent.orchestrator import (
    AgentOrchestrator,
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
    SummarizeCorrespondencesArgs,
    SummarizeCorrespondencesV2Args,
)
from cognate_reconstruction.agent.tools import default_tool_registry
from cognate_reconstruction.agent.tools.commit_reconstruction import (
    inventory_commit_requirements,
)
from cognate_reconstruction.agent.tools.correspondences import summarize_correspondences
from cognate_reconstruction.evaluation.critic import audit_run_directory
from cognate_reconstruction.alignment.lingpy_adapter import LingPyAligner
from cognate_reconstruction.ingestion import ingest_payload
from cognate_reconstruction.schemas.ingestion import WorkbenchPayload
from cognate_reconstruction.schemas.inventory import (
    CorrespondenceCommitment,
    ResiduePolicy,
)
from cognate_reconstruction.schemas.lexicon import LanguageLexicon, LexicalForm
from cognate_reconstruction.schemas.traversal import (
    EvidenceKind,
    EvidenceRelation,
    NodeEvidence,
)
from cognate_reconstruction.traversal.assembler import inventory_contrast_reductions
from cognate_reconstruction.traversal.beam import beam_to_lexicon, make_leaf_beam
from cognate_reconstruction.traversal.checkpoint import CheckpointStore
from cognate_reconstruction.tree import assign_node_ids, parse_newick, postorder_groups
from tests.workbench.test_evidence_contract import context as make_unit_context, form, lex
from tools import real_family_benchmark_probe as probe_mod

ROOT = Path(__file__).resolve().parents[2]
B04_POLY_PAYLOAD = (
    ROOT / "runs/experiments/b04-polynesian-gemini-b03-benchmark/inputs/polynesian.payload.json"
)
B04_POLY_RUN = (
    ROOT / "runs/experiments/b04-polynesian-gemini-b03-benchmark/runs/polynesian-gemini"
)
B04_BURM_PAYLOAD = (
    ROOT / "runs/experiments/b04-burmish-gemini-b03-benchmark/inputs/burmish.payload.json"
)
B04_BURM_RUN = (
    ROOT / "runs/experiments/b04-burmish-gemini-b03-benchmark/runs/burmish-gemini"
)

PINNED_FULL_PAYLOAD_INSTRUCTIONS_SHA256 = (
    "a97c77f3358fd0b2e3bb96589b5209a1f1f31807328c78380b94e3d4f79f4791"
)
PINNED_FULL_PAYLOAD_TOOL_SCHEMA_SHA256 = (
    "e173a9abca74813cb22cd95f20f9e9a02ec333177bfe5bf3272f5412af59ab90"
)
PINNED_STORED_HYPOTHESIS_INSTRUCTIONS_SHA256 = (
    "8cb7fd072b66af8cb5be3966b296358c772c7ce64af9a0f077a49b8408086326"
)
PINNED_STORED_HYPOTHESIS_TOOL_SCHEMA_SHA256 = (
    "5803626df825a4e5c00882796ab31b0696b756d29f2b1b768a225ca7eaa5b0bf"
)


def _exec_v2(ctx: AgentContext, name: str, call_id: str, **arguments: Any):
    reg = default_tool_registry(inventory_protocol="stored-hypothesis-v2")
    return reg.execute(
        LLMToolCall(call_id=call_id, name=name, arguments=arguments),
        ctx,
    )


def _exec_v1(ctx: AgentContext, name: str, call_id: str, **arguments: Any):
    reg = default_tool_registry(inventory_protocol="stored-hypothesis")
    return reg.execute(
        LLMToolCall(call_id=call_id, name=name, arguments=arguments),
        ctx,
    )


def _build_banked_node_contexts(
    payload_path: Path, run_dir: Path
) -> tuple[dict[str, AgentContext], dict[str, dict[str, Any]]]:
    payload = WorkbenchPayload.model_validate_json(
        payload_path.read_text(encoding="utf-8")
    )
    ds = ingest_payload(payload)
    lexicons = {l.variety_id: l for l in ds.lexicons}
    steps = CheckpointStore(run_dir / "checkpoint.json").load().steps_by_node
    trajs = {
        row["node_id"]: row
        for line in (run_dir / "trajectories.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
        for row in [json.loads(line)]
    }
    root = parse_newick(ds.tree.newick)
    node_ids = assign_node_ids(root)
    beams: dict[int, Any] = {}
    observed_evidence: dict[str, tuple[LanguageLexicon, tuple[str, ...]]] = {}
    for leaf in root.get_leaves():
        assert leaf.label is not None
        beams[id(leaf)] = make_leaf_beam(lexicons[leaf.label], beam_width=5)
        observed_evidence[leaf.label] = (lexicons[leaf.label], (leaf.label,))
    reconstructed_evidence: dict[str, tuple[LanguageLexicon, tuple[str, ...]]] = {}
    ctxs: dict[str, AgentContext] = {}
    for children, parent in postorder_groups(root):
        pid = node_ids[id(parent)]
        if pid not in trajs:
            continue
        active_child_ids = tuple(node_ids[id(c)] for c in children)
        parent_leaf_ids = tuple(sorted(parent.get_leaf_labels()))
        available_nodes = []
        for kind, ev_items in (
            (EvidenceKind.OBSERVED, observed_evidence),
            (EvidenceKind.RECONSTRUCTED, reconstructed_evidence),
        ):
            for nid, (lex_item, desc_ids) in sorted(ev_items.items()):
                if nid in active_child_ids:
                    rel = EvidenceRelation.ACTIVE_CHILD
                elif set(desc_ids) <= set(parent_leaf_ids):
                    rel = EvidenceRelation.DESCENDANT
                else:
                    rel = EvidenceRelation.OUTGROUP
                available_nodes.append(
                    NodeEvidence(
                        node_id=nid,
                        kind=kind,
                        relation=rel,
                        lexicon=lex_item,
                        descendant_leaf_ids=desc_ids,
                    )
                )
        child_beams = tuple(beams[id(c)] for c in children)
        child_lexs = tuple(beam_to_lexicon(b) for b in child_beams)
        ctxs[pid] = AgentContext(
            node_id=pid,
            child_lexicons=child_lexs,
            child_beams=child_beams,
            aligner=LingPyAligner(),
            concepts=ds.concepts,
            evidence=tuple(available_nodes),
        )
        if pid in steps:
            step = steps[pid]
            beams[id(parent)] = step.output_beam
            reconstructed_evidence[pid] = (
                beam_to_lexicon(step.output_beam),
                parent_leaf_ids,
            )
    return ctxs, trajs


# ===========================================================================
# 0. Historical Digest Invariance & B06 Probe Support
# ===========================================================================


def test_b05_preserves_v1_digests_and_registers_b06_probe_stage() -> None:
    full_prompt = load_agent_instructions(inventory_protocol="full-payload")
    assert (
        hashlib.sha256(full_prompt.encode("utf-8")).hexdigest()
        == PINNED_FULL_PAYLOAD_INSTRUCTIONS_SHA256
    )

    full_reg = default_tool_registry(inventory_protocol="full-payload")
    full_schema_bytes = json.dumps(
        [d.model_dump(mode="json") for d in full_reg.definitions()],
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    assert (
        hashlib.sha256(full_schema_bytes).hexdigest()
        == PINNED_FULL_PAYLOAD_TOOL_SCHEMA_SHA256
    )

    sh_prompt = load_agent_instructions(inventory_protocol="stored-hypothesis")
    v2_prompt = load_agent_instructions(inventory_protocol="stored-hypothesis-v2")
    assert sh_prompt == v2_prompt
    assert (
        hashlib.sha256(sh_prompt.encode("utf-8")).hexdigest()
        == PINNED_STORED_HYPOTHESIS_INSTRUCTIONS_SHA256
    )
    assert "limit <= 25" in sh_prompt
    assert "retain_from_witness" in sh_prompt
    assert "confidence=1.0" in sh_prompt

    sh_reg = default_tool_registry(inventory_protocol="stored-hypothesis")
    v2_reg = default_tool_registry(inventory_protocol="stored-hypothesis-v2")
    sh_schema_bytes = json.dumps(
        [d.model_dump(mode="json") for d in sh_reg.definitions()],
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    v2_schema_bytes = json.dumps(
        [d.model_dump(mode="json") for d in v2_reg.definitions()],
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    assert sh_schema_bytes == v2_schema_bytes
    assert (
        hashlib.sha256(sh_schema_bytes).hexdigest()
        == PINNED_STORED_HYPOTHESIS_TOOL_SCHEMA_SHA256
    )

    assert "B06" in probe_mod.SUPPORTED_STAGES


# ===========================================================================
# 1. B05-1: Outgroup Witness Stripping, v2 Survey Cap, & Boundary Filtering
# ===========================================================================


def test_b05_1_outgroup_witnesses_stripped_polarize_preserved_and_v2_bounds() -> None:
    # Unified schema defaults limit=25, caps at 50, enables exclude_singleton_boundaries=True:
    assert SummarizeCorrespondencesV2Args is SummarizeCorrespondencesArgs
    v2_default = SummarizeCorrespondencesArgs()
    assert v2_default.limit == 25
    assert v2_default.exclude_singleton_boundaries is True
    assert SummarizeCorrespondencesArgs(limit=50).limit == 50
    with pytest.raises(ValidationError):
        SummarizeCorrespondencesArgs(limit=51)
    with pytest.raises(ValidationError):
        SummarizeCorrespondencesArgs(limit=200)

    # Synthetic context with outgroups AND 1-daughter '+' boundary vs 2-daughter ('+', '+') vs 1-daughter ('ʔ', None):
    c_a = LanguageLexicon(
        variety_id="A",
        name="A",
        forms=(
            LexicalForm(form_id="A:c1", variety_id="A", concept_id="c1", segments=("p", "a")),
            LexicalForm(form_id="A:c2", variety_id="A", concept_id="c2", segments=("p", "u")),
            LexicalForm(form_id="A:c3", variety_id="A", concept_id="c3", segments=("k", "+", "i")),
            LexicalForm(form_id="A:c4", variety_id="A", concept_id="c4", segments=("k", "+", "o")),
            LexicalForm(form_id="A:c5", variety_id="A", concept_id="c5", segments=("t", "+", "e")),
            LexicalForm(form_id="A:c6", variety_id="A", concept_id="c6", segments=("t", "+", "a")),
            LexicalForm(form_id="A:c7", variety_id="A", concept_id="c7", segments=("ʔ", "a")),
            LexicalForm(form_id="A:c8", variety_id="A", concept_id="c8", segments=("ʔ", "i")),
        ),
    )
    c_b = LanguageLexicon(
        variety_id="B",
        name="B",
        forms=(
            LexicalForm(form_id="B:c1", variety_id="B", concept_id="c1", segments=("f", "a")),
            LexicalForm(form_id="B:c2", variety_id="B", concept_id="c2", segments=("f", "u")),
            LexicalForm(form_id="B:c3", variety_id="B", concept_id="c3", segments=("k", "i")),
            LexicalForm(form_id="B:c4", variety_id="B", concept_id="c4", segments=("k", "o")),
            LexicalForm(form_id="B:c5", variety_id="B", concept_id="c5", segments=("t", "+", "e")),
            LexicalForm(form_id="B:c6", variety_id="B", concept_id="c6", segments=("t", "+", "a")),
            LexicalForm(form_id="B:c7", variety_id="B", concept_id="c7", segments=("a",)),
            LexicalForm(form_id="B:c8", variety_id="B", concept_id="c8", segments=("i",)),
        ),
    )
    og = LanguageLexicon(
        variety_id="OG",
        name="OG",
        forms=(
            LexicalForm(form_id="OG:c1", variety_id="OG", concept_id="c1", segments=("p", "a")),
            LexicalForm(form_id="OG:c2", variety_id="OG", concept_id="c2", segments=("p", "u")),
        ),
    )
    ctx = AgentContext(
        node_id="PROTO",
        child_lexicons=(c_a, c_b),
        aligner=LingPyAligner(),
        evidence=(
            NodeEvidence(
                node_id="OG",
                lexicon=og,
                kind=EvidenceKind.OBSERVED,
                relation=EvidenceRelation.OUTGROUP,
            ),
        ),
    )

    surv = _exec_v2(ctx, "summarize_correspondences", "s1")
    assert surv.ok, surv.error
    profiles = surv.result["outgroup_reflexes"]
    assert profiles
    for prof in profiles:
        assert prof["witnesses"] == []
        if prof["witness_count"] > 0:
            assert prof["witnesses_truncated"] is True
        assert prof["reflexes"]

    # Under Stage 1 Branch 2b, ALL boundary-only columns (('+', None) and ('+', '+')) are structural
    # and excluded from units-v2 survey sets, while 1-daughter ('ʔ', None) remains visible!
    seg_tuples = {tuple(s["segments"]) for s in surv.result["sets"]}
    assert ("+", None) not in seg_tuples
    assert ("+", "+") not in seg_tuples
    assert ("ʔ", None) in seg_tuples

    # Even with explicit segment="+" or exclude_singleton_boundaries=False, units-v2 excludes boundary-only sets:
    surv_plus = _exec_v2(ctx, "summarize_correspondences", "s-plus", segment="+")
    assert ("+", None) not in {tuple(s["segments"]) for s in surv_plus.result["sets"]}
    surv_raw = _exec_v2(
        ctx,
        "summarize_correspondences",
        "s-raw",
        exclude_singleton_boundaries=False,
    )
    assert ("+", None) not in {tuple(s["segments"]) for s in surv_raw.result["sets"]}

    # Meanwhile `polarize` still returns full LocalOutgroupWitness entries:
    pol = _exec_v2(
        ctx,
        "polarize",
        "pol1",
        child_ids=["A", "B"],
        correspondence=["p", "f"],
    )
    assert pol.ok, pol.error
    assert pol.result["nodes"][0]["observations"]


@pytest.mark.skipif(
    not (B04_POLY_PAYLOAD.exists() and B04_POLY_RUN.exists()),
    reason="Banked B04 Polynesian run not present in checkout",
)
def test_b05_1_real_tahitic_turn13_and_tongic_glottal_replay() -> None:
    poly_ctxs, poly_trajs = _build_banked_node_contexts(B04_POLY_PAYLOAD, B04_POLY_RUN)

    # Replay tahitic Turn 13 (`min_support=1, limit=100` -> 517,345 B in B04):
    tah_traj = poly_trajs["tahitic"]
    tah_ctx = poly_ctxs["tahitic"]
    huge_msgs = [
        (idx, m)
        for idx, m in enumerate(tah_traj["messages"])
        if m.get("role") == "tool"
        and m.get("name") == "summarize_correspondences"
        and len(m["content"].encode("utf-8")) > 500_000
    ]
    assert len(huge_msgs) == 1
    msg_idx, tool_msg = huge_msgs[0]
    b04_bytes = len(tool_msg["content"].encode("utf-8"))
    assert b04_bytes == 517_345
    call_args = tah_traj["messages"][msg_idx - 1]["tool_calls"][0]["arguments"]
    b04_parsed = json.loads(tool_msg["content"])["result"]

    # Historical B04 call_args had limit=100, which unified SummarizeCorrespondencesArgs now rejects (le=50):
    with pytest.raises(ValidationError):
        SummarizeCorrespondencesArgs(**call_args)

    # Unified `summarize_correspondences` strips `SetOutgroupProfile.witnesses == ()` while keeping 100% of `OutgroupReflex` entries!
    v2_res_50 = summarize_correspondences(
        SummarizeCorrespondencesArgs(
            reading=call_args["reading"],
            min_support=call_args["min_support"],
            offset=call_args["offset"],
            limit=50,
            exclude_singleton_boundaries=False,
        ),
        tah_ctx,
        "tahitic-t13-v2-50",
    )
    v2_bytes_50 = len(
        json.dumps(
            {"ok": True, "result": v2_res_50.model_dump(mode="json")},
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
    )
    assert v2_bytes_50 < 70_000  # ~64 KB (-87.5% vs 517,345 B!)
    assert all(p.witnesses == () for p in v2_res_50.outgroup_reflexes)
    # Every disagreeing pattern on the page retains its outgroup_reflexes (keyed by segments,
    # since Wave 1 P0 co-occurrence components update csp-* IDs on multi-component nodes).
    v2_by_id = {s.set_id: tuple(s.segments) for s in v2_res_50.sets}
    b04_by_id = {s["set_id"]: tuple(s["segments"]) for s in b04_parsed["sets"]}
    v2_og_segs = {
        v2_by_id[p.set_id]
        for p in v2_res_50.outgroup_reflexes
        if p.set_id in v2_by_id
    }
    b04_og_segs = {
        b04_by_id[p["set_id"]]
        for p in b04_parsed["outgroup_reflexes"]
        if p["set_id"] in b04_by_id
    }
    assert v2_og_segs
    # Stage 2 boundary-free LingPy aligns compound stems cleanly, adding `(None, 'a', 'a')`.
    assert (v2_og_segs - b04_og_segs) <= {(None, "a", "a")}
    assert all(len(p.reflexes) > 0 for p in v2_res_50.outgroup_reflexes)

    v2_res_25 = summarize_correspondences(
        SummarizeCorrespondencesV2Args(
            reading=call_args["reading"],
            min_support=call_args["min_support"],
            offset=call_args["offset"],
        ),
        tah_ctx,
        "tahitic-t13-v2-default",
    )
    v2_bytes_25 = len(
        json.dumps(
            {"ok": True, "result": v2_res_25.model_dump(mode="json")},
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
    )
    assert v2_bytes_25 < 45_000  # < 45 KB at default limit=25 (-92% vs 517 KB, incl. node_relations)

    # Verify Tongic ('ʔ', None) (Proto-Tongic *ʔ, lost in Niuean) stays visible under v2 defaults
    # (support=10 under Wave 1 P0 after removing 1 non-cognate split concept):
    tong_v2 = summarize_correspondences(
        SummarizeCorrespondencesV2Args(limit=40),
        poly_ctxs["tongic"],
        "tongic-v2-default",
    )
    assert any(
        tuple(s.segments) == ("ʔ", None) and s.support == 10 for s in tong_v2.sets
    )
    assert not any(
        "+" in s.segments and sum(1 for x in s.segments if x is not None) == 1
        for s in tong_v2.sets
    )


# ===========================================================================
# 2. B05-2: Hysteresis Compaction, Below-Watermark Prefix Guard, & Thrash Guard
# ===========================================================================


class _ScriptedProvider:
    model = "scripted-b05"

    def __init__(self, turns: list[tuple[LLMMessage, int]]) -> None:
        self._turns = list(turns)
        self.recorded_prompts: list[list[LLMMessage]] = []

    def complete(self, messages, tools, **kwargs) -> ProviderResponse:
        self.recorded_prompts.append([m.model_copy(deep=True) for m in messages])
        msg, in_tok = self._turns.pop(0)
        return ProviderResponse(
            message=msg,
            metadata=ProviderResponseMetadata(
                usage=ProviderUsage(
                    input_tokens=in_tok,
                    output_tokens=64,
                    total_tokens=in_tok + 64,
                    cost_usd=0.0,
                ),
            ),
        )


def test_b05_2_defers_superseded_below_watermark_and_escalates_bulky_second_page() -> None:
    # Build 20 concepts so get_alignments / summarize_correspondences pages can be padded or sized cleanly:
    forms_a = [
        LexicalForm(
            form_id=f"A:c{i:02d}",
            variety_id="A",
            concept_id=f"c{i:02d}",
            segments=("p", "a", "t", "a", "k", "u"),
        )
        for i in range(24)
    ]
    forms_b = [
        LexicalForm(
            form_id=f"B:c{i:02d}",
            variety_id="B",
            concept_id=f"c{i:02d}",
            segments=("f", "a", "t", "a", "k", "u"),
        )
        for i in range(24)
    ]
    ctx = AgentContext(
        node_id="PROTO",
        child_lexicons=(
            LanguageLexicon(variety_id="A", name="A", forms=tuple(forms_a)),
            LanguageLexicon(variety_id="B", name="B", forms=tuple(forms_b)),
        ),
        aligner=LingPyAligner(),
    )
    reg = default_tool_registry(inventory_protocol="stored-hypothesis-v2")

    # Turn 1: narrow get_alignments (4 concepts) -> below watermark (40,000 < 100,000)
    # Turn 2: widening get_alignments (24 concepts, >16 KB in full mode!) -> STILL below watermark (60,000 < 100,000)
    #         Verify Turn 1's superseded result is NOT mutated on Turn 3's prompt!
    # Turn 3: another 24-concept full get_alignments -> crosses watermark (105,000 >= 100,000)!
    #         Sweeps Turn 1 (superseded) AND escalates 2nd-newest >=16 KB page if needed toward 65,000 low watermark!
    # Turn 4: commit identity reconstruction so run_node finishes cleanly.
    cids_4 = [f"c{i:02d}" for i in range(4)]
    cids_24 = [f"c{i:02d}" for i in range(24)]
    cids_23 = [f"c{i:02d}" for i in range(23)]

    turns = [
        (
            LLMMessage(
                role=MessageRole.ASSISTANT,
                content="",
                tool_calls=(
                    LLMToolCall(
                        call_id="ga1",
                        name="get_alignments",
                        arguments={"node_ids": ["A", "B"], "concept_ids": cids_4, "detail": "full"},
                    ),
                ),
            ),
            10_000,
        ),
        (
            LLMMessage(
                role=MessageRole.ASSISTANT,
                content="",
                tool_calls=(
                    LLMToolCall(
                        call_id="ga2",
                        name="get_alignments",
                        arguments={"node_ids": ["A", "B"], "concept_ids": cids_23, "detail": "full"},
                    ),
                ),
            ),
            15_000,
        ),
        (
            LLMMessage(
                role=MessageRole.ASSISTANT,
                content="",
                tool_calls=(
                    LLMToolCall(
                        call_id="ga3",
                        name="get_alignments",
                        arguments={"node_ids": ["A", "B"], "concept_ids": cids_24, "detail": "full"},
                    ),
                ),
            ),
            45_000,  # Still below 100k watermark even after post-append ga3 projection -> ga1 & ga2 STILL untouched on Turn 4!
        ),
        (
            LLMMessage(
                role=MessageRole.ASSISTANT,
                content="",
                tool_calls=(
                    LLMToolCall(
                        call_id="ga4",
                        name="get_alignments",
                        arguments={"node_ids": ["A", "B"], "concept_ids": [f"c{i:02d}" for i in range(1, 23)], "detail": "full"},
                    ),
                ),
            ),
            88_000,  # Starts < 100k pre-append, and ga4 pushes post-append projected tokens >= 100k BEFORE Turn 5!
        ),
        (
            LLMMessage(
                role=MessageRole.ASSISTANT,
                content="",
                tool_calls=(
                    LLMToolCall(
                        call_id="asm0",
                        name="test_proto_assembly",
                        arguments={"choices": [], "residue_policy": "drop"},
                    ),
                ),
            ),
            70_000,
        ),
        (
            LLMMessage(
                role=MessageRole.ASSISTANT,
                content="",
                tool_calls=(),
            ),
            71_000,
        ),
    ]

    # Dynamically fill Turn 6 to commit asm0's hypothesis_id:
    class _DynamicCommitProvider(_ScriptedProvider):
        def complete(self, messages, tools, **kwargs) -> ProviderResponse:
            if len(self._turns) == 1:
                # Extract hypothesis_id from asm0 tool output
                asm_msg = next(
                    m for m in reversed(messages) if m.role is MessageRole.TOOL and m.tool_call_id == "asm0"
                )
                hid = json.loads(asm_msg.content)["result"]["hypothesis_id"]
                self._turns[0] = (
                    LLMMessage(
                        role=MessageRole.ASSISTANT,
                        content="",
                        tool_calls=(
                            LLMToolCall(
                                call_id="commit0",
                                name="commit_reconstruction",
                                arguments={
                                    "node_id": "PROTO",
                                    "hypothesis_id": hid,
                                    "anomalies": [],
                                    "summary": "Identity commit after compaction test.",
                                },
                            ),
                        ),
                    ),
                    71_000,
                )
                self._turns.append(
                    (
                        LLMMessage(role=MessageRole.ASSISTANT, content="Done."),
                        72_000,
                    )
                )
            return super().complete(messages, tools, **kwargs)

    provider = _DynamicCommitProvider(turns)
    orch = AgentOrchestrator(
        provider=provider,
        registry=reg,
        compaction_watermark_tokens=100_000,
    )
    res = orch.run(ctx)
    assert res.trajectory.metrics.committed_rule_count == 0

    # On Turn 4's prompt (index 3, right after 95,000 < 100,000), ga1 and ga2 were superseded by ga3
    # yet MUST remain 100% uncompacted in the prompt prefix!
    prompt_before_watermark = provider.recorded_prompts[3]
    ga1_before = next(m for m in prompt_before_watermark if m.tool_call_id == "ga1")
    ga2_before = next(m for m in prompt_before_watermark if m.tool_call_id == "ga2")
    assert "compacted" not in json.loads(ga1_before.content)
    assert "compacted" not in json.loads(ga2_before.content)

    # On Turn 5's prompt (index 4, after 105,000 >= 100,000), ga1 & ga2 (superseded) AND ga3 (2nd-newest >=16KB escalated)
    # are compacted in a single batch, while newest ga4 stays live!
    prompt_after_watermark = provider.recorded_prompts[4]
    for cid in ("ga1", "ga2", "ga3"):
        m_comp = next(m for m in prompt_after_watermark if m.tool_call_id == cid)
        assert json.loads(m_comp.content).get("compacted") is True
    ga4_live = next(m for m in prompt_after_watermark if m.tool_call_id == "ga4")
    assert "compacted" not in json.loads(ga4_live.content)
    assert orch._node_compaction["PROTO"]["watermark_trigger_count"] == 1
    assert orch._node_compaction["PROTO"]["compacted_read_only_results"] == 3


def test_b05_2_large_prefix_thrash_guard_defers_tiny_mid_prefix_batch() -> None:
    ctx = make_unit_context(
        lex("A", form("A", ("p", "a"), (("one", (0, 1)),))),
        lex("B", form("B", ("f", "a"), (("one", (0, 1)),))),
    )
    reg = default_tool_registry(inventory_protocol="stored-hypothesis-v2")

    class _DummyProvider:
        model = "dummy"

    orch = AgentOrchestrator(
        provider=_DummyProvider(),
        registry=reg,
        compaction_watermark_tokens=200_000,
    )
    state = _RunState(
        started_at=datetime.now(UTC),
        started_monotonic=0.0,
        effective_max_tokens=49152,
    )
    state.latest_prompt_tokens = 210_000  # >= 128k prefix-cache guard & >= 200k watermark

    # Early small preview (saves ~2 KB < 32 KB), followed by 500 KB of cached suffix messages!
    early_preview_content = json.dumps(
        {
            "ok": True,
            "result": {
                "validation_call_id": "p1",
                "hypothesis_id": "hyp-1",
                "executable": True,
                "commit_ready": False,
                "covered_set_ids": ["csu-1"],
                "unaccounted_column_rate": 0.5,
                "residue_policy": "drop",
                "concepts": [{"pad": "x" * 2400}],
            },
        }
    )
    later_preview_content = json.dumps(
        {
            "ok": True,
            "result": {
                "validation_call_id": "p2",
                "hypothesis_id": "hyp-2",
                "executable": True,
                "commit_ready": True,
                "covered_set_ids": ["csu-1"],
                "unaccounted_column_rate": 0.0,
                "residue_policy": "retain_from_witness",
            },
        }
    )
    messages = _MessageLog()
    for m in [
        LLMMessage(role=MessageRole.SYSTEM, content="sys"),
        LLMMessage(role=MessageRole.USER, content="usr"),
        LLMMessage(
            role=MessageRole.ASSISTANT,
            content="",
            tool_calls=(LLMToolCall(call_id="p1", name="test_proto_assembly", arguments={"choices": []}),),
        ),
        LLMMessage(role=MessageRole.TOOL, content=early_preview_content, name="test_proto_assembly", tool_call_id="p1"),
        LLMMessage(role=MessageRole.ASSISTANT, content="y" * 400_000),
        LLMMessage(
            role=MessageRole.ASSISTANT,
            content="",
            tool_calls=(LLMToolCall(call_id="p2", name="test_proto_assembly", arguments={"choices": []}),),
        ),
        LLMMessage(role=MessageRole.TOOL, content=later_preview_content, name="test_proto_assembly", tool_call_id="p2"),
    ]:
        messages.append(m)
    state.live_preview_results.extend(
        [
            _PreviewResultRecord(
                index=3,
                call_id="p1",
                name="test_proto_assembly",
                argument_sha256="sha1",
                validation_id="p1",
                inventory_id="hyp-1",
                executable=True,
                commit_ready=False,
                covered_set_count=1,
                unaccounted_column_rate=0.5,
                residue_policy="drop",
            ),
            _PreviewResultRecord(
                index=6,
                call_id="p2",
                name="test_proto_assembly",
                argument_sha256="sha2",
                validation_id="p2",
                inventory_id="hyp-2",
                executable=True,
                commit_ready=True,
                covered_set_count=1,
                unaccounted_column_rate=0.0,
                residue_policy="retain_from_witness",
            ),
        ]
    )

    orch._compact_above_watermark(ctx, state, messages)
    # Deferred because saved_bytes (~2.2 KB < 32 KB) is dwarfed > 8x by 400 KB invalidated suffix!
    assert state.deferred_compaction_count == 1
    assert state.watermark_trigger_count == 0
    assert "compacted" not in json.loads(messages.prompt[3].content)


def test_b05_2_peels_early_micro_candidate_while_compacting_bulky_tail_above_128k() -> None:
    ctx = make_unit_context(
        lex("A", form("A", ("p", "a"), (("one", (0, 1)),))),
        lex("B", form("B", ("f", "a"), (("one", (0, 1)),))),
    )
    reg = default_tool_registry(inventory_protocol="stored-hypothesis-v2")

    class _DummyProvider:
        model = "dummy"

    orch = AgentOrchestrator(
        provider=_DummyProvider(),
        registry=reg,
        compaction_watermark_tokens=200_000,
    )
    state = _RunState(
        started_at=datetime.now(UTC),
        started_monotonic=0.0,
        effective_max_tokens=49152,
    )
    state.latest_prompt_tokens = 220_000

    early_micro_preview = json.dumps(
        {
            "ok": True,
            "result": {
                "validation_call_id": "p1",
                "hypothesis_id": "hyp-1",
                "executable": True,
                "commit_ready": False,
                "covered_set_ids": ["csu-1"],
                "unaccounted_column_rate": 0.5,
                "residue_policy": "drop",
                "concepts": [{"pad": "x" * 1200}],
            },
        }
    )
    bulky_tail_preview = json.dumps(
        {
            "ok": True,
            "result": {
                "validation_call_id": "p2",
                "hypothesis_id": "hyp-2",
                "executable": True,
                "commit_ready": False,
                "covered_set_ids": ["csu-1"],
                "unaccounted_column_rate": 0.2,
                "residue_policy": "drop",
                "concepts": [{"pad": "z" * 45_000}],
            },
        }
    )
    newest_preview = json.dumps(
        {
            "ok": True,
            "result": {
                "validation_call_id": "p3",
                "hypothesis_id": "hyp-3",
                "executable": True,
                "commit_ready": True,
                "covered_set_ids": ["csu-1"],
                "unaccounted_column_rate": 0.0,
                "residue_policy": "retain_from_witness",
            },
        }
    )
    messages = _MessageLog()
    for m in [
        LLMMessage(role=MessageRole.SYSTEM, content="sys"),
        LLMMessage(role=MessageRole.USER, content="usr"),
        LLMMessage(
            role=MessageRole.ASSISTANT,
            content="",
            tool_calls=(LLMToolCall(call_id="p1", name="test_proto_assembly", arguments={"choices": []}),),
        ),
        LLMMessage(role=MessageRole.TOOL, content=early_micro_preview, name="test_proto_assembly", tool_call_id="p1"),
        LLMMessage(role=MessageRole.ASSISTANT, content="y" * 350_000),
        LLMMessage(
            role=MessageRole.ASSISTANT,
            content="",
            tool_calls=(LLMToolCall(call_id="p2", name="test_proto_assembly", arguments={"choices": []}),),
        ),
        LLMMessage(role=MessageRole.TOOL, content=bulky_tail_preview, name="test_proto_assembly", tool_call_id="p2"),
        LLMMessage(
            role=MessageRole.ASSISTANT,
            content="",
            tool_calls=(LLMToolCall(call_id="p3", name="test_proto_assembly", arguments={"choices": []}),),
        ),
        LLMMessage(role=MessageRole.TOOL, content=newest_preview, name="test_proto_assembly", tool_call_id="p3"),
    ]:
        messages.append(m)

    state.live_preview_results.extend(
        [
            _PreviewResultRecord(
                index=3,
                call_id="p1",
                name="test_proto_assembly",
                argument_sha256="sha1",
                validation_id="p1",
                inventory_id="hyp-1",
                executable=True,
                commit_ready=False,
                covered_set_count=1,
                unaccounted_column_rate=0.5,
                residue_policy="drop",
            ),
            _PreviewResultRecord(
                index=6,
                call_id="p2",
                name="test_proto_assembly",
                argument_sha256="sha2",
                validation_id="p2",
                inventory_id="hyp-2",
                executable=True,
                commit_ready=False,
                covered_set_count=1,
                unaccounted_column_rate=0.2,
                residue_policy="drop",
            ),
            _PreviewResultRecord(
                index=8,
                call_id="p3",
                name="test_proto_assembly",
                argument_sha256="sha3",
                validation_id="p3",
                inventory_id="hyp-3",
                executable=True,
                commit_ready=True,
                covered_set_count=1,
                unaccounted_column_rate=0.0,
                residue_policy="retain_from_witness",
            ),
        ]
    )

    orch._compact_above_watermark(ctx, state, messages)
    # Early micro-candidate p1 (~1 KB at index 3 before 350 KB prefix) stays UNTOUCHED,
    # while bulky tail candidate p2 (~45 KB at index 6) IS compacted!
    assert "compacted" not in json.loads(messages.prompt[3].content)
    assert json.loads(messages.prompt[6].content).get("compacted") is True
    assert state.watermark_trigger_count == 1


@pytest.mark.skipif(
    not (B04_POLY_PAYLOAD.exists() and B04_POLY_RUN.exists()),
    reason="Banked B04 Polynesian run not present in checkout",
)
def test_b05_2_simulated_polynesian_local_qwen_curve_stays_under_96k() -> None:
    poly_ctxs, poly_trajs = _build_banked_node_contexts(B04_POLY_PAYLOAD, B04_POLY_RUN)
    reg = default_tool_registry(inventory_protocol="stored-hypothesis-v2")

    class _DummyProvider:
        model = "qwen-sim"

    for node_id, traj in poly_trajs.items():
        orch = AgentOrchestrator(
            provider=_DummyProvider(),
            registry=reg,
            compaction_watermark_tokens=80_000,
        )
        raw_msgs = traj["messages"]
        idx = 0
        messages = _MessageLog()
        while idx < len(raw_msgs) and raw_msgs[idx]["role"] in ("system", "user"):
            messages.append(
                LLMMessage(
                    role=MessageRole(raw_msgs[idx]["role"]),
                    content=raw_msgs[idx]["content"],
                )
            )
            idx += 1
        state = _RunState(
            started_at=datetime.now(UTC),
            started_monotonic=0.0,
            effective_max_tokens=49152,
        )
        peak_tokens = 0
        while idx < len(raw_msgs):
            rm = raw_msgs[idx]
            est_tokens = int(
                sum(
                    len((m.content or "").encode("utf-8"))
                    + sum(
                        len(json.dumps(tc.arguments, ensure_ascii=False).encode("utf-8"))
                        for tc in m.tool_calls
                    )
                    for m in messages.prompt
                )
                / 3.6
            )
            state.latest_prompt_tokens = est_tokens
            peak_tokens = max(peak_tokens, est_tokens)
            tcs = tuple(
                LLMToolCall(
                    call_id=tc.get("call_id") or tc.get("id"),
                    name=tc["name"],
                    arguments=tc["arguments"],
                )
                for tc in rm.get("tool_calls", [])
            )
            tc_by_id = {tc.call_id: tc for tc in tcs}
            messages.append(
                LLMMessage(
                    role=MessageRole.ASSISTANT,
                    content=rm.get("content") or "",
                    tool_calls=tcs,
                )
            )
            idx += 1
            while idx < len(raw_msgs) and raw_msgs[idx]["role"] == "tool":
                tm = raw_msgs[idx]
                tcontent = tm["content"]
                tname = tm.get("name")
                tc_id = tm.get("tool_call_id")
                tc_obj = tc_by_id.get(tc_id)
                if tname == "summarize_correspondences":
                    parsed_s = json.loads(tcontent)
                    if parsed_s.get("ok") and "result" in parsed_s:
                        res_s = parsed_s["result"]
                        if len(res_s.get("sets", [])) > 50:
                            res_s["sets"] = res_s["sets"][:50]
                            kept = {s["set_id"] for s in res_s["sets"]}
                            res_s["outgroup_reflexes"] = [
                                p
                                for p in res_s.get("outgroup_reflexes", [])
                                if p["set_id"] in kept
                            ]
                        for p in res_s.get("outgroup_reflexes", []):
                            p["witnesses"] = []
                        tcontent = json.dumps(
                            parsed_s, ensure_ascii=False, separators=(",", ":")
                        )
                messages.append(
                    LLMMessage(
                        role=MessageRole.TOOL,
                        content=tcontent,
                        name=tname,
                        tool_call_id=tc_id,
                    )
                )
                msg_idx = len(messages.prompt) - 1
                parsed = json.loads(tcontent)
                if parsed.get("ok") and tc_obj is not None:
                    orch._compact_superseded_results(
                        poly_ctxs[node_id], state, messages, tc_obj
                    )
                    if tname in {"test_proto_assembly", "test_rule_cascade"}:
                        rdict = parsed.get("result", {})
                        state.live_preview_results.append(
                            _PreviewResultRecord(
                                index=msg_idx,
                                call_id=tc_id,
                                name=tname,
                                argument_sha256=_sha256_json(tc_obj.arguments),
                                validation_id=rdict.get("validation_call_id") or tc_id,
                                inventory_id=rdict.get("hypothesis_id"),
                                executable=rdict.get("executable"),
                                commit_ready=rdict.get("commit_ready"),
                                covered_set_count=len(rdict.get("covered_set_ids") or ()),
                                unaccounted_column_rate=rdict.get("unaccounted_column_rate"),
                                residue_policy=rdict.get("residue_policy"),
                            )
                        )
                    else:
                        state.live_tool_results.append(
                            _ToolResultRecord(
                                index=msg_idx,
                                call_id=tc_id,
                                name=tname,
                                arguments=dict(tc_obj.arguments),
                            )
                        )
                idx += 1
            # Mirror AgentOrchestrator's post-append prompt token projection before _compact_above_watermark:
            state.latest_prompt_tokens = int(
                sum(
                    len((m.content or "").encode("utf-8"))
                    + sum(
                        len(json.dumps(tc.arguments, ensure_ascii=False).encode("utf-8"))
                        for tc in m.tool_calls
                    )
                    for m in messages.prompt
                )
                / 3.6
            )
            orch._compact_above_watermark(poly_ctxs[node_id], state, messages)

        assert peak_tokens < 96_000, f"{node_id} exceeded 96k Qwen budget: {peak_tokens}"


# ===========================================================================
# 3. B05-3: `excessive-unaccounted-residue-drop` Guard & Sticky Witness Warning
# ===========================================================================


def test_b05_3_drop_residue_guard_erased_concepts_escape_hatch_and_v1_invariance() -> None:
    # Build 21 concepts where 20 share ('p','f') + ('a','a') and 1 concept ('c_rare') has ('k','g') + ('u','u'):
    # Covering ONLY ('p','f') and ('a','a') under residue_policy='drop' gives 0% unaccounted_column_rate
    # on the 20 surviving reports while COMPLETELY ERASING 'c_rare' (omitted from assembly_reports)!
    forms_a = [
        form("A", ("p", "a"), ((f"cog_{i}", (0, 1)),), concept=f"c_{i:02d}")
        for i in range(20)
    ] + [form("A", ("k", "u"), (("cog_rare", (0, 1)),), concept="c_rare")]
    forms_b = [
        form("B", ("f", "a"), ((f"cog_{i}", (0, 1)),), concept=f"c_{i:02d}")
        for i in range(20)
    ] + [form("B", ("g", "u"), (("cog_rare", (0, 1)),), concept="c_rare")]
    ctx = AgentContext(
        node_id="PROTO",
        child_lexicons=(lex("A", *forms_a), lex("B", *forms_b)),
        aligner=LingPyAligner(),
    )

    surv = _exec_v2(
        ctx,
        "summarize_correspondences",
        "s-rec",
        reading="recurrence",
        min_support=1,
        include_member_set_ids=True,
    )
    assert surv.ok
    by_segs = {tuple(s["segments"]): s for s in surv.result["sets"]}
    shared_pf_aa = [
        {
            "pattern_id": by_segs[("p", "f")]["set_id"],
            "member_set_ids": by_segs[("p", "f")]["member_set_ids"],
            "proto_segment": "p",
            "confidence": 0.9,
            "rationale": "lenition",
        },
        {
            "pattern_id": by_segs[("a", "a")]["set_id"],
            "member_set_ids": by_segs[("a", "a")]["member_set_ids"],
            "proto_segment": "a",
            "confidence": 1.0,
            "rationale": "retention",
        },
    ]

    # 1. Witness preview first (`retain_from_witness="A"`) -> commit_ready=True!
    p_wit = _exec_v2(
        ctx,
        "test_proto_assembly",
        "p-wit",
        shared_claims=shared_pf_aa,
        residue_policy="retain_from_witness",
        residue_witness_child_id="A",
    )
    assert p_wit.ok and p_wit.result["commit_ready"] is True

    # 2. Reverting to `drop` (even with 0% unaccounted on the 20 surviving concepts!) erases `c_rare` -> NOT READY + reversion warning!
    p_drop = _exec_v2(
        ctx,
        "test_proto_assembly",
        "p-drop",
        shared_claims=shared_pf_aa,
        residue_policy="drop",
    )
    assert p_drop.ok
    assert p_drop.result["unaccounted_column_rate"] == 0.0
    assert p_drop.result["commit_ready"] is False
    issues = p_drop.result["missing_commit_requirements"]
    assert [i["code"] for i in issues] == ["excessive-unaccounted-residue-drop"]
    assert "c_rare" in issues[0]["message"]
    assert p_wit.result["hypothesis_id"] in issues[0]["message"]

    # Attempting to commit `p_drop` fails closed with `hypothesis-not-ready`:
    c_fail = _exec_v2(
        ctx,
        "commit_reconstruction",
        "c-fail",
        node_id="PROTO",
        hypothesis_id=p_drop.result["hypothesis_id"],
        anomalies=[],
        summary="Should fail.",
    )
    assert not c_fail.ok
    assert c_fail.error.code == "hypothesis-not-ready"

    # Scoped `concept_ids=["c_00"]` smoke preview also checks full-node residue for `commit_ready`:
    p_scoped = _exec_v2(
        ctx,
        "test_proto_assembly",
        "p-scoped",
        shared_claims=shared_pf_aa,
        concept_ids=["c_00"],
        residue_policy="drop",
    )
    assert p_scoped.ok and p_scoped.result["commit_ready"] is False

    # Unified `stored-hypothesis` enforces the exact same >5% drop-residue guard (`commit_ready=False`):
    ctx_v1 = AgentContext(
        node_id="PROTO",
        child_lexicons=(lex("A", *forms_a), lex("B", *forms_b)),
        aligner=LingPyAligner(),
    )
    p_v1 = _exec_v1(
        ctx_v1,
        "test_proto_assembly",
        "p-v1",
        shared_claims=shared_pf_aa,
        residue_policy="drop",
    )
    assert p_v1.ok and p_v1.result["commit_ready"] is False
    assert any(
        req.get("code") == "excessive-unaccounted-residue-drop"
        for req in p_v1.result["missing_commit_requirements"]
    )

    # Explicit `allow_high_drop_residue=True` escape hatch unlocks `commit_ready=True` under a distinct handle:
    p_ack = _exec_v2(
        ctx,
        "test_proto_assembly",
        "p-ack",
        base_hypothesis_id=p_drop.result["hypothesis_id"],
        allow_high_drop_residue=True,
    )
    assert p_ack.ok and p_ack.result["commit_ready"] is True
    assert p_ack.result["hypothesis_id"] != p_drop.result["hypothesis_id"]
    c_ok = _exec_v2(
        ctx,
        "commit_reconstruction",
        "c-ok",
        node_id="PROTO",
        hypothesis_id=p_ack.result["hypothesis_id"],
        anomalies=[],
        summary="Deliberate high-drop commit.",
    )
    assert c_ok.ok, c_ok.error

    # 3. Conditioned commitment whose environment misses `c_rare` (`_ i` vs `k u`) is ALSO caught as an erased concept!
    ctx_cond = AgentContext(
        node_id="PROTO",
        child_lexicons=(lex("A", *forms_a), lex("B", *forms_b)),
        aligner=LingPyAligner(),
    )
    surv_local = _exec_v2(
        ctx_cond, "summarize_correspondences", "s-loc", reading="local", min_support=1, limit=50
    )
    kg_set = next(s["set_id"] for s in surv_local.result["sets"] if tuple(s["segments"]) == ("k", "g"))
    uu_set = next(s["set_id"] for s in surv_local.result["sets"] if tuple(s["segments"]) == ("u", "u"))
    p_cond_miss = _exec_v2(
        ctx_cond,
        "test_proto_assembly",
        "p-cond-miss",
        shared_claims=shared_pf_aa,
        choices=[
            {
                "set_id": kg_set,
                "proto_segment": "k",
                "confidence": 0.8,
                "conditioning": {"right": {"tokens": ["i"]}},
                "rationale": "only before i",
            },
            {
                "set_id": uu_set,
                "proto_segment": "u",
                "confidence": 0.8,
                "conditioning": {"left": {"tokens": ["t"]}},
                "rationale": "only after t",
            },
        ],
        residue_policy="drop",
    )
    assert p_cond_miss.ok
    assert p_cond_miss.result["commit_ready"] is False
    cond_issue = p_cond_miss.result["missing_commit_requirements"][0]
    assert cond_issue["code"] == "excessive-unaccounted-residue-drop"
    assert "c_rare" in cond_issue["message"]
    assert "exceeding the 5%" not in cond_issue["message"]


def _replay_b04_node_assemblies(
    ctx: AgentContext, traj: dict[str, Any]
) -> list[tuple[str, Any]]:
    """Replay a banked B04 node trajectory's edit/assembly calls, rebinding pre-P0 IDs."""
    from cognate_reconstruction.agent.tools.inventory_evidence import node_inventory
    from cognate_reconstruction.alignment.correspondence_sets import unit_set_id
    from cognate_reconstruction.schemas.evidence import digest as ev_digest

    old_revs: set[str] = set()
    old_hyps: dict[str, str] = {}
    for m in traj["messages"]:
        if m.get("role") == "tool" and m.get("name") in (
            "summarize_correspondences",
            "test_proto_assembly",
        ):
            payload = json.loads(m["content"])
            if payload.get("ok"):
                res_obj = payload.get("result") or {}
                if res_obj.get("evidence_revision"):
                    old_revs.add(res_obj["evidence_revision"])
                if m.get("name") == "test_proto_assembly" and res_obj.get(
                    "hypothesis_id"
                ):
                    old_hyps[m["tool_call_id"]] = res_obj["hypothesis_id"]

    inv, cur_map = node_inventory(
        ctx, segmentation_overlay_id=None, alignment_overlay_id=None
    )
    set_map: dict[str, str] = {}
    pat_map: dict[str, str] = {}
    for old_rev in old_revs:
        if old_rev == cur_map.evidence_revision:
            continue
        for s in inv.sets:
            set_map[unit_set_id(s.segments, s.scope_id, ctx.child_ids, old_rev)] = (
                s.set_id
            )
        for p in inv.recurrence_patterns:
            for cat in ("material", "boundary"):
                pat_map["csp-" + ev_digest([p.segments, cat, ctx.child_ids, old_rev])] = (
                    p.set_id
                )

    hyp_map: dict[str, str] = {}
    assemblies: list[tuple[str, Any]] = []
    for m in traj["messages"]:
        if m.get("role") != "assistant":
            continue
        for tc in m.get("tool_calls", []):
            tc_id = tc.get("call_id") or tc.get("id")
            if tc["name"] not in ("segment_morphemes", "realign", "test_proto_assembly"):
                continue
            args = json.loads(json.dumps(tc["arguments"]))
            if tc["name"] == "test_proto_assembly" and (set_map or pat_map or hyp_map):
                if args.get("base_hypothesis_id") in hyp_map:
                    args["base_hypothesis_id"] = hyp_map[args["base_hypothesis_id"]]
                if "choices" in args:
                    args["choices"] = [
                        {
                            **c,
                            "set_id": set_map[c["set_id"]],
                            **(
                                {"merges_with_set_id": set_map[c["merges_with_set_id"]]}
                                if c.get("merges_with_set_id") in set_map
                                else {}
                            ),
                        }
                        for c in args["choices"]
                        if c["set_id"] in set_map
                    ]
                if "shared_claims" in args:
                    rebound_sc = []
                    for sc in args["shared_claims"]:
                        if sc["pattern_id"] not in pat_map:
                            continue
                        sc_copy = {**sc, "pattern_id": pat_map[sc["pattern_id"]]}
                        if sc_copy.get("member_set_ids") is not None:
                            mapped = [
                                set_map[sid]
                                for sid in sc_copy["member_set_ids"]
                                if sid in set_map
                            ]
                            if not mapped:
                                continue
                            sc_copy["member_set_ids"] = mapped
                        if sc_copy.get("exclude_set_ids"):
                            sc_copy["exclude_set_ids"] = [
                                set_map[sid]
                                for sid in sc_copy["exclude_set_ids"]
                                if sid in set_map
                            ]
                        rebound_sc.append(sc_copy)
                    args["shared_claims"] = rebound_sc
                if "drop_set_ids" in args:
                    args["drop_set_ids"] = [
                        set_map[sid] for sid in args["drop_set_ids"] if sid in set_map
                    ]
                if "drop_pattern_ids" in args:
                    args["drop_pattern_ids"] = [
                        pat_map[pid] for pid in args["drop_pattern_ids"] if pid in pat_map
                    ]
            res = _exec_v2(ctx, tc["name"], tc_id, **args)
            if tc["name"] == "test_proto_assembly":
                if res.ok and tc_id in old_hyps:
                    hyp_map[old_hyps[tc_id]] = res.result["hypothesis_id"]
                assemblies.append((tc_id, res))
    return assemblies


@pytest.mark.skipif(
    not (B04_POLY_PAYLOAD.exists() and B04_POLY_RUN.exists()),
    reason="Banked B04 Polynesian run not present in checkout",
)
def test_b05_3_real_futunic_and_marquesic_drop_reversions_blocked_and_one_call_repaired() -> None:
    poly_ctxs, poly_trajs = _build_banked_node_contexts(B04_POLY_PAYLOAD, B04_POLY_RUN)

    # 1. Replay Futunic: Turn 22 (`call_993f5485cea94459be1f30789320`) is blocked (`18.9%`, erased concept(s))
    fut_ctx = poly_ctxs["futunic"]
    fut_assemblies = _replay_b04_node_assemblies(fut_ctx, poly_trajs["futunic"])

    last_fut_id, last_fut = fut_assemblies[-1]
    assert last_fut_id == "call_993f5485cea94459be1f30789320"
    assert last_fut.ok, last_fut.error
    assert last_fut.result["commit_ready"] is False
    fut_issue = last_fut.result["missing_commit_requirements"][0]
    assert fut_issue["code"] == "excessive-unaccounted-residue-drop"
    # 31/196 unaccounted material columns under Stage 2 boundary-free LingPy alignment
    # (down from 33/196 pre-Stage-2 as compound stems align cleanly without `+` block splitting).
    assert "31/196" in fut_issue["message"]
    assert "completely erases" in fut_issue["message"]
    assert "walworthpolynesian:EastFutuna" in fut_issue["message"]

    # 1-call `base_hypothesis_id` patch to `retain_from_witness` immediately restores `commit_ready=True` & all 46 attested concepts!
    assert last_fut.result["assembled_concept_count"] < 46
    fut_patched = _exec_v2(
        fut_ctx,
        "test_proto_assembly",
        "fut-repair",
        base_hypothesis_id=last_fut.result["hypothesis_id"],
        residue_policy="retain_from_witness",
        residue_witness_child_id="walworthpolynesian:EastFutuna",
    )
    assert fut_patched.ok, fut_patched.error
    assert fut_patched.result["commit_ready"] is True
    assert fut_patched.result["assembled_concept_count"] == 46

    # 2. Replay Marquesic: Turn 18 (`retain_from_witness="walworthpolynesian:Hawaiian"`) is ready,
    #    Turn 19 (`drop`) is blocked with sticky reversion warning!
    marq_ctx = poly_ctxs["marquesic"]
    marq_assemblies = _replay_b04_node_assemblies(marq_ctx, poly_trajs["marquesic"])

    t18_id, t18_res = marq_assemblies[-2]
    t19_id, t19_res = marq_assemblies[-1]
    assert t18_id == "call_13b8e36462a64316814093ee8aa2"
    assert t18_res.ok and t18_res.result["commit_ready"] is True
    assert t19_id == "call_93fbf31dc2634d31a04f51462cf6"
    assert t19_res.ok and t19_res.result["commit_ready"] is False
    marq_issue = t19_res.result["missing_commit_requirements"][0]
    assert marq_issue["code"] == "excessive-unaccounted-residue-drop"
    # 28/205 unaccounted material columns (7 boundary-only columns are now structural in Branch 2b).
    # 31/205 unaccounted columns under Stage 2 boundary-free LingPy alignment.
    assert "31/205" in marq_issue["message"]
    assert "walworthpolynesian:Hawaiian" in marq_issue["message"]


# ===========================================================================
# 4. B05-4: Unanimous Identity Retention Exemption from Retroactive Rationale
# ===========================================================================


def test_b05_4_unanimous_identity_exempted_while_innovating_mergers_and_deletions_enforced() -> None:
    c_ret = CorrespondenceCommitment(
        set_id="csu-ret",
        reflexes=("t", "t"),
        proto_segment="t",
        support=10,
        confidence=1.0,
        rationale="identity retention",
    )
    c_inn = CorrespondenceCommitment(
        set_id="csu-inn",
        reflexes=("t", "k"),
        proto_segment="t",
        support=4,
        confidence=0.9,
        rationale="*t > k in daughter 2",
        directionality_rationale=None,
    )
    # Structural contrast reduction reporting still includes both sets:
    reds = inventory_contrast_reductions((c_ret, c_inn))
    assert {r.set_id for r in reds} == {"csu-ret", "csu-inn"}

    # Only `csu-inn` triggers `missing-directionality-rationale` (`1 committed set(s)`):
    reqs = inventory_commit_requirements((c_ret, c_inn))
    assert len(reqs) == 1
    assert reqs[0].code == "missing-directionality-rationale"
    assert "1 committed set(s)" in reqs[0].message

    # Supplying `directionality_rationale` ONLY on `csu-inn` clears all requirements!
    c_inn_ready = c_inn.model_copy(
        update={"directionality_rationale": "Outgroup attests *t; daughter 2 innovated *t > k."}
    )
    assert list(inventory_commit_requirements((c_ret, c_inn_ready))) == []

    # Non-identity unanimous shift `('m','m') -> *n` merging with `('n','n') -> *n` STILL requires rationale on `('m','m') -> *n`:
    c_mm_to_n = CorrespondenceCommitment(
        set_id="csu-mm",
        reflexes=("m", "m"),
        proto_segment="n",
        support=3,
        confidence=0.8,
        rationale="shift",
    )
    c_nn_to_n = CorrespondenceCommitment(
        set_id="csu-nn",
        reflexes=("n", "n"),
        proto_segment="n",
        support=5,
        confidence=1.0,
        rationale="identity retention",
    )
    reqs_non_ident = inventory_commit_requirements((c_mm_to_n, c_nn_to_n))
    assert len(reqs_non_ident) == 1
    assert "1 committed set(s)" in reqs_non_ident[0].message

    # Unanimous deletion `('h','h') -> None` STILL requires `directionality_rationale`:
    c_del = CorrespondenceCommitment(
        set_id="csu-del",
        reflexes=("h", "h"),
        proto_segment=None,
        support=2,
        confidence=0.8,
        rationale="apocope",
    )
    assert len(inventory_commit_requirements((c_del,))) == 1


@pytest.mark.skipif(
    not (
        B04_POLY_PAYLOAD.exists()
        and B04_POLY_RUN.exists()
        and B04_BURM_PAYLOAD.exists()
        and B04_BURM_RUN.exists()
    ),
    reason="Banked B04 Polynesian & Burmish runs not present in checkout",
)
def test_b05_4_real_tongic_t19_and_proto_burmish_t16_zero_retroactive_blocks() -> None:
    poly_ctxs, poly_trajs = _build_banked_node_contexts(B04_POLY_PAYLOAD, B04_POLY_RUN)
    burm_ctxs, burm_trajs = _build_banked_node_contexts(B04_BURM_PAYLOAD, B04_BURM_RUN)

    # Tongic Turn 19 (`call_3b97a7cb4f3f4e37853e6a7755db` had 70 missing-directionality sets in B04 -> now 0!):
    tong_ctx = poly_ctxs["tongic"]
    tong_by_id = dict(_replay_b04_node_assemblies(tong_ctx, poly_trajs["tongic"]))
    tong_t19 = tong_by_id.get("call_3b97a7cb4f3f4e37853e6a7755db")
    assert tong_t19 is not None and tong_t19.ok
    assert tong_t19.result["commit_ready"] is True
    assert tong_t19.result["missing_commit_requirements"] == []

    # Proto-Burmish Turn 16 (`call_d03550c29e74410a8712cb18ac47` had 14 missing-directionality sets in B04 -> now 0!):
    pb_ctx = burm_ctxs["proto_burmish"]
    pb_by_id = dict(_replay_b04_node_assemblies(pb_ctx, burm_trajs["proto_burmish"]))
    pb_t16 = pb_by_id.get("call_d03550c29e74410a8712cb18ac47")
    assert pb_t16 is not None and pb_t16.ok
    assert pb_t16.result["commit_ready"] is True
    assert pb_t16.result["missing_commit_requirements"] == []


# ===========================================================================
# 5. B05-5: `critic.py` Outgroup Survey Credit on B04 Polynesian & Burmish
# ===========================================================================


@pytest.mark.skipif(
    not (B04_POLY_RUN.exists() and B04_BURM_RUN.exists()),
    reason="Banked B04 Polynesian & Burmish runs not present in checkout",
)
def test_b05_5_audit_run_directory_credits_survey_outgroup_reflexes() -> None:
    poly_audit = audit_run_directory(B04_POLY_RUN)
    poly_og = [
        d
        for d in poly_audit["defects"]
        if d["category"] == "uninspected_outgroup_citation"
    ]
    # Down from 32 false-positive flags to the 1 genuine unprofiled unanimous `('aː','aː')` citation on marquesic!
    assert len(poly_og) == 1
    assert poly_og[0]["node_id"] == "marquesic"

    burm_audit = audit_run_directory(B04_BURM_RUN)
    burm_og = [
        d
        for d in burm_audit["defects"]
        if d["category"] == "uninspected_outgroup_citation"
    ]
    # Down from 96 flags to 27 (burmic 11 -> 0, proto_burmish 0, maruic 85 -> 27 unprofiled unanimous sets)!
    assert len(burm_og) == 27
    assert {d["node_id"] for d in burm_og} == {"maruic"}
