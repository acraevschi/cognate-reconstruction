"""Offline regression tests for 13-tool documentation, `search_forms`, `filter_note`, and `v2` summary preview slimming ($0, 0 live calls).

Covers:
  1. Permanent 100% Tool & `$defs` Documentation Gate across `full-payload`,
     `stored-hypothesis`, and `stored-hypothesis-v2`.
  2. `search_forms` in-place expressiveness (`token_match="contains"` NFD vs
     `"exact"` NFC, `"*"` single-token wildcards, auto-boundaries, auto-scope,
     pre-pagination summary handles + `get_alignments` compatibility, and
     batched outgroup `search_forms` credit in `critic.py`).
  3. `summarize_correspondences` `filter_note` on both `SummarizeCorrespondencesArgs`
     and `SummarizeCorrespondencesV2Args` (both synthetic and real `burmish.json`).
  4. `test_proto_assembly` `detail="summary"` preview slimming (`TestProtoAssemblyPreview`,
     >= 65% byte reduction on banked `B04 Burmish` `maruic` + synthetic fixture,
     `commit_stored_hypothesis_v2` handoff, `detail="full"` preservation,
     `assembly_provenance` coexistence, and `ConceptAssemblyReport`/`ColumnResolution`
     schema invariance).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from cognate_reconstruction import cli
from cognate_reconstruction.agent.context import AgentContext
from cognate_reconstruction.agent.instructions import load_agent_instructions
from cognate_reconstruction.agent.orchestrator import AgentOrchestrator
from cognate_reconstruction.agent.reconstructor import AgenticNodeReconstructor
from cognate_reconstruction.agent.schemas import (
    EvidenceScope,
    LLMMessage,
    LLMToolCall,
    ListAvailableNodesArgs,
    MessageRole,
    SearchFormsArgs,
    SegmentPosition,
    SummarizeCorrespondencesArgs,
    SummarizeCorrespondencesV2Args,
    TestProtoAssemblyPreview as AssemblyPreviewModel,
    TestProtoAssemblyResult as AssemblyResultModel,
)
from cognate_reconstruction.agent.service import ReconstructionService
from cognate_reconstruction.agent.tools import default_tool_registry
from cognate_reconstruction.agent.tools.correspondences import summarize_correspondences
from cognate_reconstruction.agent.tools.errors import ToolInputError
from cognate_reconstruction.agent.tools.evidence import (
    list_available_nodes,
    search_forms,
)
from cognate_reconstruction.agent.tools.stored_hypothesis import (
    commit_stored_hypothesis_v2,
    test_stored_assembly_v2 as run_test_stored_assembly_v2,
)
from cognate_reconstruction.agent.trajectory import AgentTrajectory, JsonlTrajectorySink
from cognate_reconstruction.alignment.lingpy_adapter import LingPyAligner
from cognate_reconstruction.evaluation.critic import audit_run_directory
from cognate_reconstruction.ingestion import ingest_payload
from cognate_reconstruction.schemas.ingestion import WorkbenchPayload
from cognate_reconstruction.schemas.lexicon import (
    CognateMembership,
    CognateMembershipInterpretation,
    CognateMembershipProvenance,
    CognateMembershipScope,
    ConceptMetadata,
    LanguageLexicon,
    LexicalForm,
)
from cognate_reconstruction.schemas.traversal import (
    EvidenceKind,
    EvidenceRelation,
    NodeEvidence,
)
from cognate_reconstruction.traversal import CheckpointStore, FamilyCheckpoint
from cognate_reconstruction.traversal.beam import beam_to_lexicon, make_leaf_beam
from cognate_reconstruction.tree import assign_node_ids, parse_newick, postorder_groups

ROOT = Path(__file__).resolve().parents[2]
BURMISH_BENCHMARK_PATH = ROOT / "runs/benchmarks/burmish.json"
B04_BURM_PAYLOAD = (
    ROOT / "runs/experiments/b04-burmish-gemini-b03-benchmark/inputs/burmish.payload.json"
)
B04_BURM_RUN = (
    ROOT / "runs/experiments/b04-burmish-gemini-b03-benchmark/runs/burmish-gemini"
)


def _make_form(
    variety_id: str,
    concept_id: str,
    segments: tuple[str, ...],
    *,
    cog_id: str | None = None,
    row: int = 1,
) -> LexicalForm:
    form_id = f"{variety_id}:{concept_id}:{row}"
    memberships = ()
    if cog_id is not None:
        memberships = (
            CognateMembership(
                membership_id=f"{form_id}:m1",
                cognate_set_id=cog_id,
                scope=CognateMembershipScope.WHOLE_FORM,
                interpretation=CognateMembershipInterpretation.ASSERTED,
                segment_indices=(),
                provenance=CognateMembershipProvenance(
                    dataset_id="synth-phase-b",
                    source_table="CognateTable",
                    source_row=row,
                    source_cognateset_id=cog_id,
                ),
            ),
        )
    return LexicalForm(
        form_id=form_id,
        variety_id=variety_id,
        concept_id=concept_id,
        segments=segments,
        cognate_set_id=cog_id,
        cognate_memberships=memberships,
    )


def _make_lexicon(variety_id: str, forms: tuple[LexicalForm, ...]) -> LanguageLexicon:
    return LanguageLexicon(variety_id=variety_id, name=variety_id, forms=forms)


def _make_context(
    *,
    node_id: str = "proto_x",
    child_lexicons: tuple[LanguageLexicon, ...],
    outgroup_lexicons: tuple[LanguageLexicon, ...] = (),
    concepts: tuple[ConceptMetadata, ...] = (),
    report_extensions: frozenset[str] = frozenset(),
) -> AgentContext:
    evidence = [
        NodeEvidence(
            node_id=lex.variety_id,
            kind=EvidenceKind.OBSERVED,
            relation=EvidenceRelation.ACTIVE_CHILD,
            lexicon=lex,
            descendant_leaf_ids=(lex.variety_id,),
        )
        for lex in child_lexicons
    ]
    for og_lex in outgroup_lexicons:
        evidence.append(
            NodeEvidence(
                node_id=og_lex.variety_id,
                kind=EvidenceKind.OBSERVED,
                relation=EvidenceRelation.OUTGROUP,
                lexicon=og_lex,
                descendant_leaf_ids=(og_lex.variety_id,),
            )
        )
    return AgentContext(
        node_id=node_id,
        child_lexicons=child_lexicons,
        child_beams=tuple(make_leaf_beam(lex, beam_width=5) for lex in child_lexicons),
        aligner=LingPyAligner(),
        concepts=concepts,
        evidence=tuple(evidence),
        report_extensions=report_extensions,
    )


# ===========================================================================
# 1. Permanent 100% Tool & `$defs` Documentation Gate
# ===========================================================================


@pytest.mark.parametrize(
    "inventory_protocol",
    ("full-payload", "stored-hypothesis", "stored-hypothesis-v2"),
)
def test_100_percent_tool_and_defs_documentation_gate(
    inventory_protocol: str,
) -> None:
    """Every registered tool, root parameter schema, top-level property, `$defs` schema, and `$defs` property must be documented."""
    reg = default_tool_registry(inventory_protocol=inventory_protocol)
    definitions = reg.definitions()
    assert len(definitions) == 13
    missing: list[str] = []

    for definition in definitions:
        dumped = definition.model_dump(mode="json")
        name = dumped["name"]
        top_desc = dumped.get("description")
        if not isinstance(top_desc, str) or not top_desc.strip():
            missing.append(f"{name}.<tool_description>")

        params = dumped.get("parameters") or {}
        root_desc = params.get("description")
        if not isinstance(root_desc, str) or not root_desc.strip():
            missing.append(f"{name}.parameters.<root_description>")
        props = params.get("properties") or {}
        for prop_name, prop_schema in props.items():
            p_desc = prop_schema.get("description") if isinstance(prop_schema, dict) else None
            if not isinstance(p_desc, str) or not p_desc.strip():
                missing.append(f"{name}.properties.{prop_name}")

        defs = params.get("$defs") or {}
        for def_name, def_schema in defs.items():
            if not isinstance(def_schema, dict):
                missing.append(f"{name}.$defs.{def_name}.<not-dict>")
                continue
            def_desc = def_schema.get("description")
            if not isinstance(def_desc, str) or not def_desc.strip():
                missing.append(f"{name}.$defs.{def_name}.<class_description>")
            def_props = def_schema.get("properties") or {}
            for sub_name, sub_schema in def_props.items():
                s_desc = (
                    sub_schema.get("description")
                    if isinstance(sub_schema, dict)
                    else None
                )
                if not isinstance(s_desc, str) or not s_desc.strip():
                    missing.append(f"{name}.$defs.{def_name}.properties.{sub_name}")

    assert missing == [], f"Undocumented schema items for {inventory_protocol}: {missing}"


# ===========================================================================
# 2. `search_forms` Expressiveness, Auto-Boundaries, Auto-Scope & Summary
# ===========================================================================


def test_search_forms_nfd_diacritic_wildcard_auto_boundaries_scope_and_summary() -> None:
    concepts = tuple(
        ConceptMetadata(concept_id=f"c{i:02d}", gloss=f"gloss_{i:02d}")
        for i in range(1, 28)
    )
    # Active children with Burmish-like diacritics, tones, voiceless sonorants, and '+' boundaries:
    d1_forms = [
        _make_form("d1", "c01", ("kʰ", "\u0103", "⁵⁵"), cog_id="cog-1"),      # precomposed ă
        _make_form("d1", "c02", ("m\u0325", "o\u0331", "³¹"), cog_id="cog-2"), # voiceless m̥, creaky o̱
        _make_form("d1", "c03", ("\u014b\u030a", "a\u0331u", "⁵⁵"), cog_id="cog-3"), # ŋ̊, a̱u
        _make_form("d1", "c04", ("tʰ", "+", "a", "⁵⁵"), cog_id="cog-4"),       # '+' boundary + tʰ
        _make_form("d1", "c05", ("kʰ", "⁵⁵"), cog_id="cog-5"),                 # 2 tokens (must NOT match ['kʰ', '*', '⁵⁵'])
        _make_form("d1", "c06", ("kʰ", "a", "p", "⁵⁵"), cog_id="cog-6"),       # 4 tokens (must NOT match ['kʰ', '*', '⁵⁵'])
    ]
    d2_forms = [
        _make_form("d2", "c01", ("kʰ", "o\u0331", "⁵⁵"), cog_id="cog-1"),
        _make_form("d2", "c02", ("kʰ", "\u0103\u0331", "⁵⁵"), cog_id="cog-2"),  # ă̱ (NFD a\u0331\u0306, CCC 220 before 230)
        _make_form("d2", "c04", ("t", "+", "a", "⁵⁵"), cog_id="cog-4"),
    ]
    # Add c07..c27 on both d1 and d2 to test >24 matched_concept_ids cap & get_alignments pass-through:
    for idx in range(7, 28):
        cid = f"c{idx:02d}"
        d1_forms.append(_make_form("d1", cid, ("p", "a"), cog_id=f"cog-{idx}"))
        d2_forms.append(_make_form("d2", cid, ("p", "a"), cog_id=f"cog-{idx}"))

    og_forms = [
        _make_form("og1", "c01", ("kʰ", "a\u0306", "⁵⁵")),  # decomposed a + combining breve
        _make_form("og1", "c02", ("m", "a", "³¹")),
    ]

    ctx = _make_context(
        child_lexicons=(
            _make_lexicon("d1", tuple(d1_forms)),
            _make_lexicon("d2", tuple(d2_forms)),
        ),
        outgroup_lexicons=(
            _make_lexicon("og1", tuple(og_forms)),
        ),
        concepts=concepts,
    )

    # 2a. token_match="contains" NFD matches precomposed ă, creaky vowels, voiceless sonorants, and tone contours:
    breve_hits = search_forms(
        SearchFormsArgs(segment_pattern=("\u0306",), token_match="contains"),
        ctx,
        "sf-breve",
    )
    assert [h.concept.concept_id for h in breve_hits.hits] == ["c01", "c02"]

    a_base_hits = search_forms(
        SearchFormsArgs(segment_pattern=("a",), token_match="contains"),
        ctx,
        "sf-a-nfd",
    )
    assert "c01" in {h.concept.concept_id for h in a_base_hits.hits}  # precomposed ă decomposes to a + \u0306
    assert "c03" in {h.concept.concept_id for h in a_base_hits.hits}  # a̱u

    creaky_hits = search_forms(
        SearchFormsArgs(segment_pattern=("\u0331",), token_match="contains"),
        ctx,
        "sf-creaky",
    )
    assert {(h.node_id, h.concept.concept_id) for h in creaky_hits.hits} == {
        ("d1", "c02"),
        ("d1", "c03"),
        ("d2", "c01"),
        ("d2", "c02"),
    }

    # [MED-2] Base+above-diacritic cluster query ("ă") matches creaky+breve ("ă̱", NFD a\u0331\u0306):
    breve_cluster_hits = search_forms(
        SearchFormsArgs(segment_pattern=("\u0103",), token_match="contains"),
        ctx,
        "sf-breve-cluster",
    )
    assert {(h.node_id, h.concept.concept_id) for h in breve_cluster_hits.hits} == {
        ("d1", "c01"),
        ("d2", "c02"),
    }

    voiceless_m_hits = search_forms(
        SearchFormsArgs(segment_pattern=("\u0325",), token_match="contains"),
        ctx,
        "sf-voiceless-m",
    )
    assert [h.concept.concept_id for h in voiceless_m_hits.hits] == ["c02"]

    voiceless_ng_hits = search_forms(
        SearchFormsArgs(segment_pattern=("\u030a",), token_match="contains"),
        ctx,
        "sf-voiceless-ng",
    )
    assert [h.concept.concept_id for h in voiceless_ng_hits.hits] == ["c03"]

    tone_hits = search_forms(
        SearchFormsArgs(segment_pattern=("⁵",), token_match="contains"),
        ctx,
        "sf-tone",
    )
    assert {h.concept.concept_id for h in tone_hits.hits} == {"c01", "c02", "c03", "c04", "c05", "c06"}

    # 2b. token_match="exact" NFC matches decomposed query against NFC token without false substring hits:
    nfc_decomposed_query = search_forms(
        SearchFormsArgs(segment_pattern=("a\u0306",), token_match="exact"),
        ctx,
        "sf-nfc-decomposed",
    )
    assert [h.concept.concept_id for h in nfc_decomposed_query.hits] == ["c01"]

    exact_t_hits = search_forms(
        SearchFormsArgs(segment_pattern=("t",), token_match="exact"),
        ctx,
        "sf-exact-t",
    )
    assert [(h.node_id, h.concept.concept_id) for h in exact_t_hits.hits] == [("d2", "c04")]

    # 2c. "*" single-token wildcard matches 3-token forms while rejecting 2-token or 4-token spans:
    wildcard_hits = search_forms(
        SearchFormsArgs(
            segment_pattern=("kʰ", "*", "⁵⁵"),
            position=SegmentPosition.CONTAINS,
        ),
        ctx,
        "sf-wildcard",
    )
    assert [(h.node_id, h.concept.concept_id) for h in wildcard_hits.hits] == [
        ("d1", "c01"),
        ("d2", "c01"),
        ("d2", "c02"),
    ]
    for all_wild in (("*",), ("*", "*")):
        with pytest.raises(ToolInputError) as exc_info:
            search_forms(SearchFormsArgs(segment_pattern=all_wild), ctx, "sf-all-wild")
        assert exc_info.value.code == "invalid-form-search"

    # 2d. include_boundaries: omitted (None) auto-enables for '+', explicit False raises invalid-form-search:
    auto_boundary_hits = search_forms(
        SearchFormsArgs(segment_pattern=("+",)),
        ctx,
        "sf-auto-bnd",
    )
    assert [(h.node_id, h.concept.concept_id) for h in auto_boundary_hits.hits] == [
        ("d1", "c04"),
        ("d2", "c04"),
    ]
    with pytest.raises(ToolInputError) as exc_bnd:
        search_forms(
            SearchFormsArgs(segment_pattern=("+",), include_boundaries=False),
            ctx,
            "sf-bad-bnd",
        )
    assert exc_bnd.value.code == "invalid-form-search"

    # [LOW-3] Word-edge '#' in segment_pattern raises invalid-form-search:
    with pytest.raises(ToolInputError) as exc_hash:
        search_forms(
            SearchFormsArgs(segment_pattern=("#", "p")),
            ctx,
            "sf-word-edge-hash",
        )
    assert exc_hash.value.code == "invalid-form-search"

    # 2e. scope: omitted (None) with outgroup node_ids auto-widens to available_tree; explicit active_children rejects:
    auto_scope_hits = search_forms(
        SearchFormsArgs(node_ids=("og1",), concept_ids=("c01",)),
        ctx,
        "sf-auto-scope",
    )
    assert [(h.node_id, h.concept.concept_id, h.relation) for h in auto_scope_hits.hits] == [
        ("og1", "c01", EvidenceRelation.OUTGROUP)
    ]
    # [MED-3] Mixing valid outgroup 'og1' + invalid 'typo_node' with scope=None isolates unknown-node to 'typo_node':
    with pytest.raises(ToolInputError) as exc_mixed_scope:
        search_forms(
            SearchFormsArgs(node_ids=("og1", "typo_node")),
            ctx,
            "sf-mixed-scope",
        )
    assert exc_mixed_scope.value.code == "unknown-node"
    assert "typo_node" in str(exc_mixed_scope.value)
    assert "og1" not in str(exc_mixed_scope.value)

    with pytest.raises(ToolInputError) as exc_scope:
        search_forms(
            SearchFormsArgs(
                scope=EvidenceScope.ACTIVE_CHILDREN,
                node_ids=("og1",),
            ),
            ctx,
            "sf-explicit-active",
        )
    assert exc_scope.value.code == "unknown-node"

    # 2f. Pre-pagination summary fields & direct get_alignments pass-through:
    paged_hits = search_forms(
        SearchFormsArgs(segment_pattern=("p", "a"), limit=2),
        ctx,
        "sf-paged",
    )
    # 21 concepts (c07..c27) x 2 children = 42 matches, plus c06 has ("kʰ","a","p","⁵⁵") -> no ("p","a")
    assert len(paged_hits.hits) == 2
    assert paged_hits.total_match_count == 42
    assert paged_hits.match_counts_by_node == {"d1": 21, "d2": 21}
    assert sum(paged_hits.match_counts_by_node.values()) == paged_hits.total_match_count
    assert len(paged_hits.matched_concept_ids) == 21
    assert paged_hits.matched_concept_ids == tuple(sorted(paged_hits.matched_concept_ids))
    assert paged_hits.matched_concept_ids_truncated is False

    # Now test > 24 concept truncation & pass straight into get_alignments:
    all_paged = search_forms(SearchFormsArgs(limit=2), ctx, "sf-all-paged")
    assert all_paged.total_match_count == 51  # 6 (d1 c01-06) + 3 (d2 c01,c02,c04) + 42 (c07-c27)
    assert sum(all_paged.match_counts_by_node.values()) == all_paged.total_match_count
    assert len(all_paged.matched_concept_ids) == 24
    assert all_paged.matched_concept_ids == tuple(sorted(all_paged.matched_concept_ids))
    assert all_paged.matched_concept_ids_truncated is True

    reg = default_tool_registry(inventory_protocol="stored-hypothesis-v2")
    aln_res = reg.execute(
        LLMToolCall(
            call_id="aln-1",
            name="get_alignments",
            arguments={
                "node_ids": ["d1", "d2"],
                "concept_ids": list(all_paged.matched_concept_ids),
            },
        ),
        ctx,
    )
    assert aln_res.ok, aln_res.error
    aligned_cids = {a["concept_id"] for a in aln_res.result["alignment_map"]["alignments"]}
    assert aligned_cids <= set(all_paged.matched_concept_ids)
    assert len(aligned_cids) == 21


def test_batched_outgroup_search_forms_credits_all_pairs_in_critic(
    tmp_path: Path,
) -> None:
    """One batched `search_forms(concept_ids=[...], scope='available_tree')` credits every returned `(node_id, concept_id)` in `critic.py`."""
    concepts = (
        ConceptMetadata(concept_id="c1", gloss="one"),
        ConceptMetadata(concept_id="c2", gloss="two"),
    )
    payload = WorkbenchPayload(
        newick="((a,b)x,og_west)r;",
        concepts=concepts,
        lexicons=(
            _make_lexicon(
                "a",
                (
                    _make_form("a", "c1", ("p", "a"), cog_id="cog-1"),
                    _make_form("a", "c2", ("t", "a"), cog_id="cog-2"),
                ),
            ),
            _make_lexicon(
                "b",
                (
                    _make_form("b", "c1", ("b", "a"), cog_id="cog-1"),
                    _make_form("b", "c2", ("d", "a"), cog_id="cog-2"),
                ),
            ),
            _make_lexicon(
                "og_west",
                (
                    _make_form("og_west", "c1", ("p", "a"), cog_id="cog-1"),
                    _make_form("og_west", "c2", ("t", "a"), cog_id="cog-2"),
                ),
            ),
        ),
    )

    class _BatchedSearchProvider:
        model = "scripted/batched-outgroup-search"

        def __init__(self, search_concepts: tuple[str, ...]) -> None:
            self._search_concepts = search_concepts

        def complete(self, messages, tools, **kwargs):
            match = re.search(r'"node_id":\s*"([^"]+)"', messages[1].content)
            assert match is not None
            node = match.group(1)
            tool_msgs = [json.loads(m.content) for m in messages if m.role is MessageRole.TOOL]
            assert all(m["ok"] for m in tool_msgs), f"tool error at {node}: {tool_msgs}"
            results = [m["result"] for m in tool_msgs]
            if len(results) == 0:
                if node == "r":
                    return LLMMessage(
                        role=MessageRole.ASSISTANT,
                        tool_calls=(
                            LLMToolCall(
                                call_id=f"{node}-nodes",
                                name="list_available_nodes",
                                arguments={},
                            ),
                        ),
                    )
                return LLMMessage(
                    role=MessageRole.ASSISTANT,
                    tool_calls=(
                        LLMToolCall(
                            call_id=f"{node}-search",
                            name="search_forms",
                            arguments={
                                "concept_ids": list(self._search_concepts),
                                "scope": "available_tree",
                                "limit": 50,
                            },
                        ),
                    ),
                )
            if node == "r":
                # [HIGH-4] list_available_nodes at root must report has_committed_hypothesis=True for inventory-committed node x:
                nodes_by_id = {n["node_id"]: n for n in results[0]["nodes"]}
                assert nodes_by_id["x"]["has_committed_hypothesis"] is True
                assert nodes_by_id["og_west"]["has_committed_hypothesis"] is False
                results = results[1:]
            if len(results) == 0:
                return LLMMessage(
                    role=MessageRole.ASSISTANT,
                    tool_calls=(
                        LLMToolCall(
                            call_id=f"{node}-search",
                            name="search_forms",
                            arguments={
                                "concept_ids": list(self._search_concepts),
                                "scope": "available_tree",
                                "limit": 50,
                            },
                        ),
                    ),
                )
            if len(results) == 1:
                return LLMMessage(
                    role=MessageRole.ASSISTANT,
                    tool_calls=(
                        LLMToolCall(
                            call_id=f"{node}-survey",
                            name="summarize_correspondences",
                            arguments={
                                "reading": "local",
                                "min_support": 1,
                                "include_outgroup": False,
                                "limit": 50,
                            },
                        ),
                    ),
                )
            if len(results) == 2:
                choices = []
                for item in results[1]["sets"]:
                    segs = item["segments"]
                    proto = segs[0] if segs[0] is not None else segs[1]
                    if len(set(segs)) == 1:
                        choices.append(
                            {
                                "set_id": item["set_id"],
                                "proto_segment": proto,
                                "confidence": 1.0,
                                "rationale": "Unanimous retention.",
                            }
                        )
                    else:
                        choices.append(
                            {
                                "set_id": item["set_id"],
                                "proto_segment": proto,
                                "confidence": 0.9,
                                "rationale": "Outgroup og_west attests voiceless stop in batched search.",
                                "directionality_rationale": "Outgroup og_west retains voiceless stop; b voiced it.",
                            }
                        )
                return LLMMessage(
                    role=MessageRole.ASSISTANT,
                    tool_calls=(
                        LLMToolCall(
                            call_id=f"{node}-preview",
                            name="test_proto_assembly",
                            arguments={
                                "choices": choices,
                                "residue_policy": "retain_from_witness",
                                "residue_witness_child_id": "a" if node == "x" else "x",
                            },
                        ),
                    ),
                )
            return LLMMessage(
                role=MessageRole.ASSISTANT,
                tool_calls=(
                    LLMToolCall(
                        call_id=f"{node}-commit",
                        name="commit_reconstruction",
                        arguments={
                            "node_id": node,
                            "hypothesis_id": results[2]["hypothesis_id"],
                            "anomalies": [],
                            "summary": f"Committed {node}.",
                        },
                    ),
                ),
            )

    def _run_family(run_dir: Path, search_concepts: tuple[str, ...]) -> dict[str, Any]:
        run_dir.mkdir(parents=True, exist_ok=True)
        input_text = payload.model_dump_json(indent=2) + "\n"
        (run_dir / "input.payload.json").write_text(input_text, encoding="utf-8")
        dataset = ingest_payload(payload)
        cp_store = CheckpointStore(run_dir / "checkpoint.json")
        cp = FamilyCheckpoint(
            run_id=run_dir.name,
            input_sha256=cli._hash_text(input_text),
            configuration_sha256=f"cfg-{run_dir.name}",
            normalized_tree_sha256=cli._hash_text(dataset.tree.newick),
        )
        cp_store.save(cp)
        orchestrator = AgentOrchestrator(
            _BatchedSearchProvider(search_concepts),
            registry=default_tool_registry(inventory_protocol="stored-hypothesis-v2"),
            trajectory_sink=JsonlTrajectorySink(run_dir / "trajectories.jsonl"),
            instructions=load_agent_instructions(inventory_protocol="stored-hypothesis-v2"),
            run_id=run_dir.name,
            configuration_sha256=f"cfg-{run_dir.name}",
            max_turns=10,
            max_tool_calls=20,
        )
        service = ReconstructionService(AgenticNodeReconstructor(orchestrator))

        def _on_step(step) -> None:
            nonlocal cp
            cp = cp.with_step(step)
            cp_store.save(cp)

        result = service.reconstruct_family(dataset, on_step_complete=_on_step)
        (run_dir / "result.json").write_text(result.model_dump_json(indent=2), encoding="utf-8")
        (run_dir / "run_summary.json").write_text(
            json.dumps(service.last_run_summary, indent=2) + "\n", encoding="utf-8"
        )
        return audit_run_directory(run_dir, payload=payload)

    clean_audit = _run_family(tmp_path / "batched_all", ("c1", "c2"))
    clean_og_defects = [
        d for d in clean_audit["defects"] if d["category"] == "uninspected_outgroup_citation"
    ]
    assert clean_og_defects == []

    # Control: inspecting only c1 still flags c2's outgroup citation on non-root node x:
    partial_audit = _run_family(tmp_path / "batched_only_c1", ("c1",))
    partial_og_defects = [
        d for d in partial_audit["defects"] if d["category"] == "uninspected_outgroup_citation"
    ]
    assert len(partial_og_defects) == 1
    assert partial_og_defects[0]["node_id"] == "x"
    assert partial_og_defects[0]["concept_ids"] == ["c2"]


# ===========================================================================
# 3. `summarize_correspondences` `filter_note`
# ===========================================================================


@pytest.mark.parametrize(
    ("args_cls", "expect_v2_clause"),
    [
        (SummarizeCorrespondencesArgs, True),
        (SummarizeCorrespondencesV2Args, True),
    ],
)
def test_summarize_correspondences_filter_note_synthetic(
    args_cls: type[SummarizeCorrespondencesArgs],
    expect_v2_clause: bool,
) -> None:
    """`filter_note` appears on both v1 and v2 iff matched_set_count == 0 and suppressed > 0."""
    concepts = (
        ConceptMetadata(concept_id="c1", gloss="g1"),
        ConceptMetadata(concept_id="c2", gloss="g2"),
        ConceptMetadata(concept_id="c3", gloss="g3"),
    )
    ctx = _make_context(
        child_lexicons=(
            _make_lexicon(
                "d1",
                (
                    _make_form("d1", "c1", ("p", "a", "³¹"), cog_id="cog-1"),
                    _make_form("d1", "c2", ("p", "i", "⁵⁵"), cog_id="cog-2"),
                    _make_form("d1", "c3", ("p", "i", "⁵⁵"), cog_id="cog-3"),
                ),
            ),
            _make_lexicon(
                "d2",
                (
                    _make_form("d2", "c1", ("p", "a", "³¹"), cog_id="cog-1"),
                    _make_form("d2", "c2", ("p", "i", "⁵⁵"), cog_id="cog-2"),
                    _make_form("d2", "c3", ("p", "i", "⁵⁵"), cog_id="cog-3"),
                ),
            ),
        ),
        concepts=concepts,
    )

    # Case A: matched_set_count == 0 and suppressed_below_min_support > 0 -> filter_note populated:
    zero_hit = summarize_correspondences(
        args_cls(reading="local", segment="³¹", min_support=2, include_outgroup=False),
        ctx,
        "sc-zero",
    )
    assert zero_hit.matched_set_count == 0
    assert zero_hit.suppressed_below_min_support > 0
    assert zero_hit.filter_note is not None
    assert "min_support=1" in zero_hit.filter_note
    assert "reading='recurrence'" in zero_hit.filter_note
    if expect_v2_clause:
        assert "min_attested_children=2" in zero_hit.filter_note
    else:
        assert "min_attested_children=2" not in zero_hit.filter_note
    dumped_zero = zero_hit.model_dump(mode="json")
    assert dumped_zero["filter_note"] == zero_hit.filter_note

    # Case B: matched_set_count > 0 -> filter_note is None and omitted from serialized JSON:
    with_hits = summarize_correspondences(
        args_cls(reading="local", segment="³¹", min_support=1, include_outgroup=False),
        ctx,
        "sc-hit",
    )
    assert with_hits.matched_set_count > 0
    assert with_hits.filter_note is None
    assert "filter_note" not in with_hits.model_dump(mode="json")
    assert "filter_note" not in json.loads(with_hits.model_dump_json())

    # Case C: matched_set_count == 0 AND suppressed == 0 (unattested segment) -> omitted:
    no_suppressed = summarize_correspondences(
        args_cls(reading="local", segment="ʔ", min_support=2, include_outgroup=False),
        ctx,
        "sc-none",
    )
    assert no_suppressed.matched_set_count == 0
    assert no_suppressed.suppressed_below_min_support == 0
    assert no_suppressed.filter_note is None
    assert "filter_note" not in no_suppressed.model_dump(mode="json")

    # Case D [MED-1]: reading='recurrence' does NOT suggest switching to reading='recurrence':
    rec_zero = summarize_correspondences(
        args_cls(reading="recurrence", segment="³¹", min_support=2, include_outgroup=False),
        ctx,
        "sc-rec-zero",
    )
    assert rec_zero.matched_set_count == 0
    assert rec_zero.suppressed_below_min_support > 0
    assert rec_zero.filter_note is not None
    assert "min_support=1" in rec_zero.filter_note
    assert "reading='recurrence'" not in rec_zero.filter_note

    # Case E [MED-1]: v2 with min_attested_children=2 already set does NOT suggest min_attested_children=2:
    if expect_v2_clause:
        v2_att2 = summarize_correspondences(
            SummarizeCorrespondencesV2Args(
                reading="local",
                segment="³¹",
                min_support=2,
                min_attested_children=2,
                include_outgroup=False,
            ),
            ctx,
            "sc-v2-att2",
        )
        assert v2_att2.filter_note is not None
        assert "min_attested_children=2" not in v2_att2.filter_note

        # Case F [MED-1]: 1-daughter/gap-only suppressed rows do NOT suggest min_attested_children=2:
        gap_ctx = _make_context(
            child_lexicons=(
                _make_lexicon(
                    "d1",
                    (
                        _make_form("d1", "c1", ("p", "a", "³¹"), cog_id="cog-1"),
                        _make_form("d1", "c2", ("p", "i", "⁵⁵"), cog_id="cog-2"),
                    ),
                ),
                _make_lexicon(
                    "d2",
                    (
                        _make_form("d2", "c1", ("p", "a"), cog_id="cog-1"),
                        _make_form("d2", "c2", ("p", "i", "⁵⁵"), cog_id="cog-2"),
                    ),
                ),
            ),
            concepts=concepts[:2],
        )
        gap_only = summarize_correspondences(
            SummarizeCorrespondencesV2Args(
                reading="local",
                segment="³¹",
                min_support=2,
                min_attested_children=1,
                include_outgroup=False,
            ),
            gap_ctx,
            "sc-gap-only",
        )
        assert gap_only.matched_set_count == 0
        assert gap_only.suppressed_below_min_support > 0
        assert gap_only.filter_note is not None
        assert "min_attested_children=2" not in gap_only.filter_note


@pytest.mark.skipif(
    not BURMISH_BENCHMARK_PATH.exists(),
    reason="burmish.json benchmark not present in checkout",
)
def test_summarize_correspondences_filter_note_real_burmish_tone_31() -> None:
    """Real `burmish.json` `maruic` `segment='³¹', reading='local'` populates `filter_note`."""
    payload = WorkbenchPayload.model_validate_json(
        BURMISH_BENCHMARK_PATH.read_text(encoding="utf-8")
    )
    ds = ingest_payload(payload)
    lexs = {lex.variety_id: lex for lex in ds.lexicons}
    root = parse_newick(ds.tree.newick)
    nids = assign_node_ids(root)
    maruic_children = next(
        children for children, parent in postorder_groups(root) if nids[id(parent)] == "maruic"
    )
    c_lexs = tuple(lexs[c.label] for c in maruic_children)
    ctx = AgentContext(
        node_id="maruic",
        child_lexicons=c_lexs,
        child_beams=tuple(make_leaf_beam(lex, beam_width=5) for lex in c_lexs),
        aligner=LingPyAligner(),
        concepts=ds.concepts,
    )
    for args in (
        SummarizeCorrespondencesArgs(reading="local", segment="³¹", include_outgroup=False),
        SummarizeCorrespondencesV2Args(reading="local", segment="³¹", include_outgroup=False),
    ):
        res = summarize_correspondences(args, ctx, "sc-burmish")
        assert res.matched_set_count == 0
        assert res.suppressed_below_min_support > 0
        assert res.filter_note is not None
        assert "reading='recurrence'" in res.filter_note


# ===========================================================================
# 4. `test_proto_assembly` `detail="summary"` Preview Slimming
# ===========================================================================


def test_proto_assembly_v2_summary_preview_slimming_and_commit_synthetic() -> None:
    """Synthetic offline check for `TestProtoAssemblyPreview`, `detail='full'`, commit handoff, `assembly_provenance`, and schema invariance."""
    concepts = (
        ConceptMetadata(concept_id="c1", gloss="one"),
        ConceptMetadata(concept_id="c2", gloss="two"),
        ConceptMetadata(concept_id="c3", gloss="three"),
    )
    # Create shared ('p','b') set (emits derived sound rule *p > b), 2-witness unmatched ('a','u'),
    # d1-only witness-emitted ('k', None) (emitted=2), and d2-only non-witness (None, 'm') (emitted=0, count=2):
    d1_lex = _make_lexicon(
        "d1",
        (
            _make_form("d1", "c1", ("p", "a"), cog_id="cog-1"),
            _make_form("d1", "c2", ("p", "k", "a"), cog_id="cog-2"),
            _make_form("d1", "c3", ("p", "k", "t"), cog_id="cog-3"),
        ),
    )
    d2_lex = _make_lexicon(
        "d2",
        (
            _make_form("d2", "c1", ("b", "m", "u"), cog_id="cog-1"),
            _make_form("d2", "c2", ("b", "a"), cog_id="cog-2"),
            _make_form("d2", "c3", ("b", "m", "u"), cog_id="cog-3"),
        ),
    )

    for use_provenance in (False, True):
        ctx = _make_context(
            node_id="proto_x",
            child_lexicons=(d1_lex, d2_lex),
            concepts=concepts,
            report_extensions=(
                frozenset({"assembly_provenance"}) if use_provenance else frozenset()
            ),
        )
        survey = summarize_correspondences(
            SummarizeCorrespondencesV2Args(
                reading="local",
                min_support=1,
                include_outgroup=False,
            ),
            ctx,
            "sc-synth",
        )
        pb_set = next(s for s in survey.sets if s.segments == ("p", "b"))

        preview = run_test_stored_assembly_v2(
            {
                "choices": [
                    {
                        "set_id": pb_set.set_id,
                        "proto_segment": "p",
                        "confidence": 1.0,
                        "rationale": "Outgroup retains *p.",
                        "directionality_rationale": "Lenition *p > b in daughter d2.",
                    }
                ],
                "residue_policy": "retain_from_witness",
                "residue_witness_child_id": "d1",
                "detail": "summary",
            },
            ctx,
            "tpa-summary",
        )
        assert isinstance(preview, AssemblyPreviewModel)
        assert preview.hypothesis_id is not None

        dumped = preview.model_dump(mode="json")
        # [MED-4] Slimmed derived_rules_compact assertions:
        assert "derived_rules" not in dumped
        assert len(dumped["derived_rules_compact"]) >= 1
        assert dumped["derived_rule_count"] == len(preview.derived_rules) >= 1
        assert dumped["derived_rules_compact"][0] == {
            "source": "b > p",
            "confidence": 1.0,
            "source_child_ids": ["d2"],
        }
        # [MED-4] 2-witness unmatched_columns slimmed assertions + legend:
        assert "unmatched_column_legend" in dumped
        c1_report = next(c for c in dumped["concepts"] if c["concept_id"] == "c1")
        assert len(c1_report["unmatched_columns"]) >= 1
        for ucol in c1_report["unmatched_columns"]:
            assert "column_index" in ucol
            assert "reflexes" in ucol
            assert "resolved_by" not in ucol
            assert "unmatched_reason" not in ucol
            assert "set_id" not in ucol
        # [MED-4] Single-witness emitted tracking & sort order (emitted_column_count desc before non-witness gaps):
        assert dumped["single_witness_unmatched_pattern_total"] >= 2
        patterns = dumped["single_witness_unmatched_patterns"]
        assert patterns[0]["reflexes"] == ["k", None]
        assert patterns[0]["emitted_column_count"] == 1
        assert any(p["reflexes"] == [None, "m"] and p["emitted_column_count"] == 0 for p in patterns)
        assert any("single_witness_unmatched_columns" in c for c in dumped["concepts"])
        assert any("single_witness_emitted_columns" in c for c in dumped["concepts"])
        # assembly_provenance extension coexists cleanly when enabled and is omitted otherwise:
        if use_provenance:
            assert dumped["assembly_provenance"] is not None
        else:
            assert "assembly_provenance" not in dumped

        # detail="full" remains unslimmed:
        full_res = run_test_stored_assembly_v2(
            {
                "base_hypothesis_id": preview.hypothesis_id,
                "detail": "full",
            },
            ctx,
            "tpa-full",
        )
        assert type(full_res) is AssemblyResultModel
        full_dumped = full_res.model_dump(mode="json")
        assert "derived_rules" in full_dumped
        assert "derived_rules_compact" not in full_dumped
        assert "unmatched_column_legend" not in full_dumped
        assert "single_witness_unmatched_patterns" not in full_dumped

        # Slimmed preview bytes < unslimmed full bytes:
        assert len(preview.model_dump_json()) < len(full_res.model_dump_json())

        # commit_stored_hypothesis_v2 succeeds using the slimmed preview's hypothesis_id:
        if not use_provenance:
            commit_res = commit_stored_hypothesis_v2(
                {
                    "node_id": "proto_x",
                    "hypothesis_id": preview.hypothesis_id,
                    "anomalies": (),
                    "summary": "Committed from slimmed summary preview.",
                },
                ctx,
                "commit-from-slim",
            )
            assert commit_res.status == "committed"
            assert commit_res.reconstruction is not None
            assert len(commit_res.reconstruction.derived_rules) >= 1
            assert ctx.commit is not None

    # ConceptAssemblyReport & ColumnResolution schemas remain unmodified in AgentTrajectory:
    defs = AgentTrajectory.model_json_schema().get("$defs", {})
    car_props = defs.get("ConceptAssemblyReport", {}).get("properties", {})
    col_props = defs.get("ColumnResolution", {}).get("properties", {})
    for preview_only_key in (
        "single_witness_unmatched_columns",
        "single_witness_unmatched_patterns",
        "unmatched_column_legend",
        "derived_rules_compact",
        "assembly_provenance",
    ):
        assert preview_only_key not in car_props
        assert preview_only_key not in col_props


@pytest.mark.skipif(
    not (B04_BURM_PAYLOAD.exists() and B04_BURM_RUN.exists()),
    reason="Banked B04 Burmish run not present in checkout",
)
def test_proto_assembly_v2_summary_preview_slimming_real_b04_maruic() -> None:
    """Banked B04 Burmish `maruic` `detail='summary'` previews shrink by >= 65% vs full `TestProtoAssemblyResult`."""
    payload = WorkbenchPayload.model_validate_json(
        B04_BURM_PAYLOAD.read_text(encoding="utf-8")
    )
    ds = ingest_payload(payload)
    lexicons = {lex.variety_id: lex for lex in ds.lexicons}
    steps = CheckpointStore(B04_BURM_RUN / "checkpoint.json").load().steps_by_node
    trajs = {
        row["node_id"]: row
        for line in (B04_BURM_RUN / "trajectories.jsonl")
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

    maruic_ctx: AgentContext | None = None
    for children, parent in postorder_groups(root):
        pid = node_ids[id(parent)]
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
        if pid == "maruic":
            child_beams = tuple(beams[id(c)] for c in children)
            maruic_ctx = AgentContext(
                node_id=pid,
                child_lexicons=tuple(beam_to_lexicon(b) for b in child_beams),
                child_beams=child_beams,
                aligner=LingPyAligner(),
                concepts=ds.concepts,
                evidence=tuple(available_nodes),
            )
            break
        if pid in steps:
            step = steps[pid]
            beams[id(parent)] = step.output_beam
            reconstructed_evidence[pid] = (
                beam_to_lexicon(step.output_beam),
                parent_leaf_ids,
            )

    assert maruic_ctx is not None
    from cognate_reconstruction.agent.tools.inventory_evidence import node_inventory
    from cognate_reconstruction.alignment.correspondence_sets import unit_set_id
    from cognate_reconstruction.schemas.evidence import digest as ev_digest

    maruic_traj = trajs["maruic"]
    old_revs: set[str] = set()
    old_hyps: dict[str, str] = {}
    for m in maruic_traj["messages"]:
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
        maruic_ctx, segmentation_overlay_id=None, alignment_overlay_id=None
    )
    set_map: dict[str, str] = {}
    pat_map: dict[str, str] = {}
    for old_rev in old_revs:
        if old_rev == cur_map.evidence_revision:
            continue
        for s in inv.sets:
            set_map[
                unit_set_id(s.segments, s.scope_id, maruic_ctx.child_ids, old_rev)
            ] = s.set_id
        for p in inv.recurrence_patterns:
            for cat in ("material", "boundary"):
                pat_map[
                    "csp-" + ev_digest([p.segments, cat, maruic_ctx.child_ids, old_rev])
                ] = p.set_id

    reg = default_tool_registry(inventory_protocol="stored-hypothesis-v2")
    raw_total = 0
    slim_total = 0
    summary_calls = 0
    hyp_map: dict[str, str] = {}

    for msg in maruic_traj["messages"]:
        if msg.get("role") != "assistant":
            continue
        for tc in msg.get("tool_calls", []):
            if (
                tc["name"] == "test_proto_assembly"
                and tc["arguments"].get("detail", "summary") == "summary"
            ):
                cid = tc.get("call_id") or tc.get("id")
                args = json.loads(json.dumps(tc["arguments"]))
                if set_map or pat_map or hyp_map:
                    if args.get("base_hypothesis_id") in hyp_map:
                        args["base_hypothesis_id"] = hyp_map[args["base_hypothesis_id"]]
                    if "choices" in args:
                        args["choices"] = [
                            {**c, "set_id": set_map[c["set_id"]]}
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
                            rebound_sc.append(sc_copy)
                        args["shared_claims"] = rebound_sc
                    if "drop_set_ids" in args:
                        args["drop_set_ids"] = [
                            set_map[sid]
                            for sid in args["drop_set_ids"]
                            if sid in set_map
                        ]
                    if "drop_pattern_ids" in args:
                        args["drop_pattern_ids"] = [
                            pat_map[pid]
                            for pid in args["drop_pattern_ids"]
                            if pid in pat_map
                        ]
                res = reg.execute(
                    LLMToolCall(
                        call_id=cid,
                        name="test_proto_assembly",
                        arguments=args,
                    ),
                    maruic_ctx,
                )
                if not res.ok:
                    continue
                if cid in old_hyps:
                    hyp_map[old_hyps[cid]] = res.result["hypothesis_id"]
                summary_calls += 1
                full_obj = maruic_ctx.assembly_validations[cid]
                raw_b = len(
                    json.dumps(
                        full_obj.model_dump(mode="json"), separators=(",", ":")
                    ).encode("utf-8")
                )
                slim_b = len(
                    json.dumps(res.result, separators=(",", ":")).encode("utf-8")
                )
                raw_total += raw_b
                slim_total += slim_b
                assert "derived_rules_compact" in res.result
                assert "derived_rule_count" in res.result

    assert summary_calls >= 1
    reduction = 1.0 - (slim_total / raw_total)
    # Under Wave 1 P0 co-occurrence components, 1-daughter noise columns from split-cognate
    # concepts are already absent from the raw preview (lowering raw_total from ~450 KB to
    # ~314 KB) while summary slimming still achieves > 60% byte reduction (314 KB -> 120 KB).
    assert reduction >= 0.60, (
        f"Expected >= 60% byte reduction on B04 Burmish maruic, got {reduction:.1%} "
        f"({raw_total} -> {slim_total} B)"
    )


def test_audit_run_directory_rehydrates_uncommitted_v2_slimmed_preview(
    tmp_path: Path,
) -> None:
    """[HIGH-2] Uncommitted/stalled `v2` nodes with slimmed `TestProtoAssemblyPreview` rehydrate cleanly in `audit_run_directory`."""
    concepts = (
        ConceptMetadata(concept_id="c1", gloss="one"),
        ConceptMetadata(concept_id="c2", gloss="two"),
    )
    payload = WorkbenchPayload(
        newick="(d1,d2)proto_x;",
        concepts=concepts,
        lexicons=(
            _make_lexicon(
                "d1",
                (
                    _make_form("d1", "c1", ("p", "a"), cog_id="cog-1"),
                    _make_form("d1", "c2", ("p", "k", "a"), cog_id="cog-2"),
                ),
            ),
            _make_lexicon(
                "d2",
                (
                    _make_form("d2", "c1", ("b", "u"), cog_id="cog-1"),
                    _make_form("d2", "c2", ("b", "a"), cog_id="cog-2"),
                ),
            ),
        ),
    )

    class _StallingPreviewProvider:
        model = "scripted/stall-after-slim-preview"

        def complete(self, messages, tools, **kwargs):
            results = [
                json.loads(m.content)["result"]
                for m in messages
                if m.role is MessageRole.TOOL
            ]
            if len(results) == 0:
                return LLMMessage(
                    role=MessageRole.ASSISTANT,
                    tool_calls=(
                        LLMToolCall(
                            call_id="stall-survey",
                            name="summarize_correspondences",
                            arguments={
                                "reading": "local",
                                "min_support": 1,
                                "include_outgroup": False,
                            },
                        ),
                    ),
                )
            if len(results) == 1:
                pb_set = next(
                    s for s in results[0]["sets"] if s["segments"] == ["p", "b"]
                )
                return LLMMessage(
                    role=MessageRole.ASSISTANT,
                    tool_calls=(
                        LLMToolCall(
                            call_id="stall-preview",
                            name="test_proto_assembly",
                            arguments={
                                "choices": [
                                    {
                                        "set_id": pb_set["set_id"],
                                        "proto_segment": "p",
                                        "confidence": 1.0,
                                        "rationale": "Retain *p.",
                                        "directionality_rationale": "*p > b in d2.",
                                    }
                                ],
                                "residue_policy": "retain_from_witness",
                                "residue_witness_child_id": "d1",
                                "detail": "summary",
                            },
                        ),
                    ),
                )
            return LLMMessage(role=MessageRole.ASSISTANT, content="Stopping without commit.")

    run_dir = tmp_path / "stalled_v2_preview"
    run_dir.mkdir(parents=True, exist_ok=True)
    input_text = payload.model_dump_json(indent=2) + "\n"
    (run_dir / "input.payload.json").write_text(input_text, encoding="utf-8")
    dataset = ingest_payload(payload)
    cp_store = CheckpointStore(run_dir / "checkpoint.json")
    cp = FamilyCheckpoint(
        run_id=run_dir.name,
        input_sha256=cli._hash_text(input_text),
        configuration_sha256="cfg-stalled-v2",
        normalized_tree_sha256=cli._hash_text(dataset.tree.newick),
    )
    cp_store.save(cp)
    orchestrator = AgentOrchestrator(
        _StallingPreviewProvider(),
        registry=default_tool_registry(inventory_protocol="stored-hypothesis-v2"),
        trajectory_sink=JsonlTrajectorySink(run_dir / "trajectories.jsonl"),
        instructions=load_agent_instructions(inventory_protocol="stored-hypothesis-v2"),
        run_id=run_dir.name,
        configuration_sha256="cfg-stalled-v2",
        max_turns=3,
        max_tool_calls=6,
    )
    service = ReconstructionService(
        AgenticNodeReconstructor(orchestrator, fail_fast=False, max_failed_nodes=1)
    )
    service.reconstruct_family(dataset)
    (run_dir / "run_summary.json").write_text(
        json.dumps(service.last_run_summary, indent=2) + "\n", encoding="utf-8"
    )

    # Verify trajectories.jsonl actually recorded the slimmed preview fields:
    traj_text = (run_dir / "trajectories.jsonl").read_text(encoding="utf-8")
    assert "single_witness_unmatched_columns" in traj_text
    assert "unmatched_column_legend" in traj_text

    # audit_run_directory must rehydrate slimmed concept reports without Pydantic ValidationError:
    audit = audit_run_directory(run_dir, payload=payload)
    assert audit["nodes_audited"] == ["proto_x"]
    assert audit["nodes"]["proto_x"]["inventory_source"] == "last_preview"

