"""Stage 1 end-to-end regression suite combining Wave 1 + Wave 2 mechanisms ($0, offline).

Exercises in integrated multi-node / CLI / replay / critic flows:
1. Wave 1 + Wave 2 combined pipeline:
   - P0 multi-component / split-cognate partitioning
   - P1 BeamPolicy (`normalize_column_outcomes`, `soft_unequal_alternatives`, `expand_single_unit_residue_ties`)
   - P2-Slim conditioned sound laws with `--phoneme-class-mode model` (`$CLASS_ID`),
     Turn-1 `phoneme_class_mode` visibility, and reviewer re-desugaring
   - P3 `cladistic_tie`, semantic `pspan-*` `span_dispositions`, commitment precedence
     over spans (`sliced_peripheral_spans`)
   - `base_hypothesis_id` incremental patching (including `restorations` & `drop_restoration_keys`)
   - `realign` + `segment_morphemes` overlays across a multi-level tree + `--resume`
   - `critic` (`audit_run_directory`) + `counterfactual_assembly_replay`
2. Edge-case invariants:
   - NFD -> NFC normalization on `LexicalForm.segments`
   - `"null"` / `"Ø"` live `proto_segment` normalization -> `None` and rejection of `""`, `"+"`, `"-"`
   - `"-"` morphological boundaries surviving aligner, structural boundary assembly,
     and `evaluation/metrics.py` / `evaluation/forward.py` without GAP collision
   - `d >= 8` polytomy best-first top-M enumeration (no `MAX_UNIT_TUPLES` crash,
     deterministic `retained_tuple_mass` & bounded assembly)
"""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from cognate_reconstruction import cli
from cognate_reconstruction.agent.context import AgentContext
from cognate_reconstruction.agent.instructions import load_agent_instructions
from cognate_reconstruction.agent.orchestrator import AgentOrchestrator
from cognate_reconstruction.agent.providers.litellm_provider import LiteLLMProvider
from cognate_reconstruction.agent.reconstructor import AgenticNodeReconstructor
from cognate_reconstruction.agent.schemas import (
    LLMMessage,
    LLMToolCall,
    MessageRole,
)
from cognate_reconstruction.agent.service import ReconstructionService
from cognate_reconstruction.agent.tools import default_tool_registry
from cognate_reconstruction.agent.tools.inventory_evidence import node_inventory
from cognate_reconstruction.agent.trajectory import (
    JsonlTrajectorySink,
    TrajectoryDatasetBuilder,
)
from cognate_reconstruction.alignment.lingpy_adapter import LingPyAligner
from cognate_reconstruction.alignment.units import evidence_map
from cognate_reconstruction.evaluation.critic import audit_run_directory
from cognate_reconstruction.evaluation.forward import (
    ForwardBranchHypothesis,
    evaluate_forward_split,
)
from cognate_reconstruction.evaluation.metrics import (
    GAP,
    align,
    compare_to_nearest,
)
from cognate_reconstruction.evaluation.run import evaluate_run
from cognate_reconstruction.ingestion import ingest_payload
from cognate_reconstruction.schemas.evidence import (
    EvidencePiece,
    FormAnalysis,
    PieceSource,
)
from cognate_reconstruction.schemas.historical import (
    GoldEvidenceKind,
    HistoricalFormBinding,
    HistoricalFormRole,
    TargetValidity,
)
from cognate_reconstruction.schemas.ingestion import WorkbenchPayload
from cognate_reconstruction.schemas.inventory import (
    CorrespondenceCommitment,
    ResiduePolicy,
)
from cognate_reconstruction.schemas.lexicon import (
    CognateMembership,
    CognateMembershipInterpretation,
    CognateMembershipProvenance,
    CognateMembershipScope,
    ConceptMetadata,
    LanguageLexicon,
    LexicalForm,
)
from cognate_reconstruction.schemas.phoneme_classes import (
    PhonemeClassDefinition,
    PhonemeClassFileSpec,
)
from cognate_reconstruction.traversal.assembler import (
    ProtoInventoryAssembler,
    build_plan,
    resolve_columns,
)
from cognate_reconstruction.traversal.assembly_provenance import (
    compute_peripheral_span_id,
    identify_peripheral_spans,
)
from cognate_reconstruction.traversal.beam import BeamPolicy, make_leaf_beam
from tools import real_family_benchmark_probe as probe_mod


def _cog_form(
    variety_id: str,
    concept_id: str,
    segments: tuple[str, ...],
    cog_id: str,
    *,
    suffix: str = "",
) -> LexicalForm:
    fid = f"{variety_id}:{concept_id}{suffix}"
    membership = CognateMembership(
        membership_id=f"mem:{fid}",
        cognate_set_id=cog_id,
        scope=CognateMembershipScope.WHOLE_FORM,
        interpretation=CognateMembershipInterpretation.ASSERTED,
        provenance=CognateMembershipProvenance(
            source_table="CognateTable",
            source_row=1,
            source_cognateset_id=cog_id,
        ),
    )
    return LexicalForm(
        form_id=fid,
        variety_id=variety_id,
        concept_id=concept_id,
        segments=segments,
        cognate_memberships=(membership,),
    )


def _piece_form(
    variety_id: str,
    concept_id: str,
    segments: tuple[str, ...],
    pieces: tuple[tuple[str, str | None, str, tuple[int, ...]], ...],
) -> LexicalForm:
    fid = f"{variety_id}:{concept_id}"
    analysis = FormAnalysis(
        claim="source",
        pieces=tuple(
            EvidencePiece(
                unit_id=uid,
                cognate_set_id=cid,
                kind=kind,
                segment_indices=idxs,
                sources=(
                    PieceSource(
                        form_id=fid,
                        membership_id=f"mem:{fid}:{uid}" if cid else None,
                        cognate_set_id=cid,
                        segment_indices=idxs,
                    ),
                ),
            )
            for uid, cid, kind, idxs in pieces
        ),
    )
    return LexicalForm(
        form_id=fid,
        variety_id=variety_id,
        concept_id=concept_id,
        segments=segments,
        analysis=analysis,
    )


def _node_from_prompt(content: str) -> dict[str, Any]:
    return json.loads(content[content.index("{") :])


def _completion_from_provider(provider: Any):
    def complete(*, model: str, messages: list[dict], tools: list[dict], tool_choice: str, **options: Any):
        converted = [
            LLMMessage(
                role=MessageRole(m["role"]),
                content=m.get("content"),
                tool_calls=tuple(
                    LLMToolCall(
                        call_id=c["id"],
                        name=c["function"]["name"],
                        arguments=json.loads(c["function"]["arguments"]),
                    )
                    for c in (m.get("tool_calls") or ())
                ),
                tool_call_id=m.get("tool_call_id"),
                name=m.get("name"),
            )
            for m in messages
        ]
        reply = provider.complete(converted, tools, tool_choice=tool_choice)
        return {
            "id": "e2e-resp",
            "model": model,
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": reply.content,
                        "tool_calls": [
                            {
                                "id": c.call_id,
                                "type": "function",
                                "function": {
                                    "name": c.name,
                                    "arguments": json.dumps(c.arguments),
                                },
                            }
                            for c in reply.tool_calls
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 250, "completion_tokens": 60, "total_tokens": 310},
        }

    return complete


# ---------------------------------------------------------------------------
# 1. Full Wave 1 + Wave 2 CLI end-to-end: P0 + P1 + P2-Slim + P3 + model
#    phoneme classes + base_hypothesis_id + realign + segment_morphemes +
#    --resume + critic + counterfactual replay
# ---------------------------------------------------------------------------


def _build_combined_payload() -> WorkbenchPayload:
    # Two-level tree: ((A, B)sub, C)root;
    # - c_front / c_back: conditioned palatalization <t:s> -> *ts / _$FRONT, *t elsewhere (P2-Slim + model phoneme classes)
    # - c_pref: peripheral prefix in A (`k a + m a`) vs simplex B (`m a`) and C (`m a`) -> P3 span_disposition + cladistic_tie
    # - c_dash: compound with `-` boundary (`p a - t a` vs `f a - t a`) -> structural `-` boundary (Branch 2b)
    # - c_nfd: NFD input (`e` + U+0301 combining acute) normalized to NFC (`é`)
    # - c_split: P0 split-cognate concept where A has two unrelated cognate sets (`cog_x`, `cog_y`)
    # - c_realign: 3-segment form realigned at `sub` via `realign`
    nfd_e_acute = unicodedata.normalize("NFD", "é")
    assert len(nfd_e_acute) == 2

    lex_a = LanguageLexicon(
        variety_id="A",
        name="A",
        forms=(
            _cog_form("A", "c_front", ("t", "i"), "cog_front"),
            _cog_form("A", "c_front2", ("t", "e"), "cog_front2"),
            _cog_form("A", "c_back", ("t", "a"), "cog_back"),
            _piece_form(
                "A",
                "c_pref",
                ("k", "a", "+", "m", "a"),
                (
                    ("cog:pref", "pref", "cognate", (0, 1)),
                    ("boundary:pref:ma:+", None, "boundary", (2,)),
                    ("cog:ma", "ma", "cognate", (3, 4)),
                ),
            ),
            _piece_form(
                "A",
                "c_dash",
                ("p", "a", "-", "t", "a"),
                (
                    ("cog:pa", "pa", "cognate", (0, 1)),
                    ("boundary:pa:ta:-", None, "boundary", (2,)),
                    ("cog:ta", "ta", "cognate", (3, 4)),
                ),
            ),
            _cog_form("A", "c_nfd", ("p", nfd_e_acute), "cog_nfd"),
            _cog_form("A", "c_split", ("l", "a"), "cog_split_1", suffix="_1"),
            _cog_form("A", "c_split", ("n", "u"), "cog_split_2", suffix="_2"),
            _cog_form("A", "c_realign", ("m", "a", "t", "a"), "cog_realign"),
        ),
    )
    lex_b = LanguageLexicon(
        variety_id="B",
        name="B",
        forms=(
            _cog_form("B", "c_front", ("s", "i"), "cog_front"),
            _cog_form("B", "c_front2", ("s", "e"), "cog_front2"),
            _cog_form("B", "c_back", ("t", "a"), "cog_back"),
            _piece_form(
                "B",
                "c_pref",
                ("m", "a"),
                (("cog:ma", "ma", "cognate", (0, 1)),),
            ),
            _piece_form(
                "B",
                "c_dash",
                ("f", "a", "-", "t", "a"),
                (
                    ("cog:pa", "pa", "cognate", (0, 1)),
                    ("boundary:pa:ta:-", None, "boundary", (2,)),
                    ("cog:ta", "ta", "cognate", (3, 4)),
                ),
            ),
            _cog_form("B", "c_nfd", ("f", "é"), "cog_nfd"),
            _cog_form("B", "c_split", ("l", "a"), "cog_split_1"),
            _cog_form("B", "c_realign", ("t", "a"), "cog_realign"),
        ),
    )
    lex_c = LanguageLexicon(
        variety_id="C",
        name="C",
        forms=(
            _cog_form("C", "c_front", ("t", "i"), "cog_front"),
            _cog_form("C", "c_front2", ("t", "e"), "cog_front2"),
            _cog_form("C", "c_back", ("t", "a"), "cog_back"),
            _piece_form(
                "C",
                "c_pref",
                ("m", "a"),
                (("cog:ma", "ma", "cognate", (0, 1)),),
            ),
            _piece_form(
                "C",
                "c_dash",
                ("p", "a", "-", "t", "a"),
                (
                    ("cog:pa", "pa", "cognate", (0, 1)),
                    ("boundary:pa:ta:-", None, "boundary", (2,)),
                    ("cog:ta", "ta", "cognate", (3, 4)),
                ),
            ),
            _cog_form("C", "c_nfd", ("p", "é"), "cog_nfd"),
            _cog_form("C", "c_split", ("l", "a"), "cog_split_1"),
            _cog_form("C", "c_realign", ("t", "a"), "cog_realign"),
        ),
    )
    concepts = tuple(
        ConceptMetadata(concept_id=cid, gloss=cid)
        for cid in (
            "c_front",
            "c_front2",
            "c_back",
            "c_pref",
            "c_dash",
            "c_nfd",
            "c_split",
            "c_realign",
        )
    )
    target_binding = HistoricalFormBinding(
        node_id="root",
        source_variety_id="gold:root",
        role=HistoricalFormRole.TARGET,
        gold_evidence_kind=GoldEvidenceKind.RECONSTRUCTED,
        target_validity=TargetValidity.VALIDATED,
        forms=(
            LexicalForm(form_id="g:front", variety_id="root", concept_id="c_front", segments=("ts", "i")),
            LexicalForm(form_id="g:front2", variety_id="root", concept_id="c_front2", segments=("ts", "e")),
            LexicalForm(form_id="g:back", variety_id="root", concept_id="c_back", segments=("t", "a")),
            LexicalForm(form_id="g:pref", variety_id="root", concept_id="c_pref", segments=("m", "a")),
            LexicalForm(form_id="g:dash", variety_id="root", concept_id="c_dash", segments=("p", "a", "-", "t", "a")),
            LexicalForm(form_id="g:nfd", variety_id="root", concept_id="c_nfd", segments=("p", "é")),
            LexicalForm(form_id="g:split", variety_id="root", concept_id="c_split", segments=("l", "a")),
            LexicalForm(form_id="g:realign", variety_id="root", concept_id="c_realign", segments=("t", "a")),
        ),
    )
    return WorkbenchPayload(
        newick="((A,B)sub,C)root;",
        concepts=concepts,
        lexicons=(lex_a, lex_b, lex_c),
        historical_form_bindings=(target_binding,),
    )


class _CombinedStage1Provider:
    """Drives Wave 1 + Wave 2 tools cleanly at `sub` and `root`."""

    model = "scripted/stage1-e2e"

    def __init__(self) -> None:
        self.turn1_payloads: dict[str, dict[str, Any]] = {}
        self.seen_nodes: list[str] = []

    def complete(self, messages: list[LLMMessage], tools: Any, **kwargs: Any) -> LLMMessage:
        prompt_payload = _node_from_prompt(messages[1].content or "")
        node = prompt_payload["node_id"]
        if node not in self.turn1_payloads:
            self.turn1_payloads[node] = prompt_payload
            self.seen_nodes.append(node)

        tool_results = [
            (m.name, json.loads(m.content or "{}"))
            for m in messages
            if m.role is MessageRole.TOOL
        ]
        for tname, outcome in tool_results:
            assert outcome.get("ok"), f"Tool {tname} failed at {node}: {outcome}"

        if node == "sub":
            return self._step_sub(tool_results)
        return self._step_root(tool_results)

    def _step_sub(self, tool_results: list[tuple[str | None, dict[str, Any]]]) -> LLMMessage:
        step_idx = len(tool_results)
        if step_idx == 0:
            # 1. Inspect forms on c_nfd to verify NFC normalization and locate A:c_nfd form_id
            return LLMMessage(
                role=MessageRole.ASSISTANT,
                tool_calls=(
                    LLMToolCall(
                        call_id="sub-search",
                        name="search_forms",
                        arguments={"concept_ids": ["c_nfd", "c_split", "c_realign"], "limit": 20},
                    ),
                ),
            )
        if step_idx == 1:
            # 2. Apply a boundary-only `segment_morphemes` overlay on A:c_nfd (`p é` -> `p + é` would split
            #    only if needed; instead segment a dedicated 2-syllable form or mark boundary on A:c_back?
            #    Here we segment `A:c_realign` with `m a` + `t a` and keep `realign` on `c_realign` using
            #    the post-segmentation whole-form? Even cleaner: apply `segment_morphemes` on A:c_nfd's
            #    unsegmented form? No, let's segment `A:c_split` (`n u` -> `n + u`) so `c_realign` stays
            #    whole-unit for `realign`!)
            hits = tool_results[0][1]["result"]["hits"]
            a_split_alt = next(
                h["form"]
                for h in hits
                if h["form"]["variety_id"] == "A"
                and h["form"]["concept_id"] == "c_split"
                and h["form"]["segments"] == ["n", "u"]
            )
            return LLMMessage(
                role=MessageRole.ASSISTANT,
                tool_calls=(
                    LLMToolCall(
                        call_id="sub-seg",
                        name="segment_morphemes",
                        arguments={
                            "segmentations": [
                                {
                                    "form_id": a_split_alt["form_id"],
                                    "segments": ["n", "+", "u"],
                                }
                            ],
                            "rationale": "mark morpheme boundary on split-cognate alternative in A",
                        },
                    ),
                ),
            )
        if step_idx == 2:
            # 3. Apply a `realign` override on c_realign's stem unit under the segmentation overlay
            seg_ov = tool_results[1][1]["result"]["segmentation_overlay_id"]
            return LLMMessage(
                role=MessageRole.ASSISTANT,
                tool_calls=(
                    LLMToolCall(
                        call_id="sub-realign",
                        name="realign",
                        arguments={
                            "segmentation_overlay_id": seg_ov,
                            "overrides": [
                                {
                                    "concept_id": "c_realign",
                                    "unit_id": "cog:cog_realign",
                                    "rows": [
                                        ["m", "a", "t", "a"],
                                        [None, None, "t", "a"],
                                    ],
                                    "rationale": "align stem t a across A and B",
                                }
                            ],
                            "rationale": "align prefix against gap",
                        },
                    ),
                ),
            )
        if step_idx == 3:
            # 4. Survey local sets under both overlays
            seg_ov = tool_results[1][1]["result"]["segmentation_overlay_id"]
            aln_ov = tool_results[2][1]["result"]["alignment_overlay_id"]
            return LLMMessage(
                role=MessageRole.ASSISTANT,
                tool_calls=(
                    LLMToolCall(
                        call_id="sub-survey",
                        name="summarize_correspondences",
                        arguments={
                            "reading": "local",
                            "min_support": 1,
                            "limit": 50,
                            "segmentation_overlay_id": seg_ov,
                            "alignment_overlay_id": aln_ov,
                        },
                    ),
                ),
            )
        if step_idx == 4:
            # 5. Initial preview using model phoneme class $FRONT, conditioned <t:s> -> *ts / _$FRONT,
            #    "null"/"Ø" normalization for dropped prefix segments, and a temporary restoration
            seg_ov = tool_results[1][1]["result"]["segmentation_overlay_id"]
            aln_ov = tool_results[2][1]["result"]["alignment_overlay_id"]
            sets = tool_results[3][1]["result"]["sets"]
            # Verify boundary-only sets ('-', '-') and ('+', None) are excluded in units-v2
            assert not any(
                all(seg in (None, "+", "-") for seg in item["segments"])
                for item in sets
            )
            choices = []
            for item in sets:
                segs = tuple(item["segments"])
                if segs == ("t", "s"):
                    choices.append(
                        {
                            "set_id": item["set_id"],
                            "proto_segment": "ts",
                            "conditioning": "_$FRONT",
                            "confidence": 0.95,
                            "rationale": "palatal affricate before front vowels",
                            "directionality_rationale": "lenition in B before front vowels",
                        }
                    )
                    choices.append(
                        {
                            "set_id": item["set_id"],
                            "proto_segment": "t",
                            "confidence": 0.85,
                            "rationale": "elsewhere alveolar stop",
                            "directionality_rationale": "unconditioned retention",
                        }
                    )
                elif segs == ("p", "f"):
                    choices.append(
                        {
                            "set_id": item["set_id"],
                            "proto_segment": "p",
                            "confidence": 0.9,
                            "rationale": "spirantization p > f in B",
                            "directionality_rationale": "outgroup C attests p",
                        }
                    )
                elif item["scope_id"] == "cog:pref" or segs in (("m", None), ("a", None)):
                    # Exercise live "null" and "Ø" proto_segment normalization -> None
                    null_spelling = "Ø" if segs[0] == "m" else "null"
                    choices.append(
                        {
                            "set_id": item["set_id"],
                            "proto_segment": null_spelling,
                            "confidence": 0.9,
                            "rationale": "innovative prefix absent in B and outgroup C",
                            "directionality_rationale": "absent in outgroup C",
                        }
                    )
                else:
                    non_null = [s for s in segs if s is not None]
                    is_unanimous = len(non_null) == len(segs) and len(set(non_null)) == 1
                    choices.append(
                        {
                            "set_id": item["set_id"],
                            "proto_segment": non_null[0],
                            "confidence": 1.0 if is_unanimous else 0.95,
                            "rationale": "retained segment",
                            "directionality_rationale": "unanimous retention",
                        }
                    )
            return LLMMessage(
                role=MessageRole.ASSISTANT,
                tool_calls=(
                    LLMToolCall(
                        call_id="sub-preview-1",
                        name="test_proto_assembly",
                        arguments={
                            "segmentation_overlay_id": seg_ov,
                            "alignment_overlay_id": aln_ov,
                            "phoneme_classes": [
                                {
                                    "class_id": "FRONT",
                                    "members": ["i", "e"],
                                    "description": "front vowels conditioning palatalization",
                                }
                            ],
                            "choices": choices,
                            "restorations": [
                                {
                                    "concept_id": "c_back",
                                    "unit_id": "cog:cog_back",
                                    "before_column_index": 0,
                                    "proto_segment": "t",
                                    "restored_from_node_ids": ["C"],
                                    "directionality_rationale": "temporary restoration to be dropped via patch",
                                }
                            ],
                            "residue_policy": "retain_from_witness",
                            "residue_witness_child_id": "B",
                        },
                    ),
                ),
            )
        if step_idx == 5:
            # 6. Incremental `base_hypothesis_id` patch dropping the temporary restoration via `drop_restoration_keys`
            #    and adding a semantic `pspan-*` disposition on `c_pref` (exercising Branch 3 precedence/drop)
            prev = tool_results[4][1]["result"]
            h1 = prev["hypothesis_id"]
            pspan_id = compute_peripheral_span_id(
                "c_pref", "prefix", "A", ("k", "a"), ("cog:pref", "cog:pref")
            )
            return LLMMessage(
                role=MessageRole.ASSISTANT,
                tool_calls=(
                    LLMToolCall(
                        call_id="sub-preview-2",
                        name="test_proto_assembly",
                        arguments={
                            "base_hypothesis_id": h1,
                            "drop_restoration_keys": ["c_back:0"],
                            "span_dispositions": [
                                {
                                    "concept_id": "c_pref",
                                    "peripheral_span_id": pspan_id,
                                    "action": "drop",
                                    "rationale": "drop innovative prefix in A",
                                }
                            ],
                        },
                    ),
                ),
            )
        # 7. Commit the patched hypothesis handle
        h2 = tool_results[5][1]["result"]["hypothesis_id"]
        return LLMMessage(
            role=MessageRole.ASSISTANT,
            tool_calls=(
                LLMToolCall(
                    call_id="sub-commit",
                    name="commit_reconstruction",
                    arguments={
                        "node_id": "sub",
                        "hypothesis_id": h2,
                        "anomalies": [],
                        "summary": "Committed sub with model phoneme class, overlays, and patched restoration.",
                    },
                ),
            ),
        )

    def _step_root(self, tool_results: list[tuple[str | None, dict[str, Any]]]) -> LLMMessage:
        step_idx = len(tool_results)
        if step_idx == 0:
            return LLMMessage(
                role=MessageRole.ASSISTANT,
                tool_calls=(
                    LLMToolCall(
                        call_id="root-survey",
                        name="summarize_correspondences",
                        arguments={"reading": "local", "min_support": 1, "limit": 50},
                    ),
                ),
            )
        if step_idx == 1:
            sets = tool_results[0][1]["result"]["sets"]
            choices = []
            for item in sets:
                segs = tuple(item["segments"])
                if segs == ("ts", "t"):
                    proto = "ts"
                    conf = 0.95
                else:
                    proto = next(s for s in segs if s is not None)
                    conf = 1.0 if all(s == proto for s in segs) else 0.95
                choices.append(
                    {
                        "set_id": item["set_id"],
                        "proto_segment": proto,
                        "confidence": conf,
                        "rationale": "root correspondence",
                        "directionality_rationale": "deaffrication ts > t in C",
                    }
                )
            return LLMMessage(
                role=MessageRole.ASSISTANT,
                tool_calls=(
                    LLMToolCall(
                        call_id="root-preview",
                        name="test_proto_assembly",
                        arguments={
                            "choices": choices,
                            "residue_policy": "retain_from_witness",
                            "residue_witness_child_id": "C",
                        },
                    ),
                ),
            )
        h = tool_results[1][1]["result"]["hypothesis_id"]
        return LLMMessage(
            role=MessageRole.ASSISTANT,
            tool_calls=(
                LLMToolCall(
                    call_id="root-commit",
                    name="commit_reconstruction",
                    arguments={
                        "node_id": "root",
                        "hypothesis_id": h,
                        "anomalies": [],
                        "summary": "Committed root.",
                    },
                ),
            ),
        )


def test_stage1_combined_wave1_wave2_cli_resume_critic_and_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = _build_combined_payload()
    # Verify NFD -> NFC happened automatically on LexicalForm.segments
    a_nfd = next(f for f in payload.lexicons[0].forms if f.concept_id == "c_nfd")
    assert a_nfd.segments == ("p", unicodedata.normalize("NFC", "é"))

    run_dir = tmp_path / "e2e_run"
    run_dir.mkdir()
    input_path = run_dir / "input.json"
    input_path.write_text(payload.model_dump_json(indent=2), encoding="utf-8")
    proposed_dir = run_dir / "proposed_classes"

    provider_part1 = _CombinedStage1Provider()
    real_provider = LiteLLMProvider
    monkeypatch.setattr(
        cli,
        "LiteLLMProvider",
        lambda model, **kw: real_provider(
            model, completion_fn=_completion_from_provider(provider_part1), **kw
        ),
    )

    common_argv = [
        "infer",
        "--input",
        str(input_path),
        "--model",
        "test-model",
        "--no-preflight",
        "--output",
        str(run_dir / "result.json"),
        "--trajectories",
        str(run_dir / "trajectories.jsonl"),
        "--checkpoint",
        str(run_dir / "checkpoint.json"),
        "--events",
        str(run_dir / "events.jsonl"),
        "--phoneme-class-mode",
        "model",
        "--proposed-phoneme-classes-dir",
        str(proposed_dir),
        "--peripheral-residue-policy",
        "cladistic_tie",
        "--normalize-column-outcomes",
        "--soft-unequal-alternatives",
        "--expand-single-unit-residue-ties",
        "--quiet",
    ]

    # Phase 1: run through `sub` (with segment_morphemes + realign + model classes + base_hypothesis_id + span_dispositions)
    # and stop right after `sub` to test multi-level `--resume`!
    cli.main([*common_argv, "--run-id", "stage1-e2e-run", "--stop-after-node", "sub"])
    assert provider_part1.seen_nodes == ["sub"]
    assert provider_part1.turn1_payloads["sub"].get("phoneme_class_mode") == "model"
    assert (proposed_dir / "sub_proposed_phoneme_classes.json").is_file()

    # Phase 2: `--resume` completes `root` cleanly using the checkpointed `sub` step
    # (verifying pre-overlay `input_beams` preservation on `sub`!)
    provider_part2 = _CombinedStage1Provider()
    monkeypatch.setattr(
        cli,
        "LiteLLMProvider",
        lambda model, **kw: real_provider(
            model, completion_fn=_completion_from_provider(provider_part2), **kw
        ),
    )
    cli.main([*common_argv, "--resume"])
    assert provider_part2.seen_nodes == ["root"]
    assert provider_part2.turn1_payloads["root"].get("phoneme_class_mode") == "model"

    result_data = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    trajectories = TrajectoryDatasetBuilder.read_jsonl(run_dir / "trajectories.jsonl")
    assert [t.node_id for t in trajectories] == ["sub", "root"]
    assert all(t.completed for t in trajectories)

    # Verify root reconstructions hit 8/8 exact including conditioned ts/t, `-` boundary, NFC, P0 split, realign, and P3 drop!
    eval_report = evaluate_run(payload, result_data, trajectories)
    root_eval = eval_report.targets[0].evaluation
    assert root_eval.evaluated_concepts == 8
    assert root_eval.top_exact_matches == 8, [
        (c.concept_id, c.top_candidate_segments, c.target_segment_alternatives)
        for c in root_eval.concepts
        if not c.top_exact_match
    ]

    # Verify `critic` audits the completed multi-level run cleanly with 0 false-positive defects
    audit = audit_run_directory(run_dir, payload=payload)
    assert set(audit["nodes_audited"]) == {"sub", "root"}
    assert audit["defect_counts_by_category"]["identity_confidence_length_bias"] == 0

    # Verify `counterfactual_assembly_replay` faithfully replays `sub`'s overlays (`segment_morphemes` + `realign`)
    # and semantic `pspan-*` `span_dispositions`, reproducing the exact live B09-regime beams with zero drift!
    replay = probe_mod.counterfactual_assembly_replay(run_dir, payload)
    assert replay["node_deltas"]["sub"]["live_beam_matches_b09_cladistic_tie_replay"] is True
    assert replay["node_deltas"]["root"]["live_beam_matches_b09_cladistic_tie_replay"] is True
    b09_regime = replay["regimes"]["b09_cladistic_tie"]
    assert b09_regime["rebound_nodes"] == {}
    assert b09_regime["targets"]["root"]["top_exact_matches"] == 8


# ---------------------------------------------------------------------------
# 2. Live proto_segment guards + `-` boundary survival across metrics/forward
# ---------------------------------------------------------------------------


def test_live_proto_segment_normalization_and_dash_boundary_zero_gap_collision() -> None:
    # Live normalization of null spellings -> None
    for spelling in ("null", "None", "Ø", "∅"):
        c = CorrespondenceCommitment(
            set_id="csu-test",
            reflexes=("p", None),
            proto_segment=spelling,
            support=1,
            confidence=0.9,
        )
        assert c.proto_segment is None

    # Live rejections of blank and boundary tokens
    for bad in ("", "   ", "+", "-"):
        with pytest.raises(ValidationError):
            CorrespondenceCommitment(
                set_id="csu-test",
                reflexes=("p", "p"),
                proto_segment=bad,
                support=1,
                confidence=0.9,
            )

    # Literal `-` boundary never collides with internal alignment GAP (`\0`)
    assert GAP != "-"
    aligned = align(("p", "a", "-", "t", "a"), ("f", "a", "-", "t", "a"))
    assert ("-", "-") in list(zip(*aligned, strict=True))
    dist = compare_to_nearest(("p", "a", "-", "t", "a"), (("p", "a", "-", "t", "a"),))
    assert dist.exact is True and dist.normalized_edit_distance == 0.0

    # Forward evaluation handles `-` boundary cleanly without GAP collision
    hyp = ForwardBranchHypothesis(
        hypothesis_id="h-dash",
        parent_node_id="root",
        child_node_id="B",
        rule_sources=("p > f",),
    )
    fwd = evaluate_forward_split(
        hyp,
        split_name="dev_dash",
        concept_ids=("c_dash",),
        concept_to_etymon_id={"c_dash": "e_dash"},
        ancestor_forms={"c_dash": ("p", "a", "-", "t", "a")},
        target_daughter_forms={"c_dash": ("f", "a", "-", "t", "a")},
    )
    assert fwd["all_planned"]["exact_count"] == 1
    assert fwd["all_planned"]["mean_ned"] == 0.0


# ---------------------------------------------------------------------------
# 3. Commitment precedence over peripheral spans (`sliced_peripheral_spans`)
# ---------------------------------------------------------------------------


def test_commitment_strictly_outranks_span_disposition_and_reports_sliced_warning() -> None:
    lex_a = LanguageLexicon(
        variety_id="A",
        name="A",
        forms=(
            _piece_form(
                "A",
                "c_slice",
                ("ʔ", "i", "+", "l", "a"),
                (
                    ("cog:pref", "pref", "cognate", (0, 1)),
                    ("boundary:pref:stem:+", None, "boundary", (2,)),
                    ("cog:stem", "stem", "cognate", (3, 4)),
                ),
            ),
        ),
    )
    lex_b = LanguageLexicon(
        variety_id="B",
        name="B",
        forms=(
            _piece_form(
                "B",
                "c_slice",
                ("l", "a"),
                (("cog:stem", "stem", "cognate", (0, 1)),),
            ),
        ),
    )
    ctx = AgentContext(
        node_id="P",
        child_lexicons=(lex_a, lex_b),
        aligner=LingPyAligner(),
        report_extensions=frozenset({"assembly_provenance"}),
    )
    inv, _ = node_inventory(ctx, segmentation_overlay_id=None, alignment_overlay_id=None)
    # Commit ONLY `ʔ` inside the 2-segment peripheral prefix `ʔ i +`, while also
    # supplying a `SpanDisposition(action="drop")` covering the whole prefix span!
    by_seg = {s.segments: s for s in inv.sets}
    pspan_id = compute_peripheral_span_id(
        "c_slice", "prefix", "A", ("ʔ", "i"), ("cog:pref", "cog:pref")
    )
    reg = default_tool_registry(inventory_protocol="stored-hypothesis")
    res = reg.execute(
        LLMToolCall(
            call_id="slice-prev",
            name="test_proto_assembly",
            arguments={
                "choices": [
                    {
                        "set_id": by_seg[("ʔ", None)].set_id,
                        "proto_segment": "ʔ",
                        "confidence": 0.9,
                        "rationale": "commit initial glottal inside span",
                        "directionality_rationale": "retention claim",
                    },
                    {
                        "set_id": by_seg[("l", "l")].set_id,
                        "proto_segment": "l",
                        "confidence": 0.95,
                        "rationale": "stem lateral",
                    },
                    {
                        "set_id": by_seg[("a", "a")].set_id,
                        "proto_segment": "a",
                        "confidence": 0.95,
                        "rationale": "stem vowel",
                    },
                ],
                "span_dispositions": [
                    {
                        "concept_id": "c_slice",
                        "peripheral_span_id": pspan_id,
                        "action": "drop",
                        "rationale": "drop remaining uncommitted prefix span",
                    }
                ],
                "residue_policy": "retain_from_witness",
                "residue_witness_child_id": "A",
            },
        ),
        ctx,
    )
    assert res.ok, res.error
    # Commitment `*ʔ` strictly outranks `SpanDisposition(drop)`, while uncommitted `i` and `+`
    # inside the dropped prefix span are dropped, and `sliced_peripheral_spans` surfaces the warning!
    concept = res.result["concepts"][0]
    assert concept["assembled_segments"] == ["ʔ", "l", "a"]
    sliced = res.result["assembly_provenance"].get("sliced_peripheral_spans") or []
    assert any(item["peripheral_span_id"] == pspan_id for item in sliced)


# ---------------------------------------------------------------------------
# 4. High-degree polytomy (d >= 8): best-first top-M enumeration & bounded assembly
# ---------------------------------------------------------------------------


def test_polytomy_d8_best_first_enumeration_and_bounded_assembly() -> None:
    # 8 daughters, each with 3 beam variants on a shared cognate unit -> 3^8 = 6,561 raw tuples!
    # With `max_tuples=32`, best-first enumeration bounds cleanly without crashing and
    # deterministic `ProtoInventoryAssembler` assembles with `retained_tuple_mass` recorded.
    daughters = tuple(f"D{i}" for i in range(8))
    lexicons = tuple(
        LanguageLexicon(
            variety_id=d,
            name=d,
            forms=tuple(
                LexicalForm(
                    form_id=f"{d}:w:{rank}",
                    variety_id=d,
                    concept_id="w",
                    segments=(seg, "a"),
                    beam_rank=rank,
                    prior_probability=prob,
                    analysis=FormAnalysis(
                        claim="approved_assembly",
                        pieces=(
                            EvidencePiece(
                                unit_id="cog:w",
                                cognate_set_id="w",
                                kind="cognate",
                                segment_indices=(0, 1),
                                sources=(
                                    PieceSource(
                                        form_id=f"{d}:w:{rank}",
                                        cognate_set_id="w",
                                        segment_indices=(0, 1),
                                    ),
                                ),
                            ),
                        ),
                    ),
                )
                for rank, (seg, prob) in enumerate(
                    (("p", 0.7), ("b", 0.2), ("f", 0.1)), start=1
                )
            ),
        )
        for d in daughters
    )

    reading, work = evidence_map(lexicons, LingPyAligner(), max_tuples=32)
    assert work.candidate_tuples == len(reading.alignments) == 32
    assert work.truncated_tuple_concepts == ("w",)
    assert 0.0 < work.retained_tuple_mass < 1.0
    # Top-1 tuple must be the highest-probability all-'p' tuple (`0.7^8` mass)!
    top_segs = [
        tuple(tok for tok in m.aligned_segments if tok is not None)
        for m in reading.alignments[0].members
    ]
    assert top_segs == [("p", "a")] * 8

    # Bounded ProtoInventoryAssembler handles the same d=8 polytomy cleanly without crashing
    import math
    from cognate_reconstruction.schemas.beam import (
        ConceptCandidateDistribution,
        NodeBeamState,
        ReconstructionCandidate,
    )
    from cognate_reconstruction.schemas.inventory import (
        CommitProtoInventoryArgs,
        CommittedProtoInventory,
        derive_set_id,
    )

    beams = tuple(
        NodeBeamState(
            node_id=d,
            source_child_ids=(f"{d}_l1", f"{d}_l2"),
            beam_width=3,
            distributions=(
                ConceptCandidateDistribution(
                    concept_id="w",
                    candidates=tuple(
                        ReconstructionCandidate(
                            candidate_id=f"{d}:w:{rank}",
                            segments=(seg, "a"),
                            probability=prob,
                            log_score=math.log(prob),
                            derivations=(),
                            analysis=FormAnalysis(
                                claim="approved_assembly",
                                pieces=(
                                    EvidencePiece(
                                        unit_id="cog:w",
                                        cognate_set_id="w",
                                        kind="cognate",
                                        segment_indices=(0, 1),
                                        sources=(
                                            PieceSource(
                                                form_id=f"{d}:w:{rank}",
                                                cognate_set_id="w",
                                                segment_indices=(0, 1),
                                            ),
                                        ),
                                    ),
                                ),
                            ),
                        )
                        for rank, (seg, prob) in enumerate(
                            (("p", 0.7), ("b", 0.2), ("f", 0.1)), start=1
                        )
                    ),
                ),
            ),
        )
        for d in daughters
    )
    inv_d8 = CommittedProtoInventory(
        request=CommitProtoInventoryArgs(
            node_id="PROTO_8",
            child_node_ids=daughters,
            commitments=(
                CorrespondenceCommitment(
                    set_id=derive_set_id(
                        ("p",) * 8,
                        daughters,
                        segmentation_overlay_id=None,
                        alignment_overlay_id=None,
                    ),
                    reflexes=("p",) * 8,
                    proto_segment="p",
                    support=1,
                    confidence=0.95,
                    rationale="polytomy labial retention",
                ),
                CorrespondenceCommitment(
                    set_id=derive_set_id(
                        ("a",) * 8,
                        daughters,
                        segmentation_overlay_id=None,
                        alignment_overlay_id=None,
                    ),
                    reflexes=("a",) * 8,
                    proto_segment="a",
                    support=1,
                    confidence=0.95,
                    rationale="polytomy vowel retention",
                ),
            ),
            residue_policy=ResiduePolicy.RETAIN_FROM_WITNESS,
            residue_witness_child_id="D0",
            summary="d=8 polytomy bounded assembly",
        )
    )
    asm = ProtoInventoryAssembler(
        beam_width=5,
        aligner=LingPyAligner(),
        beam_policy=BeamPolicy(
            normalize_column_outcomes=True,
            soft_unequal_alternatives=True,
        ),
    )
    step = asm.reconstruct("PROTO_8", beams, inventory=inv_d8)
    assert step.output_beam.distributions[0].candidates[0].segments == ("p", "a")
    assert asm.last_truncated_tuple_concepts == ("w",)
    assert 0.0 < asm.last_retained_tuple_mass["w"] < 1.0
