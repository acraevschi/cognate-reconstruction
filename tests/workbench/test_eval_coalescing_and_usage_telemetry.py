"""Comprehensive unit tests for Items 7a, 7b, and 9b:
- 7a: Balanced series-rule guidance & valid DSL syntax in family_workspace_prompt.md
- 7b: Post-Hungarian residual-absorption series coalescing, coalesced metrics,
      polytomy chain remapping, and borrowing timestamp fallback
- 9b: SessionUsageTotals, checkpoint persistence, cumulative cost/time cap enforcement
      across resume, request-journal reconciliation, hierarchical aggregation,
      and CLI run_summary.json telemetry emission.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

from pydantic import ValidationError
import pytest

from cognate_reconstruction import cli
from cognate_reconstruction.agent.family_orchestrator import (
    FamilySessionOrchestrator,
)
from cognate_reconstruction.agent.hierarchical_orchestrator import (
    HierarchicalFamilyOrchestrator,
)
from cognate_reconstruction.agent.instructions import load_family_workspace_instructions
from cognate_reconstruction.agent.orchestrator import RunBudgetExceeded
from cognate_reconstruction.agent.providers.litellm_provider import LiteLLMProvider
from cognate_reconstruction.agent.request_journal import (
    USAGE_RECORDED_EVENT,
    JsonlRequestJournal,
    read_request_journal,
)
from cognate_reconstruction.agent.schemas import (
    LLMMessage,
    LLMToolCall,
    MessageRole,
    ProviderResponse,
    ProviderResponseMetadata,
    ProviderUsage,
    SessionUsageTotals,
)
from cognate_reconstruction.evaluation.synthphylo_eval import (
    InferredBorrowing,
    SynthPhyloRunSubmission,
    evaluate_synthphylo_reconstruction,
)
from cognate_reconstruction.evaluation.synthphylo_rules import (
    InferredBranchRule,
    RuleFormChange,
    evaluate_branch_rules_axis,
)
from cognate_reconstruction.ingestion.synthphylo import (
    SynthPhyloBranchRule,
    SynthPhyloBranchRulesFile,
    SynthPhyloCldfTruth,
    SynthPhyloDerivationTracesFile,
    SynthPhyloEventsFile,
    SynthPhyloFormLoanTruthRow,
    SynthPhyloMorphemeSlice,
    SynthPhyloProtoForm,
    SynthPhyloProtoLexicons,
    SynthPhyloSimulationEvent,
    SynthPhyloTruthBundle,
)
from cognate_reconstruction.rules.forward_engine import ForwardRuleEngine
from cognate_reconstruction.schemas.wordlist_input import (
    InputForm,
    TaxonSpec,
    WordlistInput,
)
from cognate_reconstruction.traversal.checkpoint import (
    CHECKPOINT_SCHEMA_VERSION_V4,
    CheckpointStore,
    FamilyCheckpoint,
    WorkspaceSessionCheckpoint,
)
from cognate_reconstruction.workspace.state import FamilyWorkspace


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_proto_form(
    node_id: str,
    concept_id: str,
    tokens: tuple[str, ...],
) -> SynthPhyloProtoForm:
    return SynthPhyloProtoForm(
        form_id=f"PF_{node_id}_{concept_id}",
        node_id=node_id,
        concept_id=concept_id,
        tokens=tokens,
        morpheme_slices=(
            SynthPhyloMorphemeSlice(
                morph_id=f"M_{node_id}_{concept_id}",
                etymon_id=f"ET_{concept_id}",
                start_index=1,
                end_index=len(tokens),
                tokens=tokens,
            ),
        ),
        etymon_id=f"ET_{concept_id}",
    )


def _build_series_truth_bundle(
    *,
    rules: tuple[SynthPhyloBranchRule, ...],
    proto_forms_map: dict[str, tuple[str, ...]],
    events: tuple[SynthPhyloSimulationEvent, ...] = (),
    forms_loans: tuple[SynthPhyloFormLoanTruthRow, ...] = (),
    newick: str = "((tL01,tL02)N01,tL03)N00;",
    blind_leaf_id_map: dict[str, str] | None = None,
    blind_form_id_map: dict[str, str] | None = None,
    internal_nodes: tuple[str, ...] = ("N00", "N01"),
) -> SynthPhyloTruthBundle:
    family_id = "SERIES_COALESCE_TEST"
    leaf_map = blind_leaf_id_map or {"L01": "tL01", "L02": "tL02", "L03": "tL03"}
    proto_forms = tuple(
        _make_proto_form(nid, cid, toks)
        for nid in internal_nodes
        for cid, toks in proto_forms_map.items()
    )
    return SynthPhyloTruthBundle(
        bundle_root="/tmp/series_coalesce_test",
        truth_dir="/tmp/series_coalesce_test/truth",
        family_id=family_id,
        tree_newick=newick,
        proto_lexicons=SynthPhyloProtoLexicons(
            schema_version="synthphylo-truth-v1.1",
            family_id=family_id,
            dataset_id=family_id,
            root_node_id="N00",
            newick=newick,
            proto_forms=proto_forms,
            blind_leaf_id_map=leaf_map,
            blind_form_id_map=blind_form_id_map or {},
        ),
        branch_rules=SynthPhyloBranchRulesFile(
            schema_version="synthphylo-truth-v1.1",
            family_id=family_id,
            rules=rules,
        ),
        events=SynthPhyloEventsFile(
            schema_version="synthphylo-truth-v1.1",
            family_id=family_id,
            events=events,
        ),
        derivation_traces=SynthPhyloDerivationTracesFile(
            schema_version="synthphylo-truth-v1.1",
            family_id=family_id,
            edges=(),
        ),
        cldf_truth=SynthPhyloCldfTruth(forms_loans=forms_loans),
    )


def _make_wordlist_input(n_taxa: int = 3, dataset_id: str = "TELEM_TEST") -> WordlistInput:
    taxa = tuple(TaxonSpec(taxon_id=f"T{i:02d}") for i in range(1, n_taxa + 1))
    concepts = tuple(f"C{i}" for i in range(1, 11))
    base_words = {
        "C1": ("p", "a", "t", "a"),
        "C2": ("t", "a", "k", "a"),
        "C3": ("k", "a", "p", "a"),
        "C4": ("m", "a", "n", "a"),
        "C5": ("p", "o", "l", "a"),
        "C6": ("t", "o", "n", "a"),
        "C7": ("k", "o", "r", "a"),
        "C8": ("s", "a", "l", "a"),
        "C9": ("n", "a", "m", "a"),
        "C10": ("l", "a", "p", "a"),
    }
    forms: list[InputForm] = []
    for idx, taxon in enumerate(taxa):
        for cid in concepts:
            segs = base_words[cid]
            if idx >= n_taxa // 2 and cid in {"C1", "C5"}:
                segs = ("b", *segs[1:])
            forms.append(
                InputForm(
                    form_id=f"F_{taxon.taxon_id}_{cid}_01",
                    taxon_id=taxon.taxon_id,
                    concept_id=cid,
                    segments=segs,
                )
            )
    return WordlistInput(
        dataset_id=dataset_id,
        taxa=taxa,
        concept_ids=concepts,
        forms=tuple(forms),
    )


def _make_response(
    *,
    content: str | None = None,
    tool_calls: tuple[LLMToolCall, ...] = (),
    usage: ProviderUsage | None = None,
    finish_reason: str = "stop",
) -> ProviderResponse:
    return ProviderResponse(
        message=LLMMessage(
            role=MessageRole.ASSISTANT,
            content=content,
            tool_calls=tool_calls,
        ),
        metadata=ProviderResponseMetadata(
            provider_id="test",
            model_id="test-model",
            finish_reason=finish_reason,
            usage=usage,
        ),
    )


class _ScriptedProvider:
    """Deterministic scripted LLMProvider for unit testing telemetry & compaction."""

    def __init__(self, responses: list[ProviderResponse]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def complete(
        self,
        messages: Any,
        tools: Any,
        *,
        tool_choice: str = "auto",
        **kwargs: Any,
    ) -> ProviderResponse:
        self.calls.append(
            {
                "n_messages": len(messages),
                "tool_choice": tool_choice,
            }
        )
        if not self._responses:
            return _make_response(content="Done.")
        return self._responses.pop(0)


# ===========================================================================
# Item 7a: Series Rule Guidance in family_workspace_prompt.md
# ===========================================================================


def test_family_workspace_prompt_series_rule_guidance_and_dsl_validity() -> None:
    prompt = load_family_workspace_instructions()
    engine = ForwardRuleEngine()

    # Balanced series-rule guidance and explicit syntax prohibition must be present
    for required_snippet in (
        '"{p, t, k} > {b, d, g} / V _ V"',
        '"{b, d, g} > {p, t, k} / # _"',
        '"$VOICELESS_STOP > [+voice] / V _ V"',
        '"$STOP > {b, d, g}"',
        '"{...} > {...}"' if '"{...} > {...}"' in prompt else "`{...} > {...}`",
        '"s > ʃ / _ $FRONT_VOWEL"',
        '"h > Ø / # _"',
    ):
        assert required_snippet in prompt, f"Missing snippet: {required_snippet}"

    # All recommended DSL rules must parse cleanly in ForwardRuleEngine
    for valid_dsl in (
        "{p, t, k} > {b, d, g} / V _ V",
        "{b, d, g} > {p, t, k} / # _",
        "$VOICELESS_STOP > [+voice] / V _ V",
        "s > ʃ / _ $FRONT_VOWEL",
        "h > Ø / # _",
        "h > ∅ / _ #",
    ):
        parsed = engine.parse(valid_dsl)
        assert parsed.dsl == valid_dsl

    # Forbidden mixed syntax must be rejected by ForwardRuleEngine
    with pytest.raises(ValueError, match="paired explicit braced LHS"):
        engine.parse("$STOP > {b, d, g}")

    # Zero countdown or wrap-up pressure phrasing
    forbidden_re = re.compile(
        r"turns?\s+(?:left|remaining)|final\s+turn|last\s+turn|"
        r"running\s+out\s+of\s+turns|wrap\s+up\s+now|"
        r"commit\s+immediately\s+before\s+turn|turn\s+\d+\s+of\s+\d+",
        re.IGNORECASE,
    )
    assert not forbidden_re.search(prompt)


# ===========================================================================
# Item 7b: Post-Hungarian Residual Absorption & Coalesced Axis-2 Metrics
# ===========================================================================


def test_coalescing_rescues_3way_split_series_rule_and_preserves_strict_metrics() -> None:
    """Splitting a 3-stop series rule into 3 atomic rules (< 0.50 Dice each) is rescued by coalescing."""
    # 10 intervocalic voiceless stops (3 p, 3 t, 3 k, plus 1 extra p) so each atomic rule gets < 0.50 Dice
    proto_forms = {
        "C1": ("a", "p", "a"),
        "C2": ("o", "p", "o"),
        "C3": ("e", "p", "e"),
        "C4": ("a", "t", "a"),
        "C5": ("o", "t", "o"),
        "C6": ("e", "t", "e"),
        "C7": ("a", "k", "a"),
        "C8": ("o", "k", "o"),
        "C9": ("e", "k", "e"),
        "C10": ("u", "p", "u"),
    }
    series_truth_rule = SynthPhyloBranchRule(
        rule_id="R_SERIES",
        branch_id="N01->tL01",
        step_order=0,
        time_from_root_ky=2.0,
        rule_family="voicing",
        dsl_projection="{p, t, k} > {b, d, g} / $VOWEL _ $VOWEL",
        target_symbols=("p", "t", "k"),
        explicit_mapping={"p": "b", "t": "d", "k": "g"},
        syllable_position="intervocalic",
    )
    truth = _build_series_truth_bundle(
        rules=(series_truth_rule,),
        proto_forms_map=proto_forms,
    )

    # Agent splits the 3-stop series into 3 atomic rules (r_p covers 3 of 4 p-words -> Dice 6/13 < 0.50;
    # r_t covers 3/10 -> Dice 6/13 < 0.50; r_k covers 3/10 -> Dice 6/13 < 0.50).
    inferred_rules = (
        InferredBranchRule(
            rule_id="r_p",
            parent_id="N01",
            child_id="tL01",
            step_order=0,
            dsl="p > b / $VOWEL _ $VOWEL",
            affected_form_changes=(
                RuleFormChange(concept_id="C1", source_segment="p", target_segment="b"),
                RuleFormChange(concept_id="C2", source_segment="p", target_segment="b"),
                RuleFormChange(concept_id="C3", source_segment="p", target_segment="b"),
            ),
        ),
        InferredBranchRule(
            rule_id="r_t",
            parent_id="N01",
            child_id="tL01",
            step_order=1,
            dsl="t > d / $VOWEL _ $VOWEL",
            affected_form_changes=(
                RuleFormChange(concept_id="C4", source_segment="t", target_segment="d"),
                RuleFormChange(concept_id="C5", source_segment="t", target_segment="d"),
                RuleFormChange(concept_id="C6", source_segment="t", target_segment="d"),
            ),
        ),
        InferredBranchRule(
            rule_id="r_k",
            parent_id="N01",
            child_id="tL01",
            step_order=2,
            dsl="k > g / $VOWEL _ $VOWEL",
            affected_form_changes=(
                RuleFormChange(concept_id="C7", source_segment="k", target_segment="g"),
                RuleFormChange(concept_id="C8", source_segment="k", target_segment="g"),
                RuleFormChange(concept_id="C9", source_segment="k", target_segment="g"),
            ),
        ),
    )

    ev = evaluate_branch_rules_axis(
        truth=truth,
        inferred_rules=inferred_rules,
        branch_to_true_path={("N01", "tL01"): ("N01->tL01",)},
        inferred_node_proto_forms={"N01": proto_forms},
        matched_node_map={"N01": "N01", "tL01": "tL01"},
    )

    # Strict 1-to-1 Hungarian metrics remain 100% unchanged!
    assert ev.rule_extension_overall.true_positives == 0
    assert ev.rule_extension_overall.false_positives == 3
    assert ev.rule_extension_overall.false_negatives == 1
    assert ev.rule_extension_overall.f1 == 0.0
    assert ev.inferred_to_true_rule_map == {}
    assert ev.natural_class_generalization_f1 is None
    assert ev.series_generalization_rate == 0.0

    # Coalesced residual-absorption metrics rescue the 3-way split cleanly!
    assert ev.coalesced_matched_truth_count == 1
    assert ev.coalesced_inferred_unit_count == 1
    assert ev.coalesced_extensional_precision == pytest.approx(1.0)
    assert ev.coalesced_extensional_recall == pytest.approx(1.0)
    assert ev.coalesced_extensional_f1 == pytest.approx(1.0)
    assert len(ev.coalesced_matches) == 1
    cm = ev.coalesced_matches[0]
    assert cm.was_rescued is True
    assert cm.was_expanded is False
    assert cm.constituent_rule_ids == ("r_p", "r_t", "r_k")
    assert cm.similarity == pytest.approx(18.0 / 19.0)

    # Every constituent maps cleanly to the truth series rule
    for rid in ("r_p", "r_t", "r_k"):
        assert ev.coalesced_inferred_to_true_rule_map[rid] == "N01->tL01:R_SERIES"
        assert (
            ev.coalesced_inferred_to_true_rule_map[f"N01->tL01:{rid}"]
            == "N01->tL01:R_SERIES"
        )


def test_coalescing_expands_1to1_match_and_counts_remaining_fp_units() -> None:
    """A 1-to-1 matched split rule absorbs its disjoint partner while an unrelated FP stays 1 unit."""
    proto_forms = {
        "C1": ("a", "p", "a"),
        "C2": ("o", "p", "o"),
        "C3": ("e", "p", "e"),
        "C4": ("u", "p", "u"),
        "C5": ("a", "t", "a"),
        "C6": ("o", "t", "o"),
        "C7": ("m", "a", "n"),
    }
    truth_rule = SynthPhyloBranchRule(
        rule_id="R_PT",
        branch_id="N01->tL01",
        step_order=0,
        time_from_root_ky=1.5,
        rule_family="voicing",
        dsl_projection="{p, t} > {b, d} / $VOWEL _ $VOWEL",
        target_symbols=("p", "t"),
        explicit_mapping={"p": "b", "t": "d"},
        syllable_position="intervocalic",
    )
    truth = _build_series_truth_bundle(rules=(truth_rule,), proto_forms_map=proto_forms)

    inferred_rules = (
        InferredBranchRule(
            rule_id="r_p",
            parent_id="N01",
            child_id="tL01",
            step_order=0,
            dsl="p > b / $VOWEL _ $VOWEL",
            target_symbols=("p",),
            affected_form_changes=(
                RuleFormChange(concept_id="C1", source_segment="p", target_segment="b"),
                RuleFormChange(concept_id="C2", source_segment="p", target_segment="b"),
                RuleFormChange(concept_id="C3", source_segment="p", target_segment="b"),
                RuleFormChange(concept_id="C4", source_segment="p", target_segment="b"),
            ),
        ),
        InferredBranchRule(
            rule_id="r_t",
            parent_id="N01",
            child_id="tL01",
            step_order=1,
            dsl="t > d / $VOWEL _ $VOWEL",
            target_symbols=("t",),
            affected_form_changes=(
                RuleFormChange(concept_id="C5", source_segment="t", target_segment="d"),
                RuleFormChange(concept_id="C6", source_segment="t", target_segment="d"),
            ),
        ),
        InferredBranchRule(
            rule_id="r_fp",
            parent_id="N01",
            child_id="tL01",
            step_order=2,
            dsl="m > n",
            target_symbols=("m",),
            affected_form_changes=(
                RuleFormChange(concept_id="C7", source_segment="m", target_segment="n"),
            ),
        ),
    )

    ev = evaluate_branch_rules_axis(
        truth=truth,
        inferred_rules=inferred_rules,
        branch_to_true_path={("N01", "tL01"): ("N01->tL01",)},
        inferred_node_proto_forms={"N01": proto_forms},
        matched_node_map={"N01": "N01", "tL01": "tL01"},
    )

    # Strict 1-to-1: r_p matches (Dice 8/10 = 0.80); r_t & r_fp are FPs; natural_class_f1 stays per-1-to-1!
    # Because residual absorption expanded R_PT to 2 constituent rules (was_expanded=True),
    # series_generalization_rate MUST be 0.0 (series was split across 2 rules, not generalized into 1).
    assert ev.rule_extension_overall.true_positives == 1
    assert ev.rule_extension_overall.false_positives == 2
    assert ev.rule_extension_overall.precision == pytest.approx(1.0 / 3.0)
    assert ev.natural_class_generalization_f1 == pytest.approx(2.0 / 3.0)
    assert ev.series_generalization_rate == pytest.approx(0.0)

    # Coalesced: {r_p, r_t} counts as 1 unit + r_fp counts as 1 unmatched unit => 2 total units
    assert ev.coalesced_matched_truth_count == 1
    assert ev.coalesced_inferred_unit_count == 2
    assert ev.coalesced_extensional_precision == pytest.approx(0.5)
    assert ev.coalesced_extensional_recall == pytest.approx(1.0)
    assert ev.coalesced_extensional_f1 == pytest.approx(2.0 / 3.0)
    assert len(ev.coalesced_matches) == 1
    assert ev.coalesced_matches[0].was_expanded is True
    assert ev.coalesced_matches[0].was_rescued is False
    assert ev.coalesced_matches[0].constituent_rule_ids == ("r_p", "r_t")
    assert ev.coalesced_matches[0].similarity == pytest.approx(1.0)
    assert ev.coalesced_inferred_to_true_rule_map["r_t"] == "N01->tL01:R_PT"
    assert "r_fp" not in ev.coalesced_inferred_to_true_rule_map


def test_advisory_c_series_generalization_rate_zero_when_1to1_match_expanded_and_one_when_unified() -> None:
    """Advisory C: 1 of 3 series members matching ~0.52 in 1-to-1 + residual absorption of a 2nd atomic
    rule yields series_generalization_rate == 0.0; only an unexpanded 1-to-1 series rule scores 1.0."""
    # 11 forms (4 p, 4 t, 3 k): r_p alone has Dice = 2*4 / (4 + 11) = 8/15 = 0.5333 >= 0.50 (matches 1-to-1!)
    # and residual absorption absorbs r_t -> was_expanded=True, 2 constituents -> series_generalization_rate == 0.0!
    proto_forms = {
        "C1": ("a", "p", "a"),
        "C2": ("o", "p", "o"),
        "C3": ("e", "p", "e"),
        "C4": ("u", "p", "u"),
        "C5": ("a", "t", "a"),
        "C6": ("o", "t", "o"),
        "C7": ("e", "t", "e"),
        "C8": ("u", "t", "u"),
        "C9": ("a", "k", "a"),
        "C10": ("o", "k", "o"),
        "C11": ("e", "k", "e"),
    }
    series_truth_rule = SynthPhyloBranchRule(
        rule_id="R_PTK",
        branch_id="N01->tL01",
        step_order=0,
        time_from_root_ky=1.5,
        rule_family="voicing",
        dsl_projection="{p, t, k} > {b, d, g} / $VOWEL _ $VOWEL",
        target_symbols=("p", "t", "k"),
        explicit_mapping={"p": "b", "t": "d", "k": "g"},
        syllable_position="intervocalic",
    )
    truth = _build_series_truth_bundle(
        rules=(series_truth_rule,),
        proto_forms_map=proto_forms,
    )

    split_rules = (
        InferredBranchRule(
            rule_id="r_p",
            parent_id="N01",
            child_id="tL01",
            step_order=0,
            dsl="p > b / $VOWEL _ $VOWEL",
            target_symbols=("p",),
            affected_form_changes=(
                RuleFormChange(concept_id="C1", source_segment="p", target_segment="b"),
                RuleFormChange(concept_id="C2", source_segment="p", target_segment="b"),
                RuleFormChange(concept_id="C3", source_segment="p", target_segment="b"),
                RuleFormChange(concept_id="C4", source_segment="p", target_segment="b"),
            ),
        ),
        InferredBranchRule(
            rule_id="r_t",
            parent_id="N01",
            child_id="tL01",
            step_order=1,
            dsl="t > d / $VOWEL _ $VOWEL",
            target_symbols=("t",),
            affected_form_changes=(
                RuleFormChange(concept_id="C5", source_segment="t", target_segment="d"),
                RuleFormChange(concept_id="C6", source_segment="t", target_segment="d"),
                RuleFormChange(concept_id="C7", source_segment="t", target_segment="d"),
                RuleFormChange(concept_id="C8", source_segment="t", target_segment="d"),
            ),
        ),
    )

    ev_split = evaluate_branch_rules_axis(
        truth=truth,
        inferred_rules=split_rules,
        branch_to_true_path={("N01", "tL01"): ("N01->tL01",)},
        inferred_node_proto_forms={"N01": proto_forms},
        matched_node_map={"N01": "N01", "tL01": "tL01"},
    )
    assert ev_split.rule_extension_overall.true_positives == 1
    assert ev_split.matched_rules[0].similarity == pytest.approx(8.0 / 15.0)
    assert len(ev_split.coalesced_matches) == 1
    assert ev_split.coalesced_matches[0].was_expanded is True
    assert ev_split.coalesced_matches[0].constituent_rule_ids == ("r_p", "r_t")
    assert ev_split.series_generalization_rate == pytest.approx(0.0)

    # Single unified series rule -> not expanded (1 constituent) -> series_generalization_rate == 1.0!
    unified_rule = (
        InferredBranchRule(
            rule_id="r_ptk",
            parent_id="N01",
            child_id="tL01",
            step_order=0,
            dsl="{p, t, k} > {b, d, g} / $VOWEL _ $VOWEL",
            target_symbols=("p", "t", "k"),
            affected_form_changes=tuple(
                RuleFormChange(
                    concept_id=cid,
                    source_segment=segs[1],
                    target_segment={"p": "b", "t": "d", "k": "g"}[segs[1]],
                )
                for cid, segs in proto_forms.items()
            ),
        ),
    )
    ev_unified = evaluate_branch_rules_axis(
        truth=truth,
        inferred_rules=unified_rule,
        branch_to_true_path={("N01", "tL01"): ("N01->tL01",)},
        inferred_node_proto_forms={"N01": proto_forms},
        matched_node_map={"N01": "N01", "tL01": "tL01"},
    )
    assert len(ev_unified.coalesced_matches) == 1
    assert ev_unified.coalesced_matches[0].was_expanded is False
    assert ev_unified.coalesced_matches[0].constituent_rule_ids == ("r_ptk",)
    assert ev_unified.series_generalization_rate == pytest.approx(1.0)


def test_coalescing_anti_gaming_gates_and_single_target_series_rate_none() -> None:
    """Verify subset-precision >= 0.70, disjointness, >= 2 constituents for rescue, and None series rate."""
    proto_forms = {
        "C1": ("a", "p", "a"),
        "C2": ("o", "p", "o"),
        "C3": ("a", "t", "a"),
        "C4": ("o", "t", "o"),
        "C5": ("a", "k", "a"),
        "C6": ("o", "k", "o"),
        "C7": ("a", "s", "a"),
        "C8": ("e", "k", "e"),
    }
    # 1. Anti-gaming on multi-target truth rule
    series_rule = SynthPhyloBranchRule(
        rule_id="R_S",
        branch_id="N01->tL01",
        step_order=0,
        time_from_root_ky=1.0,
        rule_family="voicing",
        dsl_projection="{p, t, k} > {b, d, g} / $VOWEL _ $VOWEL",
        target_symbols=("p", "t", "k"),
        explicit_mapping={"p": "b", "t": "d", "k": "g"},
        syllable_position="intervocalic",
    )
    truth = _build_series_truth_bundle(rules=(series_rule,), proto_forms_map=proto_forms)

    # Duplicate r_p_dup overlaps r_p (fails disjointness); r_noisy has precision 2/3 < 0.70 (fails precision)
    inferred_gaming = (
        InferredBranchRule(
            rule_id="r_p",
            parent_id="N01",
            child_id="tL01",
            step_order=0,
            dsl="p > b",
            affected_form_changes=(
                RuleFormChange(concept_id="C1", source_segment="p", target_segment="b"),
                RuleFormChange(concept_id="C2", source_segment="p", target_segment="b"),
            ),
        ),
        InferredBranchRule(
            rule_id="r_p_dup",
            parent_id="N01",
            child_id="tL01",
            step_order=1,
            dsl="p > b",
            affected_form_changes=(
                RuleFormChange(concept_id="C1", source_segment="p", target_segment="b"),
                RuleFormChange(concept_id="C2", source_segment="p", target_segment="b"),
            ),
        ),
        InferredBranchRule(
            rule_id="r_noisy",
            parent_id="N01",
            child_id="tL01",
            step_order=2,
            dsl="{t, s} > {d, z}",
            affected_form_changes=(
                RuleFormChange(concept_id="C3", source_segment="t", target_segment="d"),
                RuleFormChange(concept_id="C4", source_segment="t", target_segment="d"),
                RuleFormChange(concept_id="C7", source_segment="s", target_segment="z"),
            ),
        ),
    )
    ev = evaluate_branch_rules_axis(
        truth=truth,
        inferred_rules=inferred_gaming,
        branch_to_true_path={("N01", "tL01"): ("N01->tL01",)},
        inferred_node_proto_forms={"N01": proto_forms},
        matched_node_map={"N01": "N01", "tL01": "tL01"},
    )
    # Neither duplicate nor noisy rule may rescue R_S; single-constituent r_p cannot rescue alone
    assert ev.coalesced_matched_truth_count == 0
    assert ev.coalesced_inferred_unit_count == 3
    assert ev.coalesced_extensional_f1 == 0.0
    assert ev.coalesced_inferred_to_true_rule_map == {}

    # 2. Single-target truth rule only => series_generalization_rate is None, coalesced == strict
    single_rule = SynthPhyloBranchRule(
        rule_id="R_SINGLE",
        branch_id="N01->tL01",
        step_order=0,
        time_from_root_ky=1.0,
        rule_family="voicing",
        dsl_projection="p > b / $VOWEL _ $VOWEL",
        target_symbols=("p",),
        explicit_mapping={"p": "b"},
        syllable_position="intervocalic",
    )
    truth_single = _build_series_truth_bundle(
        rules=(single_rule,), proto_forms_map=proto_forms
    )
    ev_single = evaluate_branch_rules_axis(
        truth=truth_single,
        inferred_rules=(inferred_gaming[0],),
        branch_to_true_path={("N01", "tL01"): ("N01->tL01",)},
        inferred_node_proto_forms={"N01": proto_forms},
        matched_node_map={"N01": "N01", "tL01": "tL01"},
    )
    assert ev_single.series_generalization_rate is None
    assert ev_single.coalesced_extensional_f1 == ev_single.rule_extension_overall.f1 == 1.0


def test_coalesced_chronology_interval_concordance_and_conservative_median_tau() -> None:
    """Interacting series rule A before B: non-overlapping => concordant, interleaved => discordant."""
    # T_a: {p, t, k} > {b, d, g} / V _ V (10 hits), followed by T_b: b > v / V _ V (feeding!)
    proto_forms = {
        "C1": ("a", "p", "a"),
        "C2": ("o", "p", "o"),
        "C3": ("e", "p", "e"),
        "C4": ("a", "t", "a"),
        "C5": ("o", "t", "o"),
        "C6": ("e", "t", "e"),
        "C7": ("a", "k", "a"),
        "C8": ("o", "k", "o"),
        "C9": ("e", "k", "e"),
        "C10": ("u", "p", "u"),
    }
    t_a = SynthPhyloBranchRule(
        rule_id="T_A",
        branch_id="N01->tL01",
        step_order=0,
        time_from_root_ky=1.0,
        rule_family="voicing",
        dsl_projection="{p, t, k} > {b, d, g} / $VOWEL _ $VOWEL",
        target_symbols=("p", "t", "k"),
        explicit_mapping={"p": "b", "t": "d", "k": "g"},
        syllable_position="intervocalic",
    )
    t_b = SynthPhyloBranchRule(
        rule_id="T_B",
        branch_id="N01->tL01",
        step_order=1,
        time_from_root_ky=2.0,
        operation="delete",
        rule_family="lenition_deletion",
        dsl_projection="b > ∅ / $VOWEL _ $VOWEL",
        target_symbols=("b",),
        syllable_position="intervocalic",
    )
    truth = _build_series_truth_bundle(rules=(t_a, t_b), proto_forms_map=proto_forms)

    r_p = InferredBranchRule(
        rule_id="r_p",
        parent_id="N01",
        child_id="tL01",
        step_order=0,
        dsl="p > b / $VOWEL _ $VOWEL",
        affected_form_changes=(
            RuleFormChange(concept_id="C1", source_segment="p", target_segment="b"),
            RuleFormChange(concept_id="C2", source_segment="p", target_segment="b"),
            RuleFormChange(concept_id="C3", source_segment="p", target_segment="b"),
        ),
    )
    r_t = InferredBranchRule(
        rule_id="r_t",
        parent_id="N01",
        child_id="tL01",
        step_order=1,
        dsl="t > d / $VOWEL _ $VOWEL",
        affected_form_changes=(
            RuleFormChange(concept_id="C4", source_segment="t", target_segment="d"),
            RuleFormChange(concept_id="C5", source_segment="t", target_segment="d"),
            RuleFormChange(concept_id="C6", source_segment="t", target_segment="d"),
        ),
    )
    r_k = InferredBranchRule(
        rule_id="r_k",
        parent_id="N01",
        child_id="tL01",
        step_order=2,
        dsl="k > g / $VOWEL _ $VOWEL",
        affected_form_changes=(
            RuleFormChange(concept_id="C7", source_segment="k", target_segment="g"),
            RuleFormChange(concept_id="C8", source_segment="k", target_segment="g"),
            RuleFormChange(concept_id="C9", source_segment="k", target_segment="g"),
        ),
    )
    r_b = InferredBranchRule(
        rule_id="r_b",
        parent_id="N01",
        child_id="tL01",
        step_order=3,
        operation="delete",
        dsl="b > ∅ / $VOWEL _ $VOWEL",
        affected_form_changes=(
            RuleFormChange(concept_id="C1", source_segment="b", target_segment="Ø"),
            RuleFormChange(concept_id="C2", source_segment="b", target_segment="Ø"),
            RuleFormChange(concept_id="C3", source_segment="b", target_segment="Ø"),
            RuleFormChange(concept_id="C10", source_segment="b", target_segment="Ø"),
        ),
    )

    # Case 1: Concordant non-overlapping: A={0,1,2}, B={3} -> max(A)=2 < 3=min(B)
    ev_ok = evaluate_branch_rules_axis(
        truth=truth,
        inferred_rules=(r_p, r_t, r_k, r_b),
        branch_to_true_path={("N01", "tL01"): ("N01->tL01",)},
        inferred_node_proto_forms={"N01": proto_forms},
        matched_node_map={"N01": "N01", "tL01": "tL01"},
    )
    assert ev_ok.relative_order_precedence_accuracy is None  # T_A unmatched in strict 1-to-1
    assert ev_ok.coalesced_ordering_accuracy == pytest.approx(1.0)
    assert ev_ok.coalesced_ordering_kendall_tau_b == pytest.approx(1.0)

    # Case 2: Interleaved with EQUAL medians! A={0, 2} (median=1.0), B={1} (median=1.0)
    # Use r_p (idx 0), r_b (idx 1), r_t (idx 2) -> {r_p, r_t} has 6/10 -> Dice 12/16 = 0.75 >= 0.50!
    ev_interleaved = evaluate_branch_rules_axis(
        truth=truth,
        inferred_rules=(
            r_p.model_copy(update={"step_order": 0}),
            r_b.model_copy(update={"step_order": 1}),
            r_t.model_copy(update={"step_order": 2}),
        ),
        branch_to_true_path={("N01", "tL01"): ("N01->tL01",)},
        inferred_node_proto_forms={"N01": proto_forms},
        matched_node_map={"N01": "N01", "tL01": "tL01"},
    )
    # max(A)=2 >= 1=min(B) => discordant (0.0); tied median=1.0 tie-broken conservatively => tau_b = -1.0!
    assert ev_interleaved.coalesced_ordering_accuracy == pytest.approx(0.0)
    assert ev_interleaved.coalesced_ordering_kendall_tau_b == pytest.approx(-1.0)


def test_polytomy_chain_coalescing_remaps_and_fixes_borrowing_stratum_lookup() -> None:
    """Over-resolved polytomy splits a truth series rule across edges & anchors a loan on an absorbed constituent."""
    # True 3-way polytomy at N01: ((tL01,tL02,tL03)N01,(tL04,tL05)N02)N00;
    proto_forms = {
        "C1": ("a", "p", "a"),
        "C2": ("o", "p", "o"),
        "C3": ("e", "p", "e"),
        "C4": ("a", "t", "a"),
        "C5": ("o", "t", "o"),
        "C6": ("e", "t", "e"),
        "C7": ("a", "k", "a"),
        "C8": ("o", "k", "o"),
        "C9": ("e", "k", "e"),
        "C10": ("u", "p", "u"),
    }
    rules = (
        SynthPhyloBranchRule(
            rule_id="R_SERIES",
            branch_id="N01->tL03",
            step_order=0,
            time_from_root_ky=2.0,
            rule_family="voicing",
            dsl_projection="{p, t, k} > {b, d, g} / $VOWEL _ $VOWEL",
            target_symbols=("p", "t", "k"),
            explicit_mapping={"p": "b", "t": "d", "k": "g"},
            syllable_position="intervocalic",
        ),
        SynthPhyloBranchRule(
            rule_id="R_LATE",
            branch_id="N01->tL03",
            step_order=1,
            time_from_root_ky=3.0,
            operation="delete",
            rule_family="lenition_deletion",
            dsl_projection="b > ∅ / $VOWEL _ $VOWEL",
            target_symbols=("b",),
            syllable_position="intervocalic",
        ),
    )
    loan_ev = SynthPhyloSimulationEvent(
        event_id="EV_LOAN_POLY",
        branch_id="N01->tL03",
        step_order=1,
        time_from_root_ky=2.5,
        event_kind="borrowing",
        donor_node_id="tL04",
        affected_form_ids=("F_tL03_C1_01",),
        details={"loan_age_fraction": 0.2},
    )
    loan_row = SynthPhyloFormLoanTruthRow(
        form_id="F_L01_C1_01",
        raw_form_id="F_tL03_C1_01",
        language_id="L01",
        raw_language_id="tL03",
        parameter_id="C1",
        is_loan=True,
        loan_event_id="EV_LOAN_POLY",
        segments=("a", "b", "a"),
    )
    truth = _build_series_truth_bundle(
        rules=rules,
        proto_forms_map=proto_forms,
        events=(loan_ev,),
        forms_loans=(loan_row,),
        newick="((tL01,tL02,tL03)N01,(tL04,tL05)N02)N00;",
        blind_leaf_id_map={
            "L01": "tL03",
            "L02": "tL05",
            "L03": "tL02",
            "L04": "tL04",
            "L05": "tL01",
        },
        blind_form_id_map={"F_L01_C1_01": "F_tL03_C1_01"},
        internal_nodes=("N00", "N01", "N02"),
    )

    # Over-resolved Newick with unmatched intermediate Proto_13 -> triggers multi-edge chain path!
    # r_p sits on Proto_135->Proto_13, while r_t, r_k, r_late sit on Proto_13->L01.
    # Loan anchors after_rule="r_p" (absorbed constituent!) and before_rule="r_late" (1-to-1 match).
    submission = SynthPhyloRunSubmission(
        dataset_id="SERIES_COALESCE_TEST",
        inferred_newick="(((L01,L03)Proto_13,L05)Proto_135,(L02,L04)Proto_24)Root;",
        branch_rules=(
            InferredBranchRule(
                rule_id="r_p",
                parent_id="Proto_135",
                child_id="Proto_13",
                step_order=0,
                dsl="p > b / $VOWEL _ $VOWEL",
                affected_form_changes=(
                    RuleFormChange(concept_id="C1", source_segment="p", target_segment="b"),
                    RuleFormChange(concept_id="C2", source_segment="p", target_segment="b"),
                    RuleFormChange(concept_id="C3", source_segment="p", target_segment="b"),
                ),
            ),
            InferredBranchRule(
                rule_id="r_t",
                parent_id="Proto_13",
                child_id="L01",
                step_order=0,
                dsl="t > d / $VOWEL _ $VOWEL",
                affected_form_changes=(
                    RuleFormChange(concept_id="C4", source_segment="t", target_segment="d"),
                    RuleFormChange(concept_id="C5", source_segment="t", target_segment="d"),
                    RuleFormChange(concept_id="C6", source_segment="t", target_segment="d"),
                ),
            ),
            InferredBranchRule(
                rule_id="r_k",
                parent_id="Proto_13",
                child_id="L01",
                step_order=1,
                dsl="k > g / $VOWEL _ $VOWEL",
                affected_form_changes=(
                    RuleFormChange(concept_id="C7", source_segment="k", target_segment="g"),
                    RuleFormChange(concept_id="C8", source_segment="k", target_segment="g"),
                    RuleFormChange(concept_id="C9", source_segment="k", target_segment="g"),
                ),
            ),
            InferredBranchRule(
                rule_id="r_late",
                parent_id="Proto_13",
                child_id="L01",
                step_order=2,
                operation="delete",
                dsl="b > ∅ / $VOWEL _ $VOWEL",
                affected_form_changes=(
                    RuleFormChange(concept_id="C1", source_segment="b", target_segment="Ø"),
                    RuleFormChange(concept_id="C2", source_segment="b", target_segment="Ø"),
                    RuleFormChange(concept_id="C3", source_segment="b", target_segment="Ø"),
                    RuleFormChange(concept_id="C10", source_segment="b", target_segment="Ø"),
                ),
            ),
        ),
        borrowings=(
            InferredBorrowing(
                form_id="F_L01_C1_01",
                status="borrowed",
                donor="L04",
                after_rule="r_p",
                before_rule="r_late",
            ),
        ),
    )

    report = evaluate_synthphylo_reconstruction(truth, submission)
    rc = report.rules_chronology
    # Strict 1-to-1 matched only R_LATE (r_p, r_t, r_k missed!)
    assert rc.rule_extension_overall.true_positives == 1
    assert "r_p" not in rc.inferred_to_true_rule_map
    assert "r_late" in rc.inferred_to_true_rule_map
    assert rc.series_generalization_rate == 0.0

    # Coalesced rescued R_SERIES across the over-resolved chain and remapped all original IDs!
    assert rc.coalesced_matched_truth_count == 2
    assert rc.coalesced_inferred_unit_count == 2
    assert rc.coalesced_extensional_precision == pytest.approx(1.0)
    assert rc.coalesced_extensional_recall == pytest.approx(1.0)
    assert rc.coalesced_extensional_f1 == pytest.approx(1.0)
    assert rc.coalesced_ordering_accuracy == pytest.approx(1.0)
    assert rc.coalesced_ordering_kendall_tau_b == pytest.approx(1.0)
    assert rc.coalesced_inferred_to_true_rule_map["r_p"] == "N01->tL03:R_SERIES"
    assert (
        rc.coalesced_inferred_to_true_rule_map["Proto_135->Proto_13:r_p"]
        == "N01->tL03:R_SERIES"
    )
    assert (
        rc.coalesced_inferred_to_true_rule_map["Proto_13->L01:r_t"]
        == "N01->tL03:R_SERIES"
    )

    # Borrowing timestamp resolution fell back to coalesced_inferred_to_true_rule_map:
    # t(r_p -> R_SERIES) = 2.0 <= t_loan = 2.5 <= t(r_late -> R_LATE) = 3.0!
    assert report.borrowing.relative_stratum_specified_rate == pytest.approx(1.0)
    assert report.borrowing.relative_stratum_containment_rate == pytest.approx(1.0)


def test_direct_edge_borrowing_stratum_falls_back_to_coalesced_map_and_prefers_1to1() -> None:
    """On a direct matched edge, _resolve_rule_timestamp uses 1-to-1 first and falls back to coalesced."""
    proto_forms = {
        "C1": ("a", "p", "a"),
        "C2": ("o", "p", "o"),
        "C3": ("e", "p", "e"),
        "C4": ("a", "t", "a"),
        "C5": ("o", "t", "o"),
        "C6": ("e", "t", "e"),
        "C7": ("a", "k", "a"),
        "C8": ("o", "k", "o"),
        "C9": ("e", "k", "e"),
        "C10": ("u", "p", "u"),
    }
    rules = (
        SynthPhyloBranchRule(
            rule_id="R_SERIES",
            branch_id="N01->tL01",
            step_order=0,
            time_from_root_ky=1.2,
            rule_family="voicing",
            dsl_projection="{p, t, k} > {b, d, g} / $VOWEL _ $VOWEL",
            target_symbols=("p", "t", "k"),
            explicit_mapping={"p": "b", "t": "d", "k": "g"},
            syllable_position="intervocalic",
        ),
        SynthPhyloBranchRule(
            rule_id="R_DEL",
            branch_id="N01->tL01",
            step_order=1,
            time_from_root_ky=2.8,
            operation="delete",
            rule_family="lenition_deletion",
            dsl_projection="b > ∅ / $VOWEL _ $VOWEL",
            target_symbols=("b",),
            syllable_position="intervocalic",
        ),
    )
    loan_ev = SynthPhyloSimulationEvent(
        event_id="EV_LOAN_DIR",
        branch_id="N01->tL01",
        step_order=1,
        time_from_root_ky=2.0,
        event_kind="borrowing",
        donor_node_id="tL03",
        affected_form_ids=("F_tL01_C1_01",),
        details={"loan_age_fraction": 0.2},
    )
    loan_row = SynthPhyloFormLoanTruthRow(
        form_id="F_L01_C1_01",
        raw_form_id="F_tL01_C1_01",
        language_id="L01",
        raw_language_id="tL01",
        parameter_id="C1",
        is_loan=True,
        loan_event_id="EV_LOAN_DIR",
        segments=("a", "b", "a"),
    )
    truth = _build_series_truth_bundle(
        rules=rules,
        proto_forms_map=proto_forms,
        events=(loan_ev,),
        forms_loans=(loan_row,),
        blind_form_id_map={"F_L01_C1_01": "F_tL01_C1_01"},
    )
    submission = SynthPhyloRunSubmission(
        dataset_id="SERIES_COALESCE_TEST",
        inferred_newick="((L01,L02)Proto_12,L03)Root;",
        branch_rules=(
            InferredBranchRule(
                rule_id="r1",
                parent_id="Proto_12",
                child_id="L01",
                step_order=0,
                dsl="p > b / $VOWEL _ $VOWEL",
                affected_form_changes=(
                    RuleFormChange(concept_id="C1", source_segment="p", target_segment="b"),
                    RuleFormChange(concept_id="C2", source_segment="p", target_segment="b"),
                    RuleFormChange(concept_id="C3", source_segment="p", target_segment="b"),
                ),
            ),
            InferredBranchRule(
                rule_id="r2",
                parent_id="Proto_12",
                child_id="L01",
                step_order=1,
                dsl="t > d / $VOWEL _ $VOWEL",
                affected_form_changes=(
                    RuleFormChange(concept_id="C4", source_segment="t", target_segment="d"),
                    RuleFormChange(concept_id="C5", source_segment="t", target_segment="d"),
                    RuleFormChange(concept_id="C6", source_segment="t", target_segment="d"),
                ),
            ),
            InferredBranchRule(
                rule_id="r3",
                parent_id="Proto_12",
                child_id="L01",
                step_order=2,
                dsl="k > g / $VOWEL _ $VOWEL",
                affected_form_changes=(
                    RuleFormChange(concept_id="C7", source_segment="k", target_segment="g"),
                    RuleFormChange(concept_id="C8", source_segment="k", target_segment="g"),
                    RuleFormChange(concept_id="C9", source_segment="k", target_segment="g"),
                ),
            ),
            InferredBranchRule(
                rule_id="r4",
                parent_id="Proto_12",
                child_id="L01",
                step_order=3,
                operation="delete",
                dsl="b > ∅ / $VOWEL _ $VOWEL",
                affected_form_changes=(
                    RuleFormChange(concept_id="C1", source_segment="b", target_segment="Ø"),
                    RuleFormChange(concept_id="C2", source_segment="b", target_segment="Ø"),
                    RuleFormChange(concept_id="C3", source_segment="b", target_segment="Ø"),
                    RuleFormChange(concept_id="C10", source_segment="b", target_segment="Ø"),
                ),
            ),
        ),
        borrowings=(
            InferredBorrowing(
                form_id="F_L01_C1_01",
                status="borrowed",
                donor="L03",
                after_rule="r1",
                before_rule="r4",
            ),
        ),
    )
    report = evaluate_synthphylo_reconstruction(truth, submission)
    assert "r1" not in report.rules_chronology.inferred_to_true_rule_map
    assert (
        report.rules_chronology.coalesced_inferred_to_true_rule_map["r1"]
        == "N01->tL01:R_SERIES"
    )
    assert report.rules_chronology.inferred_to_true_rule_map["r4"] == "N01->tL01:R_DEL"
    assert report.borrowing.relative_stratum_specified_rate == pytest.approx(1.0)
    assert report.borrowing.relative_stratum_containment_rate == pytest.approx(1.0)


def test_residual_absorption_rejects_duplicate_and_full_coverage_extensions() -> None:
    """When T is already 100% covered or a candidate overlaps E, absorption is rejected cleanly."""
    from cognate_reconstruction.evaluation.synthphylo_rules import _residual_absorption_pass

    true_ext = frozenset((f"C{i}", "p", "b") for i in range(1, 5))
    r0_ext = true_ext  # already 100% Dice = 1.0
    r_dup_ext = frozenset({("C1", "p", "b")})
    res = _residual_absorption_pass(
        true_exts=[true_ext],
        inf_exts=[r0_ext, r_dup_ext],
        observable_true_indices={0},
        hungarian_true_to_inf={0: 0},
        hungarian_true_to_sim={0: 1.0},
    )
    assert res[0][0] == (0,)
    assert res[0][1] == pytest.approx(1.0)


# ===========================================================================
# Item 9b: SessionUsageTotals, Resume-Safe Telemetry & Cap Enforcement
# ===========================================================================


def test_session_usage_totals_none_vs_zero_subset_invariants_and_strictness() -> None:
    """None stays distinct from 0, cached/reasoning are subsets, and WorkbenchModel strictness holds."""
    totals = SessionUsageTotals()
    assert totals.provider_turn_count == 0
    assert totals.input_tokens is None
    assert totals.cached_input_tokens is None
    assert totals.output_tokens is None
    assert totals.reasoning_output_tokens is None
    assert totals.total_tokens is None

    # Turn 1: provider reports no usage metadata
    t1 = totals.record_turn(None)
    assert t1.provider_turn_count == 1
    assert t1.input_tokens is None
    assert t1.cached_input_tokens is None

    # Turn 2: provider explicitly reports cached_input_tokens=0 (distinct from None!) & input/output
    t2 = t1.record_turn(
        ProviderUsage(
            input_tokens=100,
            cached_input_tokens=0,
            output_tokens=50,
            reasoning_output_tokens=None,
            total_tokens=None,
        )
    )
    assert t2.provider_turn_count == 2
    assert t2.input_tokens == 100
    assert t2.cached_input_tokens == 0
    assert t2.output_tokens == 50
    assert t2.reasoning_output_tokens is None
    assert t2.total_tokens is None

    # Turn 3: cached_input_tokens and reasoning_output_tokens must NEVER be added to input/output
    t3 = t2.record_turn(
        ProviderUsage(
            input_tokens=200,
            cached_input_tokens=80,
            output_tokens=90,
            reasoning_output_tokens=30,
            total_tokens=290,
        )
    )
    assert t3.provider_turn_count == 3
    assert t3.input_tokens == 300  # 100 + 200 (NOT 380!)
    assert t3.cached_input_tokens == 80
    assert t3.output_tokens == 140  # 50 + 90 (NOT 170!)
    assert t3.reasoning_output_tokens == 30
    assert t3.total_tokens == 290

    # Merge preserves None vs 0 cleanly
    other = SessionUsageTotals(
        provider_turn_count=2,
        input_tokens=50,
        cached_input_tokens=None,
        output_tokens=0,
        reasoning_output_tokens=10,
        total_tokens=50,
    )
    merged = t3.merge(other)
    assert merged.provider_turn_count == 5
    assert merged.input_tokens == 350
    assert merged.cached_input_tokens == 80
    assert merged.output_tokens == 140
    assert merged.reasoning_output_tokens == 40
    assert merged.total_tokens == 340

    # WorkbenchModel strict=True, extra="forbid", frozen=True
    with pytest.raises(ValidationError):
        SessionUsageTotals(provider_turn_count=-1)
    with pytest.raises(ValidationError):
        SessionUsageTotals(input_tokens=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        SessionUsageTotals(extra_field=1)  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        totals.provider_turn_count = 5  # type: ignore[misc]


def test_legacy_v4_checkpoint_without_telemetry_fields_loads_with_safe_defaults(
    tmp_path: Path,
) -> None:
    """Existing v4.0 checkpoints lacking cumulative_cost_usd/elapsed/usage_totals still load cleanly."""
    wl = _make_wordlist_input()
    ws = FamilyWorkspace(wl)
    orch = FamilySessionOrchestrator(_ScriptedProvider([]), ws)
    ws_ckpt = orch.export_workspace_checkpoint_state()

    cp = FamilyCheckpoint(
        schema_version=CHECKPOINT_SCHEMA_VERSION_V4,
        run_id="legacy-v4-run",
        input_sha256="a" * 64,
        configuration_sha256="b" * 64,
        normalized_tree_sha256="c" * 64,
        workspace_session=ws_ckpt,
    )
    raw = json.loads(cp.model_dump_json())
    for new_key in (
        "cumulative_cost_usd",
        "cumulative_elapsed_seconds",
        "usage_totals",
    ):
        raw["workspace_session"].pop(new_key, None)

    ckpt_path = tmp_path / "legacy_v4.json"
    ckpt_path.write_text(json.dumps(raw, indent=2), encoding="utf-8")

    loaded = CheckpointStore(ckpt_path).load()
    assert loaded.workspace_session is not None
    assert loaded.workspace_session.cumulative_cost_usd == 0.0
    assert loaded.workspace_session.cumulative_elapsed_seconds == 0.0
    assert loaded.workspace_session.usage_totals == SessionUsageTotals()


def test_family_orchestrator_counts_both_normal_and_compaction_provider_turns() -> None:
    """Compaction provider calls' tokens & costs are accumulated alongside normal turns."""
    wl = _make_wordlist_input()
    ws = FamilyWorkspace(wl)
    compaction_notebook_json = json.dumps(
        {
            "rev": 0,
            "active_hypotheses_in_flight": ["Checked initial taxa."],
            "ruled_out_ideas": [],
            "open_concept_puzzles": [],
            "immediate_next_steps": ["Finish session cleanly."],
        }
    )
    provider = _ScriptedProvider(
        [
            # Turn 1: request voluntary compaction
            _make_response(
                tool_calls=(
                    LLMToolCall(
                        call_id="c-1",
                        name="compact_context",
                        arguments={
                            "rationale": "Compact cleanly after initial survey.",
                            "phase_completed": "initial_survey",
                        },
                    ),
                ),
                usage=ProviderUsage(
                    input_tokens=1000,
                    cached_input_tokens=200,
                    output_tokens=100,
                    reasoning_output_tokens=40,
                    total_tokens=1100,
                    cost_usd=0.05,
                ),
            ),
            # Compaction Phase A provider call (tool_choice="none")
            _make_response(
                content=compaction_notebook_json,
                usage=ProviderUsage(
                    input_tokens=1200,
                    cached_input_tokens=900,
                    output_tokens=150,
                    reasoning_output_tokens=20,
                    total_tokens=1350,
                    cost_usd=0.03,
                ),
            ),
            # Turn 2: finish cleanly
            _make_response(
                content="Session done.",
                usage=ProviderUsage(
                    input_tokens=500,
                    cached_input_tokens=100,
                    output_tokens=50,
                    reasoning_output_tokens=10,
                    total_tokens=550,
                    cost_usd=0.02,
                ),
            ),
        ]
    )
    orch = FamilySessionOrchestrator(provider, ws, require_explicit_finalize=False)
    res = orch.run()

    assert res.turn_count == 2
    assert len(provider.calls) == 3
    assert provider.calls[1]["tool_choice"] == "none"
    assert res.compaction_telemetry.voluntary_compaction_count == 1
    assert res.total_cost_usd == pytest.approx(0.10)
    assert res.usage_totals == SessionUsageTotals(
        provider_turn_count=3,
        input_tokens=2700,
        cached_input_tokens=1200,
        output_tokens=300,
        reasoning_output_tokens=70,
        total_tokens=3000,
    )


def test_resume_enforces_cumulative_cost_and_wall_time_caps_and_accumulates_totals() -> None:
    """Resuming restores cost, elapsed time, and usage_totals and enforces cumulative caps."""
    wl = _make_wordlist_input()
    ws = FamilyWorkspace(wl)
    provider1 = _ScriptedProvider(
        [
            _make_response(
                tool_calls=(
                    LLMToolCall(
                        call_id="f-1",
                        name="set_board_focus",
                        arguments={
                            "rationale": "Focus on T01 first.",
                            "node_ids": ["T01"],
                        },
                    ),
                ),
                usage=ProviderUsage(
                    input_tokens=400,
                    cached_input_tokens=50,
                    output_tokens=80,
                    total_tokens=480,
                    cost_usd=0.60,
                ),
            ),
            _make_response(
                content="Pausing after turn 1.",
                usage=ProviderUsage(
                    input_tokens=420,
                    cached_input_tokens=100,
                    output_tokens=20,
                    total_tokens=440,
                    cost_usd=0.10,
                ),
            ),
        ]
    )
    orch1 = FamilySessionOrchestrator(provider1, ws, require_explicit_finalize=False)
    res1 = orch1.run()
    assert res1.total_cost_usd == pytest.approx(0.70)
    assert res1.usage_totals.provider_turn_count == 2

    # Export checkpoint and stamp 12.5s prior elapsed time
    ckpt_state = orch1.export_workspace_checkpoint_state().model_copy(
        update={"cumulative_elapsed_seconds": 12.5}
    )
    assert ckpt_state.cumulative_cost_usd == pytest.approx(0.70)
    assert ckpt_state.usage_totals.input_tokens == 820

    # 1. Cumulative cost cap enforced immediately on resume (0 provider calls made!)
    guard_provider_cost = _ScriptedProvider([])
    resumed_cost_cap = FamilySessionOrchestrator.from_workspace_checkpoint_state(
        guard_provider_cost,
        ckpt_state,
        max_total_cost_usd=0.70,
    )
    with pytest.raises(RunBudgetExceeded, match="max_total_cost_usd"):
        resumed_cost_cap.run()
    assert len(guard_provider_cost.calls) == 0

    # 2. Cumulative wall-time cap enforced immediately on resume (0 provider calls made!)
    guard_provider_time = _ScriptedProvider([])
    resumed_time_cap = FamilySessionOrchestrator.from_workspace_checkpoint_state(
        guard_provider_time,
        ckpt_state,
        max_run_seconds=12.5,
    )
    with pytest.raises(RunBudgetExceeded, match="max_run_seconds"):
        resumed_time_cap.run()
    assert len(guard_provider_time.calls) == 0

    # 3. With raised caps, resumed session accumulates cleanly on top of restored totals!
    provider2 = _ScriptedProvider(
        [
            _make_response(
                content="Resumed completion.",
                usage=ProviderUsage(
                    input_tokens=500,
                    cached_input_tokens=250,
                    output_tokens=60,
                    reasoning_output_tokens=15,
                    total_tokens=560,
                    cost_usd=0.30,
                ),
            )
        ]
    )
    resumed_ok = FamilySessionOrchestrator.from_workspace_checkpoint_state(
        provider2,
        ckpt_state,
        max_total_cost_usd=2.0,
        max_run_seconds=60.0,
        require_explicit_finalize=False,
    )
    res2 = resumed_ok.run()
    assert res2.total_cost_usd == pytest.approx(1.00)
    assert res2.elapsed_seconds >= 12.5
    assert res2.usage_totals == SessionUsageTotals(
        provider_turn_count=3,
        input_tokens=1320,
        cached_input_tokens=400,
        output_tokens=160,
        reasoning_output_tokens=15,
        total_tokens=1480,
    )


def test_resume_reconciles_request_journal_without_loss_or_double_count(
    tmp_path: Path,
) -> None:
    """Unrecorded journal tail is recovered via reconcile_resume_usage without double-counting."""
    wl = _make_wordlist_input()
    ws = FamilyWorkspace(wl)
    journal_path = tmp_path / "run.requests.jsonl"
    journal = JsonlRequestJournal(
        journal_path, run_id="run-j1", configuration_sha256="cfg-1"
    )
    journal.record("journal_opened", resumed=False)

    # Turn 1 completes and is persisted in checkpoint
    orch1 = FamilySessionOrchestrator(
        _ScriptedProvider(
            [
                _make_response(
                    content="Turn 1 done.",
                    usage=ProviderUsage(
                        input_tokens=100,
                        output_tokens=40,
                        total_tokens=140,
                        cost_usd=0.25,
                    ),
                )
            ]
        ),
        ws,
        request_journal=journal,
        require_explicit_finalize=False,
        run_id="run-j1",
    )
    orch1.run()
    saved_state = orch1.export_workspace_checkpoint_state().model_copy(
        update={"cumulative_elapsed_seconds": 2.0}
    )

    # Case A: Crash right AFTER checkpoint save and BEFORE USAGE_RECORDED_EVENT marker!
    # Turn 1 has provider_turn_index=1 <= saved_state.usage_totals.provider_turn_count (1) => ZERO double-count!
    records_before_marker = read_request_journal(journal_path, "run-j1", "cfg-1")
    resumed_a = FamilySessionOrchestrator.from_workspace_checkpoint_state(
        _ScriptedProvider([]),
        saved_state,
        resumed_journal_records=records_before_marker,
        run_id="run-j1",
    )
    assert resumed_a._total_cost_usd == pytest.approx(0.25)
    assert resumed_a._prior_elapsed_seconds == pytest.approx(2.0)
    assert resumed_a.usage_totals == SessionUsageTotals(
        provider_turn_count=1,
        input_tokens=100,
        output_tokens=40,
        total_tokens=140,
    )

    # Case B: Append USAGE_RECORDED_EVENT, then simulate Turn 2 crashing AFTER request_end
    # was journaled and BEFORE checkpoint was saved!
    journal.record(USAGE_RECORDED_EVENT, usage={"reported_cost_usd": 0.25})
    journal.record("request_start", node_id="Root", trajectory_id="run-j1", attempt=2)
    journal.record(
        "request_end",
        node_id="Root",
        trajectory_id="run-j1",
        attempt=2,
        outcome="response",
        duration_seconds=4.5,
        cost_usd=0.35,
        provider_turn_index=2,
        input_tokens=200,
        cached_input_tokens=50,
        output_tokens=60,
        reasoning_output_tokens=20,
        total_tokens=260,
    )

    records_with_crash_tail = read_request_journal(journal_path, "run-j1", "cfg-1")
    guard_prov = _ScriptedProvider([])
    resumed_b = FamilySessionOrchestrator.from_workspace_checkpoint_state(
        guard_prov,
        saved_state,
        max_total_cost_usd=0.55,
        resumed_journal_records=records_with_crash_tail,
        run_id="run-j1",
    )
    # Reconciled cost = 0.25 + 0.35 = 0.60, elapsed = 2.0 + 4.5 = 6.5, tokens merged!
    assert resumed_b._total_cost_usd == pytest.approx(0.60)
    assert resumed_b._prior_elapsed_seconds == pytest.approx(6.5)
    assert resumed_b.usage_totals == SessionUsageTotals(
        provider_turn_count=2,
        input_tokens=300,
        cached_input_tokens=50,
        output_tokens=100,
        reasoning_output_tokens=20,
        total_tokens=400,
    )
    # And the reconciled cost ($0.60) immediately enforces the $0.55 cap!
    with pytest.raises(RunBudgetExceeded, match="max_total_cost_usd"):
        resumed_b.run()
    assert len(guard_prov.calls) == 0


def test_hierarchical_orchestrator_aggregates_usage_totals_across_all_stages(
    tmp_path: Path,
) -> None:
    """HierarchicalFamilyOrchestrator sums usage_totals across Stage 1, Stage 2 subsessions, and Stage 3."""
    wl = _make_wordlist_input(n_taxa=6, dataset_id="HIER_TELEM")

    stage_usages: dict[str, ProviderUsage] = {
        "stage1": ProviderUsage(
            input_tokens=300,
            cached_input_tokens=50,
            output_tokens=60,
            reasoning_output_tokens=10,
            total_tokens=360,
            cost_usd=0.04,
        ),
        "stage2": ProviderUsage(
            input_tokens=200,
            cached_input_tokens=40,
            output_tokens=50,
            reasoning_output_tokens=15,
            total_tokens=250,
            cost_usd=0.03,
        ),
        "stage3": ProviderUsage(
            input_tokens=400,
            cached_input_tokens=100,
            output_tokens=80,
            reasoning_output_tokens=25,
            total_tokens=480,
            cost_usd=0.05,
        ),
    }

    stage2_calls = 0

    def _provider_factory(stage: str, sub_id: str, clade_id: str, sub_input: WordlistInput) -> Any:
        nonlocal stage2_calls
        if stage == "stage1":
            # Emit one valid commit_macro_triage call partitioning 6 taxa into 2 clades of 3
            return _ScriptedProvider(
                [
                    _make_response(
                        tool_calls=(
                            LLMToolCall(
                                call_id="s1-triage",
                                name="commit_macro_triage",
                                arguments={
                                    "rationale": "Split into two clean 3-taxon fat clades.",
                                    "fat_clades": [
                                        {
                                            "subsession_id": "s1",
                                            "clade_id": "Proto_A",
                                            "member_taxon_ids": ["T01", "T02", "T03"],
                                            "rationale": "Conservative initial stop group.",
                                        },
                                        {
                                            "subsession_id": "s2",
                                            "clade_id": "Proto_B",
                                            "member_taxon_ids": ["T04", "T05", "T06"],
                                            "rationale": "Shared voiced labial group.",
                                        },
                                    ],
                                    "untouched_isolates": [],
                                },
                            ),
                        ),
                        usage=stage_usages["stage1"],
                    )
                ]
            )
        if stage == "stage2":
            stage2_calls += 1
            return _ScriptedProvider(
                [_make_response(content="Subsession done.", usage=stage_usages["stage2"])]
            )
        return _ScriptedProvider(
            [_make_response(content="Stage 3 done.", usage=stage_usages["stage3"])]
        )

    hier = HierarchicalFamilyOrchestrator(
        _ScriptedProvider([]),
        wl,
        hierarchical_threshold=3,
        triage_mode="llm",
        provider_factory=_provider_factory,
        require_explicit_finalize=False,
        run_dir=tmp_path / "hier_run",
        run_id="hier-telem-1",
    )
    res = hier.run()

    assert res.used_hierarchy is True
    assert stage2_calls == 2
    # Total across 1 stage1 + 2 stage2 + 1 stage3 = 4 provider turns
    assert res.total_cost_usd == pytest.approx(0.04 + 2 * 0.03 + 0.05)
    assert res.usage_totals == SessionUsageTotals(
        provider_turn_count=4,
        input_tokens=300 + 2 * 200 + 400,
        cached_input_tokens=50 + 2 * 40 + 100,
        output_tokens=60 + 2 * 50 + 80,
        reasoning_output_tokens=10 + 2 * 15 + 25,
        total_tokens=360 + 2 * 250 + 480,
    )
    # Stitched checkpoint also carries aggregated telemetry
    assert res.checkpoint_path is not None
    loaded_cp = CheckpointStore(res.checkpoint_path).load()
    assert loaded_cp.workspace_session is not None
    assert loaded_cp.workspace_session.cumulative_cost_usd == pytest.approx(res.total_cost_usd)
    assert loaded_cp.workspace_session.usage_totals == res.usage_totals


def test_cli_blind_workspace_run_summary_emits_telemetry_single_resume_and_hierarchical(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CLI blind-workspace writes total_cost_usd, elapsed_seconds & usage_totals to run_summary.json."""
    # 1. Single-session + resume path
    wl = _make_wordlist_input(n_taxa=3, dataset_id="CLI_SINGLE")
    wl_path = tmp_path / "single_wl.json"
    wl_path.write_text(wl.model_dump_json(indent=2), encoding="utf-8")
    ckpt_path = tmp_path / "single_ckpt.json"
    out_path = tmp_path / "single_out.json"

    state = {"phase": 1, "calls": 0}

    def _fake_complete(self: Any, messages: Any, tools: Any, *, tool_choice: str = "auto", **kwargs: Any) -> ProviderResponse:
        state["calls"] += 1
        if state["phase"] == 1:
            if state["calls"] == 1:
                return _make_response(
                    tool_calls=(
                        LLMToolCall(
                            call_id="cli-f1",
                            name="set_board_focus",
                            arguments={"rationale": "Focus T01.", "node_ids": ["T01"]},
                        ),
                    ),
                    usage=ProviderUsage(
                        input_tokens=100,
                        cached_input_tokens=20,
                        output_tokens=30,
                        reasoning_output_tokens=5,
                        total_tokens=130,
                        cost_usd=0.05,
                    ),
                )
            return _make_response(
                content="Pause run 1.",
                usage=ProviderUsage(
                    input_tokens=110,
                    cached_input_tokens=30,
                    output_tokens=10,
                    total_tokens=120,
                    cost_usd=0.02,
                ),
            )
        return _make_response(
            content="Resume run 2 complete.",
            usage=ProviderUsage(
                input_tokens=120,
                cached_input_tokens=40,
                output_tokens=15,
                total_tokens=135,
                cost_usd=0.03,
            ),
        )

    monkeypatch.setattr(LiteLLMProvider, "complete", _fake_complete)

    cli.main(
        [
            "infer",
            "--mode", "blind-workspace",
            "--input", str(wl_path),
            "--model", "openai/test-model",
            "--no-preflight",
            "--max-total-cost-usd", "5.0",
            "--checkpoint", str(ckpt_path),
            "--output", str(out_path),
            "--quiet",
        ]
    )
    summary1 = json.loads((tmp_path / "run_summary.json").read_text(encoding="utf-8"))
    # Turn 1 tool call (0.05) + 3 consecutive no-tool turns (3 * 0.02) = 0.11 across 4 turns
    assert summary1["total_cost_usd"] == pytest.approx(0.11)
    assert isinstance(summary1["elapsed_seconds"], (int, float))
    assert summary1["elapsed_seconds"] >= 0.0
    assert summary1["usage_totals"] == {
        "provider_turn_count": 4,
        "input_tokens": 100 + 3 * 110,
        "cached_input_tokens": 20 + 3 * 30,
        "output_tokens": 30 + 3 * 10,
        "reasoning_output_tokens": 5,
        "total_tokens": 130 + 3 * 120,
    }

    # Resume and verify cumulative totals (zero double-counting!)
    state["phase"] = 2
    cli.main(
        [
            "infer",
            "--mode", "blind-workspace",
            "--input", str(wl_path),
            "--model", "openai/test-model",
            "--no-preflight",
            "--max-total-cost-usd", "5.0",
            "--resume",
            "--checkpoint", str(ckpt_path),
            "--output", str(out_path),
            "--quiet",
        ]
    )
    summary2 = json.loads((tmp_path / "run_summary.json").read_text(encoding="utf-8"))
    # 3 consecutive no-tool turns in run 2 (3 * 0.03 = 0.09) added to prior 0.11 => 0.20
    assert summary2["total_cost_usd"] == pytest.approx(0.20)
    assert summary2["elapsed_seconds"] >= summary1["elapsed_seconds"]
    assert summary2["usage_totals"] == {
        "provider_turn_count": 7,
        "input_tokens": 430 + 3 * 120,
        "cached_input_tokens": 110 + 3 * 40,
        "output_tokens": 60 + 3 * 15,
        "reasoning_output_tokens": 5,
        "total_tokens": 490 + 3 * 135,
    }

    # 2. Hierarchical CLI path (> hierarchical_threshold taxa)
    hier_dir = tmp_path / "hier_cli"
    hier_dir.mkdir()
    wl_hier = _make_wordlist_input(n_taxa=6, dataset_id="CLI_HIER")
    wl_hier_path = hier_dir / "hier_wl.json"
    wl_hier_path.write_text(wl_hier.model_dump_json(indent=2), encoding="utf-8")
    hier_out = hier_dir / "hier_out.json"

    def _fake_hier_complete(
        self: Any, messages: Any, tools: Any, *, tool_choice: str = "auto", **kwargs: Any
    ) -> ProviderResponse:
        return _make_response(
            content="Hierarchical step done.",
            usage=ProviderUsage(
                input_tokens=50,
                cached_input_tokens=10,
                output_tokens=20,
                total_tokens=70,
                cost_usd=0.01,
            ),
        )

    monkeypatch.setattr(LiteLLMProvider, "complete", _fake_hier_complete)
    cli.main(
        [
            "infer",
            "--mode", "blind-workspace",
            "--input", str(wl_hier_path),
            "--model", "openai/test-model",
            "--no-preflight",
            "--hierarchical-threshold", "3",
            "--max-turns", "1",
            "--output", str(hier_out),
            "--quiet",
        ]
    )
    hier_summary = json.loads((hier_dir / "run_summary.json").read_text(encoding="utf-8"))
    assert hier_summary["hierarchical"] is True
    assert hier_summary["total_cost_usd"] > 0.0
    assert hier_summary["elapsed_seconds"] >= 0.0
    assert hier_summary["usage_totals"]["provider_turn_count"] >= 2
    assert hier_summary["usage_totals"]["input_tokens"] == (
        50 * hier_summary["usage_totals"]["provider_turn_count"]
    )
    assert hier_summary["usage_totals"]["cached_input_tokens"] == (
        10 * hier_summary["usage_totals"]["provider_turn_count"]
    )
