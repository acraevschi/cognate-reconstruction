"""Unit and live-replay tests for post-v2 evaluator fixes (Fix 3 export, Fix 4 pinning, Fix 5 tonal rules).

Covers:
1. Fix 3 / Cross-Repo Ingestion & Submission Export:
   - ``SynthPhyloRuleExtensionRecord.citation_tone_extension_triples`` (optional default ``None``, NFC normalization).
   - ``SynthPhyloRunSubmission.declared_ambiguities`` (optional default ``()``, strict list->tuple coercion).
   - ``workspace_to_synthphylo_submission`` propagation of ``declared_ambiguities`` and multi-change emission.
2. Fix 4 / Eliminating False-Clade Multi-Branch Recall Duplication:
   - Step A: Cross-chain 1-to-1 Hungarian pinning of each ``orig_key`` to at most one winning ``(true_branch, true_rule_id)``
     with deterministic ``(max_sim, n_supporting_chains, -min_inf_ord, -min_true_ord, true_branch, true_rule_id)`` tie-break.
   - Shared true ancestor preservation across multiple daughter chains + deduplication of ``remapped_coalesced_matches``.
   - Step B: Residual absorption blocking of already-pinned ``orig_key``s on losing chains & cross-chain Pass-2 rescue
     conflict resolution.
   - Step C: Phase 2 chronology (interacting pairs & Kendall tau-b) strictly over pinned matches (no losing-duplicate leak).
   - Overlapping coalesced unit deduplication per ``(true_branch, true_rule_id)`` without double-counting ``orig_key``.
3. Fix 5 / First-Class Evaluation of Explicit Tonal Rules:
   - ``_extract_step_changes`` & ``_infer_rule_change_segments`` for disyllabic flip-flops, Chao ``REGISTROGENESIS_ONSET``,
     Chao ``TONOGENESIS_CODA``, abstract register rules, and tonal ``COALESCE``.
   - ``_effective_truth_rules_and_extensions`` shared between ``evaluate_branch_rules_axis`` and
     ``_evaluate_branch_rules_with_chains``: explicit ``citation_tone_triples_json``, retroactive ``contour_shift`` /
     ``flip_flop`` (with lexrep recovery) / ``merger`` + ``demoted_to_simple``, and 0-hit unobservable marking.
   - Dual-channel ``true_seg_ext`` + ``true_tone_ext`` scoring & coalescing for ``registrogenesis_onset`` and
     ``tonogenesis_coda`` (pure-seg 0% regression, pure-tone conditioned rescue, unconditioned rejection, mixed union).
   - Pure ``tone_drift`` tier separation in ``_rules_empirically_interact``.
   - 100% bit-for-bit atonal parity invariant + in-memory replay verification across Runs 1–5.
"""

from __future__ import annotations

import json
from pathlib import Path
import unicodedata

import pytest
from pydantic import ValidationError

from cognate_reconstruction.evaluation.synthphylo_eval import (
    SynthPhyloRunSubmission,
    _evaluate_branch_rules_with_chains,
    _infer_rule_change_segments,
    evaluate_synthphylo_reconstruction,
    workspace_to_synthphylo_submission,
)
from cognate_reconstruction.evaluation.synthphylo_rules import (
    InferredBranchRule,
    RuleFormChange,
    _apply_dsl_rule_to_tokens,
    _effective_truth_rules_and_extensions,
    _extract_step_changes,
    _rules_empirically_interact,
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
    SynthPhyloRuleExtensionRecord,
    SynthPhyloRuleExtensions,
    SynthPhyloSimulationEvent,
    SynthPhyloTruthBundle,
    load_synthphylo_truth_bundle,
)
from cognate_reconstruction.rules.forward_engine import ForwardRuleEngine
from cognate_reconstruction.schemas.forward import ForwardRuleOperation
from cognate_reconstruction.schemas.wordlist_input import (
    InputForm,
    TaxonSpec,
    WordlistInput,
)
from cognate_reconstruction.schemas.workspace import (
    NodeProtoLexiconState,
    OrderedSoundRule,
)
from cognate_reconstruction.workspace.state import FamilyWorkspace

_BENCH_ROOT = Path(__file__).resolve().parents[2] / "runs" / "bench_muse_diverse"
_ATONAL100_ROOT = Path(__file__).resolve().parents[2] / "runs" / "bench_10lang_open"


def _make_proto_form(
    node_id: str,
    concept_id: str,
    tokens: tuple[str, ...],
    *,
    form_id: str | None = None,
) -> SynthPhyloProtoForm:
    fid = form_id or f"F_{node_id}_{concept_id}_citation"
    return SynthPhyloProtoForm(
        form_id=fid,
        node_id=node_id,
        concept_id=concept_id,
        tokens=tokens,
        morpheme_slices=(
            SynthPhyloMorphemeSlice(
                morph_id=f"m_{fid}",
                etymon_id=f"E_{concept_id}",
                start_index=1,
                end_index=len(tokens),
                tokens=tokens,
            ),
        ),
        etymon_id=f"E_{concept_id}",
    )


def _make_minimal_truth(
    *,
    family_id: str = "SYNTH_TEST",
    tree_newick: str = "(L01,L02)N00;",
    proto_forms: tuple[SynthPhyloProtoForm, ...] = (),
    rules: tuple[SynthPhyloBranchRule, ...] = (),
    rule_extensions: tuple[SynthPhyloRuleExtensionRecord, ...] | None = (),
    events: tuple[SynthPhyloSimulationEvent, ...] = (),
    node_tone_realizations: dict[str, dict[str, str]] | None = None,
    node_tone_regimes: dict[str, str] | None = None,
    node_tone_domains: dict[str, str] | None = None,
    forms_loans: tuple[SynthPhyloFormLoanTruthRow, ...] = (),
) -> SynthPhyloTruthBundle:
    leaf_ids = sorted(
        {
            tok.strip()
            for tok in tree_newick.replace("(", " ")
            .replace(")", " ")
            .replace(",", " ")
            .replace(";", " ")
            .split()
            if tok.strip().startswith("L")
        }
    )
    return SynthPhyloTruthBundle(
        bundle_root="/tmp/synth_test",
        truth_dir="/tmp/synth_test/truth",
        family_id=family_id,
        tree_newick=tree_newick,
        proto_lexicons=SynthPhyloProtoLexicons(
            schema_version="synthphylo-truth-v1.1",
            family_id=family_id,
            dataset_id=family_id,
            root_node_id="N00",
            newick=tree_newick,
            proto_forms=proto_forms,
            blind_leaf_id_map={lid: lid for lid in leaf_ids},
            node_tone_realizations=node_tone_realizations or {},
            node_tone_regimes=node_tone_regimes or {},
            node_tone_domains=node_tone_domains or {},
        ),
        branch_rules=SynthPhyloBranchRulesFile(
            schema_version="synthphylo-truth-v1.1",
            family_id=family_id,
            rules=rules,
        ),
        rule_extensions=(
            SynthPhyloRuleExtensions(
                schema_version="synthphylo-truth-v1.1",
                family_id=family_id,
                dataset_id=family_id,
                rule_extensions=rule_extensions,
            )
            if rule_extensions is not None
            else None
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


# ---------------------------------------------------------------------------
# 1. Fix 3 & Cross-Repo Ingestion Schema
# ---------------------------------------------------------------------------


def test_synthphylo_rule_extension_record_citation_tone_triples_optional_and_nfc() -> None:
    """``citation_tone_extension_triples`` defaults to ``None`` and NFC-normalizes strings."""
    rec_legacy = SynthPhyloRuleExtensionRecord.model_validate(
        {
            "branch_id": "N00->N01",
            "rule_id": "R1",
            "step_order": 0,
            "operation": "substitute",
            "extension_triples": [["C1", "p", "f"]],
            "citation_extension_triples": [["C1", "p", "f"]],
        }
    )
    assert rec_legacy.citation_tone_extension_triples is None

    nfd_a = unicodedata.normalize("NFD", "á")
    rec_tonal = SynthPhyloRuleExtensionRecord.model_validate_json(
        json.dumps(
            {
                "branch_id": "N00->N01",
                "rule_id": "R_REG",
                "step_order": 1,
                "operation": "registrogenesis_onset",
                "extension_triples": [["C1", "b", "pʰ"]],
                "citation_extension_triples": [["C1", "b", "pʰ"]],
                "citation_tone_extension_triples": [
                    ["C1", "²²", "¹³"],
                    ["C2", "Ø", "⁴⁴"],
                    [f"C_{nfd_a}", "³³", "⁴⁴"],
                ],
            }
        )
    )
    assert rec_tonal.citation_tone_extension_triples == (
        ("C1", "²²", "¹³"),
        ("C2", "Ø", "⁴⁴"),
        (unicodedata.normalize("NFC", f"C_{nfd_a}"), "³³", "⁴⁴"),
    )


def test_submission_declared_ambiguities_default_and_list_coercion() -> None:
    """``SynthPhyloRunSubmission.declared_ambiguities`` defaults to ``()`` and coerces ``list[str]``."""
    sub_default = SynthPhyloRunSubmission(
        dataset_id="FAM_1",
        inferred_newick="(L01,L02)Root;",
    )
    assert sub_default.declared_ambiguities == ()

    # JSON round-trip with list payload
    raw_json = json.dumps(
        {
            "dataset_id": "FAM_1",
            "inferred_newick": "(L01,L02)Root;",
            "root_ambiguity_declared": True,
            "declared_ambiguities": [
                "Root placement between L01 and L02 is equally parsimonious.",
                "Polytomy retained at Root.",
            ],
        }
    )
    sub_json = SynthPhyloRunSubmission.model_validate_json(raw_json)
    assert sub_json.declared_ambiguities == (
        "Root placement between L01 and L02 is equally parsimonious.",
        "Polytomy retained at Root.",
    )

    # Python dict validation with list[str] under strict=True
    sub_dict = SynthPhyloRunSubmission.model_validate(json.loads(raw_json))
    assert sub_dict.declared_ambiguities == sub_json.declared_ambiguities

    # Invalid element type still rejected under strict=True
    with pytest.raises(ValidationError):
        SynthPhyloRunSubmission.model_validate(
            {
                "dataset_id": "FAM_1",
                "inferred_newick": "(L01,L02)Root;",
                "declared_ambiguities": [123],
            }
        )


def test_workspace_to_synthphylo_submission_exports_declared_ambiguities_and_multi_changes() -> None:
    """``workspace_to_synthphylo_submission`` exports ``declared_ambiguities`` and multi-change tonal rules."""
    concepts = tuple(f"C{i}" for i in range(1, 11))
    forms_list: list[InputForm] = [
        InputForm(
            form_id="L01_C1",
            taxon_id="L01",
            concept_id="C1",
            segments=("p", "a", "⁴⁴", "t", "a", "¹³"),
        ),
        InputForm(
            form_id="L01_C2",
            taxon_id="L01",
            concept_id="C2",
            segments=("pʰ", "a", "¹³"),
        ),
        InputForm(
            form_id="L02_C1",
            taxon_id="L02",
            concept_id="C1",
            segments=("p", "a", "¹³", "t", "a", "⁴⁴"),
        ),
        InputForm(
            form_id="L02_C2",
            taxon_id="L02",
            concept_id="C2",
            segments=("b", "a", "²²"),
        ),
    ]
    for cid in concepts[2:]:
        forms_list.append(
            InputForm(form_id=f"L01_{cid}", taxon_id="L01", concept_id=cid, segments=("m", "a", "³³"))
        )
        forms_list.append(
            InputForm(form_id=f"L02_{cid}", taxon_id="L02", concept_id=cid, segments=("m", "a", "³³"))
        )
    wl = WordlistInput(
        dataset_id="SYNTH_WS_TONE",
        taxa=(TaxonSpec(taxon_id="L01"), TaxonSpec(taxon_id="L02")),
        concept_ids=concepts,
        forms=tuple(forms_list),
    )
    ws = FamilyWorkspace(wl)
    root_lex = NodeProtoLexiconState(
        node_id="Root",
        committed_at_rev=0,
        proto_forms_by_concept={
            "C1": ("p", "a", "¹³", "t", "a", "⁴⁴"),
            "C2": ("b", "a", "²²"),
        },
        reconstructed_concept_count=2,
        total_target_concepts=2,
        unaccounted_column_rate=0.0,
    )
    r_flip = OrderedSoundRule(
        rule_id="r_flip",
        operation="substitute",
        dsl="{¹³, ⁴⁴} > {⁴⁴, ¹³}",
    )
    r_reg = OrderedSoundRule(
        rule_id="r_reg",
        operation="registrogenesis_onset",
        dsl=(
            "REGISTROGENESIS_ONSET: {b, d} > {pʰ, tʰ} / _ @onset "
            "& REGISTER:=L & TONE_SPLIT_H:={²²>³⁵} & TONE_SPLIT_L:={²²>¹³}"
        ),
    )
    ws.commit_mutation(
        "test_setup",
        "Populate Root proto-forms, tonal branch rules, and declared ambiguities.",
        lambda snap, _alloc: snap.model_copy(
            update={
                "node_proto_lexicons": {"Root": root_lex},
                "branch_rules": {"Root->L01": (r_flip, r_reg)},
                "root_ambiguity_declared": True,
                "declared_ambiguities": ("Root tie between L01 and L02",),
            }
        ),
    )
    sub = workspace_to_synthphylo_submission(ws)
    assert sub.declared_ambiguities == ("Root tie between L01 and L02",)
    assert sub.root_ambiguity_declared is True

    by_rid = {r.rule_id: r for r in sub.branch_rules}
    flip_pairs = {
        (c.concept_id, c.source_segment, c.target_segment)
        for c in by_rid["r_flip"].affected_form_changes
    }
    assert flip_pairs == {("C1", "¹³", "⁴⁴"), ("C1", "⁴⁴", "¹³")}

    reg_pairs = {
        (c.concept_id, c.source_segment, c.target_segment)
        for c in by_rid["r_reg"].affected_form_changes
    }
    assert ("C2", "b", "pʰ") in reg_pairs
    assert ("C2", "²²", "¹³") in reg_pairs


# ---------------------------------------------------------------------------
# 2. Fix 4: Cross-Chain False-Clade Pinning, Shared Ancestor & Chronology
# ---------------------------------------------------------------------------


def test_fix4_divergent_false_clade_rule_pinned_to_single_winning_target() -> None:
    """A single rule on an unmatched false clade W matches at most ONE divergent true rule."""
    # True tree: star (L01, L02)N00 with parallel o > u on both leaves (higher overlap on L01).
    r_l1 = SynthPhyloBranchRule(
        branch_id="N00->L01",
        rule_id="R_L01",
        step_order=0,
        time_from_root_ky=0.5,
        rule_family="vowel_shift",
        operation="substitute",
        target_symbols=("o",),
        explicit_mapping={"o": "u"},
        dsl_projection="o > u",
        affected_form_count=4,
    )
    r_l2 = SynthPhyloBranchRule(
        branch_id="N00->L02",
        rule_id="R_L02",
        step_order=0,
        time_from_root_ky=0.5,
        rule_family="vowel_shift",
        operation="substitute",
        target_symbols=("o",),
        explicit_mapping={"o": "u"},
        dsl_projection="o > u",
        affected_form_count=5,
    )
    ext_l1 = SynthPhyloRuleExtensionRecord(
        branch_id="N00->L01",
        rule_id="R_L01",
        step_order=0,
        operation="substitute",
        affected_concept_ids=("C1", "C2", "C3", "C4"),
        extension_triples=(
            ("C1", "o", "u"),
            ("C2", "o", "u"),
            ("C3", "o", "u"),
            ("C4", "o", "u"),
        ),
        citation_affected_concept_ids=("C1", "C2", "C3", "C4"),
        citation_extension_triples=(
            ("C1", "o", "u"),
            ("C2", "o", "u"),
            ("C3", "o", "u"),
            ("C4", "o", "u"),
        ),
    )
    ext_l2 = SynthPhyloRuleExtensionRecord(
        branch_id="N00->L02",
        rule_id="R_L02",
        step_order=0,
        operation="substitute",
        affected_concept_ids=("C1", "C2", "C3", "C5", "C6"),
        extension_triples=(
            ("C1", "o", "u"),
            ("C2", "o", "u"),
            ("C3", "o", "u"),
            ("C5", "o", "u"),
            ("C6", "o", "u"),
        ),
        citation_affected_concept_ids=("C1", "C2", "C3", "C5", "C6"),
        citation_extension_triples=(
            ("C1", "o", "u"),
            ("C2", "o", "u"),
            ("C3", "o", "u"),
            ("C5", "o", "u"),
            ("C6", "o", "u"),
        ),
    )
    truth = _make_minimal_truth(
        tree_newick="(L01,L02,L03)N00;",
        rules=(r_l1, r_l2),
        rule_extensions=(ext_l1, ext_l2),
    )

    # False clade W=(L01, L02) with ONE rule r1 covering C1..C4 (Dice=1.00 on L01 vs 0.667 on L02)
    r1 = InferredBranchRule(
        rule_id="r1",
        parent_id="Root",
        child_id="W",
        step_order=0,
        operation="substitute",
        dsl="o > u",
        affected_form_changes=tuple(
            RuleFormChange(
                concept_id=cid,
                before_tokens=("p", "o"),
                after_tokens=("p", "u"),
                source_segment="o",
                target_segment="u",
            )
            for cid in ("C1", "C2", "C3", "C4")
        ),
    )

    res = _evaluate_branch_rules_with_chains(
        truth=truth,
        inferred_rules=(r1,),
        branch_to_true_path={
            ("Root", "L01"): ("N00->L01",),
            ("Root", "L02"): ("N00->L02",),
        },
        branch_chains={
            ("Root", "L01"): (("Root", "W"), ("W", "L01")),
            ("Root", "L02"): (("Root", "W"), ("W", "L02")),
        },
        inferred_node_proto_forms={},
        matched_node_map={"Root": "N00", "L01": "L01", "L02": "L02"},
        forward_leaf_predictions={},
        match_threshold=0.50,
    )

    # r1 must match ONLY its winning target R_L01 (1/2 recall, NOT 2/2!)
    assert res.rule_extension_overall.true_positives == 1
    assert res.rule_extension_overall.recall == pytest.approx(0.5)
    assert res.rule_extension_overall.precision == pytest.approx(1.0)
    assert res.coalesced_matched_truth_count == 1
    assert res.coalesced_extensional_recall == pytest.approx(0.5)
    assert len(res.matched_rules) == 1
    assert res.matched_rules[0].true_rule_id == "R_L01"
    assert len(res.coalesced_matches) == 1
    assert res.coalesced_matches[0].true_rule_id == "R_L01"


def test_fix4_shared_ancestor_preserved_tiebreak_by_chain_count_and_dedup() -> None:
    """Shared true ancestor matches survive on all daughter chains, beat 1-chain ties, and dedup cleanly."""
    # True tree: ((L01, L02)N01, L03)N00
    # N00->N01 has R_ANC (2 chains: L01 & L02); N00->L03 has R_L03 (1 chain: L03) — exact same Dice!
    triples = (("C1", "o", "u"), ("C2", "o", "u"), ("C3", "o", "u"))
    r_anc = SynthPhyloBranchRule(
        branch_id="N00->N01",
        rule_id="R_ANC",
        step_order=0,
        time_from_root_ky=0.3,
        rule_family="vowel_shift",
        operation="substitute",
        target_symbols=("o",),
        explicit_mapping={"o": "u"},
        dsl_projection="o > u",
        affected_form_count=3,
    )
    r_d1 = SynthPhyloBranchRule(
        branch_id="N01->L01",
        rule_id="R_D1",
        step_order=0,
        time_from_root_ky=0.7,
        rule_family="vowel_shift",
        operation="substitute",
        target_symbols=("u",),
        explicit_mapping={"u": "y"},
        dsl_projection="u > y",
        affected_form_count=3,
    )
    r_l3 = SynthPhyloBranchRule(
        branch_id="N00->L03",
        rule_id="R_L03",
        step_order=0,
        time_from_root_ky=0.4,
        rule_family="vowel_shift",
        operation="substitute",
        target_symbols=("o",),
        explicit_mapping={"o": "u"},
        dsl_projection="o > u",
        affected_form_count=3,
    )
    ext_anc = SynthPhyloRuleExtensionRecord(
        branch_id="N00->N01",
        rule_id="R_ANC",
        step_order=0,
        operation="substitute",
        affected_concept_ids=("C1", "C2", "C3"),
        extension_triples=triples,
        citation_affected_concept_ids=("C1", "C2", "C3"),
        citation_extension_triples=triples,
    )
    ext_d1 = SynthPhyloRuleExtensionRecord(
        branch_id="N01->L01",
        rule_id="R_D1",
        step_order=0,
        operation="substitute",
        affected_concept_ids=("C1", "C2", "C3"),
        extension_triples=(("C1", "u", "y"), ("C2", "u", "y"), ("C3", "u", "y")),
        citation_affected_concept_ids=("C1", "C2", "C3"),
        citation_extension_triples=(("C1", "u", "y"), ("C2", "u", "y"), ("C3", "u", "y")),
    )
    ext_l3 = SynthPhyloRuleExtensionRecord(
        branch_id="N00->L03",
        rule_id="R_L03",
        step_order=0,
        operation="substitute",
        affected_concept_ids=("C1", "C2", "C3"),
        extension_triples=triples,
        citation_affected_concept_ids=("C1", "C2", "C3"),
        citation_extension_triples=triples,
    )
    proto_n00 = tuple(
        _make_proto_form("N00", c, ("p", "o")) for c in ("C1", "C2", "C3")
    )
    proto_n01 = tuple(
        _make_proto_form("N01", c, ("p", "u")) for c in ("C1", "C2", "C3")
    )
    truth = _make_minimal_truth(
        tree_newick="((L01,L02)N01,L03)N00;",
        proto_forms=proto_n00 + proto_n01,
        rules=(r_anc, r_d1, r_l3),
        rule_extensions=(ext_anc, ext_d1, ext_l3),
    )

    # Unmatched false clade W = (L01, L02, L03) with r_shared (o>u) + W->L01 r_d1 (u>y)
    r_shared = InferredBranchRule(
        rule_id="r_shared",
        parent_id="Root",
        child_id="W",
        step_order=0,
        operation="substitute",
        dsl="o > u",
        affected_form_changes=tuple(
            RuleFormChange(
                concept_id=c,
                before_tokens=("p", "o"),
                after_tokens=("p", "u"),
                source_segment="o",
                target_segment="u",
            )
            for c in ("C1", "C2", "C3")
        ),
    )
    r_inf_d1 = InferredBranchRule(
        rule_id="r_d1",
        parent_id="W",
        child_id="L01",
        step_order=0,
        operation="substitute",
        dsl="u > y",
        affected_form_changes=tuple(
            RuleFormChange(
                concept_id=c,
                before_tokens=("p", "u"),
                after_tokens=("p", "y"),
                source_segment="u",
                target_segment="y",
            )
            for c in ("C1", "C2", "C3")
        ),
    )

    res = _evaluate_branch_rules_with_chains(
        truth=truth,
        inferred_rules=(r_shared, r_inf_d1),
        branch_to_true_path={
            ("Root", "L01"): ("N00->N01", "N01->L01"),
            ("Root", "L02"): ("N00->N01", "N01->L02"),
            ("Root", "L03"): ("N00->L03",),
        },
        branch_chains={
            ("Root", "L01"): (("Root", "W"), ("W", "L01")),
            ("Root", "L02"): (("Root", "W"), ("W", "L02")),
            ("Root", "L03"): (("Root", "W"), ("W", "L03")),
        },
        inferred_node_proto_forms={},
        matched_node_map={"Root": "N00", "L01": "L01", "L02": "L02", "L03": "L03"},
        forward_leaf_predictions={},
        match_threshold=0.50,
    )

    # Tie-breaker: R_ANC (2 supporting chains) beats R_L03 (1 chain) at identical sim=1.0!
    matched_true_ids = {m.true_rule_id for m in res.matched_rules}
    assert matched_true_ids == {"R_ANC", "R_D1"}
    # Chronology pair (R_ANC: o>u, R_D1: u>y) on Root->L01 is preserved and concordant!
    assert res.matched_interacting_pair_count == 1
    assert res.concordant_interacting_pair_count == 1
    # Coalesced matches are deduplicated (1 entry for R_ANC, 1 for R_D1, not 2 for R_ANC!)
    assert len(res.coalesced_matches) == 2
    assert res.coalesced_matched_truth_count == 2


def test_fix4_losing_duplicate_excluded_from_phase2_chronology_pairs() -> None:
    """A losing cross-chain duplicate match must NEVER inflate Phase 2 interacting chronology pairs."""
    # On N00->L01: R_L1_A (u>o, 4 concepts -> Dice 1.0 with r1) — WINNER for r1!
    # On N00->L02: R_L2_A (u>o, 6 concepts -> Dice 0.80 with r1, LOSER!) feeds R_L2_B (o>oː, matched by r2).
    r_l1_a = SynthPhyloBranchRule(
        branch_id="N00->L01",
        rule_id="R_L1_A",
        step_order=0,
        time_from_root_ky=0.3,
        rule_family="vowel_shift",
        operation="substitute",
        target_symbols=("u",),
        explicit_mapping={"u": "o"},
        dsl_projection="u > o",
        affected_form_count=4,
    )
    r_l2_a = SynthPhyloBranchRule(
        branch_id="N00->L02",
        rule_id="R_L2_A",
        step_order=0,
        time_from_root_ky=0.3,
        rule_family="vowel_shift",
        operation="substitute",
        target_symbols=("u",),
        explicit_mapping={"u": "o"},
        dsl_projection="u > o",
        affected_form_count=6,
    )
    r_l2_b = SynthPhyloBranchRule(
        branch_id="N00->L02",
        rule_id="R_L2_B",
        step_order=1,
        time_from_root_ky=0.6,
        rule_family="vowel_shift",
        operation="substitute",
        target_symbols=("o",),
        explicit_mapping={"o": "oː"},
        dsl_projection="o > oː",
        affected_form_count=4,
    )
    c4 = ("C1", "C2", "C3", "C4")
    c6 = ("C1", "C2", "C3", "C4", "C5", "C6")
    truth = _make_minimal_truth(
        tree_newick="(L01,L02,L03)N00;",
        proto_forms=tuple(_make_proto_form("N00", c, ("p", "u")) for c in c6),
        rules=(r_l1_a, r_l2_a, r_l2_b),
        rule_extensions=(
            SynthPhyloRuleExtensionRecord(
                branch_id="N00->L01",
                rule_id="R_L1_A",
                step_order=0,
                operation="substitute",
                affected_concept_ids=c4,
                extension_triples=tuple((c, "u", "o") for c in c4),
                citation_affected_concept_ids=c4,
                citation_extension_triples=tuple((c, "u", "o") for c in c4),
            ),
            SynthPhyloRuleExtensionRecord(
                branch_id="N00->L02",
                rule_id="R_L2_A",
                step_order=0,
                operation="substitute",
                affected_concept_ids=c6,
                extension_triples=tuple((c, "u", "o") for c in c6),
                citation_affected_concept_ids=c6,
                citation_extension_triples=tuple((c, "u", "o") for c in c6),
            ),
            SynthPhyloRuleExtensionRecord(
                branch_id="N00->L02",
                rule_id="R_L2_B",
                step_order=1,
                operation="substitute",
                affected_concept_ids=c4,
                extension_triples=tuple((c, "o", "oː") for c in c4),
                citation_affected_concept_ids=c4,
                citation_extension_triples=tuple((c, "o", "oː") for c in c4),
            ),
        ),
    )

    r1 = InferredBranchRule(
        rule_id="r1",
        parent_id="Root",
        child_id="W",
        step_order=0,
        operation="substitute",
        dsl="u > o",
        affected_form_changes=tuple(
            RuleFormChange(
                concept_id=c,
                before_tokens=("p", "u"),
                after_tokens=("p", "o"),
                source_segment="u",
                target_segment="o",
            )
            for c in c4
        ),
    )
    r2 = InferredBranchRule(
        rule_id="r2",
        parent_id="W",
        child_id="L02",
        step_order=0,
        operation="substitute",
        dsl="o > oː",
        affected_form_changes=tuple(
            RuleFormChange(
                concept_id=c,
                before_tokens=("p", "o"),
                after_tokens=("p", "oː"),
                source_segment="o",
                target_segment="oː",
            )
            for c in c4
        ),
    )

    res = _evaluate_branch_rules_with_chains(
        truth=truth,
        inferred_rules=(r1, r2),
        branch_to_true_path={
            ("Root", "L01"): ("N00->L01",),
            ("Root", "L02"): ("N00->L02",),
        },
        branch_chains={
            ("Root", "L01"): (("Root", "W"), ("W", "L01")),
            ("Root", "L02"): (("Root", "W"), ("W", "L02")),
        },
        inferred_node_proto_forms={},
        matched_node_map={"Root": "N00", "L01": "L01", "L02": "L02"},
        forward_leaf_predictions={},
        match_threshold=0.50,
    )

    # (R_L2_A, R_L2_B) is empirically interacting (u>o feeds o>oː), so interacting_pair_count == 1,
    # but r1 pinned to R_L1_A (not R_L2_A) -> matched_interacting_pair_count MUST be 0!
    assert res.interacting_pair_count == 1
    assert res.matched_interacting_pair_count == 0
    assert res.coalesced_matched_interacting_pair_count == 0
    assert {m.true_rule_id for m in res.matched_rules} == {"R_L1_A", "R_L2_B"}


def test_fix4_residual_absorption_pinning_blocks_and_resolves_cross_chain_rescues() -> None:
    """Step B blocks pinned orig_keys on losing chains and resolves cross-chain Pass-2 rescue conflicts."""
    # Case 1 (Pass-2 rescue conflict):
    # False clade W has r_p (p>f, 3 triples) — below 0.50 alone against BOTH 10-triple series rules
    # T_L1 ({p,t,k}>{f,θ,x}, 10 triples on N00->L01) and T_L2 ({p,t,k}>{f,θ,x}, 10 triples on N00->L02).
    # W->L01 has r_tk1 (t>θ + k>x, 7 triples) -> combined with r_p gives Dice 1.00 on T_L1 (WINNER!).
    # W->L02 has r_t2 (t>θ, 3 triples) -> combined with r_p gives Dice 0.75 on T_L2 (LOSER!).
    # After dropping r_p from T_L2, r_t2 alone has 3/10 (Dice 0.462 < 0.50) -> T_L2 rescue MUST be dropped!
    p_triples = (("C1", "p", "f"), ("C2", "p", "f"), ("C3", "p", "f"))
    t_triples = (("C4", "t", "θ"), ("C5", "t", "θ"), ("C6", "t", "θ"))
    k_triples = (("C7", "k", "x"), ("C8", "k", "x"), ("C9", "k", "x"), ("C10", "k", "x"))
    all_10 = p_triples + t_triples + k_triples
    c10 = tuple(f"C{i}" for i in range(1, 11))

    r_t1 = SynthPhyloBranchRule(
        branch_id="N00->L01",
        rule_id="T_L1",
        step_order=0,
        time_from_root_ky=0.4,
        rule_family="lenition",
        operation="substitute",
        target_symbols=("p", "t", "k"),
        explicit_mapping={"p": "f", "t": "θ", "k": "x"},
        dsl_projection="{p, t, k} > {f, θ, x}",
        affected_form_count=10,
    )
    r_t2 = SynthPhyloBranchRule(
        branch_id="N00->L02",
        rule_id="T_L2",
        step_order=0,
        time_from_root_ky=0.4,
        rule_family="lenition",
        operation="substitute",
        target_symbols=("p", "t", "k"),
        explicit_mapping={"p": "f", "t": "θ", "k": "x"},
        dsl_projection="{p, t, k} > {f, θ, x}",
        affected_form_count=10,
    )
    truth = _make_minimal_truth(
        tree_newick="(L01,L02,L03)N00;",
        rules=(r_t1, r_t2),
        rule_extensions=(
            SynthPhyloRuleExtensionRecord(
                branch_id="N00->L01",
                rule_id="T_L1",
                step_order=0,
                operation="substitute",
                affected_concept_ids=c10,
                extension_triples=all_10,
                citation_affected_concept_ids=c10,
                citation_extension_triples=all_10,
            ),
            SynthPhyloRuleExtensionRecord(
                branch_id="N00->L02",
                rule_id="T_L2",
                step_order=0,
                operation="substitute",
                affected_concept_ids=c10,
                extension_triples=all_10,
                citation_affected_concept_ids=c10,
                citation_extension_triples=all_10,
            ),
        ),
    )

    def _mk_changes(triples: tuple[tuple[str, str, str], ...]) -> tuple[RuleFormChange, ...]:
        return tuple(
            RuleFormChange(
                concept_id=cid,
                before_tokens=(b, "a"),
                after_tokens=(a, "a"),
                source_segment=b,
                target_segment=a,
            )
            for cid, b, a in triples
        )

    inf_rules = (
        InferredBranchRule(
            rule_id="r_p",
            parent_id="Root",
            child_id="W",
            step_order=0,
            operation="substitute",
            dsl="p > f",
            affected_form_changes=_mk_changes(p_triples),
        ),
        InferredBranchRule(
            rule_id="r_tk1",
            parent_id="W",
            child_id="L01",
            step_order=0,
            operation="substitute",
            dsl="{t, k} > {θ, x}",
            affected_form_changes=_mk_changes(t_triples + k_triples),
        ),
        InferredBranchRule(
            rule_id="r_t2",
            parent_id="W",
            child_id="L02",
            step_order=0,
            operation="substitute",
            dsl="t > θ",
            affected_form_changes=_mk_changes(t_triples),
        ),
    )

    res = _evaluate_branch_rules_with_chains(
        truth=truth,
        inferred_rules=inf_rules,
        branch_to_true_path={
            ("Root", "L01"): ("N00->L01",),
            ("Root", "L02"): ("N00->L02",),
        },
        branch_chains={
            ("Root", "L01"): (("Root", "W"), ("W", "L01")),
            ("Root", "L02"): (("Root", "W"), ("W", "L02")),
        },
        inferred_node_proto_forms={},
        matched_node_map={"Root": "N00", "L01": "L01", "L02": "L02"},
        forward_leaf_predictions={},
        match_threshold=0.50,
    )

    # r_tk1 alone matched T_L1 in Phase 1 (7/10 -> Dice 0.824), then absorbed r_p (Dice 1.00).
    # On L02, r_p cannot be absorbed/rescued into T_L2 -> ONLY T_L1 is coalesced!
    assert res.coalesced_matched_truth_count == 1
    assert len(res.coalesced_matches) == 1
    assert res.coalesced_matches[0].true_rule_id == "T_L1"
    assert set(res.coalesced_matches[0].constituent_rule_ids) == {"r_p", "r_tk1"}
    assert res.coalesced_matches[0].similarity == pytest.approx(1.0)


def test_fix4_pure_pass2_rescue_conflict_drops_subthreshold_loser() -> None:
    """When an unpinned orig_key is rescued into two divergent true rules in Pass 2, only the winner keeps it."""
    # Each rule has 12 triples. Every individual inferred rule has 3/12 -> Dice 2*3/15 = 0.40 < 0.50 (0 Phase-1 matches!).
    # Root->W: r_p (3 triples)
    # W->L01: r_t1 (3 triples) + r_k1 (3 triples) -> rescues T_L1 at Dice 18/21 = 0.857 (WINNER!)
    # W->L02: r_t2 (3 triples) -> rescues T_L2 at Dice 12/18 = 0.667 (LOSER! Without r_p, r_t2 alone is 0.40 < 0.50 -> dropped!)
    p_triples = (("C1", "p", "f"), ("C2", "p", "f"), ("C3", "p", "f"))
    t_triples = (("C4", "t", "θ"), ("C5", "t", "θ"), ("C6", "t", "θ"))
    k_triples = (("C7", "k", "x"), ("C8", "k", "x"), ("C9", "k", "x"))
    q_triples = (("C10", "q", "χ"), ("C11", "q", "χ"), ("C12", "q", "χ"))
    all_12 = p_triples + t_triples + k_triples + q_triples
    c12 = tuple(f"C{i}" for i in range(1, 13))

    truth = _make_minimal_truth(
        tree_newick="(L01,L02,L03)N00;",
        rules=(
            SynthPhyloBranchRule(
                branch_id="N00->L01",
                rule_id="T_L1",
                step_order=0,
                time_from_root_ky=0.4,
                rule_family="lenition",
                operation="substitute",
                target_symbols=("p", "t", "k", "q"),
                explicit_mapping={"p": "f", "t": "θ", "k": "x", "q": "χ"},
                dsl_projection="{p, t, k, q} > {f, θ, x, χ}",
                affected_form_count=12,
            ),
            SynthPhyloBranchRule(
                branch_id="N00->L02",
                rule_id="T_L2",
                step_order=0,
                time_from_root_ky=0.4,
                rule_family="lenition",
                operation="substitute",
                target_symbols=("p", "t", "k", "q"),
                explicit_mapping={"p": "f", "t": "θ", "k": "x", "q": "χ"},
                dsl_projection="{p, t, k, q} > {f, θ, x, χ}",
                affected_form_count=12,
            ),
        ),
        rule_extensions=(
            SynthPhyloRuleExtensionRecord(
                branch_id="N00->L01",
                rule_id="T_L1",
                step_order=0,
                operation="substitute",
                affected_concept_ids=c12,
                extension_triples=all_12,
                citation_affected_concept_ids=c12,
                citation_extension_triples=all_12,
            ),
            SynthPhyloRuleExtensionRecord(
                branch_id="N00->L02",
                rule_id="T_L2",
                step_order=0,
                operation="substitute",
                affected_concept_ids=c12,
                extension_triples=all_12,
                citation_affected_concept_ids=c12,
                citation_extension_triples=all_12,
            ),
        ),
    )

    def _mk_changes(triples: tuple[tuple[str, str, str], ...]) -> tuple[RuleFormChange, ...]:
        return tuple(
            RuleFormChange(
                concept_id=cid,
                before_tokens=(b, "a"),
                after_tokens=(a, "a"),
                source_segment=b,
                target_segment=a,
            )
            for cid, b, a in triples
        )

    inf_rules = (
        InferredBranchRule(
            rule_id="r_p",
            parent_id="Root",
            child_id="W",
            step_order=0,
            operation="substitute",
            dsl="p > f",
            affected_form_changes=_mk_changes(p_triples),
        ),
        InferredBranchRule(
            rule_id="r_t1",
            parent_id="W",
            child_id="L01",
            step_order=0,
            operation="substitute",
            dsl="t > θ",
            affected_form_changes=_mk_changes(t_triples),
        ),
        InferredBranchRule(
            rule_id="r_k1",
            parent_id="W",
            child_id="L01",
            step_order=1,
            operation="substitute",
            dsl="k > x",
            affected_form_changes=_mk_changes(k_triples),
        ),
        InferredBranchRule(
            rule_id="r_t2",
            parent_id="W",
            child_id="L02",
            step_order=0,
            operation="substitute",
            dsl="t > θ",
            affected_form_changes=_mk_changes(t_triples),
        ),
    )

    res = _evaluate_branch_rules_with_chains(
        truth=truth,
        inferred_rules=inf_rules,
        branch_to_true_path={
            ("Root", "L01"): ("N00->L01",),
            ("Root", "L02"): ("N00->L02",),
        },
        branch_chains={
            ("Root", "L01"): (("Root", "W"), ("W", "L01")),
            ("Root", "L02"): (("Root", "W"), ("W", "L02")),
        },
        inferred_node_proto_forms={},
        matched_node_map={"Root": "N00", "L01": "L01", "L02": "L02"},
        forward_leaf_predictions={},
        match_threshold=0.50,
    )

    # Zero 1-to-1 matches, exactly ONE rescued coalesced match (T_L1), T_L2 dropped!
    assert res.rule_extension_overall.true_positives == 0
    assert res.coalesced_matched_truth_count == 1
    assert len(res.coalesced_matches) == 1
    assert res.coalesced_matches[0].true_rule_id == "T_L1"
    assert res.coalesced_matches[0].was_rescued is True
    assert set(res.coalesced_matches[0].constituent_rule_ids) == {"r_p", "r_t1", "r_k1"}


def test_fix4_overlapping_coalesced_units_for_same_true_rule_no_double_count() -> None:
    """When two chains form overlapping coalesced units ({r1, r2} vs {r1}) for the same T*, keep only the higher-sim unit."""
    # True ancestor N00->N01 has T_ANC ({p, t} > {f, θ}, 10 triples: 7 p>f + 3 t>θ).
    # Submission has unmatched clade W = (L01, L02) with shared Root->W: r_p (7 p>f -> Dice 0.824)
    # and leaf W->L01: r_t (3 t>θ -> expands {r_p, r_t} to Dice 1.00 on chain Root->L01, while
    # chain Root->L02 has only {r_p} at Dice 0.824).
    # Both target the SAME (N00->N01, T_ANC) and overlap on r_p -> keep ONLY {r_p, r_t} (Dice 1.00),
    # so r_p is NOT double-counted in coalesced_distinct_units (unit count == 1, NOT 2!).
    p7 = tuple((f"C{i}", "p", "f") for i in range(1, 8))
    t3 = tuple((f"C{i}", "t", "θ") for i in range(8, 11))
    all_10 = p7 + t3
    c10 = tuple(f"C{i}" for i in range(1, 11))

    truth = _make_minimal_truth(
        tree_newick="((L01,L02)N01,L03)N00;",
        rules=(
            SynthPhyloBranchRule(
                branch_id="N00->N01",
                rule_id="T_ANC",
                step_order=0,
                time_from_root_ky=0.3,
                rule_family="lenition",
                operation="substitute",
                target_symbols=("p", "t"),
                explicit_mapping={"p": "f", "t": "θ"},
                dsl_projection="{p, t} > {f, θ}",
                affected_form_count=10,
            ),
        ),
        rule_extensions=(
            SynthPhyloRuleExtensionRecord(
                branch_id="N00->N01",
                rule_id="T_ANC",
                step_order=0,
                operation="substitute",
                affected_concept_ids=c10,
                extension_triples=all_10,
                citation_affected_concept_ids=c10,
                citation_extension_triples=all_10,
            ),
        ),
    )

    inf_rules = (
        InferredBranchRule(
            rule_id="r_p",
            parent_id="Root",
            child_id="W",
            step_order=0,
            operation="substitute",
            dsl="p > f",
            affected_form_changes=tuple(
                RuleFormChange(concept_id=c, source_segment=b, target_segment=a)
                for c, b, a in p7
            ),
        ),
        InferredBranchRule(
            rule_id="r_t",
            parent_id="W",
            child_id="L01",
            step_order=0,
            operation="substitute",
            dsl="t > θ",
            affected_form_changes=tuple(
                RuleFormChange(concept_id=c, source_segment=b, target_segment=a)
                for c, b, a in t3
            ),
        ),
    )

    res = _evaluate_branch_rules_with_chains(
        truth=truth,
        inferred_rules=inf_rules,
        branch_to_true_path={
            ("Root", "L01"): ("N00->N01", "N01->L01"),
            ("Root", "L02"): ("N00->N01", "N01->L02"),
        },
        branch_chains={
            ("Root", "L01"): (("Root", "W"), ("W", "L01")),
            ("Root", "L02"): (("Root", "W"), ("W", "L02")),
        },
        inferred_node_proto_forms={},
        matched_node_map={"Root": "N00", "L01": "L01", "L02": "L02"},
        forward_leaf_predictions={},
        match_threshold=0.50,
    )

    assert len(res.coalesced_matches) == 1
    assert set(res.coalesced_matches[0].constituent_rule_ids) == {"r_p", "r_t"}
    assert res.coalesced_matches[0].similarity == pytest.approx(1.0)
    assert res.coalesced_inferred_unit_count == 1
    assert res.coalesced_extensional_precision == pytest.approx(1.0)
    assert res.coalesced_extensional_recall == pytest.approx(1.0)
    assert res.coalesced_extensional_f1 == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 3. Fix 5: First-Class Tonal Rules (Extraction, Virtual tone_drift, Dual-Channel, Atonal Parity)
# ---------------------------------------------------------------------------


def test_fix5_extract_step_changes_and_infer_segments_tonal_rules() -> None:
    """``_extract_step_changes`` and ``_infer_rule_change_segments`` handle all tonal rule operations."""
    eng = ForwardRuleEngine()

    # 1. Disyllabic flip-flop emits both distinct tone swaps
    r_flip = eng.parse("{¹³, ⁴⁴} > {⁴⁴, ¹³}", operation=ForwardRuleOperation.SUBSTITUTE)
    st_flip = eng.apply_rule(r_flip, ("p", "a", "¹³", "t", "a", "⁴⁴"))
    assert _extract_step_changes(st_flip, r_flip) == [("¹³", "⁴⁴"), ("⁴⁴", "¹³")]
    assert _infer_rule_change_segments(
        st_flip.input_segments, st_flip.output_segments, st_flip
    ) == ("¹³", "⁴⁴")

    # 2. REGISTROGENESIS_ONSET with TONE_SPLIT_H/L emits BOTH segmental and tone changes
    r_reg = eng.parse(
        "REGISTROGENESIS_ONSET: {b, d} > {pʰ, tʰ} / _ @onset & REGISTER:=L "
        "& TONE_SPLIT_H:={²²>³⁵,Ø>⁴⁴} & TONE_SPLIT_L:={²²>¹³,Ø>²¹}",
        operation=ForwardRuleOperation.REGISTROGENESIS_ONSET,
    )
    cfg = {"tone_regime": "complex", "tone_domain": "omnisyllabic_contour"}
    st_reg_v = eng.apply_rule(r_reg, ("b", "a", "²²"), tone_constraint_config=cfg)
    assert _extract_step_changes(st_reg_v, r_reg) == [("b", "pʰ"), ("²²", "¹³")]

    st_reg_vl = eng.apply_rule(r_reg, ("p", "a", "²²"), tone_constraint_config=cfg)
    assert _extract_step_changes(st_reg_vl, r_reg) == [("²²", "³⁵")]
    assert _infer_rule_change_segments(
        st_reg_vl.input_segments, st_reg_vl.output_segments, st_reg_vl
    ) == ("²²", "³⁵")

    # 3. TONOGENESIS_CODA with Chao tone splits segmental deletion + tonal insertion cleanly
    r_tono_plain = eng.parse(
        "TONOGENESIS_CODA: h > Ø / _ @coda & TONE:=³⁵",
        operation=ForwardRuleOperation.TONOGENESIS_CODA,
    )
    st_tp = eng.apply_rule(r_tono_plain, ("p", "a", "h"))
    assert set(_extract_step_changes(st_tp, r_tono_plain)) == {("h", "Ø"), ("Ø", "³⁵")}

    r_tono_auto = eng.parse(
        "TONOGENESIS_CODA: h > Ø / _ @coda & TONE:=³⁵ & AFFIX_TONE:=toneless",
        operation=ForwardRuleOperation.TONOGENESIS_CODA,
    )
    st_ta = eng.apply_rule(r_tono_auto, ("p", "a", "h"), tone_constraint_config=cfg)
    assert set(_extract_step_changes(st_ta, r_tono_auto)) == {("h", "Ø"), ("Ø", "³⁵")}

    st_ta_shift = eng.apply_rule(
        r_tono_auto, ("p", "a", "h", "²²"), tone_constraint_config=cfg
    )
    assert set(_extract_step_changes(st_ta_shift, r_tono_auto)) == {
        ("h", "Ø"),
        ("²²", "³⁵"),
    }

    # 4. Abstract REGISTROGENESIS_ONSET (& REGISTER:=L without TONE_SPLIT) stays segmental-only
    out_abs, ch_abs = _apply_dsl_rule_to_tokens(
        ("b", "a"),
        "REGISTROGENESIS_ONSET: {b, d} > {pʰ, tʰ} / _ @onset & REGISTER:=L",
        "registrogenesis_onset",
        {},
    )
    assert out_abs == ("pʰ", "a", "L")
    assert ch_abs == [("b", "pʰ")]

    # 5. COALESCE still strips tones
    r_coal = eng.parse("u u > uː", operation=ForwardRuleOperation.COALESCE)
    st_coal = eng.apply_rule(r_coal, ("n", "u", "¹³", "u", "⁵⁵"))
    assert _extract_step_changes(st_coal, r_coal) == [("u u", "uː")]
    assert _infer_rule_change_segments(
        st_coal.input_segments, st_coal.output_segments, st_coal
    ) == ("u u", "uː")


def test_fix5_virtual_tone_drift_explicit_retroactive_unobservable_and_chain_sync() -> None:
    """Explicit ``citation_tone_triples_json``, retroactive ``tone_drift`` variants, and chain sync."""
    # Branch N00->L01:
    # - step 0: explicit citation_tone_triples_json (contour shift ³³ > ⁵⁵)
    # - step 1: explicit EMPTY citation_tone_triples_json "[]" (unobservable!)
    # - step 2: retroactive flip_flop (²² <-> ³⁴) with a prior semantic_shift on C3 recovered from child_forms
    # - step 3: retroactive merger C->B with demoted_to_simple=True remapping remaining categories
    proto_n00 = (
        _make_proto_form("N00", "C1", ("p", "a", "³³")),
        _make_proto_form("N00", "C2", ("t", "a", "²²")),
        _make_proto_form("N00", "C3", ("k", "a", "²¹")),  # replaced mid-branch before step 2
        _make_proto_form("N00", "C4", ("m", "a", "³⁴")),
        _make_proto_form("N00", "C5", ("n", "a", "²¹")),
    )
    leaf_l01 = (
        SynthPhyloFormLoanTruthRow(
            form_id="L01_C3",
            raw_form_id="F_L01_C3_lex_citation",
            language_id="L01",
            raw_language_id="L01",
            parameter_id="C3",
            segments=("s", "a", "³⁴"),  # post-flip_flop value of ²²->³⁴ (before simple demotion in isolated check)
        ),
    )
    ev_explicit = SynthPhyloSimulationEvent(
        event_id="EVT_TD_EXPLICIT",
        branch_id="N00->L01",
        step_order=0,
        time_from_root_ky=0.2,
        event_kind="tone_drift",
        affected_concept_ids=("C1",),
        details={
            "kind": "contour_shift",
            "category": "B",
            "old_chao": "³³",
            "new_chao": "⁵⁵",
            "tone_map_json": json.dumps({"A": "²²", "B": "⁵⁵", "C": "²¹", "D": "³⁴"}),
            "citation_tone_triples_json": json.dumps([["C1", "³³", "⁵⁵"]]),
        },
    )
    ev_unobs = SynthPhyloSimulationEvent(
        event_id="EVT_TD_UNOBS",
        branch_id="N00->L01",
        step_order=1,
        time_from_root_ky=0.3,
        event_kind="tone_drift",
        affected_concept_ids=(),
        details={
            "kind": "contour_shift",
            "category": "D",
            "old_chao": "³⁴",
            "new_chao": "⁴⁴",
            "tone_map_json": json.dumps({"A": "²²", "B": "⁵⁵", "C": "²¹", "D": "³⁴"}),
            "citation_tone_triples_json": "[]",
        },
    )
    ev_lexrep = SynthPhyloSimulationEvent(
        event_id="EVT_LEXREP_C3",
        branch_id="N00->L01",
        step_order=1,
        time_from_root_ky=0.35,
        event_kind="semantic_shift",
        affected_concept_ids=("C3",),
        details={},
    )
    ev_flip = SynthPhyloSimulationEvent(
        event_id="EVT_TD_FLIP",
        branch_id="N00->L01",
        step_order=2,
        time_from_root_ky=0.5,
        event_kind="tone_drift",
        affected_concept_ids=("C2", "C3", "C4"),
        affected_form_ids=("F_L01_C2_citation", "F_L01_C3_lex_citation", "F_L01_C4_citation"),
        details={
            "kind": "flip_flop",
            "cat_a": "A",
            "cat_b": "D",
            "new_a": "³⁴",
            "new_b": "²²",
            "tone_map_json": json.dumps({"A": "³⁴", "B": "⁵⁵", "C": "²¹", "D": "²²"}),
        },
    )
    ev_merger_simple = SynthPhyloSimulationEvent(
        event_id="EVT_TD_MERGE_SIMPLE",
        branch_id="N00->L02",
        step_order=0,
        time_from_root_ky=0.6,
        event_kind="tone_drift",
        affected_concept_ids=("C1", "C5"),
        affected_form_ids=("F_L02_C1_citation", "F_L02_C5_citation"),
        details={
            "merged_from": "C",
            "merged_into": "B",
            "surface_chao": "⁵",
            "demoted_to_simple": True,
            "tone_map_json": json.dumps({"A": "¹", "B": "⁵", "D": "³"}),
        },
    )
    truth = _make_minimal_truth(
        tree_newick="(L01,L02)N00;",
        proto_forms=proto_n00,
        rules=(),
        rule_extensions=(),
        events=(ev_explicit, ev_unobs, ev_lexrep, ev_flip, ev_merger_simple),
        node_tone_realizations={
            "N00": {"A": "²²", "B": "³³", "C": "²¹", "D": "³⁴"},
            "L01": {"A": "³⁴", "B": "⁵⁵", "C": "²¹", "D": "²²"},
            "L02": {"A": "¹", "B": "⁵", "D": "³"},
        },
        node_tone_regimes={"N00": "complex", "L01": "complex", "L02": "simple"},
        forms_loans=leaf_l01,
    )

    eff = _effective_truth_rules_and_extensions(truth)
    assert ("N00->L01", "EVT_TD_UNOBS") in eff.unobservable_true_keys
    assert ("N00->L01", "EVT_TD_EXPLICIT") not in eff.unobservable_true_keys
    assert ("N00->L01", "EVT_TD_FLIP") not in eff.unobservable_true_keys
    assert ("N00->L02", "EVT_TD_MERGE_SIMPLE") not in eff.unobservable_true_keys

    # Explicit triples loaded verbatim
    assert eff.rule_ext_by_branch_rule[("N00->L01", "EVT_TD_EXPLICIT")].citation_extension_triples == (
        ("C1", "³³", "⁵⁵"),
    )
    # Retroactive flip-flop recovered inherited C2 (²²>³⁴), C4 (³⁴>²²), AND lexrep C3 (²²>³⁴) via child_forms!
    flip_triples = set(
        eff.rule_ext_by_branch_rule[("N00->L01", "EVT_TD_FLIP")].citation_extension_triples or ()
    )
    assert flip_triples == {("C2", "²²", "³⁴"), ("C3", "²²", "³⁴"), ("C4", "³⁴", "²²")}

    # Retroactive merger + demoted_to_simple captures BOTH C->B (²¹>⁵) AND remaining B remap (³³>⁵)!
    merge_triples = set(
        eff.rule_ext_by_branch_rule[("N00->L02", "EVT_TD_MERGE_SIMPLE")].citation_extension_triples
        or ()
    )
    assert merge_triples == {("C5", "²¹", "⁵"), ("C1", "³³", "⁵")}
    merge_rule = next(r for r in eff.rules if r.rule_id == "EVT_TD_MERGE_SIMPLE")
    assert merge_rule.caused_merger is True
    assert merge_rule.operation == "substitute"
    assert merge_rule.rule_family == "tone_drift"

    # Evaluate via BOTH direct evaluate_branch_rules_axis and multi-edge _evaluate_branch_rules_with_chains
    # to confirm 100% denominator & unobservable sync!
    inf_rules_direct = (
        InferredBranchRule(
            rule_id="i1",
            parent_id="Root",
            child_id="L01",
            step_order=0,
            operation="substitute",
            dsl="³³ > ⁵⁵",
            affected_form_changes=(
                RuleFormChange(concept_id="C1", source_segment="³³", target_segment="⁵⁵"),
            ),
        ),
        InferredBranchRule(
            rule_id="i2",
            parent_id="Root",
            child_id="L01",
            step_order=1,
            operation="substitute",
            dsl="{²², ³⁴} > {³⁴, ²²}",
            affected_form_changes=(
                RuleFormChange(concept_id="C2", source_segment="²²", target_segment="³⁴"),
                RuleFormChange(concept_id="C3", source_segment="²²", target_segment="³⁴"),
                RuleFormChange(concept_id="C4", source_segment="³⁴", target_segment="²²"),
            ),
        ),
        InferredBranchRule(
            rule_id="i3",
            parent_id="Root",
            child_id="L02",
            step_order=0,
            operation="substitute",
            dsl="{²¹, ³³} > {⁵, ⁵}",
            affected_form_changes=(
                RuleFormChange(concept_id="C5", source_segment="²¹", target_segment="⁵"),
                RuleFormChange(concept_id="C1", source_segment="³³", target_segment="⁵"),
            ),
        ),
    )
    res_direct = evaluate_branch_rules_axis(
        truth=truth,
        inferred_rules=inf_rules_direct,
        branch_to_true_path={("Root", "L01"): ("N00->L01",), ("Root", "L02"): ("N00->L02",)},
        inferred_node_proto_forms={},
        matched_node_map={"Root": "N00", "L01": "L01", "L02": "L02"},
    )
    assert res_direct.n_truth_rules_unobservable_in_scope == 1
    assert res_direct.rule_extension_overall.true_positives == 3
    assert res_direct.rule_extension_overall.false_negatives == 0
    assert res_direct.rule_extension_overall.f1 == pytest.approx(1.0)

    # Multi-edge chain wrapper must match direct metrics identically!
    inf_rules_chain = (
        inf_rules_direct[0].model_copy(update={"parent_id": "Mid", "child_id": "L01"}),
        inf_rules_direct[1].model_copy(update={"parent_id": "Mid", "child_id": "L01"}),
        inf_rules_direct[2],
    )
    res_chain = _evaluate_branch_rules_with_chains(
        truth=truth,
        inferred_rules=inf_rules_chain,
        branch_to_true_path={("Root", "L01"): ("N00->L01",), ("Root", "L02"): ("N00->L02",)},
        branch_chains={
            ("Root", "L01"): (("Root", "Mid"), ("Mid", "L01")),
            ("Root", "L02"): (("Root", "L02"),),
        },
        inferred_node_proto_forms={},
        matched_node_map={"Root": "N00", "L01": "L01", "L02": "L02"},
        forward_leaf_predictions={},
        match_threshold=0.50,
    )
    assert res_chain.n_truth_rules_unobservable_in_scope == 1
    assert res_chain.rule_extension_overall.true_positives == 3
    assert res_chain.rule_extension_overall.false_negatives == 0
    assert res_chain.rule_extension_overall.f1 == pytest.approx(1.0)
    assert res_chain.coalesced_extensional_f1 == pytest.approx(1.0)


def test_fix5_dual_channel_registrogenesis_and_tonogenesis_scoring() -> None:
    """Dual-channel scoring preserves pure-seg 1.0, rescues pure-tone conditioned splits, and scores mixed rules."""
    reg_rule = SynthPhyloBranchRule(
        branch_id="N00->L01",
        rule_id="R_REG",
        step_order=0,
        time_from_root_ky=0.5,
        rule_family="tonogenesis",
        operation="registrogenesis_onset",
        target_symbols=("b", "d"),
        explicit_mapping={"b": "pʰ", "d": "tʰ"},
        dsl_projection=(
            "REGISTROGENESIS_ONSET: {b, d} > {pʰ, tʰ} / _ @onset & REGISTER:=L "
            "& TONE_SPLIT_H:={²²>³⁵,³³>⁴⁴} & TONE_SPLIT_L:={²²>¹³,³³>²¹}"
        ),
        affected_form_count=6,
    )
    seg_triples = (("C1", "b", "pʰ"), ("C2", "d", "tʰ"))
    tone_triples = (
        ("C1", "²²", "¹³"),
        ("C2", "³³", "²¹"),
        ("C3", "²²", "³⁵"),
        ("C4", "²²", "³⁵"),
        ("C5", "³³", "⁴⁴"),
        ("C6", "³³", "⁴⁴"),
        ("C7", "²¹", "⁵¹"),
        ("C8", "⁴⁴", "⁵⁵"),
    )
    ext_rec = SynthPhyloRuleExtensionRecord(
        branch_id="N00->L01",
        rule_id="R_REG",
        step_order=0,
        operation="registrogenesis_onset",
        affected_concept_ids=("C1", "C2"),
        extension_triples=seg_triples,
        citation_affected_concept_ids=("C1", "C2"),
        citation_extension_triples=seg_triples,
        citation_tone_extension_triples=tone_triples,
    )
    truth = _make_minimal_truth(
        tree_newick="(L01,L02)N00;",
        rules=(reg_rule,),
        rule_extensions=(ext_rec,),
    )

    # 1. Purely segmental inferred rule {b, d} > {pʰ, tʰ} -> Dice 1.00 (0% regression!)
    res_seg = evaluate_branch_rules_axis(
        truth=truth,
        inferred_rules=(
            InferredBranchRule(
                rule_id="r_seg",
                parent_id="Root",
                child_id="L01",
                step_order=0,
                operation="substitute",
                dsl="{b, d} > {pʰ, tʰ}",
                affected_form_changes=tuple(
                    RuleFormChange(concept_id=c, source_segment=b, target_segment=a)
                    for c, b, a in seg_triples
                ),
            ),
        ),
        branch_to_true_path={("Root", "L01"): ("N00->L01",)},
        inferred_node_proto_forms={},
        matched_node_map={"Root": "N00", "L01": "L01"},
    )
    assert res_seg.rule_extension_overall.f1 == pytest.approx(1.0)
    assert res_seg.matched_rules[0].similarity == pytest.approx(1.0)

    # 2. Purely tonal conditioned split rules (subp=1.0 >= 0.70) coalesce cleanly via Pass-2 rescue!
    res_tone_rescue = evaluate_branch_rules_axis(
        truth=truth,
        inferred_rules=(
            InferredBranchRule(
                rule_id="r_t_hi22",
                parent_id="Root",
                child_id="L01",
                step_order=0,
                operation="substitute",
                dsl="²² > ³⁵",
                affected_form_changes=(
                    RuleFormChange(concept_id="C3", source_segment="²²", target_segment="³⁵"),
                    RuleFormChange(concept_id="C4", source_segment="²²", target_segment="³⁵"),
                ),
            ),
            InferredBranchRule(
                rule_id="r_t_hi33",
                parent_id="Root",
                child_id="L01",
                step_order=1,
                operation="substitute",
                dsl="³³ > ⁴⁴",
                affected_form_changes=(
                    RuleFormChange(concept_id="C5", source_segment="³³", target_segment="⁴⁴"),
                    RuleFormChange(concept_id="C6", source_segment="³³", target_segment="⁴⁴"),
                ),
            ),
        ),
        branch_to_true_path={("Root", "L01"): ("N00->L01",)},
        inferred_node_proto_forms={},
        matched_node_map={"Root": "N00", "L01": "L01"},
    )
    assert res_tone_rescue.coalesced_matched_truth_count == 1
    assert res_tone_rescue.coalesced_matches[0].was_rescued is True
    assert res_tone_rescue.coalesced_matches[0].similarity == pytest.approx(2.0 * 4 / (4 + 8))

    # 3. Unconditioned tonal guesses (subp = 2/4 = 0.50 < 0.70) are REJECTED!
    res_tone_reject = evaluate_branch_rules_axis(
        truth=truth,
        inferred_rules=(
            InferredBranchRule(
                rule_id="r_bad1",
                parent_id="Root",
                child_id="L01",
                step_order=0,
                operation="substitute",
                dsl="²² > ³⁵",
                affected_form_changes=(
                    RuleFormChange(concept_id="C3", source_segment="²²", target_segment="³⁵"),
                    RuleFormChange(concept_id="C4", source_segment="²²", target_segment="³⁵"),
                    RuleFormChange(concept_id="C1", source_segment="²²", target_segment="³⁵"),
                    RuleFormChange(concept_id="C9", source_segment="²²", target_segment="³⁵"),
                ),
            ),
            InferredBranchRule(
                rule_id="r_bad2",
                parent_id="Root",
                child_id="L01",
                step_order=1,
                operation="substitute",
                dsl="³³ > ⁴⁴",
                affected_form_changes=(
                    RuleFormChange(concept_id="C5", source_segment="³³", target_segment="⁴⁴"),
                    RuleFormChange(concept_id="C6", source_segment="³³", target_segment="⁴⁴"),
                    RuleFormChange(concept_id="C2", source_segment="³³", target_segment="⁴⁴"),
                    RuleFormChange(concept_id="C8", source_segment="³³", target_segment="⁴⁴"),
                ),
            ),
        ),
        branch_to_true_path={("Root", "L01"): ("N00->L01",)},
        inferred_node_proto_forms={},
        matched_node_map={"Root": "N00", "L01": "L01"},
    )
    assert res_tone_reject.coalesced_matched_truth_count == 0

    # 4. Mixed full REGISTROGENESIS_ONSET rule (seg + tone) scores 1.0 against seg | tone!
    res_mixed = evaluate_branch_rules_axis(
        truth=truth,
        inferred_rules=(
            InferredBranchRule(
                rule_id="r_full",
                parent_id="Root",
                child_id="L01",
                step_order=0,
                operation="registrogenesis_onset",
                dsl=reg_rule.dsl_projection,
                affected_form_changes=tuple(
                    RuleFormChange(concept_id=c, source_segment=b, target_segment=a)
                    for c, b, a in (seg_triples + tone_triples)
                ),
            ),
        ),
        branch_to_true_path={("Root", "L01"): ("N00->L01",)},
        inferred_node_proto_forms={},
        matched_node_map={"Root": "N00", "L01": "L01"},
    )
    assert res_mixed.rule_extension_overall.f1 == pytest.approx(1.0)
    assert res_mixed.matched_rules[0].similarity == pytest.approx(1.0)

    # 5. TONOGENESIS_CODA with explicit citation_tone_extension_triples (Ø -> ⁵⁵)
    tono_rule = SynthPhyloBranchRule(
        branch_id="N00->L01",
        rule_id="R_TONO",
        step_order=0,
        time_from_root_ky=0.5,
        rule_family="tonogenesis",
        operation="tonogenesis_coda",
        target_symbols=("h",),
        explicit_mapping={"h": "Ø"},
        dsl_projection="TONOGENESIS_CODA: h > Ø / _ @coda & TONE:=⁵⁵",
        affected_form_count=2,
    )
    tono_truth = _make_minimal_truth(
        tree_newick="(L01,L02)N00;",
        rules=(tono_rule,),
        rule_extensions=(
            SynthPhyloRuleExtensionRecord(
                branch_id="N00->L01",
                rule_id="R_TONO",
                step_order=0,
                operation="tonogenesis_coda",
                affected_concept_ids=("C1", "C2"),
                extension_triples=(("C1", "h", "Ø"), ("C2", "h", "Ø")),
                citation_affected_concept_ids=("C1", "C2"),
                citation_extension_triples=(("C1", "h", "Ø"), ("C2", "h", "Ø")),
                citation_tone_extension_triples=(("C1", "Ø", "⁵⁵"), ("C2", "Ø", "⁵⁵")),
            ),
        ),
    )
    res_tono_mixed = evaluate_branch_rules_axis(
        truth=tono_truth,
        inferred_rules=(
            InferredBranchRule(
                rule_id="r_tono",
                parent_id="Root",
                child_id="L01",
                step_order=0,
                operation="tonogenesis_coda",
                dsl="TONOGENESIS_CODA: h > Ø / _ @coda & TONE:=⁵⁵",
                affected_form_changes=(
                    RuleFormChange(concept_id="C1", source_segment="h", target_segment="Ø"),
                    RuleFormChange(concept_id="C1", source_segment="Ø", target_segment="⁵⁵"),
                    RuleFormChange(concept_id="C2", source_segment="h", target_segment="Ø"),
                    RuleFormChange(concept_id="C2", source_segment="Ø", target_segment="⁵⁵"),
                ),
            ),
        ),
        branch_to_true_path={("Root", "L01"): ("N00->L01",)},
        inferred_node_proto_forms={},
        matched_node_map={"Root": "N00", "L01": "L01"},
    )
    assert res_tono_mixed.rule_extension_overall.f1 == pytest.approx(1.0)
    assert res_tono_mixed.matched_rules[0].similarity == pytest.approx(1.0)


def test_fix5_tone_drift_interaction_tier_separation() -> None:
    """Pure ``tone_drift`` rules do not falsely interact with segmental rules, but do interact with feeding tonal rules."""
    r_seg = SynthPhyloBranchRule(
        branch_id="N00->L01",
        rule_id="R_SEG",
        step_order=0,
        time_from_root_ky=0.2,
        rule_family="fortition",
        operation="substitute",
        target_symbols=("h",),
        explicit_mapping={"h": "ʔ"},
        dsl_projection="h > ʔ",
        affected_form_count=1,
    )
    r_td1 = SynthPhyloBranchRule(
        branch_id="N00->L01",
        rule_id="EVT_TD1",
        step_order=1,
        time_from_root_ky=0.4,
        rule_family="tone_drift",
        operation="substitute",
        target_symbols=("⁴⁴",),
        explicit_mapping={"⁴⁴": "⁴²"},
        dsl_projection="⁴⁴ > ⁴²",
        affected_form_count=1,
    )
    r_td2_feed = SynthPhyloBranchRule(
        branch_id="N00->L01",
        rule_id="EVT_TD2",
        step_order=2,
        time_from_root_ky=0.6,
        rule_family="tone_drift",
        operation="substitute",
        target_symbols=("⁴²", "³⁵"),
        explicit_mapping={"⁴²": "³⁵", "³⁵": "⁴²"},
        dsl_projection="{³⁵, ⁴²} > {⁴², ³⁵}",
        affected_form_count=1,
    )
    r_td3_disj = SynthPhyloBranchRule(
        branch_id="N00->L01",
        rule_id="EVT_TD3",
        step_order=3,
        time_from_root_ky=0.8,
        rule_family="tone_drift",
        operation="substitute",
        target_symbols=("⁵¹",),
        explicit_mapping={"⁵¹": "³³"},
        dsl_projection="⁵¹ > ³³",
        affected_form_count=1,
    )
    parent_forms = {"C1": ("h", "a", "⁴⁴"), "C2": ("p", "a", "⁵¹")}
    pre_inv = {"A": "⁴⁴", "B": "³⁵", "C": "⁵¹"}
    post_inv = {"A": "⁴²", "B": "³⁵", "C": "⁵¹"}
    cfg = {"tone_regime": "complex", "tone_domain": "omnisyllabic_contour"}

    # Segmental vs tone_drift: NO false interaction even with differing pre/post tone_inventory!
    assert (
        _rules_empirically_interact(
            r_seg,
            r_td1,
            (frozenset({"h"}), frozenset({"ʔ"}), frozenset()),
            (frozenset({"⁴⁴"}), frozenset({"⁴²"}), frozenset()),
            frozenset({"C1"}),
            frozenset({"C1"}),
            parent_forms,
            {},
            tone_inventory=pre_inv,
            tone_constraint_config=cfg,
            tone_inventory_b=post_inv,
            tone_constraint_config_b=cfg,
        )
        is False
    )
    # Feeding tone_drift pair (⁴⁴>⁴² feeds {³⁵,⁴²}>{⁴²,³⁵}): TRUE interaction!
    assert (
        _rules_empirically_interact(
            r_td1,
            r_td2_feed,
            (frozenset({"⁴⁴"}), frozenset({"⁴²"}), frozenset()),
            (frozenset({"⁴²", "³⁵"}), frozenset({"³⁵", "⁴²"}), frozenset()),
            frozenset({"C1"}),
            frozenset({"C1"}),
            parent_forms,
            {},
        )
        is True
    )
    # Disjoint tone_drift pair (⁴⁴>⁴² vs ⁵¹>³³): FALSE!
    assert (
        _rules_empirically_interact(
            r_td1,
            r_td3_disj,
            (frozenset({"⁴⁴"}), frozenset({"⁴²"}), frozenset()),
            (frozenset({"⁵¹"}), frozenset({"³³"}), frozenset()),
            frozenset({"C1"}),
            frozenset({"C2"}),
            parent_forms,
            {},
        )
        is False
    )


def test_fix5_atonal_fast_path_parity() -> None:
    """Atonal bundle (0 tone_drift events, 0 tonogenesis/registrogenesis rules) takes zero-overhead parity path."""
    r1 = SynthPhyloBranchRule(
        branch_id="N00->L01",
        rule_id="R1",
        step_order=0,
        time_from_root_ky=0.5,
        rule_family="lenition",
        operation="substitute",
        target_symbols=("p",),
        explicit_mapping={"p": "f"},
        dsl_projection="p > f",
        affected_form_count=1,
    )
    ext1 = SynthPhyloRuleExtensionRecord(
        branch_id="N00->L01",
        rule_id="R1",
        step_order=0,
        operation="substitute",
        affected_concept_ids=("C1",),
        extension_triples=(("C1", "p", "f"),),
        citation_affected_concept_ids=("C1",),
        citation_extension_triples=(("C1", "p", "f"),),
    )
    truth = _make_minimal_truth(rules=(r1,), rule_extensions=(ext1,))
    eff = _effective_truth_rules_and_extensions(truth)
    assert eff.rules == (r1,)
    assert eff.tone_ext_by_branch_rule == {}
    assert eff.unobservable_true_keys == frozenset()


# ---------------------------------------------------------------------------
# 4. Live In-Memory Replay Verification on Runs 1–5 (v2) & Run 9 Atonal
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not (_BENCH_ROOT / "run3_v2_div3_tonal_sino_10l" / "synthphylo_submission.json").is_file(),
    reason="bench_muse_diverse v2 run outputs not present on disk",
)
def test_live_replay_runs_1_to_5_invariants_and_deltas() -> None:
    """In-memory replay verifies Fix 4 pinning on Runs 1–5, Fix 5 tonal lift on Run 3, and Run 1 exact parity."""
    specs = [
        (
            "Run1",
            "SYNTH_DIV1_FUSIONAL_ISO_10L",
            "run1_v2_div1_fusional_iso_10l",
            8,
            43,
            3,
        ),
        (
            "Run2",
            "SYNTH_DIV2_SPRACHBUND_10L",
            "run2_v2_div2_sprachbund_10l",
            5,
            32,
            0,
        ),
        (
            "Run3",
            "SYNTH_DIV3_TONAL_SINO_10L",
            "run3_v2_div3_tonal_sino_10l",
            12,
            46,
            0,
        ),
        (
            "Run4",
            "SYNTH_SCALE4_HARD_FUSIONAL_6L",
            "run4_v2_scale4_hard_fusional_6l",
            7,
            25,
            1,
        ),
        (
            "Run5",
            "SYNTH_SCALE5_EASY_ATONAL_15L",
            "run5_v2_scale5_easy_atonal_15l",
            11,
            57,
            0,
        ),
    ]
    for label, fam_name, run_name, exp_tp, exp_units, exp_int in specs:
        fam_dir = _BENCH_ROOT / fam_name
        run_dir = _BENCH_ROOT / run_name
        old_raw = json.loads((run_dir / "eval_report.json").read_text(encoding="utf-8"))
        old_report = old_raw["report"] if "report" in old_raw else old_raw
        sub = SynthPhyloRunSubmission.model_validate_json(
            (run_dir / "synthphylo_submission.json").read_text(encoding="utf-8")
        )
        truth = load_synthphylo_truth_bundle(fam_dir)
        new_report = evaluate_synthphylo_reconstruction(truth=truth, submission=sub)
        nr = new_report.rules_chronology

        assert nr.coalesced_matched_truth_count == exp_tp, label
        assert nr.coalesced_inferred_unit_count == exp_units, label
        assert nr.matched_interacting_pair_count == exp_int, label

        # Fix 4 universal invariant: no original submitted rule (inferred_branch, inferred_rule_id)
        # ever matches > 1 distinct (true_branch, true_rule_id) in matched_rules or coalesced_matches!
        p1_targets_by_orig: dict[tuple[str, str], set[tuple[str, str]]] = {}
        for m in nr.matched_rules:
            p1_targets_by_orig.setdefault(
                (m.inferred_branch, m.inferred_rule_id), set()
            ).add((m.true_branch, m.true_rule_id))
        for orig_k, t_set in p1_targets_by_orig.items():
            assert len(t_set) == 1, f"{label} P1 duplicate for {orig_k}: {t_set}"

        c_targets_by_orig: dict[tuple[str, str], set[tuple[str, str]]] = {}
        for cm in nr.coalesced_matches:
            for b, rid in zip(
                cm.constituent_branches, cm.constituent_rule_ids, strict=True
            ):
                c_targets_by_orig.setdefault((b, rid), set()).add(
                    (cm.true_branch, cm.true_rule_id)
                )
        for orig_k, t_set in c_targets_by_orig.items():
            assert len(t_set) == 1, f"{label} coalesced duplicate for {orig_k}: {t_set}"

        if label == "Run1":
            # Atonal run with zero false-clade duplicates: 100% bit-for-bit JSON identical
            # except for:
            # - the 8 spurious cross-stress-policy restamping pairs eliminated by
            #   tightening `_is_prosody_or_tone_coupled` (`environment_prosodic_anchor != "any"`),
            # - the 7 live `source_core_concept_id` + `concept_id` semantic_shift events
            #   previously missed by the old key-name bug (FN 87 -> 94), plus the additive
            #   `strict_cross_concept_shift` and `neutral_t0_identical_pair_count` fields.
            assert nr.interacting_pair_count == 159
            new_json = json.loads(new_report.model_dump_json())
            expected_old = json.loads(json.dumps(old_report))
            expected_old["rules_chronology"]["interacting_pair_count"] = 159
            run1_shift_prf = {
                "precision": 1.0,
                "recall": 3 / 97,
                "f1": (2 * 1.0 * (3 / 97)) / (1.0 + (3 / 97)),
                "true_positives": 3,
                "false_positives": 0,
                "false_negatives": 94,
            }
            expected_old["cognacy_morphology_orthography"]["cross_concept_shift"] = run1_shift_prf
            expected_old["cognacy_morphology_orthography"]["strict_cross_concept_shift"] = dict(
                run1_shift_prf
            )
            expected_old["cognacy_morphology_orthography"]["neutral_t0_identical_pair_count"] = 0
            assert new_json == expected_old
        elif label == "Run3":
            # Tonal run lifts CoalF1 and CRS cleanly above pre-Fix-5 baseline (0.31614) while keeping interacting pairs clean (47 after eliminating 1 spurious sandhi-config restamping pair)
            assert nr.coalesced_extensional_f1 > 0.18
            assert new_report.comparative_reconstruction.crs > 0.3162
            assert nr.interacting_pair_count == 47
            assert any(
                cm.true_rule_id.startswith("EVT_TDRIFT_") for cm in nr.coalesced_matches
            )


@pytest.mark.skipif(
    not (_ATONAL100_ROOT / "SYNTH_10LANG_ATONAL_100" / "truth").is_dir()
    or not (_ATONAL100_ROOT / "run9_muse_glimmer_1_5_30b_xhigh_500k_v36" / "synthphylo_submission.json").is_file(),
    reason="SYNTH_10LANG_ATONAL_100 Run 9 not present on disk",
)
def test_live_replay_synth_10lang_atonal_100_run9_atonal_parity() -> None:
    """SYNTH_10LANG_ATONAL_100 (atonal, 0 tone_drift): Fix 5 fast-path produces exact atonal metrics."""
    truth = load_synthphylo_truth_bundle(_ATONAL100_ROOT / "SYNTH_10LANG_ATONAL_100")
    sub = SynthPhyloRunSubmission.model_validate_json(
        (
            _ATONAL100_ROOT
            / "run9_muse_glimmer_1_5_30b_xhigh_500k_v36"
            / "synthphylo_submission.json"
        ).read_text(encoding="utf-8")
    )
    eff = _effective_truth_rules_and_extensions(truth)
    assert eff.rules == tuple(truth.branch_rules.rules)
    assert eff.tone_ext_by_branch_rule == {}

    rep = evaluate_synthphylo_reconstruction(truth=truth, submission=sub)
    # E2.3a composed-chain bleeding eliminates false TP credit on Proto_L06_L07->L07 r39
    # (`p > f / $VOWEL _ $VOWEL`), which is 100% e2e-bled to 0 applications by upstream
    # Proto_East->Proto_L06_L07 r51 (`{t, k, p} > {d, g, b} / $VOWEL _ $VOWEL`):
    # coalesced TP 11 -> 10, inferred units 33 -> 34, CoalF1 20/111 ~= 0.18018.
    assert rep.rules_chronology.coalesced_matched_truth_count == 10
    assert rep.rules_chronology.coalesced_inferred_unit_count == 34
    assert rep.rules_chronology.coalesced_extensional_f1 == pytest.approx(20 / 111, abs=1e-6)
    assert not any(
        "r39" in cm.constituent_rule_ids for cm in rep.rules_chronology.coalesced_matches
    )
