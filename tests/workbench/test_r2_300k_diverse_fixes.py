"""Dedicated regression test suite for all 12 Round-2 diverse-benchmark fixes (A1..E2).

Covers:
- Domain A:
  - A1: Local preset (`unsloth-studio`, `lm-studio`) timeout/retry window scaling,
    orchestrator `max_retry_seconds=None` derivation, and loopback-only timeout retryability.
  - A2: KV-cache-safe Compaction Phase A (`attempt == 0` uses `tool_choice="auto"` + tools intact,
    valid notebook accepted despite stray tool calls with audit refusal messages, escalation to
    `tool_choice="none"` on `attempt == 1` only when content is empty/unparseable).
- Domain B:
  - B1: CLI `--include-paradigms` / `--no-include-paradigms` (`BooleanOptionalAction`, `default=None`)
    auto-honoring `blind_manifest.json` and JSON stripping/validation.
  - B2: Multi-class, allomorph-aware `(cit_affix, cell_affix)` MDL commutation + explicit `-`
    boundary seeding + stress stripping + paired cell-level Sturtevant gate (`n_non >= 1`, invariant
    suffix rejection) + `len(sig_taxa) >= 2` per grouped neutralization in `diagnose_root_asymmetries`.
- Domain C:
  - C1: Multi-taxon predictable-paragoge clade guard in `_detect_lost_trigger_witnesses` and
    `confirmed_paragogic_taxa` passenger stripping in `diagnose_root_asymmetries`.
  - C2: Tone-aware conservatism (`tone_loss` with voiced-stop guard + capped tonal bonus;
    `tone_split_explosion` with compact-peer + contour/onset guard), NFD `\u0303` nasalization +
    front-rounded harmony + final-syllable lengthening + `c/ɟ` folding, and tightened
    `_is_apocope_exposed_pair` (`-CV` rejection + consonant-skeleton check).
- Domain D:
  - D1: Reject stale `base_hypothesis_id` in `workspace_test_proto_assembly` AND stale
    `hypothesis_id` in `commit_node_proto_lexicon` with `code="hypothesis-stale"` when `child_ids` changed.
  - D2: Binary-`Root` `binary_root_etymon_tie_candidate` recovery ranked by
    `(has_committed_or_multi_leaf_support, distinct_attesting_leaves, conservatism_rank)` with both
    candidates in `beam_by_concept`, strictly restricted to `Root` (never non-Root clades).
  - D3: Width-1 `'-'` binary guard, `_extract_boundary_fusion_summary` `has_left and has_right` +
    prefix/suffix shorter-side disambiguation, `outlier_chaos_guard` cognate-stem protection,
    `effective_auto_stress` across fallback/recovery paths, and uncommitted clade proxy
    non-paragogic descendant preference in `survey_node_dossier`.
  - D4: Round-robin global unreplaced Tier-1a cap & proven-replaced Tier-1a cap in
    `inspect_cognate_candidates`.
- Domain E:
  - E1: Decoupled `stress_adjusted_exact_match_rate` vs genuinely segmental `segmental_exact_match_rate`
    (tone residuals remain blocking even alongside stress-only residuals!), `unassigned_child_stress`
    wording on internal edges, and `causes_net_noop_rule_ids` 1-rule ablation on
    `OrderingSwapDiagnostic` suppressing false blocking swaps while keeping `causes_vacuous_rule_ids == ()`.
  - E2: `tone_loss` virtual truth deletion rules (including `tone_loss`-only bundles & unobservable
    marking), `STRESS > <policy>` prosody-event filtering & policy matching, composed multi-edge
    chain e2e-bleeding suppression, and 1-to-1 `orig_key` invariant across chains.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import litellm
import pytest

from cognate_reconstruction import cli
from cognate_reconstruction.agent.compaction import (
    build_compaction_request_prompt,
    compute_compaction_thresholds,
)
from cognate_reconstruction.agent.error_codes import ToolInputError
from cognate_reconstruction.agent.family_orchestrator import FamilySessionOrchestrator
from cognate_reconstruction.agent.orchestrator import AgentOrchestrator
from cognate_reconstruction.agent.providers.errors import (
    ProviderError,
    ProviderFailureKind,
    ProviderFailureMetadata,
    ProviderTransientError,
)
from cognate_reconstruction.agent.providers.litellm_provider import (
    LiteLLMProvider,
    ReasoningHistory,
)
from cognate_reconstruction.agent.schemas import (
    LLMMessage,
    LLMToolCall,
    MessageRole,
    ProviderResponse,
    ProviderResponseMetadata,
    ProviderUsage,
)
from cognate_reconstruction.agent.tools.workspace_tools import (
    default_workspace_tool_registry,
)
from cognate_reconstruction.agent.tools.chronology_tools import (
    EditBranchRulesArgs,
    OrderedSoundRuleSpec,
    edit_branch_rules,
)
from cognate_reconstruction.agent.tools.node_assembly_tools import (
    AssemblyDetail,
    CommitNodeProtoLexiconArgs,
    SurveyNodeDossierArgs,
    WorkspaceTestProtoAssemblyArgs,
    _extract_boundary_fusion_summary,
    commit_node_proto_lexicon,
    survey_node_dossier,
    workspace_test_proto_assembly,
)
from cognate_reconstruction.evaluation.substance_critic import (
    evaluate_real_run_substance_v2,
)
from cognate_reconstruction.evaluation.synthphylo_eval import (
    SynthPhyloRunSubmission,
    _evaluate_branch_rules_with_chains,
    evaluate_synthphylo_reconstruction,
)
from cognate_reconstruction.evaluation.synthphylo_rules import (
    InferredBranchRule,
    RuleFormChange,
    _effective_truth_rules_and_extensions,
    evaluate_branch_rules_axis,
)
from cognate_reconstruction.forward.verifier import (
    verify_branch_derivation,
    verify_family_derivation,
)
from cognate_reconstruction.ingestion.cldf import CLDFIngestionError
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
)
from cognate_reconstruction.morphology.internal_reconstruction import (
    analyze_family_paradigms,
)
from cognate_reconstruction.phonology.conservatism import (
    _is_apocope_exposed_pair,
    compute_child_conservatism_reports,
)
from cognate_reconstruction.schemas import (
    LexemeParadigm,
    ParadigmCellForm,
)
from cognate_reconstruction.schemas.wordlist_input import (
    InputForm,
    PartialStructuredPriors,
    TaxonSpec,
    WordlistInput,
)
from cognate_reconstruction.schemas.workspace import NodeProtoLexiconState
from cognate_reconstruction.workspace.cognacy import inspect_cognate_candidates
from cognate_reconstruction.workspace.state import FamilyWorkspace
from cognate_reconstruction.workspace.topology import (
    _detect_lost_trigger_witnesses,
    _extract_correspondence_patterns,
    _resolve_active_forms,
    diagnose_root_asymmetries,
    reroot_tree,
)

_R2_BENCH_ROOT = Path(__file__).resolve().parents[2] / "runs" / "bench_muse_diverse_r2_300k"


# ---------------------------------------------------------------------------
# Shared test helpers
# ---------------------------------------------------------------------------


def _make_ws(
    family_id: str,
    taxa: tuple[str, ...],
    concept_forms: dict[str, dict[str, tuple[str, ...]]],
    *,
    newick: str | None = None,
    paradigms: tuple[LexemeParadigm, ...] = (),
) -> FamilyWorkspace:
    cids = sorted(concept_forms)
    pad_idx = 1
    while len(cids) < 10:
        cand = f"C_PAD_{pad_idx:02d}"
        pad_idx += 1
        if cand not in cids:
            cids.append(cand)
    forms: list[InputForm] = []
    for cid in sorted(concept_forms):
        for tid in taxa:
            segs = concept_forms[cid].get(tid)
            if segs is None:
                continue
            forms.append(
                InputForm(
                    form_id=f"F_{tid}_{cid}_01",
                    taxon_id=tid,
                    concept_id=cid,
                    segments=segs,
                )
            )
    priors = PartialStructuredPriors(initial_tree_newick=newick) if newick else None
    wl = WordlistInput(
        dataset_id=family_id,
        taxa=tuple(TaxonSpec(taxon_id=t) for t in taxa),
        concept_ids=tuple(cids),
        forms=tuple(forms),
        partial_priors=priors,
        paradigms=paradigms,
        include_paradigms=bool(paradigms),
    )
    return FamilyWorkspace(wl)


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


def _commit_protos(
    ws: FamilyWorkspace,
    protos_by_node: dict[str, dict[str, tuple[str, ...]]],
    *,
    source_clusters_by_node: dict[str, dict[str, str]] | None = None,
) -> None:
    total_c = len(ws.wordlist_input.concept_ids)
    sc_map = source_clusters_by_node or {}

    def _delta(snap: Any, _alloc: Any) -> dict[str, Any]:
        lex = dict(snap.node_proto_lexicons)
        for nid, pmap in protos_by_node.items():
            lex[nid] = NodeProtoLexiconState(
                node_id=nid,
                committed_at_rev=snap.rev + 1,
                proto_forms_by_concept=dict(pmap),
                source_cluster_by_concept=dict(sc_map.get(nid, {})),
                reconstructed_concept_count=len(pmap),
                total_target_concepts=total_c,
                unaccounted_column_rate=0.0,
                status="draft",
            )
        return {"node_proto_lexicons": lex}

    ws.commit_mutation(
        "commit_node_proto_lexicon",
        "Commit test proto-lexicons.",
        _delta,
    )


def _make_minimal_truth(
    *,
    family_id: str = "SYNTH_R2_TEST",
    tree_newick: str,
    proto_forms: tuple[SynthPhyloProtoForm, ...],
    rules: tuple[SynthPhyloBranchRule, ...] = (),
    events: tuple[SynthPhyloSimulationEvent, ...] = (),
    rule_extensions: tuple[SynthPhyloRuleExtensionRecord, ...] | None = None,
    node_stress_systems: dict[str, str] | None = None,
    node_tone_realizations: dict[str, dict[str, str]] | None = None,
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
        bundle_root="/tmp/synth_r2_test",
        truth_dir="/tmp/synth_r2_test/truth",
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
            node_stress_systems=node_stress_systems or {},
            node_tone_realizations=node_tone_realizations or {},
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
        cldf_truth=SynthPhyloCldfTruth(forms_loans=forms_loans),
    )


# ===========================================================================
# Domain A — Provider Timeout/Retry Scaling & KV-Cache-Safe Phase-A Compaction
# ===========================================================================


def test_a1_local_timeout_retry_scaling_and_loopback_timeout() -> None:
    """A1: Local presets scale timeout/retry windows; orchestrators derive max_retry_seconds; loopback-only timeout retries."""
    parser = cli._parser()

    # 1. Local preset omitted --timeout / --max-retry-seconds -> (900.0, 1800.0)
    args_unsloth = parser.parse_args(
        ["infer", "--input", "x.json", "--preset", "unsloth-studio", "--model", "local-m"]
    )
    assert cli._resolve_timeout_and_retry_window(args_unsloth, preset="unsloth-studio") == (
        900.0,
        1800.0,
    )
    args_lm = parser.parse_args(
        ["infer", "--input", "x.json", "--preset", "lm-studio", "--model", "local-m"]
    )
    assert cli._resolve_timeout_and_retry_window(args_lm, preset="lm-studio") == (900.0, 1800.0)

    # 2. Explicit --timeout on local preset scales max_retry_seconds to 2x timeout
    args_unsloth_1200 = parser.parse_args(
        [
            "infer",
            "--input",
            "x.json",
            "--preset",
            "unsloth-studio",
            "--model",
            "local-m",
            "--timeout",
            "1200",
        ]
    )
    assert cli._resolve_timeout_and_retry_window(args_unsloth_1200, preset="unsloth-studio") == (
        1200.0,
        2400.0,
    )

    # 3. Cloud preset keeps 300s default & max(300, resolved_timeout) when explicit
    args_cloud = parser.parse_args(
        ["infer", "--input", "x.json", "--preset", "openai", "--model", "gpt-5"]
    )
    assert cli._resolve_timeout_and_retry_window(args_cloud, preset="openai") == (300.0, 300.0)
    args_cloud_600 = parser.parse_args(
        [
            "infer",
            "--input",
            "x.json",
            "--preset",
            "openai",
            "--model",
            "gpt-5",
            "--timeout",
            "600",
        ]
    )
    assert cli._resolve_timeout_and_retry_window(args_cloud_600, preset="openai") == (600.0, 600.0)

    # 4. Orchestrators derive max(300.0, provider.completion_kwargs["timeout"]) when None
    class _DummyProvider:
        model = "openai/local"

        def __init__(self, timeout_val: float | None) -> None:
            self.completion_kwargs = {} if timeout_val is None else {"timeout": timeout_val}

        def complete(self, *a: Any, **kw: Any) -> ProviderResponse:
            return ProviderResponse(
                message=LLMMessage(role=MessageRole.ASSISTANT, content="ok"),
                metadata=ProviderResponseMetadata(usage=ProviderUsage()),
            )

    ws = _make_ws("a1_orch", ("L1", "L2"), {"C1": {"L1": ("p", "a"), "L2": ("p", "a")}})
    fam_orch_hi = FamilySessionOrchestrator(_DummyProvider(5400.0), ws)
    assert fam_orch_hi.max_retry_seconds == pytest.approx(5400.0)
    fam_orch_def = FamilySessionOrchestrator(_DummyProvider(None), ws)
    assert fam_orch_def.max_retry_seconds == pytest.approx(300.0)
    ag_orch_hi = AgentOrchestrator(_DummyProvider(1200.0), registry=None)  # type: ignore[arg-type]
    assert ag_orch_hi.max_retry_seconds == pytest.approx(1200.0)

    # 5. Strict hostname-based loopback detection (never substring match!)
    for loop_url in (
        "http://127.0.0.1:8080/v1",
        "http://localhost:1234/v1",
        "http://[::1]:8000/v1",
    ):
        prov_l = LiteLLMProvider(
            model="openai/local",
            completion_kwargs={"api_base": loop_url, "api_key": "k"},
        )
        assert prov_l._is_loopback_endpoint() is True
    for remote_url in (
        "https://api.openai.com/v1",
        "http://127.0.0.1.evil.com/v1",
        "https://localhost.example.org/v1",
        None,
    ):
        ckw: dict[str, Any] = {"api_key": "k"}
        if remote_url is not None:
            ckw["api_base"] = remote_url
        prov_r = LiteLLMProvider(model="openai/gpt-5", completion_kwargs=ckw)
        assert prov_r._is_loopback_endpoint() is False

    # 6. LiteLLMProvider.complete converts Timeout to retryable CAPACITY only on loopback
    timeout_exc = litellm.Timeout(
        message="Read timed out", model="openai/local", llm_provider="openai"
    )
    prov_loop = LiteLLMProvider(
        model="openai/local",
        completion_kwargs={"api_base": "http://127.0.0.1:8080/v1", "api_key": "k"},
    )
    with patch("litellm.completion", side_effect=timeout_exc):
        with pytest.raises(ProviderTransientError) as exc_loop:
            prov_loop.complete([LLMMessage(role=MessageRole.USER, content="hi")], [])
    assert exc_loop.value.metadata is not None
    assert exc_loop.value.metadata.retryable is True
    assert exc_loop.value.metadata.kind == ProviderFailureKind.CAPACITY
    assert exc_loop.value.metadata.response_state == "unknown"

    prov_cloud = LiteLLMProvider(
        model="openai/gpt-5",
        completion_kwargs={"api_base": "https://api.openai.com/v1", "api_key": "k"},
    )
    with patch("litellm.completion", side_effect=timeout_exc):
        with pytest.raises(ProviderError) as exc_cloud:
            prov_cloud.complete([LLMMessage(role=MessageRole.USER, content="hi")], [])
    assert exc_cloud.value.metadata is not None
    assert exc_cloud.value.metadata.retryable is False
    assert exc_cloud.value.metadata.response_state == "unknown"


def test_a2_compaction_phase_a_kv_cache_safe_and_escalation() -> None:
    """A2: Phase A uses tool_choice='auto' on attempt 0, accepts valid content despite stray tool calls, escalates attempt 1 to 'none'."""
    ws = _make_ws("a2_comp", ("L1", "L2"), {"C1": {"L1": ("p", "a"), "L2": ("p", "a")}})
    prompt_txt = build_compaction_request_prompt(
        ws,
        reason="token_threshold",
        deferred_calls=(),
        thresholds=compute_compaction_thresholds(),
    )
    assert "DO NOT CALL ANY TOOLS" in prompt_txt.upper() or "NO TOOL CALLS" in prompt_txt.upper()

    valid_notebook_text = json.dumps(
        {
            "rev": ws.rev,
            "active_hypotheses_in_flight": ["Preliminary p > f hypothesis on L1."],
            "ruled_out_ideas": [],
            "open_concept_puzzles": [],
            "immediate_next_steps": ["Inspect remaining concepts."],
        }
    )

    # Case 1: attempt 0 emits stray tool call PLUS valid notebook -> accepted without attempt 1!
    seen_choices_1: list[str] = []
    seen_tool_counts_1: list[int] = []

    class _ValidWithStrayToolProvider:
        model = "test/local"

        def complete(self, messages, tools, *, tool_choice="auto", **kwargs):
            seen_choices_1.append(str(tool_choice))
            seen_tool_counts_1.append(len(tools))
            return ProviderResponse(
                message=LLMMessage(
                    role=MessageRole.ASSISTANT,
                    content=valid_notebook_text,
                    tool_calls=(
                        LLMToolCall(
                            call_id="stray_1",
                            name="inspect_workspace_summary",
                            arguments={},
                        ),
                    ),
                ),
                metadata=ProviderResponseMetadata(
                    usage=ProviderUsage(input_tokens=100, output_tokens=50, total_tokens=150),
                ),
            )

    defs = default_workspace_tool_registry().definitions()
    orch1 = FamilySessionOrchestrator(_ValidWithStrayToolProvider(), ws)
    orch1._messages.append(LLMMessage(role=MessageRole.USER, content="Start."))
    nb1 = orch1._run_compaction(
        reason="soft_milestone", deferred_calls=(), definitions=defs
    )
    assert nb1 is not None
    assert seen_choices_1 == ["auto"]
    assert seen_tool_counts_1[0] > 0
    # Synthetic tool refusal message recorded cleanly in audit history
    assert any(
        m.role == MessageRole.TOOL and m.tool_call_id == "stray_1"
        for m in orch1._messages.audit
    )

    # Case 2: attempt 0 emits stray tool call with empty content -> escalates attempt 1 to tool_choice="none"!
    seen_choices_2: list[str] = []

    class _EmptyStrayThenOkProvider:
        model = "test/local"

        def complete(self, messages, tools, *, tool_choice="auto", **kwargs):
            seen_choices_2.append(str(tool_choice))
            if len(seen_choices_2) == 1:
                return ProviderResponse(
                    message=LLMMessage(
                        role=MessageRole.ASSISTANT,
                        content="",
                        tool_calls=(
                            LLMToolCall(
                                call_id="stray_2",
                                name="inspect_workspace_summary",
                                arguments={},
                            ),
                        ),
                    ),
                    metadata=ProviderResponseMetadata(
                        usage=ProviderUsage(input_tokens=100, output_tokens=20, total_tokens=120),
                    ),
                )
            return ProviderResponse(
                message=LLMMessage(role=MessageRole.ASSISTANT, content=valid_notebook_text),
                metadata=ProviderResponseMetadata(
                    usage=ProviderUsage(input_tokens=120, output_tokens=50, total_tokens=170),
                ),
            )

    orch2 = FamilySessionOrchestrator(_EmptyStrayThenOkProvider(), ws)
    orch2._messages.append(LLMMessage(role=MessageRole.USER, content="Start."))
    nb2 = orch2._run_compaction(
        reason="soft_milestone", deferred_calls=(), definitions=defs
    )
    assert nb2 is not None
    assert seen_choices_2 == ["auto", "none"]


# ===========================================================================
# Domain B — CLI Paradigm Ingestion & Multi-Class Allomorph Sturtevant IR
# ===========================================================================


def test_b1_cli_include_paradigms_flag_and_manifest_autohonor(tmp_path: Path) -> None:
    """B1: --include-paradigms / --no-include-paradigms defaults None, auto-honors manifest, strips/validates JSON."""
    parser = cli._parser()
    a_def = parser.parse_args(["infer", "--input", "x.json", "--model", "m"])
    a_on = parser.parse_args(["infer", "--input", "x.json", "--model", "m", "--include-paradigms"])
    a_off = parser.parse_args(["infer", "--input", "x.json", "--model", "m", "--no-include-paradigms"])
    assert a_def.include_paradigms is None
    assert a_on.include_paradigms is True
    assert a_off.include_paradigms is False

    # JSON round-trip with paradigms: default preserves, --no-include-paradigms strips & updates text
    par = LexemeParadigm(
        variety_id="L1",
        concept_id="C1",
        citation_form_id="F_L1_C1_01",
        cells=(
            ParadigmCellForm(
                cell_form_id="P1", cell_id="NOM", is_citation=True, segments=("p", "a", "t")
            ),
            ParadigmCellForm(
                cell_form_id="P2", cell_id="GEN", is_citation=False, segments=("p", "a", "d", "a")
            ),
        ),
    )
    wl_with = WordlistInput(
        dataset_id="b1_json",
        taxa=(TaxonSpec(taxon_id="L1"), TaxonSpec(taxon_id="L2")),
        concept_ids=tuple(f"C{i}" for i in range(1, 11)),
        forms=(
            InputForm(form_id="F_L1_C1_01", taxon_id="L1", concept_id="C1", segments=("p", "a", "t")),
            InputForm(form_id="F_L2_C1_01", taxon_id="L2", concept_id="C1", segments=("p", "a", "d")),
        ),
        paradigms=(par,),
        include_paradigms=True,
    )
    p_with = tmp_path / "wl_with.json"
    p_with.write_text(wl_with.model_dump_json(), encoding="utf-8")

    wl_auto, txt_auto = cli._load_wordlist_input_for_cli(p_with, include_paradigms=None)
    assert wl_auto.include_paradigms is True
    assert len(wl_auto.paradigms) == 1

    wl_stripped, txt_stripped = cli._load_wordlist_input_for_cli(p_with, include_paradigms=False)
    assert wl_stripped.include_paradigms is False
    assert wl_stripped.paradigms == ()
    assert txt_stripped != txt_auto

    wl_without = wl_with.model_copy(update={"paradigms": (), "include_paradigms": False})
    p_without = tmp_path / "wl_without.json"
    p_without.write_text(wl_without.model_dump_json(), encoding="utf-8")
    with pytest.raises(ValueError, match="paradigm"):
        cli._load_wordlist_input_for_cli(p_without, include_paradigms=True)

    # Guarded live-bundle verification on SYNTH_R2_1_PARADIGM_FUS_6L if present
    r1_bundle = _R2_BENCH_ROOT / "SYNTH_R2_1_PARADIGM_FUS_6L"
    if (r1_bundle / "blind_manifest.json").is_file():
        wl_b_auto, _ = cli._load_wordlist_input_for_cli(r1_bundle, include_paradigms=None)
        wl_b_off, _ = cli._load_wordlist_input_for_cli(r1_bundle, include_paradigms=False)
        assert wl_b_auto.include_paradigms is True
        assert len(wl_b_auto.paradigms) > 0
        assert wl_b_off.include_paradigms is False
        assert wl_b_off.paradigms == ()

    r2_bundle = _R2_BENCH_ROOT / "SYNTH_R2_2_SIMPLE_TONE_AGGLUT_8L"
    if (r2_bundle / "blind_manifest.json").is_file():
        with pytest.raises(CLDFIngestionError):
            cli._load_wordlist_input_for_cli(r2_bundle, include_paradigms=True)


def test_b2_multiclass_allomorph_sturtevant_ir_and_rooting_min_2_taxa() -> None:
    """B2: Multi-class allomorph commutation rejects invariant suffix bijections, recovers stem neutralization, requires >=2 taxa for rooting."""
    # Construct variety L1 with:
    # - Citation cell CELL_04 (-d / -ed allomorphs), oblique CELL_05 (-na), oblique CELL_06 (-k invariant!)
    # - Genuine stem neutralization: stem-final dʒ alternates with ɟ before -na (3 lexemes)
    #   while non-alternating dʒ stays dʒ before -na (2 lexemes) -> n_alt=3, n_non=2 -> VALID!
    # - Invariant suffix -k on CELL_06 vs citation -d MUST NOT produce a bogus d~k signal!
    paradigms: list[LexemeParadigm] = []
    # 3 alternating stems (citation dʒ-ed, CELL_05 ɟ-na, CELL_06 dʒ-ek)
    for idx, stem_pre in enumerate([("p", "ˈa"), ("t", "ˈo"), ("m", "ˈu")], start=1):
        cid = f"C_ALT_{idx}"
        paradigms.append(
            LexemeParadigm(
                variety_id="L1",
                concept_id=cid,
                citation_form_id=f"F_L1_{cid}_01",
                cells=(
                    ParadigmCellForm(
                        cell_form_id=f"P_A{idx}_4",
                        cell_id="CELL_04",
                        is_citation=True,
                        segments=stem_pre + ("dʒ", "-", "e", "d"),
                        morphological_boundary_tokens=frozenset("-"),
                    ),
                    ParadigmCellForm(
                        cell_form_id=f"P_A{idx}_5",
                        cell_id="CELL_05",
                        is_citation=False,
                        segments=stem_pre + ("ɟ", "-", "n", "a"),
                        morphological_boundary_tokens=frozenset("-"),
                    ),
                    ParadigmCellForm(
                        cell_form_id=f"P_A{idx}_6",
                        cell_id="CELL_06",
                        is_citation=False,
                        segments=stem_pre + ("dʒ", "e", "k"),
                    ),
                ),
            )
        )
    # 3 non-alternating dʒ stems (citation dʒ-ed, CELL_05 dʒ-na, CELL_06 dʒ-ek)
    for idx, stem_pre in enumerate([("k", "ˈa"), ("s", "ˈe"), ("n", "ˈi")], start=1):
        cid = f"C_NON_{idx}"
        paradigms.append(
            LexemeParadigm(
                variety_id="L1",
                concept_id=cid,
                citation_form_id=f"F_L1_{cid}_01",
                cells=(
                    ParadigmCellForm(
                        cell_form_id=f"P_N{idx}_4",
                        cell_id="CELL_04",
                        is_citation=True,
                        segments=stem_pre + ("dʒ", "-", "e", "d"),
                        morphological_boundary_tokens=frozenset("-"),
                    ),
                    ParadigmCellForm(
                        cell_form_id=f"P_N{idx}_5",
                        cell_id="CELL_05",
                        is_citation=False,
                        segments=stem_pre + ("dʒ", "-", "n", "a"),
                        morphological_boundary_tokens=frozenset("-"),
                    ),
                    ParadigmCellForm(
                        cell_form_id=f"P_N{idx}_6",
                        cell_id="CELL_06",
                        is_citation=False,
                        segments=stem_pre + ("dʒ", "e", "k"),
                    ),
                ),
            )
        )
    # 4 vowel-final stems taking -d allomorph on CELL_04 and -k on CELL_06 (stress shifted)
    for idx, stem_pre in enumerate([("l", "a", "p", "e"), ("r", "o", "t", "i"), ("w", "a", "k", "o"), ("j", "e", "m", "a")], start=1):
        cid = f"C_V_{idx}"
        paradigms.append(
            LexemeParadigm(
                variety_id="L1",
                concept_id=cid,
                citation_form_id=f"F_L1_{cid}_01",
                cells=(
                    ParadigmCellForm(
                        cell_form_id=f"P_V{idx}_4",
                        cell_id="CELL_04",
                        is_citation=True,
                        segments=(stem_pre[0], "ˈ" + stem_pre[1], stem_pre[2], stem_pre[3], "-", "d"),
                        morphological_boundary_tokens=frozenset("-"),
                    ),
                    ParadigmCellForm(
                        cell_form_id=f"P_V{idx}_5",
                        cell_id="CELL_05",
                        is_citation=False,
                        segments=(stem_pre[0], stem_pre[1], stem_pre[2], "ˈ" + stem_pre[3], "-", "n", "a"),
                        morphological_boundary_tokens=frozenset("-"),
                    ),
                    ParadigmCellForm(
                        cell_form_id=f"P_V{idx}_6",
                        cell_id="CELL_06",
                        is_citation=False,
                        segments=stem_pre + ("k",),
                    ),
                ),
            )
        )

    rep = analyze_family_paradigms(paradigms)
    pairs = {(s.neutralized_segment, s.proposed_underlying_segment) for s in rep.signals}
    # Genuine stem-final dʒ ~ ɟ neutralization is recovered
    assert ("dʒ", "ɟ") in pairs
    # Invariant suffix bijection d ~ k MUST NOT emit a bogus Sturtevant signal!
    assert ("d", "k") not in pairs
    assert ("k", "d") not in pairs
    assert all(s.non_alternating_count >= 1 for s in rep.signals)

    # Single-taxon paradigm neutralization MUST NOT add rooting asymmetry score in diagnose_root_asymmetries
    cforms = {
        p.concept_id: {
            "L1": p.cells[0].segments,
            "L2": ("p", "a", "t", "a"),
            "L3": ("p", "a", "t", "a"),
            "L4": ("p", "a", "t", "a"),
        }
        for p in paradigms
    }
    ws_single = _make_ws(
        "b2_root_1tax",
        ("L1", "L2", "L3", "L4"),
        cforms,
        newick="((L1,L2)N1,(L3,L4)N2)Root;",
        paradigms=tuple(paradigms),
    )
    diag_single = diagnose_root_asymmetries(ws_single, include_paradigms=True)
    # Single-taxon signal (only L1) cannot discriminate roots -> 0 paradigm rooting evidence
    assert all(
        not any("paradigm" in str(ev).lower() for ev in cand.get("asymmetry_evidence", ()))
        for cand in diag_single.get("candidate_roots", ())
    )


# ===========================================================================
# Domain C — Multi-Taxon Paragoge Guard & Tonal/Harmony/Apocope Conservatism
# ===========================================================================


def test_c1_multi_taxon_paragoge_guard_and_passenger_stripping() -> None:
    """C1: Multi-taxon uniform-paragoge clades trigger paragoge_apocope_symmetric=True while diverse vowel retentions stay False."""
    # 7 taxa: L1, L2, L3 have uniform final -i paragoge (0 codas); L4..L7 end in consonants!
    paragogic_taxa = ("L1", "L2", "L3")
    coda_taxa = ("L4", "L5", "L6", "L7")
    all_taxa = paragogic_taxa + coda_taxa
    stems = [
        ("p", "a", "t"),
        ("k", "o", "m"),
        ("s", "u", "n"),
        ("m", "e", "l"),
        ("t", "a", "k"),
        ("n", "i", "p"),
        ("r", "a", "s"),
        ("l", "o", "t"),
    ]
    active_forms: list[Any] = []
    # Build mock ActiveForm-like objects via FamilyWorkspace + _CorrespondencePattern
    cforms = {
        f"C{i:02d}": {
            **{t: st + ("i",) for t in paragogic_taxa},
            **{t: st for t in coda_taxa},
        }
        for i, st in enumerate(stems, start=1)
    }
    ws_para = _make_ws(
        "c1_para",
        all_taxa,
        cforms,
        newick="(((L1,L2)N12,L3)N_P,((L4,L5)N45,(L6,L7)N67)N_C)Root;",
    )
    af_para = _resolve_active_forms(ws_para)
    pats_para, _ = _extract_correspondence_patterns(ws_para)
    lt_para = _detect_lost_trigger_witnesses(pats_para, active_forms=af_para)
    para_i = [
        w
        for w in lt_para
        if set(w["preserved_taxa"]) == set(paragogic_taxa)
        and set(w["deleted_taxa"]) == set(coda_taxa)
    ]
    assert len(para_i) >= 1
    assert all(w["paragoge_apocope_symmetric"] is True for w in para_i)

    # Contrast: diverse vowel retention (-a/-i/-u/-e/-o across concepts in L1,L2,L3) MUST stay False!
    diverse_vs = ("a", "i", "u", "e", "o", "a", "u", "e")
    extra_stems = [
        ("p", "e", "k"),
        ("t", "o", "p"),
        ("k", "i", "t"),
        ("s", "a", "m"),
    ]
    cforms_div = {
        **{
            f"C_I_{i:02d}": {
                **{t: st + ("i",) for t in paragogic_taxa},
                **{t: st for t in coda_taxa},
            }
            for i, st in enumerate(extra_stems, start=1)
        },
        **{
            f"C_D_{i:02d}": {
                **{t: st + (v,) for t in paragogic_taxa},
                **{t: st for t in coda_taxa},
            }
            for i, (st, v) in enumerate(zip(stems, diverse_vs, strict=True), start=1)
        },
    }
    ws_div = _make_ws(
        "c1_div",
        all_taxa,
        cforms_div,
        newick="(((L1,L2)N12,L3)N_P,((L4,L5)N45,(L6,L7)N67)N_C)Root;",
    )
    af_div = _resolve_active_forms(ws_div)
    pats_div, _ = _extract_correspondence_patterns(ws_div)
    lt_div = _detect_lost_trigger_witnesses(pats_div, active_forms=af_div)
    div_i = [
        w
        for w in lt_div
        if set(w["preserved_taxa"]) == set(paragogic_taxa)
        and set(w["deleted_taxa"]) == set(coda_taxa)
    ]
    assert len(div_i) >= 1
    assert all(w["paragoge_apocope_symmetric"] is False for w in div_i)


def test_c2_tonal_conservatism_harmony_folding_and_apocope_skeleton() -> None:
    """C2: Tone loss/explosion conservatism, NFD nasal+harmony folding, and tightened apocope skeleton check."""
    # 1. _is_apocope_exposed_pair rejects -CV suffixes and divergent consonant skeletons, keeps genuine apocope
    assert _is_apocope_exposed_pair(("b", "a", "xʷ", "e", "j", "a", "d"), ("b", "a", "xʷ", "e", "j", "a", "d", "k", "u")) is False
    assert _is_apocope_exposed_pair(("j", "e", "t"), ("j", "e", "t", "k", "u")) is False
    assert _is_apocope_exposed_pair(("ʔ", "uː", "k", "u", "b"), ("b", "a", "w", "e", "l", "u")) is False
    assert _is_apocope_exposed_pair(("k", "o", "n", "e", "t"), ("l", "i", "c", "e", "ʃ", "i")) is False
    assert _is_apocope_exposed_pair(("l", "u", "t", "e", "s"), ("s", "o", "j", "u", "k", "a")) is False
    assert _is_apocope_exposed_pair(("t", "e", "ŋ", "a", "m"), ("t", "e", "ŋ", "a", "m", "a")) is True
    assert _is_apocope_exposed_pair(("k", "a", "l", "p", "i", "n"), ("k", "a", "l", "b", "i", "n", "a")) is True

    # 2. tone_loss flag fires on atonal sister when >50% (>=2) sisters are tonal (without voiced-stop preservation)
    bases = [
        ("p", "a", "t", "a"),
        ("t", "i", "k", "u"),
        ("k", "o", "m", "a"),
        ("s", "u", "n", "i"),
        ("m", "e", "l", "a"),
        ("n", "a", "p", "u"),
        ("l", "i", "t", "o"),
        ("r", "a", "k", "e"),
    ]
    tones_alt = ("⁵⁵", "¹¹", "⁵⁵", "¹¹", "⁵⁵", "¹¹", "⁵⁵", "¹¹")
    forms_tloss = {
        "T1": [b + (tn,) for b, tn in zip(bases, tones_alt, strict=True)],
        "T2": [b + (tn,) for b, tn in zip(bases, tones_alt, strict=True)],
        "T3": [b + (tn,) for b, tn in zip(bases, tones_alt, strict=True)],
        "ATONAL_LOST": list(bases),
    }
    reps_tl = {r.taxon_id: r for r in compute_child_conservatism_reports(forms_tloss)}
    assert "tone_loss" in reps_tl["ATONAL_LOST"].erosion_flags
    assert reps_tl["T1"].conservatism_score > reps_tl["ATONAL_LOST"].conservatism_score

    # 3. tone_split_explosion flags 7-tone contour-heavy daughter against compact 2-tone level sisters
    exploded_tones = ("⁵⁵", "¹¹", "³⁵", "⁵¹", "²¹⁴", "³¹", "⁴⁵", "²⁴")
    forms_texp = {
        "COMP1": [b + (tn,) for b, tn in zip(bases, tones_alt, strict=True)],
        "COMP2": [b + (tn,) for b, tn in zip(bases, tones_alt, strict=True)],
        "COMP3": [b + (tn,) for b, tn in zip(bases, tones_alt, strict=True)],
        "EXPLODED": [b + (tn,) for b, tn in zip(bases, exploded_tones, strict=True)],
    }
    reps_te = {r.taxon_id: r for r in compute_child_conservatism_reports(forms_texp)}
    assert "tone_split_explosion" in reps_te["EXPLODED"].erosion_flags
    assert reps_te["COMP1"].conservatism_score > reps_te["EXPLODED"].conservatism_score

    # 4. NFD nasalization + front-rounded harmony folding prevents secondary-split inflation
    clean_forms = [
        ("p", "u", "t", "i"),
        ("t", "u", "k", "i"),
        ("k", "u", "p", "e"),
        ("s", "u", "t", "e"),
        ("p", "u", "n", "i"),
        ("t", "u", "m", "i"),
        ("k", "u", "n", "e"),
        ("s", "u", "m", "e"),
        ("l", "u", "n", "i"),
        ("r", "u", "m", "i"),
        ("p", "o", "t", "i"),
        ("t", "o", "k", "i"),
        ("k", "o", "p", "e"),
        ("s", "o", "t", "e"),
        ("p", "o", "n", "i"),
        ("t", "o", "m", "i"),
        ("k", "o", "n", "e"),
        ("s", "o", "m", "e"),
        ("l", "o", "n", "i"),
        ("r", "o", "m", "i"),
        ("p", "a", "n", "a"),
        ("t", "a", "m", "a"),
        ("k", "a", "n", "u"),
        ("s", "a", "m", "o"),
        ("p", "a", "t", "a"),
        ("t", "a", "k", "u"),
        ("k", "o", "t", "a"),
        ("s", "u", "p", "a"),
        ("m", "a", "l", "u"),
        ("r", "u", "k", "a"),
        ("p", "o", "k", "u"),
        ("t", "u", "p", "o"),
        ("k", "a", "p", "a"),
        ("s", "a", "t", "u"),
        ("l", "u", "t", "a"),
    ]
    # Secondary innovator applies u,o > y,ø before front vowel AND V > Ṽ / _ $NASAL
    innov_forms = [
        ("p", "y", "t", "i"),
        ("t", "y", "k", "i"),
        ("k", "y", "p", "e"),
        ("s", "y", "t", "e"),
        ("p", "ỹ", "n", "i"),
        ("t", "ỹ", "m", "i"),
        ("k", "ỹ", "n", "e"),
        ("s", "ỹ", "m", "e"),
        ("l", "ỹ", "n", "i"),
        ("r", "ỹ", "m", "i"),
        ("p", "ø", "t", "i"),
        ("t", "ø", "k", "i"),
        ("k", "ø", "p", "e"),
        ("s", "ø", "t", "e"),
        ("p", "ø̃", "n", "i"),
        ("t", "ø̃", "m", "i"),
        ("k", "ø̃", "n", "e"),
        ("s", "ø̃", "m", "e"),
        ("l", "ø̃", "n", "i"),
        ("r", "ø̃", "m", "i"),
        ("p", "ã", "n", "a"),
        ("t", "ã", "m", "a"),
        ("k", "ã", "n", "u"),
        ("s", "ã", "m", "o"),
        ("p", "a", "t", "a"),
        ("t", "a", "k", "u"),
        ("k", "o", "t", "a"),
        ("s", "u", "p", "a"),
        ("m", "a", "l", "u"),
        ("r", "u", "k", "a"),
        ("p", "o", "k", "u"),
        ("t", "u", "p", "o"),
        ("k", "a", "p", "a"),
        ("s", "a", "t", "u"),
        ("l", "u", "t", "a"),
    ]
    reps_fold = {
        r.taxon_id: r
        for r in compute_child_conservatism_reports({"CLEAN": clean_forms, "INNOV": innov_forms})
    }
    assert reps_fold["INNOV"].conservatism_score <= reps_fold["CLEAN"].conservatism_score + 0.05


# ===========================================================================
# Domain D — Stale Hypothesis Guard, Binary Root Ties, Assembly Guards & Cap
# ===========================================================================


def test_d1_stale_hypothesis_rejected_on_child_ids_change() -> None:
    """D1: Pre-reroot hypothesis_id is rejected with code='hypothesis-stale' in BOTH test_proto_assembly and commit_node_proto_lexicon."""
    cforms = {
        f"C{i:02d}": {t: ("p", "a", "t", "a") for t in ("L1", "L2", "L3", "L4")}
        for i in range(1, 5)
    }
    ws = _make_ws("d1_stale", ("L1", "L2", "L3", "L4"), cforms, newick="((L1,L2)N1,(L3,L4)N2)Root;")
    asm_before = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(node_id="Root"),
        ws,
        "asm-pre",
    )
    # Reroot so Root's child_ids change from (N1, N2) to (L1, ...)
    reroot_tree(
        ws,
        rationale="Reroot on N1->L1 edge to change Root child_ids.",
        asymmetry_evidence_summary="Synthetic reroot to verify stale hypothesis child_ids guard.",
        target_mode="split_edge",
        edge_parent_id="N1",
        edge_child_id="L1",
    )
    with pytest.raises(ToolInputError) as exc_asm:
        workspace_test_proto_assembly(
            WorkspaceTestProtoAssemblyArgs(
                node_id="Root",
                base_hypothesis_id=asm_before.hypothesis_id,
            ),
            ws,
            "asm-post",
        )
    assert exc_asm.value.code == "hypothesis-stale"

    with pytest.raises(ToolInputError) as exc_commit:
        commit_node_proto_lexicon(
            CommitNodeProtoLexiconArgs(
                rationale="Attempt to commit stale pre-reroot hypothesis.",
                node_id="Root",
                hypothesis_id=asm_before.hypothesis_id,
            ),
            ws,
            "commit-post",
        )
    assert exc_commit.value.code == "hypothesis-stale"


def test_d2_binary_root_etymon_tie_candidate_only_on_root() -> None:
    """D2: Binary Root emits tie candidate ranked by clade support with both candidates in beam; non-Root binary clade does NOT fabricate."""
    cforms = {
        "C1": {t: ("m", "a", "n", "a") for t in ("L1", "L2", "L3", "L4")},
        "C2": {t: ("s", "a", "l", "a") for t in ("L1", "L2", "L3", "L4")},
        "C3": {t: ("t", "o", "r", "a") for t in ("L1", "L2", "L3", "L4")},
        "C4": {t: ("k", "a", "p", "u") for t in ("L1", "L2", "L3", "L4")},
        # Competing native etymons across binary Root ((L1,L2,L3)Proto_A, L4)Root
        "C_TIE": {
            "L1": ("p", "e", "l", "o"),
            "L2": ("p", "e", "l", "o"),
            "L3": ("p", "e", "l", "o"),
            "L4": ("k", "u", "z", "i", "n"),
        },
    }
    ws = _make_ws(
        "d2_root_tie",
        ("L1", "L2", "L3", "L4"),
        cforms,
        newick="((L1,L2,L3)Proto_A,L4)Root;",
    )
    snap = ws.current_snapshot
    cg_a = next(cid for cid, cg in snap.cognate_clusters.items() if "F_L1_C_TIE_01" in cg.form_ids)
    _commit_protos(
        ws,
        {
            "Proto_A": {
                "C1": ("m", "a", "n", "a"),
                "C2": ("s", "a", "l", "a"),
                "C3": ("t", "o", "r", "a"),
                "C4": ("k", "a", "p", "u"),
                "C_TIE": ("p", "e", "l", "o"),
            }
        },
        source_clusters_by_node={"Proto_A": {"C_TIE": cg_a}},
    )
    asm = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(node_id="Root", detail=AssemblyDetail.FULL),
        ws,
        "asm-root",
    )
    hyp = ws._node_hypotheses[asm.hypothesis_id]
    # Picks 3-leaf committed Proto_A over 1-leaf L4, keeping BOTH candidates in beam!
    assert hyp["proto_forms_by_concept"]["C_TIE"] == ("p", "e", "l", "o")
    beam_forms = [seg for seg, _w in hyp["beam_by_concept"]["C_TIE"]]
    assert ("p", "e", "l", "o") in beam_forms
    assert ("k", "u", "z", "i", "n") in beam_forms
    assert any("binary_root_etymon_tie_candidate" in a for a in asm.advisories)

    # Committing Root and verifying Root->L4 excludes L4's divergent cluster cleanly (0 residual bloat)
    commit_node_proto_lexicon(
        CommitNodeProtoLexiconArgs(
            rationale="Commit binary Root proto-lexicon.",
            node_id="Root",
            hypothesis_id=asm.hypothesis_id,
        ),
        ws,
        "commit-root",
    )
    br_l4 = verify_branch_derivation(ws, "Root", "L4")
    assert br_l4.excluded_lexical_replacement_count == 1
    assert br_l4.exact_match_rate == pytest.approx(1.0)

    # STRICT NO on binary non-Root clade!
    cforms_nonroot = {
        "C1": {t: ("m", "a", "n", "a") for t in ("L1", "L2", "L3", "L4")},
        "C2": {t: ("s", "a", "l", "a") for t in ("L1", "L2", "L3", "L4")},
        "C3": {t: ("t", "o", "r", "a") for t in ("L1", "L2", "L3", "L4")},
        "C_DIV": {
            "L1": ("p", "e", "l", "o"),
            "L2": ("k", "u", "z", "i", "n"),
            "L3": ("w", "a", "r", "a", "m"),
            "L4": ("w", "a", "r", "a", "m"),
        },
    }
    ws_nr = _make_ws(
        "d2_nonroot",
        ("L1", "L2", "L3", "L4"),
        cforms_nonroot,
        newick="((L1,L2)Proto_West,(L3,L4)Proto_East)Root;",
    )
    asm_pw = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(node_id="Proto_West"),
        ws_nr,
        "asm-pw",
    )
    assert "C_DIV" in asm_pw.missing_concept_ids
    assert "C_DIV" not in ws_nr._node_hypotheses[asm_pw.hypothesis_id]["proto_forms_by_concept"]


def test_d3_width1_dash_guard_fusion_prefix_outlier_stem_and_auto_stress() -> None:
    """D3: Width-1 '-' guard, fused prefix disambiguation, cognate-stem outlier protection, auto-stress gating, proxy paragoge preference."""
    # 1. _extract_boundary_fusion_summary filters has_left and has_right + disambiguates prefix vs suffix
    aln_pref_fused = SimpleNamespace(
        alignments=(
            SimpleNamespace(
                concept_id="C_PREF",
                members=(
                    SimpleNamespace(
                        variety_id="L1",
                        form_id="F_L1_C_PREF_01",
                        is_anchor=False,
                        aligned_segments=("u", "-", "t", "e", "ɟ", "i", "p"),
                    ),
                    SimpleNamespace(
                        variety_id="L2",
                        form_id="F_L2_C_PREF_01",
                        is_anchor=False,
                        aligned_segments=("u", None, "t", "e", "ɟ", "i", "p"),
                    ),
                    SimpleNamespace(
                        variety_id="L3",
                        form_id="F_L3_C_PREF_01",
                        is_anchor=False,
                        aligned_segments=(None, None, "t", "e", "ɟ", "i", "p"),
                    ),
                ),
            ),
        )
    )
    # Ensure L3 (missing left side) is NOT falsely called fused, and L2 IS called prefix!
    summaries = _extract_boundary_fusion_summary(aln_pref_fused, ("L1", "L2", "L3"))  # type: ignore[arg-type]
    assert len(summaries) == 1
    assert "prefix" in summaries[0]
    assert "L2" in summaries[0]
    assert "L3" not in summaries[0]

    # 2. Width-1 '-' binary guard rejects incompatible '-' when witness is not a dash child
    cforms_dash = {
        "C1": {"L1": ("p", "a", "t", "a"), "L2": ("p", "a", "t", "a")},
        "C2": {"L1": ("k", "o", "m", "a"), "L2": ("k", "o", "m", "a")},
        "C3": {"L1": ("m", "u", "n", "i"), "L2": ("m", "u", "n", "i")},
        "C_DASH": {
            "L1": ("ɲ", "a", "k", "i", "n", "i", "-", "w"),
            "L2": ("ɲ", "a", "k", "i", "n", "i", "t", "a", "p"),
        },
    }
    ws_dash = _make_ws("d3_dash", ("L1", "L2"), cforms_dash, newick="(L1,L2)Root;")
    asm_dash = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(node_id="Root", residue_witness_child_id="L2"),
        ws_dash,
        "asm-dash",
    )
    assert "-" not in ws_dash._node_hypotheses[asm_dash.hypothesis_id]["proto_forms_by_concept"]["C_DASH"]

    # 3. Cognate-stem protection in outlier_chaos_guard rescues shorter-stem witness (ceb vs cebij)
    cforms_stem = {
        "C1": {t: ("m", "a", "n", "a") for t in ("L1", "L2", "L3", "L4")},
        "C2": {t: ("s", "a", "l", "a") for t in ("L1", "L2", "L3", "L4")},
        "C3": {t: ("t", "o", "r", "a") for t in ("L1", "L2", "L3", "L4")},
        "C_STEM": {
            "L1": ("c", "e", "b", "i", "j", "e", "g", "u", "b"),
            "L2": ("c", "e", "b", "i", "j", "e", "g", "u", "b"),
            "L3": ("c", "e", "b", "i", "j", "e", "g", "u", "b"),
            "L4": ("c", "e", "b"),
        },
    }
    ws_stem = _make_ws("d3_stem", ("L1", "L2", "L3", "L4"), cforms_stem)
    asm_stem = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(node_id="Root", residue_witness_child_id="L4"),
        ws_stem,
        "asm-stem",
    )
    # L4 ('ceb') is NOT falsely dropped by outlier_chaos_guard when witnessing C_STEM!
    assert not any(
        "outlier_truncation_guard" in a and "C_STEM" in a for a in asm_stem.advisories
    )

    # 4. effective_auto_stress prevents stress leakage onto unstressed witness
    cforms_stress = {
        "C1": {"L1": ("p", "ˈa", "t", "a"), "L2": ("p", "ˈa", "t", "a"), "L3": ("p", "a", "t", "a")},
        "C2": {"L1": ("k", "ˈo", "m", "a"), "L2": ("k", "ˈo", "m", "a"), "L3": ("k", "o", "m", "a")},
        "C3": {"L1": ("s", "ˈu", "n", "i"), "L2": ("s", "ˈu", "n", "i"), "L3": ("s", "u", "n", "i")},
        "C4": {"L1": ("m", "ˈe", "l", "a"), "L2": ("m", "ˈe", "l", "a"), "L3": ("m", "e", "l", "a")},
    }
    ws_st = _make_ws("d3_stress", ("L1", "L2", "L3"), cforms_stress)
    asm_st = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(node_id="Root", residue_witness_child_id="L3"),
        ws_st,
        "asm-st",
    )
    root_protos_st = ws_st._node_hypotheses[asm_st.hypothesis_id]["proto_forms_by_concept"]
    assert all(
        "ˈ" not in tok and "ˌ" not in tok
        for segs in root_protos_st.values()
        for tok in segs
    )

    # 5. Uncommitted clade proxy prefers non-paragogic descendant over paragogic descendant in survey_node_dossier
    stems_p = [
        ("p", "a", "t"),
        ("k", "o", "m"),
        ("s", "u", "n"),
        ("m", "e", "l"),
        ("t", "a", "k"),
        ("n", "i", "p"),
        ("r", "a", "s"),
        ("l", "o", "t"),
    ]
    cforms_proxy = {
        f"C{i:02d}": {
            "L_PARA": st + ("i",),
            "L_CLEAN": st,
            "L_B1": st,
            "L_B2": st,
        }
        for i, st in enumerate(stems_p, start=1)
    }
    ws_proxy = _make_ws(
        "d3_proxy",
        ("L_PARA", "L_CLEAN", "L_B1", "L_B2"),
        cforms_proxy,
        newick="((L_PARA,L_CLEAN)Proto_A,(L_B1,L_B2)Proto_B)Root;",
    )
    dossier = survey_node_dossier(SurveyNodeDossierArgs(node_id="Root"), ws_proxy, "surv-root")
    pb_rep = next(r for r in dossier.conservatism_reports if r.taxon_id == "Proto_B")
    assert "vowel_apocope" not in pb_rep.erosion_flags


def test_d4_round_robin_tier1a_cap_and_proven_replaced_cap() -> None:
    """D4: inspect_cognate_candidates caps unreplaced Tier-1a round-robin across clades so Tier-1b leaf loans aren't starved."""
    taxa = ("L01", "L02", "L03", "L04", "L05", "L06", "L07", "L08")
    newick = "((L01,L02)Proto_A,(L03,L04)Proto_B,L05,((L06,L07)Proto_C,L08)Proto_East)Root;"
    cforms: dict[str, dict[str, tuple[str, ...]]] = {}
    root_p: dict[str, tuple[str, ...]] = {}
    east_p: dict[str, tuple[str, ...]] = {}
    b_p: dict[str, tuple[str, ...]] = {}

    # 6 unreplaced subclade contact hits linking Proto_A & Proto_B against conservative Root/Proto_East
    sub_loans = (
        ("C_S1", ("t", "u", "s", "i", "m", "a"), ("s", "i", "f", "i")),
        ("C_S2", ("k", "o", "m", "a", "r", "i"), ("p", "i", "l", "a")),
        ("C_S3", ("b", "e", "r", "u", "n", "a"), ("m", "a", "n", "u")),
        ("C_S4", ("g", "a", "n", "o", "l", "u"), ("t", "i", "r", "o")),
        ("C_S5", ("d", "u", "l", "e", "s", "a"), ("k", "a", "s", "e")),
        ("C_S6", ("v", "i", "n", "a", "t", "u"), ("p", "o", "k", "a")),
    )
    for cid, loan_w, nat_w in sub_loans:
        cforms[cid] = {
            t: (loan_w if t in ("L01", "L02", "L03", "L04") else nat_w) for t in taxa
        }
        root_p[cid] = nat_w
        east_p[cid] = nat_w
        b_p[cid] = loan_w

    # 2 Tier-1b single-leaf loans on L05 matching Proto_B
    for idx, lw in enumerate([("k", "u", "m", "o", "r", "i"), ("z", "e", "m", "i", "k", "o")], start=1):
        cid = f"C_LEAF_{idx:02d}"
        cforms[cid] = {
            t: (lw if t in ("L05", "L03", "L04") else ("p", "a", "t", "a")) for t in taxa
        }
        root_p[cid] = ("p", "a", "t", "a")
        east_p[cid] = ("p", "a", "t", "a")
        b_p[cid] = lw

    ws = _make_ws("d4_cap", taxa, cforms, newick=newick)
    _commit_protos(ws, {"Root": root_p, "Proto_East": east_p, "Proto_B": b_p})
    res = inspect_cognate_candidates(ws, include_cross_concept_shifts=False, limit=16)
    # global_cap = max(3, 16 // 4) = 4 unreplaced subclade candidates max ahead of Tier-1b leaf loans!
    leaf_indices = [
        i for i, c in enumerate(res.cluster_outliers) if c.inferred_recipient_clade is None
    ]
    assert leaf_indices, "Expected Tier-1b leaf loan candidates to surface"
    first_leaf = leaf_indices[0]
    unrep_before_leaf = [
        c
        for c in res.cluster_outliers[:first_leaf]
        if c.inferred_recipient_clade is not None and "EXT_SUBSTRATE" not in c.reason
    ]
    assert len(unrep_before_leaf) <= max(3, 16 // 4)


# ===========================================================================
# Domain E — Verifier, Critic & Evaluator Fidelity
# ===========================================================================


def test_e1_decoupled_segmental_tone_metric_child_stress_wording_and_net_noop_swap() -> None:
    """E1: Tone stays blocking even alongside stress-only residuals; internal edges emit unassigned_child_stress; net-no-op swaps don't block."""
    # 1. Mixed branch: 2 stress-only residuals + 8 tone-only residuals -> segmental=1.0, stress_adjusted=0.2 (< 0.30 hard-blocking!), STILL BLOCKING!
    onsets = ["p", "t", "k", "m", "n", "s", "l", "r", "w", "j"]
    cforms_mix = {}
    for idx, ons in enumerate(onsets, start=1):
        cid = f"C{idx:02d}"
        if idx <= 2:
            # Stress-only residual on L_MIX (unstressed Root -> stressed L_MIX, same tone ³³)
            cforms_mix[cid] = {
                "L_BASE": (ons, "a", "t", "i", "³³"),
                "L_MIX": (ons, "ˈa", "t", "i", "³³"),
            }
        else:
            # Tone-only residual on L_MIX (tone ³³ -> ⁵⁵)
            cforms_mix[cid] = {
                "L_BASE": (ons, "a", "t", "i", "³³"),
                "L_MIX": (ons, "ˈa", "t", "i", "⁵⁵"),
            }
    ws_mix = _make_ws("e1_mix", ("L_BASE", "L_MIX"), cforms_mix, newick="(L_BASE,L_MIX)Root;")
    _commit_protos(
        ws_mix,
        {"Root": {f"C{idx:02d}": (ons, "a", "t", "i", "³³") for idx, ons in enumerate(onsets, start=1)}},
    )
    br_mix = verify_branch_derivation(ws_mix, "Root", "L_MIX")
    assert br_mix.stress_only_residual_count == 2
    assert br_mix.tone_only_residual_count == 8
    assert br_mix.segmental_exact_match_rate == pytest.approx(1.0)
    assert br_mix.stress_adjusted_exact_match_rate == pytest.approx(0.2)
    assert any("forward_cascade_residual_mismatch" in a for a in br_mix.advisories)

    rep_mix = evaluate_real_run_substance_v2(ws_mix)
    assert any(
        f.check_kind == "forward_cascade_residual_mismatch"
        and f.severity == "blocking"
        and f.edge_key == "Root->L_MIX"
        for f in rep_mix.findings
    )

    # 2. Internal edge unassigned_child_stress wording (NOT unassigned_leaf_stress!)
    cforms_int = {
        f"C{i:02d}": {t: (ons, "ˈa", "t", "a") for t in ("L1", "L2", "L3")}
        for i, ons in enumerate(["p", "t", "k", "m"], start=1)
    }
    ws_int = _make_ws(
        "e1_int_stress",
        ("L1", "L2", "L3"),
        cforms_int,
        newick="((L1,L2)Proto_Mid,L3)Root;",
    )
    _commit_protos(
        ws_int,
        {
            "Root": {f"C{i:02d}": (ons, "a", "t", "a") for i, ons in enumerate(["p", "t", "k", "m"], start=1)},
            "Proto_Mid": {f"C{i:02d}": (ons, "ˈa", "t", "a") for i, ons in enumerate(["p", "t", "k", "m"], start=1)},
        },
    )
    br_int = verify_branch_derivation(ws_int, "Root", "Proto_Mid")
    assert any("unassigned_child_stress:" in a for a in br_int.advisories)
    assert not any("unassigned_leaf_stress:" in a for a in br_int.advisories)
    rep_int = evaluate_real_run_substance_v2(ws_int)
    assert any(f.subject_id == "unassigned_child_stress:Root->Proto_Mid" for f in rep_int.findings)

    # 3. Net-no-op inverse swap (causes_vacuous_rule_ids == (), causes_net_noop_rule_ids == ('r_undo',))
    cforms_noop = {
        "C1": {"L1": ("p", "i", "t", "a"), "L2": ("p", "u", "t", "a")},
        "C2": {"L1": ("k", "i", "l", "a"), "L2": ("k", "u", "l", "a")},
        "C3": {"L1": ("m", "i", "n", "a"), "L2": ("m", "u", "n", "a")},
        "C4": {"L1": ("t", "i", "p", "a"), "L2": ("t", "i", "p", "a")},
    }
    ws_noop = _make_ws("e1_noop", ("L1", "L2"), cforms_noop, newick="(L1,L2)Root;")
    _commit_protos(
        ws_noop,
        {
            "Root": {
                "C1": ("p", "u", "t", "a"),
                "C2": ("k", "u", "l", "a"),
                "C3": ("m", "u", "n", "a"),
                "C4": ("t", "i", "p", "a"),
            }
        },
    )
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Install u>i followed by inverse i>u so swapping makes i>u a net no-op (not vacuous).",
            parent_id="Root",
            child_id="L1",
            action="batch_set",
            rules=(
                OrderedSoundRuleSpec(rationale="Raise u to i.", rule_id="r_keep", dsl="u > i / _ C V"),
                OrderedSoundRuleSpec(rationale="Inverse i to u.", rule_id="r_undo", dsl="i > u / _ C V"),
            ),
        ),
        ws_noop,
        "edit-noop",
    )
    br_noop = verify_branch_derivation(ws_noop, "Root", "L1")
    assert len(br_noop.ordering_diagnostics) == 1
    diag_n = br_noop.ordering_diagnostics[0]
    assert diag_n.exact_match_delta == 4
    assert diag_n.causes_vacuous_rule_ids == ()
    assert diag_n.causes_net_noop_rule_ids == ("r_undo",)
    assert any("over_applying_rule:" in a for a in br_noop.advisories)
    assert not any("chronology_ordering_inconsistency:" in a for a in br_noop.advisories)

    fam_noop = verify_family_derivation(ws_noop)
    r_l1 = next(r for r in fam_noop.branch_rollups if r.edge_key == "Root->L1")
    assert r_l1.beneficial_swap_count == 0

    rep_noop = evaluate_real_run_substance_v2(ws_noop)
    assert not any(
        f.check_kind == "chronology_ordering_inconsistency" and f.severity == "blocking"
        for f in rep_noop.findings
    )
    assert any(
        f.check_kind == "forward_cascade_residual_mismatch"
        and f.severity == "advisory"
        and f.subject_id == "over_applying_rule:r_undo"
        for f in rep_noop.findings
    )


def test_e2_tone_loss_virtual_rules_stress_shift_matching_and_composed_chain_bleeding() -> None:
    """E2: tone_loss-only virtual rule emission + coalescing, STRESS > <policy> matching, and composed-chain e2e bleeding."""
    # 1. tone_loss-only bundle (0 tone_drift, 0 tonogenesis) emits virtual delete rule and coalesces split ¹¹>Ø + ⁵⁵>Ø
    pforms_tl = (
        _make_proto_form("N00", "C1", ("p", "a", "¹¹"), form_id="PF1"),
        _make_proto_form("N00", "C2", ("t", "i", "¹¹"), form_id="PF2"),
        _make_proto_form("N00", "C3", ("k", "u", "⁵⁵"), form_id="PF3"),
        _make_proto_form("N00", "C4", ("m", "o", "⁵⁵"), form_id="PF4"),
    )
    ev_tloss = SynthPhyloSimulationEvent(
        event_id="EVT_TLOSS_N00_to_L01_0001",
        branch_id="N00->L01",
        step_order=1,
        time_from_root_ky=0.5,
        event_kind="tone_loss",
        affected_concept_ids=("C1", "C2", "C3", "C4"),
        details={"reason": "tonoexodus"},
    )
    # Also add an empty tone_loss on N00->L02 (no tones left) -> marked unobservable
    truth_tl = _make_minimal_truth(
        tree_newick="(L01,L02)N00;",
        proto_forms=pforms_tl,
        events=(ev_tloss,),
        node_tone_realizations={"N00": {"L": "¹¹", "H": "⁵⁵"}},
    )
    eff_tl = _effective_truth_rules_and_extensions(truth_tl)
    tl_rules = [r for r in eff_tl.rules if r.rule_family == "tone_loss"]
    assert len(tl_rules) == 1
    assert tl_rules[0].operation == "delete"
    assert set(tl_rules[0].target_symbols) == {"¹¹", "⁵⁵"}
    assert ("N00->L01", "EVT_TLOSS_N00_to_L01_0001") not in eff_tl.unobservable_true_keys

    eval_tl = evaluate_branch_rules_axis(
        truth=truth_tl,
        inferred_rules=(
            InferredBranchRule(
                rule_id="r1", parent_id="Root", child_id="L01", step_order=0,
                operation="delete", dsl="¹¹ > Ø",
            ),
            InferredBranchRule(
                rule_id="r2", parent_id="Root", child_id="L01", step_order=1,
                operation="delete", dsl="⁵⁵ > Ø",
            ),
        ),
        branch_to_true_path={("Root", "L01"): ("N00->L01",)},
        inferred_node_proto_forms={"Root": {pf.concept_id: pf.tokens for pf in pforms_tl}},
        matched_node_map={"Root": "N00", "L01": "L01"},
    )
    assert len(eval_tl.coalesced_matches) == 1
    cm = eval_tl.coalesced_matches[0]
    assert cm.true_rule_id == "EVT_TLOSS_N00_to_L01_0001"
    assert set(cm.constituent_rule_ids) == {"r1", "r2"}
    assert cm.similarity == pytest.approx(1.0)

    # 2. STRESS > weight_sensitive skips syllable_grammar_drift & no-op stress events, matches right policy
    ev_drift = SynthPhyloSimulationEvent(
        event_id="EVT_DRIFT",
        branch_id="N00->L01",
        step_order=1,
        time_from_root_ky=0.2,
        event_kind="prosody_shift",
        details={
            "reason": "syllable_grammar_drift",
            "previous_stress_system": "penultimate",
            "reanalyzed_stress_system": "penultimate",
            "max_coda": 1,
        },
    )
    ev_shift_ws = SynthPhyloSimulationEvent(
        event_id="EVT_STRESS_WS",
        branch_id="N00->L01",
        step_order=2,
        time_from_root_ky=0.6,
        event_kind="prosody_shift",
        details={
            "reason": "standalone_stress_shift",
            "previous_stress_system": "penultimate",
            "reanalyzed_stress_system": "weight_sensitive",
        },
    )
    truth_st = _make_minimal_truth(
        tree_newick="(L01,L02)N00;",
        proto_forms=(
            _make_proto_form("N00", "C1", ("p", "a", "t", "a"), form_id="PF1"),
        ),
        events=(ev_drift, ev_shift_ws),
        node_stress_systems={"N00": "penultimate", "L01": "weight_sensitive"},
    )
    eval_st = evaluate_branch_rules_axis(
        truth=truth_st,
        inferred_rules=(
            InferredBranchRule(
                rule_id="r_st_ws", parent_id="Root", child_id="L01", step_order=0,
                operation="substitute", tier="syllable", dsl="STRESS > weight_sensitive",
            ),
            InferredBranchRule(
                rule_id="r_st_unmatched", parent_id="Root", child_id="L01", step_order=1,
                operation="substitute", tier="syllable", dsl="STRESS > final",
            ),
        ),
        branch_to_true_path={("Root", "L01"): ("N00->L01",)},
        inferred_node_proto_forms={"Root": {"C1": ("p", "a", "t", "a")}},
        matched_node_map={"Root": "N00", "L01": "L01"},
    )
    assert eval_st.inferred_to_true_rule_map.get("r_st_ws") == "N00->L01:EVT_STRESS_WS"
    assert "r_st_unmatched" not in eval_st.inferred_to_true_rule_map

    # 3. Composed multi-edge chain e2e-bleeding suppression (upstream h>s bleeds downstream stale h>ɦ to 0!)
    c4 = ("C1", "C2", "C3", "C4")
    pforms_ch = tuple(
        _make_proto_form("N00", c, ("h", "a", "t"), form_id=f"PF_{c}")
        for c in c4
    )
    r_true_h = SynthPhyloBranchRule(
        branch_id="N00->L01",
        rule_id="R_H_VOICE",
        step_order=0,
        time_from_root_ky=0.5,
        rule_family="lenition",
        operation="substitute",
        target_symbols=("h",),
        explicit_mapping={"h": "ɦ"},
        dsl_projection="h > ɦ",
        affected_form_count=4,
    )
    truth_ch = _make_minimal_truth(
        tree_newick="(L01,L02)N00;",
        proto_forms=pforms_ch,
        rules=(r_true_h,),
        rule_extensions=(
            SynthPhyloRuleExtensionRecord(
                branch_id="N00->L01",
                rule_id="R_H_VOICE",
                step_order=0,
                operation="substitute",
                affected_concept_ids=c4,
                extension_triples=tuple((c, "h", "ɦ") for c in c4),
                citation_affected_concept_ids=c4,
                citation_extension_triples=tuple((c, "h", "ɦ") for c in c4),
            ),
        ),
    )
    # Upstream Root->W runs h > s; downstream W->L01 has stale local h > ɦ that is 100% bled e2e!
    r_up = InferredBranchRule(
        rule_id="r_up", parent_id="Root", child_id="W", step_order=0,
        operation="substitute", dsl="h > s",
        affected_form_changes=tuple(
            RuleFormChange(
                concept_id=c, before_tokens=("h", "a", "t"), after_tokens=("s", "a", "t"),
                source_segment="h", target_segment="s",
            )
            for c in c4
        ),
    )
    r_bled = InferredBranchRule(
        rule_id="r_bled", parent_id="W", child_id="L01", step_order=0,
        operation="substitute", dsl="h > ɦ",
        affected_form_changes=tuple(
            RuleFormChange(
                concept_id=c, before_tokens=("h", "a", "t"), after_tokens=("ɦ", "a", "t"),
                source_segment="h", target_segment="ɦ",
            )
            for c in c4
        ),
    )
    eval_ch = _evaluate_branch_rules_with_chains(
        truth=truth_ch,
        inferred_rules=(r_up, r_bled),
        branch_to_true_path={("Root", "L01"): ("N00->L01",)},
        branch_chains={("Root", "L01"): (("Root", "W"), ("W", "L01"))},
        inferred_node_proto_forms={"Root": {c: ("h", "a", "t") for c in c4}},
        matched_node_map={"Root": "N00", "L01": "L01"},
        forward_leaf_predictions={},
        match_threshold=0.50,
    )
    assert eval_ch.matched_rules == ()
    assert eval_ch.coalesced_matches == ()


# ===========================================================================
# Post-Litmus Residual Closure Tests (P0, P2, P3)
# ===========================================================================


def test_p0_compaction_phase_a_preserves_reasoning_content_and_kv_prefix() -> None:
    """P0: Phase-A compaction attaches onto trailing TOOL message, preserves reasoning_content across all turns, and handles synthetic retry USER messages & Phase-A aborts cleanly."""
    # 1. LiteLLMProvider._messages_payload preserves reasoning_content across:
    #    (a) trailing TOOL message carrying [COMPACTION_REQUEST],
    #    (b) synthetic USER [COMPACTION_REQUEST] and all 3 compaction retry USER messages,
    #    while still dropping prior reasoning_content on genuine non-compaction USER messages.
    rh = ReasoningHistory(budget_tokens=100_000, older_head_tokens=200)
    prov = LiteLLMProvider("openai/local-model", reasoning_history=rh)
    prov._reasoning["call_1"] = ("Step 1 deep reasoning about labial lenition.", 25)
    prov._reasoning["call_2"] = ("Step 2 deep reasoning about velar palatalization.", 30)

    base_msgs = [
        LLMMessage(role=MessageRole.SYSTEM, content="sys"),
        LLMMessage(role=MessageRole.USER, content="initial wordlist"),
        LLMMessage(
            role=MessageRole.ASSISTANT,
            content="",
            tool_calls=(LLMToolCall(call_id="call_1", name="read_working_board", arguments={}),),
        ),
        LLMMessage(
            role=MessageRole.TOOL,
            content='{"ok": true, "rev": 0}',
            tool_call_id="call_1",
            name="read_working_board",
        ),
        LLMMessage(
            role=MessageRole.ASSISTANT,
            content="",
            tool_calls=(LLMToolCall(call_id="call_2", name="set_board_focus", arguments={"node_ids": ["L1"]}),),
        ),
        LLMMessage(
            role=MessageRole.TOOL,
            content='{"ok": true, "rev": 1}',
            tool_call_id="call_2",
            name="set_board_focus",
        ),
    ]
    pre_payload = prov._messages_payload(base_msgs)
    assert pre_payload[2]["reasoning_content"] == "Step 1 deep reasoning about labial lenition."
    assert pre_payload[4]["reasoning_content"] == "Step 2 deep reasoning about velar palatalization."

    # (a) Trailing TOOL attachment keeps messages[0..len-2] 100% byte-identical and zero new USER messages
    tool_carried_msgs = list(base_msgs[:-1]) + [
        base_msgs[-1].model_copy(
            update={"content": '{"ok": true, "rev": 1}\n\n[COMPACTION_REQUEST rev=1 reason=prespill]'}
        )
    ]
    tool_carried_payload = prov._messages_payload(tool_carried_msgs)
    assert tool_carried_payload[:-1] == pre_payload[:-1]
    assert sum(1 for m in tool_carried_payload if m["role"] == "user") == 1
    assert tool_carried_payload[2]["reasoning_content"] == pre_payload[2]["reasoning_content"]
    assert tool_carried_payload[4]["reasoning_content"] == pre_payload[4]["reasoning_content"]

    # (b) Synthetic compaction & retry USER messages ALSO preserve prior reasoning_content
    for synthetic_user_text in (
        "[COMPACTION_REQUEST rev=1 reason=voluntary ceiling=300000]\nEmit JSON.",
        "Retry: do NOT emit tool calls. Return ONLY the valid JSON CompactionNotebook for rev=1.",
        "Retry: your previous CompactionNotebook was truncated. Emit a concise valid JSON CompactionNotebook.",
        "Retry: invalid CompactionNotebook (bad json). Return ONLY valid JSON with rev=1.",
    ):
        synth_msgs = list(base_msgs) + [
            LLMMessage(role=MessageRole.USER, content=synthetic_user_text)
        ]
        synth_payload = prov._messages_payload(synth_msgs)
        assert synth_payload[:-1] == pre_payload
        assert synth_payload[2]["reasoning_content"] == pre_payload[2]["reasoning_content"]
        assert synth_payload[4]["reasoning_content"] == pre_payload[4]["reasoning_content"]

    # (c) Genuine non-compaction USER message still resets last_user and drops earlier reasoning_content
    real_user_payload = prov._messages_payload(
        list(base_msgs) + [LLMMessage(role=MessageRole.USER, content="Please inspect L2 next.")]
    )
    assert "reasoning_content" not in real_user_payload[2]
    assert "reasoning_content" not in real_user_payload[4]

    # 2. End-to-end FamilySessionOrchestrator + real LiteLLMProvider with ReasoningHistory
    ws = _make_ws("p0_e2e_kv", ("L1", "L2"), {"C1": {"L1": ("p", "a"), "L2": ("p", "a")}})
    captured_wire: list[dict[str, Any]] = []
    turn_idx = 0

    def _fake_completion(**kwargs: Any) -> dict[str, Any]:
        nonlocal turn_idx
        captured_wire.append({"messages": kwargs["messages"], "tool_choice": kwargs.get("tool_choice")})
        msgs = kwargs["messages"]
        if any("[COMPACTION_REQUEST" in str(m.get("content", "")) for m in msgs):
            nb_json = json.dumps(
                {
                    "rev": ws.rev,
                    "active_hypotheses_in_flight": ["Checked board focus cleanly."],
                    "ruled_out_ideas": [],
                    "open_concept_puzzles": [],
                    "immediate_next_steps": ["Continue analysis."],
                }
            )
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": nb_json,
                            "reasoning_content": "Brief compaction thought.",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 500,
                    "completion_tokens": 60,
                    "total_tokens": 560,
                    "completion_tokens_details": {"reasoning_tokens": 10},
                },
            }
        turn_idx += 1
        if turn_idx == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "reasoning_content": "Turn 1 reasoning: focusing L1 first.",
                            "tool_calls": [
                                {
                                    "id": "t1_focus",
                                    "type": "function",
                                    "function": {
                                        "name": "set_board_focus",
                                        "arguments": json.dumps(
                                            {"rationale": "Focus on L1 first.", "node_ids": ["L1"]}
                                        ),
                                    },
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {
                    "prompt_tokens": 200,
                    "completion_tokens": 40,
                    "total_tokens": 240,
                    "completion_tokens_details": {"reasoning_tokens": 15},
                },
            }
        if turn_idx == 2:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "reasoning_content": "Turn 2 reasoning: requesting voluntary compaction after phase 1.",
                            "tool_calls": [
                                {
                                    "id": "t2_compact",
                                    "type": "function",
                                    "function": {
                                        "name": "compact_context",
                                        "arguments": json.dumps(
                                            {
                                                "rationale": "Completed phase 1 focus.",
                                                "phase_completed": "Phase 1 focus done",
                                                "next_phase_focus": ["L2"],
                                            }
                                        ),
                                    },
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {
                    "prompt_tokens": 350,
                    "completion_tokens": 45,
                    "total_tokens": 395,
                    "completion_tokens_details": {"reasoning_tokens": 18},
                },
            }
        return {
            "choices": [
                {
                    "message": {"role": "assistant", "content": "Done after compaction."},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 180, "completion_tokens": 20, "total_tokens": 200},
        }

    live_prov = LiteLLMProvider(
        "openai/local-model",
        completion_fn=_fake_completion,
        reasoning_history=ReasoningHistory(budget_tokens=100_000, older_head_tokens=200),
    )
    orch = FamilySessionOrchestrator(live_prov, ws)
    res = orch.run()
    assert res.compaction_telemetry.voluntary_compaction_count == 1
    assert len(captured_wire) == 4  # Turn 1, Turn 2, Phase A, Post-compaction Turn 3

    turn2_wire = captured_wire[1]["messages"]
    phase_a_wire = captured_wire[2]["messages"]
    # Prefix messages[0..len(turn2_wire)-1] are 100% BYTE-IDENTICAL across Turn 2 -> Phase A!
    assert phase_a_wire[: len(turn2_wire)] == turn2_wire
    # Zero new USER messages introduced for Phase A; carried on trailing TOOL message!
    assert sum(1 for m in phase_a_wire if m["role"] == "user") == 1
    assert phase_a_wire[-1]["role"] == "tool"
    assert "\n\n[COMPACTION_REQUEST" in phase_a_wire[-1]["content"]
    # Both Turn 1 and Turn 2 reasoning_content preserved verbatim in Phase A!
    assert phase_a_wire[2]["reasoning_content"] == "Turn 1 reasoning: focusing L1 first."
    assert (
        phase_a_wire[4]["reasoning_content"]
        == "Turn 2 reasoning: requesting voluntary compaction after phase 1."
    )
    # Audit log keeps raw TOOL output pure JSON + separate USER audit entry for [COMPACTION_REQUEST]
    audit_t2 = next(
        m for m in res.audit_messages if m.role is MessageRole.TOOL and m.tool_call_id == "t2_compact"
    )
    assert json.loads(audit_t2.content or "{}")["ok"] is True
    assert any(
        m.role is MessageRole.USER and "[COMPACTION_REQUEST" in (m.content or "")
        for m in res.audit_messages
    )

    # 3. Aborted Phase A with deferred calls must NOT duplicate TOOL closures in `finally:`!
    ws_abort = _make_ws("p0_abort", ("L1", "L2"), {"C1": {"L1": ("p", "a"), "L2": ("p", "a")}})

    class _AbortOnPhaseAProvider:
        model = "test/abort-phase-a"
        step = 0

        def complete(self, messages, tools, *, tool_choice="auto", **kwargs):
            if any("[COMPACTION_REQUEST" in (m.content or "") for m in messages):
                raise ProviderError(
                    "Simulated Phase-A provider failure",
                    metadata=ProviderFailureMetadata(
                        kind=ProviderFailureKind.AUTH,
                        http_status=401,
                        retryable=False,
                        response_state="rejected",
                    ),
                )
            self.step += 1
            return ProviderResponse(
                message=LLMMessage(
                    role=MessageRole.ASSISTANT,
                    content="",
                    tool_calls=(
                        LLMToolCall(
                            call_id="def_call_1",
                            name="read_working_board",
                            arguments={},
                        ),
                    ),
                ),
                metadata=ProviderResponseMetadata(
                    usage=ProviderUsage(input_tokens=392_000, output_tokens=20, total_tokens=392_020),
                ),
            )

    orch_abort = FamilySessionOrchestrator(
        _AbortOnPhaseAProvider(),
        ws_abort,
        compaction_watermark_tokens=400_000,
    )
    with pytest.raises(ProviderError, match="Simulated Phase-A provider failure"):
        orch_abort.run()
    # Exactly ONE TOOL message for def_call_1 (no duplicate batch-aborted closure from finally!)
    def_tool_msgs = [
        m
        for m in orch_abort._messages.prompt
        if m.role is MessageRole.TOOL and m.tool_call_id == "def_call_1"
    ]
    assert len(def_tool_msgs) == 1


def test_p2_merger_conditioning_detects_nasal_vowel_conditioning_preserves_velar_merger() -> None:
    """P2: _assess_merger_conditioning detects right_nasal & left_nasal vowel nasalization as conditioned splits while keeping unconditioned *ŋ > n and coda-loss Ṽ unconditioned."""
    taxa = ("L01", "L02", "L03", "L04", "L05", "L06")
    # 1. Right-nasal conditioning in L05 (a > ã / _ $NASAL) + true unconditioned *ŋ > n in L01..L04,L06
    cforms_rn: dict[str, dict[str, tuple[str, ...]]] = {}
    # 8 nasal-following contexts -> L05 has ã, others have a
    rn_stems = [
        ("p", "a", "m", "i"),
        ("t", "a", "n", "u"),
        ("k", "a", "m", "e"),
        ("s", "a", "n", "o"),
        ("f", "a", "m", "a"),
        ("l", "a", "n", "i"),
        ("r", "a", "m", "u"),
        ("b", "a", "n", "e"),
    ]
    for idx, st in enumerate(rn_stems, start=1):
        cforms_rn[f"C_RN_{idx:02d}"] = {
            t: ((st[0], "ã", st[2], st[3]) if t == "L05" else st) for t in taxa
        }
    # 8 oral-following contexts -> all taxa have a
    oral_stems = [
        ("p", "a", "t", "i"),
        ("t", "a", "k", "u"),
        ("k", "a", "p", "e"),
        ("s", "a", "l", "o"),
        ("f", "a", "r", "i"),
        ("l", "a", "s", "u"),
        ("r", "a", "t", "e"),
        ("b", "a", "k", "i"),
    ]
    for idx, st in enumerate(oral_stems, start=1):
        cforms_rn[f"C_OR_{idx:02d}"] = {t: st for t in taxa}
    # 4 *ŋ words (preserved as ŋ only in L05; merged to n in L01..L04, L06)
    vel_stems = [
        ("p", "i", "ŋ", "o"),
        ("t", "u", "ŋ", "e"),
        ("k", "o", "ŋ", "i"),
        ("s", "e", "ŋ", "u"),
    ]
    for idx, st in enumerate(vel_stems, start=1):
        cforms_rn[f"C_NG_{idx:02d}"] = {
            t: (st if t == "L05" else (st[0], st[1], "n", st[3])) for t in taxa
        }
    # 4 *n words in matching V_V environments (n in all taxa)
    cor_stems = [
        ("p", "i", "n", "o"),
        ("t", "u", "n", "e"),
        ("k", "o", "n", "i"),
        ("s", "e", "n", "u"),
    ]
    for idx, st in enumerate(cor_stems, start=1):
        cforms_rn[f"C_NN_{idx:02d}"] = {t: st for t in taxa}

    ws_rn = _make_ws(
        "p2_right_nasal",
        taxa,
        cforms_rn,
        newick="((L01,(L02,L03)Proto_L23)Proto_West,(L05,(L04,L06)Proto_L46)Proto_East)Root;",
    )
    diag_rn = diagnose_root_asymmetries(ws_rn)
    nas_pairs = [
        m
        for m in diag_rn["detected_merger_pairs"]
        if set(m["distinguished_reflexes"]) == {"ã", "a"} and m["merged_reflex"] == "a"
    ]
    assert nas_pairs, f"Expected {{ã, a}} pair, got {diag_rn['detected_merger_pairs']}"
    assert all(m["is_conditioned_split"] is True for m in nas_pairs)
    assert all(m["conditioning_view"] == "right_nasal" for m in nas_pairs)
    assert all(m["conditioning_p_value"] < 0.02 for m in nas_pairs)

    vel_pairs = [
        m
        for m in diag_rn["detected_merger_pairs"]
        if set(m["distinguished_reflexes"]) == {"n", "ŋ"} and m["merged_reflex"] == "n"
    ]
    assert vel_pairs, f"Expected {{n, ŋ}} pair, got {diag_rn['detected_merger_pairs']}"
    assert all(m["is_conditioned_split"] is False for m in vel_pairs)

    top_cand = diag_rn["ranked_candidates"][0]
    assert top_cand["candidate_id"] == "split_edge:Proto_East->L05"
    assert any("ŋ" in w for w in top_cand["polarized_merger_witnesses"])
    assert not any("ã" in w for w in top_cand["polarized_merger_witnesses"])

    # 2. Left-nasal progressive nasalization (a > ã / $NASAL _) detected as left_nasal conditioned split!
    cforms_ln: dict[str, dict[str, tuple[str, ...]]] = {}
    ln_stems = [
        ("m", "a", "t", "i"),
        ("n", "a", "k", "u"),
        ("m", "a", "p", "e"),
        ("n", "a", "l", "o"),
        ("m", "a", "r", "i"),
        ("n", "a", "s", "u"),
        ("m", "a", "k", "e"),
        ("n", "a", "t", "o"),
    ]
    for idx, st in enumerate(ln_stems, start=1):
        cforms_ln[f"C_LN_{idx:02d}"] = {
            t: ((st[0], "ã", st[2], st[3]) if t == "L05" else st) for t in taxa
        }
    for idx, st in enumerate(oral_stems, start=1):
        cforms_ln[f"C_OR_{idx:02d}"] = {t: st for t in taxa}
    ws_ln = _make_ws("p2_left_nasal", taxa, cforms_ln, newick="((L01,L02,L03)W,(L04,L05,L06)E)Root;")
    diag_ln = diagnose_root_asymmetries(ws_ln)
    ln_pairs = [
        m
        for m in diag_ln["detected_merger_pairs"]
        if set(m["distinguished_reflexes"]) == {"ã", "a"} and m["merged_reflex"] == "a"
    ]
    assert ln_pairs and all(
        m["is_conditioned_split"] is True and m["conditioning_view"] == "left_nasal"
        for m in ln_pairs
    )

    # 3. Unconditioned contrastive nasal vowels (e.g. post-coda-loss VN > Ṽ with no adjacent $NASAL)
    #    MUST remain is_conditioned_split=False!
    cforms_uncond: dict[str, dict[str, tuple[str, ...]]] = {}
    for idx, st in enumerate(oral_stems[:4], start=1):
        cforms_uncond[f"C_NV_{idx:02d}"] = {
            t: ((st[0], "ã", st[2], st[3]) if t == "L05" else st) for t in taxa
        }
    for idx, st in enumerate(oral_stems[4:], start=1):
        cforms_uncond[f"C_OV_{idx:02d}"] = {t: st for t in taxa}
    ws_uncond = _make_ws(
        "p2_uncond_nasal_vowel", taxa, cforms_uncond, newick="((L01,L02,L03)W,(L04,L05,L06)E)Root;"
    )
    diag_uncond = diagnose_root_asymmetries(ws_uncond)
    unc_pairs = [
        m
        for m in diag_uncond["detected_merger_pairs"]
        if set(m["distinguished_reflexes"]) == {"ã", "a"} and m["merged_reflex"] == "a"
    ]
    assert unc_pairs and all(m["is_conditioned_split"] is False for m in unc_pairs)

    # 4. Guarded replay check on Litmus 1 pre-diagnose snapshot (rev=8) if available
    litmus1_ckpt = _R2_BENCH_ROOT / "run1_v2_post_be841fc_paradigm_fus_6l" / "checkpoint.json"
    if litmus1_ckpt.is_file():
        from cognate_reconstruction.traversal.checkpoint import FamilyCheckpoint

        cp = FamilyCheckpoint.model_validate_json(litmus1_ckpt.read_text(encoding="utf-8"))
        ws_sess = cp.workspace_session
        ws_full = FamilyWorkspace.from_checkpoint_state(
            wordlist_input=ws_sess.wordlist_input,
            latest_snapshot=ws_sess.latest_snapshot,
            delta_journal=ws_sess.delta_journal,
            id_counters=ws_sess.id_counters,
        )
        snap8 = ws_full.snapshots.get(8)
        ws_rev8 = FamilyWorkspace.from_checkpoint_state(
            wordlist_input=ws_sess.wordlist_input,
            latest_snapshot=snap8,
            delta_journal=tuple(d for d in ws_sess.delta_journal if d.rev <= 8),
            id_counters=ws_sess.id_counters,
        )
        res8 = diagnose_root_asymmetries(ws_rev8, include_paradigms=True)
        r8_nas = [
            m
            for m in res8["detected_merger_pairs"]
            if m["distinguishing_taxa"] == ["L05"]
            and set(m["distinguished_reflexes"]) == {"ã", "a"}
        ]
        r8_ng = [
            m
            for m in res8["detected_merger_pairs"]
            if m["distinguishing_taxa"] == ["L05"]
            and set(m["distinguished_reflexes"]) == {"n", "ŋ"}
        ]
        assert r8_nas and all(
            m["is_conditioned_split"] is True and m["conditioning_view"] == "right_nasal"
            for m in r8_nas
        )
        assert r8_ng and all(m["is_conditioned_split"] is False for m in r8_ng)
        assert res8["ranked_candidates"][0]["candidate_id"] == "split_edge:Proto_East->L05"
        assert res8["ranked_candidates"][0]["impossible_unconditioned_split_count"] == 0


def test_p3_boundary_fusion_summary_excludes_compound_plus_boundaries() -> None:
    """P3: _extract_boundary_fusion_summary ignores '+' compound boundaries while keeping '-' affix fusions."""
    aln_map = SimpleNamespace(
        alignments=(
            # Compound with '+' fused in L2 + real suffix '-e' fused in L2 (Litmus 2 Proto_A pattern)
            SimpleNamespace(
                concept_id="CONCEPT_015",
                members=(
                    SimpleNamespace(
                        variety_id="L1",
                        form_id="F_L1_C15_01",
                        is_anchor=False,
                        aligned_segments=("i", "f", "a", "+", "k", "o", "k", "-", "e"),
                    ),
                    SimpleNamespace(
                        variety_id="L2",
                        form_id="F_L2_C15_01",
                        is_anchor=False,
                        aligned_segments=("i", "f", "a", None, "k", "o", "k", None, "e"),
                    ),
                ),
            ),
            # Real '-' prefix fusion alongside compound '+'
            SimpleNamespace(
                concept_id="CONCEPT_016",
                members=(
                    SimpleNamespace(
                        variety_id="L1",
                        form_id="F_L1_C16_01",
                        is_anchor=False,
                        aligned_segments=("u", "-", "i", "f", "a", "+", "k", "o", "k"),
                    ),
                    SimpleNamespace(
                        variety_id="L2",
                        form_id="F_L2_C16_01",
                        is_anchor=False,
                        aligned_segments=("u", None, "i", "f", "a", None, "k", "o", "k"),
                    ),
                ),
            ),
        )
    )
    summaries = _extract_boundary_fusion_summary(aln_map, ("L1", "L2"))  # type: ignore[arg-type]
    assert not any("+" in line for line in summaries), f"Unexpected '+' compound boundary: {summaries}"
    assert not any("ifa" in line for line in summaries), f"Unexpected 'ifa+' prefix: {summaries}"
    assert any("suffix '-e'" in line for line in summaries), f"Expected suffix '-e' in {summaries}"
    assert any("prefix 'u-'" in line for line in summaries), f"Expected prefix 'u-' in {summaries}"


# ===========================================================================
# Post-Litmus Minor Diagnostic Polish (Items 1-3)
# ===========================================================================


def test_minor_polish_1_internal_reconstruction_tail_signal_filter() -> None:
    """Polish 1: analyze_family_paradigms filters weak tail noise (p > 0.10 and LBF < 3.0) while keeping genuine signals."""
    paradigms: list[LexemeParadigm] = []

    # 1. Strong signal (p <= 0.10 & LBF >= 3.0): stem-final t ~ d (n_alt=5, n_non=5)
    for idx, pre in enumerate([("r", "a"), ("b", "a"), ("l", "i"), ("m", "o"), ("k", "u")], start=1):
        cid = f"C_TD_ALT_{idx}"
        paradigms.append(
            LexemeParadigm(
                variety_id="L1",
                concept_id=cid,
                citation_form_id=f"F_L1_{cid}",
                cells=(
                    ParadigmCellForm(cell_form_id=f"{cid}_nom", cell_id="NOM", is_citation=True, segments=pre + ("t",)),
                    ParadigmCellForm(cell_form_id=f"{cid}_gen", cell_id="GEN", is_citation=False, segments=pre + ("d", "a")),
                ),
            )
        )
    for idx, pre in enumerate([("k", "a"), ("p", "a"), ("s", "i"), ("n", "o"), ("f", "u")], start=1):
        cid = f"C_TD_NON_{idx}"
        paradigms.append(
            LexemeParadigm(
                variety_id="L1",
                concept_id=cid,
                citation_form_id=f"F_L1_{cid}",
                cells=(
                    ParadigmCellForm(cell_form_id=f"{cid}_nom", cell_id="NOM", is_citation=True, segments=pre + ("t",)),
                    ParadigmCellForm(cell_form_id=f"{cid}_gen", cell_id="GEN", is_citation=False, segments=pre + ("t", "a")),
                ),
            )
        )

    # 2. Small-fixture genuine signal (p = 0.1818 > 0.10, but LBF = 4.0863 >= 3.0): dʒ ~ ɟ (n_alt=3, n_non=3)
    for idx, pre in enumerate([("p", "a"), ("t", "o"), ("m", "u")], start=1):
        cid = f"C_DJ_ALT_{idx}"
        paradigms.append(
            LexemeParadigm(
                variety_id="L1",
                concept_id=cid,
                citation_form_id=f"F_L1_{cid}",
                cells=(
                    ParadigmCellForm(cell_form_id=f"{cid}_nom", cell_id="NOM", is_citation=True, segments=pre + ("dʒ",)),
                    ParadigmCellForm(cell_form_id=f"{cid}_gen", cell_id="GEN", is_citation=False, segments=pre + ("ɟ", "a")),
                ),
            )
        )
    for idx, pre in enumerate([("k", "a"), ("s", "e"), ("n", "i")], start=1):
        cid = f"C_DJ_NON_{idx}"
        paradigms.append(
            LexemeParadigm(
                variety_id="L1",
                concept_id=cid,
                citation_form_id=f"F_L1_{cid}",
                cells=(
                    ParadigmCellForm(cell_form_id=f"{cid}_nom", cell_id="NOM", is_citation=True, segments=pre + ("dʒ",)),
                    ParadigmCellForm(cell_form_id=f"{cid}_gen", cell_id="GEN", is_citation=False, segments=pre + ("dʒ", "a")),
                ),
            )
        )

    # 3. Weak tail noise (p = 0.4667 > 0.10 AND LBF < 3.0): u ~ a (n_alt=2, n_non=6)
    for idx, pre in enumerate([("p", "o", "l"), ("t", "e", "m")], start=1):
        cid = f"C_UA_ALT_{idx}"
        paradigms.append(
            LexemeParadigm(
                variety_id="L1",
                concept_id=cid,
                citation_form_id=f"F_L1_{cid}",
                cells=(
                    ParadigmCellForm(cell_form_id=f"{cid}_nom", cell_id="NOM", is_citation=True, segments=pre + ("u",)),
                    ParadigmCellForm(cell_form_id=f"{cid}_gen", cell_id="GEN", is_citation=False, segments=pre + ("a", "a")),
                ),
            )
        )
    for idx, pre in enumerate([("k", "a", "n"), ("s", "i", "r"), ("m", "e", "l"), ("n", "o", "p"), ("l", "a", "k"), ("r", "i", "t")], start=1):
        cid = f"C_UA_NON_{idx}"
        paradigms.append(
            LexemeParadigm(
                variety_id="L1",
                concept_id=cid,
                citation_form_id=f"F_L1_{cid}",
                cells=(
                    ParadigmCellForm(cell_form_id=f"{cid}_nom", cell_id="NOM", is_citation=True, segments=pre + ("u",)),
                    ParadigmCellForm(cell_form_id=f"{cid}_gen", cell_id="GEN", is_citation=False, segments=pre + ("u", "a")),
                ),
            )
        )

    rep = analyze_family_paradigms(paradigms)
    pairs = {(s.neutralized_segment, s.proposed_underlying_segment) for s in rep.signals}
    assert ("t", "d") in pairs
    assert ("dʒ", "ɟ") in pairs
    assert ("u", "a") not in pairs
    assert all(s.fisher_p_value <= 0.10 or s.log_bayes_factor >= 3.0 for s in rep.signals)

    # Guarded replay check on SYNTH_R2_1_PARADIGM_FUS_6L if present on disk
    r2_1_dir = _R2_BENCH_ROOT / "SYNTH_R2_1_PARADIGM_FUS_6L" / "solver_input"
    if r2_1_dir.is_dir():
        from cognate_reconstruction.ingestion.synthphylo import load_synthphylo_solver_input

        wl1 = load_synthphylo_solver_input(r2_1_dir, include_paradigms=True)
        rep1 = analyze_family_paradigms(wl1.paradigms)
        assert len(rep1.signals) == 11
        assert all(s.fisher_p_value <= 0.10 or s.log_bayes_factor >= 3.0 for s in rep1.signals)
        top_keys = [
            (s.variety_id, s.neutralized_segment, s.proposed_underlying_segment)
            for s in rep1.signals[:3]
        ]
        assert ("L03", "m", "n") in top_keys
        assert ("L02", "o", "a") in top_keys
        all_keys = {
            (s.variety_id, s.neutralized_segment, s.proposed_underlying_segment)
            for s in rep1.signals
        }
        assert ("L06", "u", "a") not in all_keys
        assert ("L06", "u", "i") not in all_keys
        assert ("L04", "d", "f") not in all_keys


def test_minor_polish_2_conservatism_peer_relative_contrast_collapse() -> None:
    """Polish 2: contrast_collapse requires >= max(0.35, min_peer_collapse + 0.06) across evaluated taxa."""
    # Construct 3 taxa with rich equal-length forms and correspondence tuples where:
    # Case A: All 3 taxa have uniformly high collapse in [0.40, 0.45] (within < 0.06 of min) -> 0 flagged!
    base_forms = [
        ("p", "a", "t", "i"),
        ("k", "e", "m", "u"),
        ("s", "o", "n", "a"),
        ("l", "u", "r", "e"),
    ]
    # Four symmetric 2x2x2 parity blocks (16 tuples, collapsed=8 for every ordered pair)
    # plus 4 1-to-1 tuples -> exact correspondence_collapse_ratio = 8/20 = 0.4000 for T1, T2, T3!
    parity_blocks: list[tuple[str, str, str]] = []
    for a, b in (("p", "t"), ("k", "s"), ("f", "v"), ("x", "h")):
        parity_blocks.extend([(a, a, a), (a, b, b), (b, a, b), (b, b, a)])
    uniform_tuples = parity_blocks + [
        ("b", "b", "b"),
        ("d", "d", "d"),
        ("g", "g", "g"),
        ("z", "z", "z"),
    ]
    reps_unif = {
        r.taxon_id: r
        for r in compute_child_conservatism_reports(
            {"T1": base_forms, "T2": base_forms, "T3": base_forms},
            correspondence_tuples=uniform_tuples,
            taxon_order=("T1", "T2", "T3"),
        )
    }
    assert all(r.correspondence_collapse_ratio == pytest.approx(0.40, abs=1e-4) for r in reps_unif.values())
    assert all("contrast_collapse" not in r.erosion_flags for r in reps_unif.values())

    # Case B: T3 additionally merges (b, d, g, z) -> r while T1, T2 keep them distinct:
    # T1, T2 stay at 8/20 = 0.4000 (unflagged), while T3 jumps to 11/20 = 0.5500 >= 0.46 -> FLAGGED!
    skewed_tuples = parity_blocks + [
        ("b", "b", "r"),
        ("d", "d", "r"),
        ("g", "g", "r"),
        ("z", "z", "r"),
    ]
    reps_skew = {
        r.taxon_id: r
        for r in compute_child_conservatism_reports(
            {"T1": base_forms, "T2": base_forms, "T3": base_forms},
            correspondence_tuples=skewed_tuples,
            taxon_order=("T1", "T2", "T3"),
        )
    }
    min_c = min(r.correspondence_collapse_ratio for r in reps_skew.values())
    assert reps_skew["T1"].correspondence_collapse_ratio == pytest.approx(0.40, abs=1e-4)
    assert reps_skew["T2"].correspondence_collapse_ratio == pytest.approx(0.40, abs=1e-4)
    assert reps_skew["T3"].correspondence_collapse_ratio == pytest.approx(0.55, abs=1e-4)
    assert reps_skew["T3"].correspondence_collapse_ratio >= min_c + 0.06
    assert "contrast_collapse" not in reps_skew["T1"].erosion_flags
    assert "contrast_collapse" not in reps_skew["T2"].erosion_flags
    assert "contrast_collapse" in reps_skew["T3"].erosion_flags

    # Case C: Clean peer (collapse=0.0) vs genuinely collapsing peer (>= 0.35) still triggers cleanly!
    clean_vs_coll = [
        ("p", "p"), ("b", "p"),
        ("t", "t"), ("d", "t"),
        ("k", "k"), ("g", "k"),
        ("m", "m"), ("n", "n"),
    ]
    reps_bin = {
        r.taxon_id: r
        for r in compute_child_conservatism_reports(
            {"CLEAN": base_forms, "MERGED": base_forms},
            correspondence_tuples=clean_vs_coll,
            taxon_order=("CLEAN", "MERGED"),
        )
    }
    assert reps_bin["CLEAN"].correspondence_collapse_ratio == 0.0
    assert reps_bin["MERGED"].correspondence_collapse_ratio >= 0.35
    assert "contrast_collapse" not in reps_bin["CLEAN"].erosion_flags
    assert "contrast_collapse" in reps_bin["MERGED"].erosion_flags

    # Guarded replay check on SYNTH_R2_1_PARADIGM_FUS_6L if present on disk
    r2_1_dir = _R2_BENCH_ROOT / "SYNTH_R2_1_PARADIGM_FUS_6L" / "solver_input"
    if r2_1_dir.is_dir():
        from cognate_reconstruction.ingestion.synthphylo import load_synthphylo_solver_input

        wl1 = load_synthphylo_solver_input(r2_1_dir, include_paradigms=True)
        ws1 = FamilyWorkspace(wl1)
        doss1 = survey_node_dossier(SurveyNodeDossierArgs(node_id="Root"), ws1, "polish2_r2_1")
        by_id = {r.taxon_id: r for r in doss1.conservatism_reports}
        assert "contrast_collapse" not in by_id["L05"].erosion_flags
        assert by_id["L05"].recommended_witness is True
        assert "contrast_collapse" in by_id["L06"].erosion_flags


def test_minor_polish_3_mixed_pattern_paragogic_passenger_stripping() -> None:
    """Polish 3: _detect_lost_trigger_witnesses strips confirmed paragogic passengers from mixed patterns."""
    from cognate_reconstruction.workspace.topology import _CorrespondencePattern

    # 10 taxa:
    # - P1, P2, P3: uniform -i paragoge clade (0 codas)
    # - R1, R2: genuine vowel-retaining clade (-o on mixed stems, plus diverse -a/-e/-u/-i)
    # - C1..C5: consonant-final / apocopating taxa
    para_taxa = ("P1", "P2", "P3")
    ret_taxa = ("R1", "R2")
    coda_taxa = ("C1", "C2", "C3", "C4", "C5")
    all_taxa = para_taxa + ret_taxa + coda_taxa

    # 6 pure C-final stems (P1..P3 add paragogic -i; R1..R2 & C1..C5 end in C)
    pure_stems = [
        ("p", "a", "t"),
        ("k", "o", "m"),
        ("s", "u", "n"),
        ("m", "e", "l"),
        ("t", "a", "k"),
        ("n", "i", "p"),
    ]
    # 3 mixed stems: P1..P3 add paragogic -i, R1..R2 retain genuine final -o, C1..C5 end in C
    mixed_o_stems = [
        ("l", "a", "r"),
        ("r", "e", "m"),
        ("w", "o", "n"),
    ]
    # 4 diverse vowel-final stems retained across R1, R2 (and C1..C5, P1..P3 have -i on pure stems)
    # so R1, R2 have diverse final vowels (-o, -a, -u, -e) and are NOT uniform-paragogic!
    diverse_r_stems = [
        (("p", "i", "k"), "a"),
        (("t", "u", "s"), "e"),
        (("k", "a", "l"), "u"),
        (("m", "o", "p"), "a"),
    ]

    cforms: dict[str, dict[str, tuple[str, ...]]] = {}
    for i, st in enumerate(pure_stems, start=1):
        cforms[f"C_PURE_{i:02d}"] = {
            **{t: st + ("i",) for t in para_taxa},
            **{t: st for t in ret_taxa + coda_taxa},
        }
    for i, st in enumerate(mixed_o_stems, start=1):
        cforms[f"C_MIX_O_{i:02d}"] = {
            **{t: st + ("i",) for t in para_taxa},
            **{t: st + ("o",) for t in ret_taxa},
            **{t: st for t in coda_taxa},
        }
    for i, (st, v) in enumerate(diverse_r_stems, start=1):
        cforms[f"C_DIV_{i:02d}"] = {
            **{t: st + ("i",) for t in para_taxa},
            **{t: st + (v,) for t in ret_taxa},
            **{t: st + (v,) for t in coda_taxa},
        }

    ws = _make_ws(
        "polish3_mixed_paragoge",
        all_taxa,
        cforms,
        newick="((P1,P2,P3,C1,(R1,R2)Clade_R)Clade_A,(C2,C3,C4,C5)Clade_B)Root;",
    )
    af = _resolve_active_forms(ws)
    pats, _ = _extract_correspondence_patterns(ws)
    lts = _detect_lost_trigger_witnesses(pats, active_forms=af)

    # Pure paragoge patterns remain symmetric on {P1, P2, P3}
    pure_lts = [w for w in lts if w["paragoge_apocope_symmetric"] is True]
    assert pure_lts and any(set(w["preserved_taxa"]) == set(para_taxa) for w in pure_lts)

    # Mixed pattern strips {P1, P2, P3} -> preserved_taxa strictly {R1, R2}, deleted_segments == ["o"]
    stripped_o = [
        w
        for w in lts
        if not w["paragoge_apocope_symmetric"]
        and set(w["preserved_taxa"]) == set(ret_taxa)
        and w["deleted_segments"] == ["o"]
    ]
    assert len(stripped_o) == 1, f"Expected stripped mixed -o pattern, got {lts}"
    assert stripped_o[0]["preserved_vowel_by_taxon"] == {"R1": "o", "R2": "o"}
    assert "stripped confirmed paragogic passengers" in stripped_o[0]["description"]

    # diagnose_root_asymmetries evaluates lost-trigger credit/penalties purely on {R1, R2}
    diag = diagnose_root_asymmetries(ws)
    by_id = {c["candidate_id"]: c for c in diag["ranked_candidates"]}
    # Splitting inside the paragogic clade (Clade_A->P1) MUST NOT dodge the -o pattern via passenger P1!
    p1_split = by_id["split_edge:Clade_A->P1"]
    assert all("P1" not in v and "'i'" not in v for v in p1_split["lost_trigger_violations"])
    assert any("['R1', 'R2']" in v and "['o']" in v for v in p1_split["lost_trigger_violations"])
    # Rooting on the genuine vowel-retaining clade (Clade_A->Clade_R) gets clean positive credit
    # without paragogic passengers {P1, P2, P3} breaking monophyly inside Clade_A!
    r_split = by_id["split_edge:Clade_A->Clade_R"]
    assert r_split["lost_trigger_violations"] == []
    assert r_split["lost_trigger_score"] > 0.0

    # Edge case B: all-passenger pattern that missed Pass 2 (witnesses=()) -> marked paragoge_apocope_symmetric=True
    all_para_pat = _CorrespondencePattern(
        pattern_id="P_ALL_PARA",
        reflexes={
            **{t: "i" for t in para_taxa},
            **{t: None for t in ret_taxa + coda_taxa},
        },
        support=3,
        example_concepts=("C1", "C2", "C3"),
        witnesses=(),
        right_front_ratio=0.0,
        word_final_ratio=1.0,
        intervocalic_ratio=0.0,
        dominant_context="_#",
        is_conditioned_homoplasy_prone=False,
        homoplasy_reason=None,
        specificity_bits=1.0,
    )
    # Edge case C: uniform -i paragogic taxon P1 genuinely retaining inherited -a alongside R1, R2 is NOT stripped
    genuine_a_pat = _CorrespondencePattern(
        pattern_id="P_GENUINE_A",
        reflexes={
            "P1": "a",
            "R1": "a",
            "R2": "a",
            **{t: None for t in coda_taxa},
        },
        support=3,
        example_concepts=("C4", "C5", "C6"),
        witnesses=(),
        right_front_ratio=0.0,
        word_final_ratio=1.0,
        intervocalic_ratio=0.0,
        dominant_context="_#",
        is_conditioned_homoplasy_prone=False,
        homoplasy_reason=None,
        specificity_bits=1.0,
    )
    lt_edge = {
        w["pattern_id"]: w
        for w in _detect_lost_trigger_witnesses([all_para_pat, genuine_a_pat], active_forms=af)
    }
    assert lt_edge["P_ALL_PARA"]["paragoge_apocope_symmetric"] is True
    assert set(lt_edge["P_ALL_PARA"]["preserved_taxa"]) == set(para_taxa)
    assert lt_edge["P_GENUINE_A"]["paragoge_apocope_symmetric"] is False
    assert set(lt_edge["P_GENUINE_A"]["preserved_taxa"]) == {"P1", "R1", "R2"}

    # Guarded replay check on run5_v2_post_be841fc_deep_isolate_agglut_15l (rev=14) if present
    run5_ckpt = _R2_BENCH_ROOT / "run5_v2_post_be841fc_deep_isolate_agglut_15l" / "checkpoint.json"
    if run5_ckpt.is_file():
        from cognate_reconstruction.traversal.checkpoint import FamilyCheckpoint

        cp5 = FamilyCheckpoint.model_validate_json(run5_ckpt.read_text(encoding="utf-8"))
        ws5_sess = cp5.workspace_session
        ws5_full = FamilyWorkspace.from_checkpoint_state(
            wordlist_input=ws5_sess.wordlist_input,
            latest_snapshot=ws5_sess.latest_snapshot,
            delta_journal=ws5_sess.delta_journal,
            id_counters=ws5_sess.id_counters,
        )
        snap14 = ws5_full.get_snapshot(14)
        ws5_14 = FamilyWorkspace.from_checkpoint_state(
            wordlist_input=ws5_sess.wordlist_input,
            latest_snapshot=snap14,
            delta_journal=tuple(d for d in ws5_sess.delta_journal if d.rev <= 14),
            id_counters=ws5_sess.id_counters,
        )
        af14 = _resolve_active_forms(ws5_14)
        pats14, _ = _extract_correspondence_patterns(ws5_14)
        lts14 = {
            w["pattern_id"]: w for w in _detect_lost_trigger_witnesses(pats14, active_forms=af14)
        }
        assert lts14["P91"]["paragoge_apocope_symmetric"] is False
        assert set(lts14["P91"]["preserved_taxa"]) == {"L03", "L15"}
        assert lts14["P91"]["preserved_vowel_by_taxon"] == {"L03": "o", "L15": "o"}
        assert lts14["P91"]["deleted_segments"] == ["o"]
        assert lts14["P90"]["paragoge_apocope_symmetric"] is False
        assert set(lts14["P90"]["preserved_taxa"]) == {"L04"}
        assert lts14["P90"]["deleted_segments"] == ["o"]
        diag14 = diagnose_root_asymmetries(ws5_14)
        assert diag14["ranked_candidates"][0]["candidate_id"] == "split_edge:Proto_A<->Proto_B"
        r14_by_id = {c["candidate_id"]: c for c in diag14["ranked_candidates"]}
        assert r14_by_id["split_edge:Proto_A->L01"]["lost_trigger_score"] == pytest.approx(
            -10.302, abs=1e-2
        )
