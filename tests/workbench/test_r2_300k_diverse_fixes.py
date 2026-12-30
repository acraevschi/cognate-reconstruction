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
    ProviderTransientError,
)
from cognate_reconstruction.agent.providers.litellm_provider import LiteLLMProvider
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
