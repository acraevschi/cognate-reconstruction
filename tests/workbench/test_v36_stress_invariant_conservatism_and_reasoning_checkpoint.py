"""Unit and regression tests for v36:
- [P0] Stress-invariant segmental statistics in ``conservatism.py`` (``_clean_non_tone``,
  ``compute_child_conservatism_reports``, ``compute_marginal_segment_profiles``) and
  ``cognacy.py`` Tier-0 asymmetric donor-phoneme scanner (+ stress-stripped marginal
  lookup parity in ``contact.py`` and ``promotion.py``).
- [P0] Live Run 8 (``rev=10``) ``Root`` conservatism witness & ``substance_critic``
  regression verification (``L04`` entropy ``4.3859 -> 3.8157``, no longer
  ``recommended_witness``; ``L08`` passes cleanly with 0 ``eroding_residue_witness``).
- [P1] ``LiteLLMProvider._reasoning`` checkpoint persistence, compaction pruning,
  ``--resume`` exact ``_messages_payload`` KV-prefix preservation, backward-compatible
  loading of Run 6/7/8 checkpoints, and ``blind-workspace`` ``run_summary.json``
  ``reasoning_history`` decision recording.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from cognate_reconstruction import cli
from cognate_reconstruction.agent.family_orchestrator import FamilySessionOrchestrator
from cognate_reconstruction.agent.providers.errors import ProviderError
from cognate_reconstruction.agent.providers.litellm_provider import (
    LiteLLMProvider,
    ReasoningHistory,
)
from cognate_reconstruction.agent.schemas import LLMMessage, LLMToolCall, MessageRole
from cognate_reconstruction.agent.tools.node_assembly_tools import (
    SurveyNodeDossierArgs,
    WorkspaceTestProtoAssemblyArgs,
    survey_node_dossier,
    workspace_test_proto_assembly,
)
from cognate_reconstruction.evaluation.substance_critic import (
    evaluate_node_substance_v2_advisories,
)
from cognate_reconstruction.phonology.conservatism import (
    compute_child_conservatism_reports,
    compute_marginal_segment_profiles,
)
from cognate_reconstruction.schemas.wordlist_input import (
    InputForm,
    TaxonSpec,
    WordlistInput,
)
from cognate_reconstruction.traversal.checkpoint import (
    CHECKPOINT_SCHEMA_VERSION_V4,
    CheckpointStore,
    FamilyCheckpoint,
)
from cognate_reconstruction.workspace.cognacy import inspect_cognate_candidates
from cognate_reconstruction.workspace.contact import check_loan_stratum
from cognate_reconstruction.workspace.state import FamilyWorkspace


REPO_ROOT = Path(__file__).resolve().parents[2]


def _find_bench_checkpoint(run_dir_name: str) -> Path | None:
    for base in (
        REPO_ROOT / "runs" / "bench_10lang_open",
        Path("/Users/acraev/Work/cognate-reconstruction/runs/bench_10lang_open"),
    ):
        cand = base / run_dir_name / "checkpoint.json"
        if cand.exists():
            return cand
    return None


RUN6_CHECKPOINT = _find_bench_checkpoint("run6_gemini_helium_high_500k_v3")
RUN7_CHECKPOINT = _find_bench_checkpoint("run7_gemini_neon_high_500k_v34")
RUN8_CHECKPOINT = _find_bench_checkpoint("run8_muse_glimmer_1_5_30b_xhigh_500k_v35")


# =============================================================================
# ITEM 1 ([P0]): Stress-Invariant Conservatism, Marginal Profiles & Tier-0 Scan
# =============================================================================


def test_conservatism_reports_are_stress_invariant_for_attached_and_standalone_stress() -> None:
    """Attached ('ˈa', 'ˌa') and standalone ('ˈ', 'ˌ') stress marks yield identical conservatism reports."""
    base_forms: dict[str, list[tuple[str, ...]]] = {
        "ConsA": [
            ("p", "a", "t", "a"),
            ("k", "i", "m", "u"),
            ("t", "u", "n", "a"),
            ("p", "i", "l", "i"),
            ("k", "a", "r", "a"),
            ("b", "u", "s", "i"),
        ],
        "LenB": [
            ("β", "a", "ð", "a"),
            ("h", "i", "m", "u"),
            ("ð", "u", "n", "a"),
            ("β", "i", "l", "i"),
            ("h", "a", "r", "a"),
            ("β", "u", "s", "i"),
        ],
    }
    attached_stress_forms = {
        "ConsA": base_forms["ConsA"],
        "LenB": [
            ("β", "ˈa", "ð", "ˌa"),
            ("h", "ˈi", "m", "u"),
            ("ð", "ˈu", "n", "ˌa"),
            ("β", "ˈi", "l", "i"),
            ("h", "ˈa", "r", "ˌa"),
            ("β", "ˈu", "s", "i"),
        ],
    }
    standalone_stress_forms = {
        "ConsA": base_forms["ConsA"],
        "LenB": [
            ("β", "ˈ", "a", "ð", "ˌ", "a"),
            ("h", "ˈ", "i", "m", "u"),
            ("ð", "ˈ", "u", "n", "ˌ", "a"),
            ("β", "ˈ", "i", "l", "i"),
            ("h", "ˈ", "a", "r", "ˌ", "a"),
            ("β", "ˈ", "u", "s", "i"),
        ],
    }

    base_corresp = [
        ("p", "β"),
        ("b", "β"),
        ("t", "ð"),
        ("k", "h"),
        ("a", "a"),
        ("i", "i"),
        ("u", "u"),
    ]
    attached_corresp = [
        ("p", "β"),
        ("b", "β"),
        ("t", "ð"),
        ("k", "h"),
        ("a", "a"),
        ("a", "ˈa"),
        ("a", "ˌa"),
        ("i", "i"),
        ("i", "ˈi"),
        ("u", "u"),
        ("u", "ˈu"),
    ]
    standalone_corresp = [
        *attached_corresp,
        (None, "ˈ"),
        (None, "ˌ"),
        ("+", "+"),
        ("⁵⁵", "²¹"),
    ]

    concepts = [f"C{i}" for i in range(len(base_forms["ConsA"]))]
    base_by_c = {
        tid: dict(zip(concepts, forms)) for tid, forms in base_forms.items()
    }
    attached_by_c = {
        tid: dict(zip(concepts, forms)) for tid, forms in attached_stress_forms.items()
    }
    standalone_by_c = {
        tid: dict(zip(concepts, forms)) for tid, forms in standalone_stress_forms.items()
    }

    rep_base = compute_child_conservatism_reports(
        base_forms,
        correspondence_tuples=base_corresp,
        taxon_order=("ConsA", "LenB"),
        concept_forms_by_taxon=base_by_c,
    )
    rep_attached = compute_child_conservatism_reports(
        attached_stress_forms,
        correspondence_tuples=attached_corresp,
        taxon_order=("ConsA", "LenB"),
        concept_forms_by_taxon=attached_by_c,
    )
    rep_standalone = compute_child_conservatism_reports(
        standalone_stress_forms,
        correspondence_tuples=standalone_corresp,
        taxon_order=("ConsA", "LenB"),
        concept_forms_by_taxon=standalone_by_c,
    )

    assert rep_attached == rep_base
    assert rep_standalone == rep_base

    by_id = {r.taxon_id: r for r in rep_attached}
    assert by_id["ConsA"].recommended_witness is True
    assert by_id["LenB"].recommended_witness is False
    # Sister ConsA must NOT suffer correspondence_collapse_ratio inflation from LenB's stress marks!
    assert by_id["ConsA"].correspondence_collapse_ratio == 0.0
    assert by_id["LenB"].correspondence_collapse_ratio > 0.0
    assert by_id["ConsA"].phoneme_entropy_bits > by_id["LenB"].phoneme_entropy_bits


def test_conservatism_standalone_stress_before_final_coda_does_not_distort_coda_or_length() -> None:
    """Standalone stress marks before final syllables or codas never inflate word length or break coda stats."""
    unstressed = {
        "T1": [("p", "a", "t"), ("k", "i", "m"), ("t", "u", "n"), ("s", "a", "k")],
        "T2": [("p", "a", "t"), ("k", "i", "m"), ("t", "u", "n"), ("s", "a", "k")],
    }
    stressed = {
        "T1": [("p", "a", "t"), ("k", "i", "m"), ("t", "u", "n"), ("s", "a", "k")],
        "T2": [
            ("p", "ˈ", "a", "t"),
            ("k", "ˌ", "i", "m"),
            ("ˈ", "t", "u", "n"),
            ("s", "ˈa", "k", "ˈ"),
        ],
    }
    assert compute_child_conservatism_reports(
        stressed, taxon_order=("T1", "T2")
    ) == compute_child_conservatism_reports(unstressed, taxon_order=("T1", "T2"))


def test_marginal_segment_profiles_are_stress_invariant_and_preserve_real_exotic_vowels() -> None:
    """Stressed common vowels never spawn fake singleton marginals, while a truly rare stressed vowel resolves cleanly."""
    unstressed: dict[str, list[tuple[str, tuple[str, ...]]]] = {
        "T1": [(f"C{i:02d}", ("p", "a", "t", "i")) for i in range(1, 26)],
        "T2": [
            (f"C{i:02d}", ("p", "a", "t", "i") if i < 25 else ("p", "ø", "t", "i"))
            for i in range(1, 26)
        ],
    }
    stressed: dict[str, list[tuple[str, tuple[str, ...]]]] = {
        "T1": unstressed["T1"],
        "T2": [
            (
                f"C{i:02d}",
                ("p", "ˈa", "t", "ˌi")
                if i % 2 == 0 and i < 25
                else (
                    ("p", "ˈ", "a", "t", "i")
                    if i < 25
                    else ("p", "ˈø", "t", "ˌi")
                ),
            )
            for i in range(1, 26)
        ],
    }
    cons_u = compute_child_conservatism_reports(
        {tid: [s for _, s in rows] for tid, rows in unstressed.items()},
        taxon_order=("T1", "T2"),
    )
    cons_s = compute_child_conservatism_reports(
        {tid: [s for _, s in rows] for tid, rows in stressed.items()},
        taxon_order=("T1", "T2"),
    )
    marg_u = compute_marginal_segment_profiles(unstressed, conservatism_reports=cons_u)
    marg_s = compute_marginal_segment_profiles(stressed, conservatism_reports=cons_s)

    assert marg_s == marg_u
    assert all("ˈ" not in m.segment and "ˌ" not in m.segment for m in marg_s)
    assert [m.segment for m in marg_s] == ["ø"]
    assert marg_s[0].is_singleton_taxon is True
    assert marg_s[0].taxon_ids == ("T2",)

    # Verify check_loan_stratum still detects the stress-stripped exotic vowel signal on a stressed form.
    wl = WordlistInput(
        dataset_id="STRESS_EXOTIC_STRATUM",
        taxa=(TaxonSpec(taxon_id="T1"), TaxonSpec(taxon_id="T2")),
        concept_ids=tuple(f"C{i:02d}" for i in range(1, 26)),
        forms=tuple(
            InputForm(
                form_id=f"F_{tid}_{cid}_01",
                taxon_id=tid,
                concept_id=cid,
                segments=segs,
            )
            for tid, rows in stressed.items()
            for cid, segs in rows
        ),
    )
    ws = FamilyWorkspace(wl)
    stratum = check_loan_stratum(ws, form_id="F_T2_C25_01")
    assert [mp.segment for mp in stratum.exotic_segment_signals] == ["ø"]


def test_cognacy_tier0_ignores_stress_marks_and_preserves_true_asymmetric_phoneme_loans() -> None:
    """Tier-0 (b.1) never fires false signals on rare stressed vowels, yet catches real loans in stressed forms."""
    concepts = tuple(f"C{i:02d}" for i in range(1, 41))
    forms: list[InputForm] = []
    for idx, cid in enumerate(concepts):
        # Baseline shared native stems across L1, L2, L3.
        base = (
            ("p", "a", "t", "a")
            if idx % 3 == 0
            else (("k", "i", "m", "u") if idx % 3 == 1 else ("t", "u", "n", "a"))
        )
        # L1 is a stress-transcribed taxon: uses 'ˈa' everywhere except ONE form with 'ˌa'
        # and ONE form with standalone 'ˈ' — previously treated as rare segments!
        # L2 has many 'ˌa' forms (or 'ˈa') so without stress-stripping, L1's single 'ˌa'
        # would look like a rare asymmetric donor phoneme from L2!
        if idx == 0:
            # C01: L1 has single 'ˌa', L2 has 'ˌa' — MUST NOT trigger Tier-0!
            l1_segs = ("p", "ˌa", "t", "a")
            l2_segs = ("p", "ˌa", "t", "a")
            l3_segs = ("p", "a", "t", "a")
        elif idx == 1:
            # C02: L1 has standalone 'ˈ' token — MUST NOT trigger Tier-0!
            l1_segs = ("k", "ˈ", "i", "m", "u")
            l2_segs = ("k", "ˈi", "m", "u")
            l3_segs = ("k", "i", "m", "u")
        elif idx == 38:
            # C39: Genuine asymmetric donor-phoneme loan ('q' rare in L2, common in L3)
            # inside a form with standalone stress token 'ˈ' — MUST STILL trigger Tier-0!
            l1_segs = ("p", "ˈa", "t", "a")
            l2_segs = ("q", "ˈ", "a", "t", "a")
            l3_segs = ("q", "a", "t", "a")
        elif idx == 39:
            # C40: Genuine asymmetric donor-phoneme loan ('q' rare in L1, common in L3)
            # inside an attached-stress L1 form — MUST STILL trigger Tier-0!
            l1_segs = ("q", "ˈa", "t", "a")
            l2_segs = ("p", "ˌa", "t", "a")
            l3_segs = ("q", "a", "t", "a")
        else:
            l1_segs = tuple(f"ˈ{s}" if s in {"a", "i", "u"} and j == 1 else s for j, s in enumerate(base))
            l2_segs = tuple(f"ˌ{s}" if s in {"a", "i", "u"} and j == 1 else s for j, s in enumerate(base))
            # Make 'q' genuinely common in L3 (>= 8 tokens)
            l3_segs = ("q", *base[1:]) if idx < 10 else base

        forms.append(InputForm(form_id=f"F_L1_{cid}_01", taxon_id="L1", concept_id=cid, segments=l1_segs))
        forms.append(InputForm(form_id=f"F_L2_{cid}_01", taxon_id="L2", concept_id=cid, segments=l2_segs))
        forms.append(InputForm(form_id=f"F_L3_{cid}_01", taxon_id="L3", concept_id=cid, segments=l3_segs))

    wl = WordlistInput(
        dataset_id="TIER0_STRESS_INVARIANCE",
        taxa=(TaxonSpec(taxon_id="L1"), TaxonSpec(taxon_id="L2"), TaxonSpec(taxon_id="L3")),
        concept_ids=concepts,
        forms=tuple(forms),
    )
    ws = FamilyWorkspace(wl)
    res = inspect_cognate_candidates(ws, include_cross_concept_shifts=False, limit=40)
    tier0_hits = [
        o for o in res.cluster_outliers if "asymmetric donor-phoneme" in o.reason
    ]

    # Zero false Tier-0 hits on stressed vowels or standalone stress marks (C01, C02, etc.)
    assert all(
        "ˈ" not in o.reason and "ˌ" not in o.reason and o.concept_id not in {"C01", "C02"}
        for o in tier0_hits
    ), f"Unexpected stress-induced Tier-0 hit: {tier0_hits}"
    # True asymmetric donor-phoneme loans on standalone-stress (F_L2_C39_01) and
    # attached-stress (F_L1_C40_01) forms still trigger Tier-0 cleanly!
    assert any(
        o.form_id == "F_L2_C39_01" and "on 'q'" in o.reason
        for o in tier0_hits
    ), f"Expected genuine standalone-stress Tier-0 hit on F_L2_C39_01, got: {tier0_hits}"
    assert any(
        o.form_id == "F_L1_C40_01" and "on 'q'" in o.reason
        for o in tier0_hits
    ), f"Expected genuine attached-stress Tier-0 hit on F_L1_C40_01, got: {tier0_hits}"


@pytest.mark.skipif(
    RUN8_CHECKPOINT is None,
    reason="Real Run 8 SYNTH_10LANG_ATONAL_100 checkpoint not present on disk.",
)
def test_live_run8_rev10_root_conservatism_demotes_l04_and_substance_critic_passes() -> None:
    """Live Run 8 (rev=10) regression: L04 entropy drops 4.3859 -> 3.8157, L04 is no longer recommended_witness."""
    assert RUN8_CHECKPOINT is not None
    cp8 = CheckpointStore(RUN8_CHECKPOINT).load()
    assert cp8.configuration_sha256.startswith("66e2300fca5f5495")
    ws_sess = cp8.workspace_session
    assert ws_sess is not None
    assert ws_sess.provider_reasoning_history == {}

    ws_full = FamilyWorkspace.from_checkpoint_state(
        ws_sess.wordlist_input,
        latest_snapshot=ws_sess.latest_snapshot,
        delta_journal=ws_sess.delta_journal,
        id_counters=ws_sess.id_counters,
    )
    snap10 = ws_full.get_snapshot(10)
    ws10 = FamilyWorkspace.from_checkpoint_state(
        ws_sess.wordlist_input,
        latest_snapshot=snap10,
        delta_journal=tuple(d for d in ws_sess.delta_journal if d.rev <= 10),
        id_counters=ws_sess.id_counters,
    )

    dossier = survey_node_dossier(SurveyNodeDossierArgs(node_id="Root"), ws10, "call_run8_rev10")
    rep_by_id = {r.taxon_id: r for r in dossier.conservatism_reports}

    # L04's phoneme entropy drops from inflated 4.3859 -> 3.8157 and loses recommended_witness!
    # With secondary-split folding (allophonic V > Ṽ / _ $NASAL on L08 and V > Vː / _ # on
    # Proto_LongVowel), clean L05 takes recommended_witness while L04 stays demoted.
    assert rep_by_id["L04"].phoneme_entropy_bits == pytest.approx(3.8157, abs=1e-4)
    assert rep_by_id["L04"].unique_segment_count == 27
    assert rep_by_id["L04"].recommended_witness is False
    assert rep_by_id["L05"].recommended_witness is True
    assert rep_by_id["L05"].conservatism_score > rep_by_id["L04"].conservatism_score
    # Non-L04 children are no longer penalized by L04's stress-split correspondence patterns
    assert rep_by_id["L08"].correspondence_collapse_ratio < 0.8578
    assert rep_by_id["Proto_LongVowel"].correspondence_collapse_ratio < 0.8810
    assert rep_by_id["L05"].correspondence_collapse_ratio < 0.8756
    assert rep_by_id["Proto_0102"].correspondence_collapse_ratio < 0.8690

    # Zero stressed fake marginal segments remain on Root dossier
    assert all(
        "ˈ" not in m.segment and "ˌ" not in m.segment
        for m in dossier.marginal_segment_profiles
    )

    # substance_critic: selecting recommended_witness ('L05') passes with 0 eroding_residue_witness;
    # non-eroding 'L04' is demoted without bogus contrast_collapse, while apocopated 'L09'
    # properly flags eroding_residue_witness recommending 'L05'.
    asm_l05 = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(node_id="Root", residue_witness_child_id="L05"),
        ws10,
        "call_asm_l05",
    )
    adv_l05 = evaluate_node_substance_v2_advisories(
        ws10,
        "Root",
        hyp_record=ws10._node_hypotheses[asm_l05.hypothesis_id],
        unaccounted_column_rate=asm_l05.unaccounted_column_rate,
    )
    assert not any("eroding_residue_witness" in a for a in adv_l05)

    asm_l09 = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(node_id="Root", residue_witness_child_id="L09"),
        ws10,
        "call_asm_l09",
    )
    adv_l09 = evaluate_node_substance_v2_advisories(
        ws10,
        "Root",
        hyp_record=ws10._node_hypotheses[asm_l09.hypothesis_id],
        unaccounted_column_rate=asm_l09.unaccounted_column_rate,
    )
    assert any("eroding_residue_witness" in a and "'L05'" in a for a in adv_l09)


# =============================================================================
# ITEM 2 ([P1]): LiteLLMProvider._reasoning Checkpoint & run_summary.json
# =============================================================================


def test_litellm_provider_export_and_restore_reasoning_history_exact_payload() -> None:
    """Export (with optional active-ID pruning) and restore preserve exact _messages_payload."""
    responses = [
        {
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "content": None,
                        "reasoning_content": "a" * 400,
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "lookup", "arguments": "{}"},
                            }
                        ],
                    },
                }
            ],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 105,
                "completion_tokens_details": {"reasoning_tokens": 100},
            },
        },
        {
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "content": None,
                        "reasoning_content": "b" * 40,
                        "tool_calls": [
                            {
                                "id": "call_2",
                                "type": "function",
                                "function": {"name": "lookup", "arguments": "{}"},
                            }
                        ],
                    },
                }
            ],
            "usage": {
                "prompt_tokens": 20,
                "completion_tokens": 15,
                "completion_tokens_details": {"reasoning_tokens": 10},
            },
        },
    ]
    rh = ReasoningHistory(budget_tokens=25, older_head_tokens=5)
    p1 = LiteLLMProvider("openai/local", completion_fn=lambda **_kw: responses.pop(0), reasoning_history=rh)
    msgs = [
        LLMMessage(role=MessageRole.SYSTEM, content="sys"),
        LLMMessage(role=MessageRole.USER, content="usr"),
    ]
    for _ in range(2):
        r = p1.complete(msgs, ())
        msgs.append(r.message)
        for c in r.message.tool_calls:
            msgs.append(LLMMessage(role=MessageRole.TOOL, content="{}", tool_call_id=c.call_id, name=c.name))

    assert p1.export_reasoning_history() == {
        "call_1": ("a" * 400, 100),
        "call_2": ("b" * 40, 10),
    }
    assert p1.export_reasoning_history(active_call_ids={"call_2"}) == {
        "call_2": ("b" * 40, 10)
    }
    assert p1.export_reasoning_history(active_call_ids=set()) == {}

    # Restore into a fresh provider (including list-shaped JSON payloads and ignoring invalid entries)
    p2 = LiteLLMProvider("openai/local", reasoning_history=rh)
    p2.restore_reasoning_history(
        {
            "call_1": ["a" * 400, 100],
            "call_2": ("b" * 40, 10),
            "": ("bad", 1),
            "bad_blank": ("   ", 5),
            "bad_neg": ("text", -1),
            "bad_bool": ("text", True),
            "bad_len": ("only_one",),
            "bad_str": "not_a_pair",
        }
    )
    assert p2.export_reasoning_history() == p1.export_reasoning_history()
    assert p2._messages_payload(msgs) == p1._messages_payload(msgs)
    sent_reasoning = [
        m.get("reasoning_content")
        for m in p2._messages_payload(msgs)
        if m["role"] == "assistant"
    ]
    assert sent_reasoning == ["a" * 20 + " …", "b" * 40]


def _minimal_workspace_for_reasoning_resume() -> FamilyWorkspace:
    taxa = (TaxonSpec(taxon_id="T01"), TaxonSpec(taxon_id="T02"), TaxonSpec(taxon_id="T03"))
    concepts = tuple(f"C{i}" for i in range(1, 11))
    forms = tuple(
        InputForm(
            form_id=f"F_{taxon.taxon_id}_{cid}_01",
            taxon_id=taxon.taxon_id,
            concept_id=cid,
            segments=("p", "a", "t", "a") if idx % 2 == 0 else ("t", "a", "k", "a"),
        )
        for taxon in taxa
        for idx, cid in enumerate(concepts)
    )
    return FamilyWorkspace(
        WordlistInput(
            dataset_id="REASONING_RESUME_TEST",
            taxa=taxa,
            concept_ids=concepts,
            forms=forms,
        )
    )


def test_workspace_checkpoint_persists_prunes_and_restores_reasoning_history_exact_kv_prefix(
    tmp_path: Path,
) -> None:
    """Compacted turns are pruned from checkpoint, active turns survive resume with identical _messages_payload."""
    notebook_json = json.dumps(
        {
            "rev": 0,
            "active_hypotheses_in_flight": ["Surveyed working board."],
            "ruled_out_ideas": [],
            "open_concept_puzzles": [],
            "immediate_next_steps": ["Continue post-compaction inspection."],
        }
    )
    step = {"idx": 0}

    def run1_completion(**_kwargs: Any) -> dict[str, Any]:
        idx = step["idx"]
        step["idx"] += 1
        if idx == 0:
            return {
                "id": "resp-1",
                "model": "local-reasoner",
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "content": None,
                            "reasoning_content": "Pre-compaction thought that must be pruned.",
                            "tool_calls": [
                                {
                                    "id": "call_pre_compact",
                                    "type": "function",
                                    "function": {
                                        "name": "compact_context",
                                        "arguments": json.dumps(
                                            {
                                                "rationale": "Compact initial survey.",
                                                "phase_completed": "initial_survey",
                                            }
                                        ),
                                    },
                                }
                            ],
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 30,
                    "completion_tokens_details": {"reasoning_tokens": 12},
                },
            }
        if idx == 1:
            return {
                "id": "resp-2",
                "model": "local-reasoner",
                "choices": [
                    {"finish_reason": "stop", "message": {"content": notebook_json}}
                ],
            }
        if idx == 2:
            return {
                "id": "resp-3",
                "model": "local-reasoner",
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "content": None,
                            "reasoning_content": "Post-compaction thought 1: " + ("x" * 240),
                            "tool_calls": [
                                {
                                    "id": "call_post_1",
                                    "type": "function",
                                    "function": {
                                        "name": "read_working_board",
                                        "arguments": "{}",
                                    },
                                }
                            ],
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": 150,
                    "completion_tokens": 90,
                    "completion_tokens_details": {"reasoning_tokens": 60},
                },
            }
        if idx == 3:
            return {
                "id": "resp-4",
                "model": "local-reasoner",
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "content": None,
                            "reasoning_content": "Post-compaction thought 2: checking correspondences.",
                            "tool_calls": [
                                {
                                    "id": "call_post_2",
                                    "type": "function",
                                    "function": {
                                        "name": "read_working_board",
                                        "arguments": "{}",
                                    },
                                }
                            ],
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": 180,
                    "completion_tokens": 40,
                    "completion_tokens_details": {"reasoning_tokens": 15},
                },
            }
        raise ConnectionResetError("transient local server restart")

    rh = ReasoningHistory(budget_tokens=30, older_head_tokens=10)
    provider1 = LiteLLMProvider(
        "openai/local-reasoner",
        completion_fn=run1_completion,
        reasoning_history=rh,
    )
    orch1 = FamilySessionOrchestrator(
        provider1,
        _minimal_workspace_for_reasoning_resume(),
        require_explicit_finalize=False,
    )
    with pytest.raises(ProviderError):
        orch1.run()

    # Provider RAM still has all 3 entries, while checkpoint export prunes call_pre_compact.
    assert set(provider1.export_reasoning_history()) == {
        "call_pre_compact",
        "call_post_1",
        "call_post_2",
    }
    ws_ckpt = orch1.export_workspace_checkpoint_state()
    assert set(ws_ckpt.provider_reasoning_history) == {"call_post_1", "call_post_2"}
    assert ws_ckpt.provider_reasoning_history["call_post_1"] == (
        "Post-compaction thought 1: " + ("x" * 240),
        60,
    )
    assert ws_ckpt.provider_reasoning_history["call_post_2"] == (
        "Post-compaction thought 2: checking correspondences.",
        15,
    )

    expected_pre_interrupt_payload = provider1._messages_payload(orch1._messages.prompt)

    ckpt_path = tmp_path / "reasoning_v4_checkpoint.json"
    CheckpointStore(ckpt_path).save(
        FamilyCheckpoint(
            schema_version=CHECKPOINT_SCHEMA_VERSION_V4,
            run_id="reasoning-resume-run",
            input_sha256="a" * 64,
            configuration_sha256="b" * 64,
            normalized_tree_sha256="c" * 64,
            workspace_session=ws_ckpt,
        )
    )
    loaded = CheckpointStore(ckpt_path).load()
    assert loaded.workspace_session is not None
    assert loaded.workspace_session.provider_reasoning_history == ws_ckpt.provider_reasoning_history

    # Resume with a fresh provider and verify EXACT _messages_payload KV-prefix match!
    resumed_captured: dict[str, Any] = {}

    def run2_completion(**kwargs: Any) -> dict[str, Any]:
        resumed_captured.update(kwargs)
        return {
            "id": "resp-resumed",
            "model": "local-reasoner",
            "choices": [
                {"finish_reason": "stop", "message": {"content": "Resumed cleanly."}}
            ],
        }

    provider2 = LiteLLMProvider(
        "openai/local-reasoner",
        completion_fn=run2_completion,
        reasoning_history=rh,
    )
    orch2 = FamilySessionOrchestrator.from_workspace_checkpoint_state(
        provider2,
        loaded.workspace_session,
        require_explicit_finalize=False,
    )
    assert provider2.export_reasoning_history() == ws_ckpt.provider_reasoning_history
    orch2.run()

    # Exact bit-for-bit KV prefix preservation across checkpoint resume!
    assert resumed_captured["messages"] == expected_pre_interrupt_payload
    resumed_assistant_reasoning = [
        m.get("reasoning_content")
        for m in resumed_captured["messages"]
        if m.get("role") == "assistant" and m.get("tool_calls")
    ]
    assert len(resumed_assistant_reasoning) == 2
    assert resumed_assistant_reasoning[0].endswith(" …")
    assert resumed_assistant_reasoning[1] == "Post-compaction thought 2: checking correspondences."

    # Backward compatibility: legacy checkpoint JSON without provider_reasoning_history loads cleanly.
    raw_cp = json.loads(ckpt_path.read_text(encoding="utf-8"))
    raw_cp["workspace_session"].pop("provider_reasoning_history", None)
    legacy_path = tmp_path / "legacy_v4_checkpoint.json"
    legacy_path.write_text(json.dumps(raw_cp, indent=2), encoding="utf-8")
    legacy_loaded = CheckpointStore(legacy_path).load()
    assert legacy_loaded.workspace_session is not None
    assert legacy_loaded.workspace_session.provider_reasoning_history == {}


def test_blind_workspace_run_summary_records_reasoning_history_decision(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """blind-workspace run_summary.json includes reasoning_history decision without altering required keys."""
    ws = _minimal_workspace_for_reasoning_resume()
    wl_path = tmp_path / "wordlist.json"
    wl_path.write_text(ws.wordlist_input.model_dump_json(indent=2), encoding="utf-8")
    out_path = tmp_path / "result.json"
    ckpt_path = tmp_path / "checkpoint.json"

    def fake_complete(self: LiteLLMProvider, *_args: Any, **_kwargs: Any) -> Any:
        from cognate_reconstruction.agent.schemas import (
            ProviderResponse,
            ProviderResponseMetadata,
        )

        return ProviderResponse(
            message=LLMMessage(
                role=MessageRole.ASSISTANT,
                content="Done without further tools.",
                tool_calls=(),
            ),
            metadata=ProviderResponseMetadata(
                provider_id="openai",
                model_id=self.model,
                finish_reason="stop",
            ),
        )

    monkeypatch.setattr(LiteLLMProvider, "complete", fake_complete)
    # Allow finishing cleanly on stop message without full family reconstruction
    orig_init = FamilySessionOrchestrator.__init__

    def patched_init(self: FamilySessionOrchestrator, *args: Any, **kwargs: Any) -> None:
        kwargs["require_explicit_finalize"] = False
        orig_init(self, *args, **kwargs)

    monkeypatch.setattr(FamilySessionOrchestrator, "__init__", patched_init)

    argv = [
        "infer",
        "--mode",
        "blind-workspace",
        "--input",
        str(wl_path),
        "--output",
        str(out_path),
        "--checkpoint",
        str(ckpt_path),
        "--preset",
        "lm-studio",
        "--model",
        "local-test-model",
        "--reasoning-history",
        "keep",
        "--reasoning-history-budget",
        "32000",
        "--reasoning-history-head",
        "250",
        "--no-preflight",
    ]
    cli.main(argv)

    summary = json.loads((tmp_path / "run_summary.json").read_text(encoding="utf-8"))
    # All existing required blind-workspace run_summary.json keys stay intact
    for required_key in (
        "mode",
        "run_id",
        "dataset_id",
        "configuration_sha256",
        "final_rev",
        "turn_count",
        "tool_call_count",
        "finalized",
        "total_cost_usd",
        "elapsed_seconds",
        "usage_totals",
        "compaction_watermark_tokens",
        "compaction",
        "tool_bpt_state",
        "effective_limits",
    ):
        assert required_key in summary
    assert summary["reasoning_history"] == {
        "mode": "keep",
        "budget_tokens": 32000,
        "older_head_tokens": 250,
    }

    # Also verify default (auto -> drop fallback) records the decision cleanly.
    out_drop = tmp_path / "drop_run" / "result.json"
    ckpt_drop = tmp_path / "drop_run" / "checkpoint.json"
    cli.main(
        [
            "infer",
            "--mode",
            "blind-workspace",
            "--input",
            str(wl_path),
            "--output",
            str(out_drop),
            "--checkpoint",
            str(ckpt_drop),
            "--preset",
            "lm-studio",
            "--model",
            "local-test-model",
            "--no-preflight",
        ]
    )
    summary_drop = json.loads(
        (tmp_path / "drop_run" / "run_summary.json").read_text(encoding="utf-8")
    )
    assert summary_drop["reasoning_history"] == {
        "requested": "auto (default)",
        "mode": "drop",
        "reason": "no chat template to read (pass --chat-template)",
    }


@pytest.mark.skipif(
    RUN6_CHECKPOINT is None or RUN7_CHECKPOINT is None or RUN8_CHECKPOINT is None,
    reason="Real Run 6 / Run 7 / Run 8 checkpoints not all present on disk.",
)
def test_backward_compatible_loading_and_zero_config_sha_drift_on_runs_6_7_8(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Runs 6, 7, 8 v4.0 checkpoints load cleanly with default empty reasoning history and 0 SHA drift."""
    assert RUN6_CHECKPOINT is not None
    assert RUN7_CHECKPOINT is not None
    assert RUN8_CHECKPOINT is not None

    monkeypatch.setenv("GEMINI_API_KEY", "test-key-for-hash-check")

    cp6 = CheckpointStore(RUN6_CHECKPOINT).load()
    cp7 = CheckpointStore(RUN7_CHECKPOINT).load()
    cp8 = CheckpointStore(RUN8_CHECKPOINT).load()

    assert cp6.configuration_sha256.startswith("0e40f901cb28a774")
    assert cp7.configuration_sha256.startswith("f7cfd5a67ea8c78a")
    assert cp8.configuration_sha256.startswith("66e2300fca5f5495")
    for cp in (cp6, cp7, cp8):
        assert cp.workspace_session is not None
        assert cp.workspace_session.provider_reasoning_history == {}

    # Verify exact end-to-end configuration_sha256 reproducibility on Run 6 & Run 7
    args6 = cli._parser().parse_args(
        [
            "infer",
            "--mode",
            "blind-workspace",
            "--input",
            "unused.json",
            "--preset",
            "gemini",
            "--model",
            "gemini-4-helium",
            "--reasoning-effort",
            "high",
            "--price-table",
            str(REPO_ROOT / "examples" / "pricing" / "gemini-helium.price-table.json"),
            "--compaction-watermark-tokens",
            "500000",
            "--max-total-cost-usd",
            "10.0",
            "--max-tool-calls",
            "500",
            "--timeout",
            "600",
            "--no-preflight",
        ]
    )
    _, digest6, _, comps6 = cli._provider_and_configuration(args6)
    assert digest6 == cp6.configuration_sha256

    args7 = cli._parser().parse_args(
        [
            "infer",
            "--mode",
            "blind-workspace",
            "--input",
            "unused.json",
            "--preset",
            "gemini",
            "--model",
            "gemini-4-neon",
            "--reasoning-effort",
            "high",
            "--price-table",
            str(REPO_ROOT / "examples" / "pricing" / "gemini-neon.price-table.json"),
            "--compaction-watermark-tokens",
            "500000",
            "--max-total-cost-usd",
            "10.0",
            "--max-tool-calls",
            "500",
            "--timeout",
            "600",
            "--no-preflight",
        ]
    )
    _, digest7, _, comps7 = cli._provider_and_configuration(args7)
    assert digest7 == cp7.configuration_sha256

    # All non-provider behavioural/protocol components match Run 8 bit-for-bit too.
    # (RETRY_COMPONENT is advisory and now auto-scales max_retry_seconds to >= --timeout 600.)
    for key, val in cp8.configuration_components.items():
        if key in ("the provider and limit settings", cli.RETRY_COMPONENT):
            continue
        assert comps6.get(key) == val, f"Drift in {key!r} against Run 8"
        assert comps7.get(key) == val, f"Drift in {key!r} against Run 8"
    assert comps6.get(cli.RETRY_COMPONENT) == comps7.get(cli.RETRY_COMPONENT)
