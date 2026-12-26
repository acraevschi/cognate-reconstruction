"""Unit and regression tests for v34 performance, evaluator ordering, and subclade loan fixes.

Covers:
- Item A: Weakref-safe revision-keyed bounded LRU caching in ``check_loan_stratum``
  (``_LOAN_STRATUM_CACHE``), concept-aligned conservatism, shared-stage ``q``-sweep
  memoization, precompiled edge rules in ``inspect_cognate_candidates``, and
  ``ForwardRuleEngine._candidate_chao_tones`` parity + cold ``run6`` benchmark (< 3s).
- Item B: Strict empirical non-commutativity in ``_rules_empirically_interact``
  (commuting-pair exclusion, intermediate-stage feeding detection, earlier-rule
  bleeding exclusion, and non-DSL / empty-lexicon fallbacks).
- Item C: Monophyletic subclade loan scanner direction guards (``c_regular_all_above``,
  corrupted immediate superclade recovery, shared-superclade replacement protection,
  partial-sister retention Guard 1, strict independent outgroup-lineage Guard 2 without
  leaf-count tie-breaking, and ``rep_fwd_ned >= OUTLIER_FORWARD_NED_THRESHOLD`` reason guard).
"""

from __future__ import annotations

import gc
import time
import weakref
from pathlib import Path
from unittest.mock import patch

import pytest

from cognate_reconstruction.agent.tools.chronology_tools import (
    EditBranchRulesArgs,
    OrderedSoundRuleSpec,
    edit_branch_rules,
)
from cognate_reconstruction.evaluation.synthphylo_rules import (
    InferredBranchRule,
    RuleFormChange,
    _build_class_catalog,
    _extract_true_rule_alphabets,
    _rules_empirically_interact,
    evaluate_branch_rules_axis,
)
from cognate_reconstruction.ingestion.synthphylo import (
    SynthPhyloBranchRule,
    SynthPhyloBranchRulesFile,
    SynthPhyloDerivationTracesFile,
    SynthPhyloEventsFile,
    SynthPhyloMorphemeSlice,
    SynthPhyloProtoForm,
    SynthPhyloProtoLexicons,
    SynthPhyloRuleExtensionRecord,
    SynthPhyloRuleExtensions,
    SynthPhyloTruthBundle,
)
from cognate_reconstruction.rules.forward_engine import (
    ForwardRuleEngine,
    _collect_attested_chao_tones,
)
from cognate_reconstruction.schemas.wordlist_input import (
    InputForm,
    PartialStructuredPriors,
    TaxonSpec,
    WordlistInput,
)
from cognate_reconstruction.schemas.workspace import (
    CognateClusterState,
    NodeProtoLexiconState,
)
from cognate_reconstruction.traversal.checkpoint import CheckpointStore
from cognate_reconstruction.workspace import contact as contact_mod
from cognate_reconstruction.workspace.cognacy import (
    OUTLIER_FORWARD_NED_THRESHOLD,
    edit_cognate_clusters,
    inspect_cognate_candidates,
)
from cognate_reconstruction.workspace.contact import (
    _LOAN_STRATUM_CACHE,
    _LOAN_STRATUM_CACHE_MAXSIZE,
    check_loan_stratum,
    mark_borrowing,
)
from cognate_reconstruction.workspace.state import FamilyWorkspace


REPO_ROOT = Path(__file__).resolve().parents[2]
RUN6_CHECKPOINT_CANDIDATES = (
    REPO_ROOT / "runs" / "bench_10lang_open" / "run6_gemini_helium_high_500k_v3" / "checkpoint.json",
    Path(
        "/Users/acraev/Work/cognate-reconstruction/runs/bench_10lang_open/"
        "run6_gemini_helium_high_500k_v3/checkpoint.json"
    ),
)
RUN6_CHECKPOINT = next((p for p in RUN6_CHECKPOINT_CANDIDATES if p.exists()), None)


_PAD_STEMS: tuple[tuple[str, ...], ...] = (
    ("n", "a", "l", "a"),
    ("r", "o", "m", "a"),
    ("l", "u", "n", "a"),
    ("m", "e", "r", "a"),
    ("s", "o", "l", "a"),
    ("n", "u", "r", "i"),
    ("l", "a", "m", "o"),
    ("r", "a", "n", "i"),
    ("m", "o", "n", "a"),
    ("s", "u", "l", "i"),
)


def _make_workspace(
    dataset_id: str,
    taxa: tuple[str, ...],
    concept_forms: dict[str, dict[str, tuple[str, ...]]],
    *,
    newick: str,
    extra_forms: tuple[InputForm, ...] = (),
) -> FamilyWorkspace:
    padded = dict(concept_forms)
    pad_idx = 0
    while len(padded) < 10:
        cid = f"C_PAD_{pad_idx:02d}"
        stem = _PAD_STEMS[pad_idx % len(_PAD_STEMS)]
        padded[cid] = {t: stem for t in taxa}
        pad_idx += 1

    forms: list[InputForm] = []
    concept_ids = tuple(sorted(padded))
    for cid in concept_ids:
        for tid in taxa:
            segs = padded[cid].get(tid)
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
    forms.extend(extra_forms)
    wl = WordlistInput(
        dataset_id=dataset_id,
        taxa=tuple(TaxonSpec(taxon_id=t) for t in taxa),
        concept_ids=concept_ids,
        forms=tuple(forms),
        partial_priors=PartialStructuredPriors(initial_tree_newick=newick),
    )
    return FamilyWorkspace(wl)


def _commit_protos(
    ws: FamilyWorkspace,
    protos_by_node: dict[str, dict[str, tuple[str, ...]]],
) -> None:
    def _delta(snap, _alloc):
        lexs = dict(snap.node_proto_lexicons)
        for nid, pmap in protos_by_node.items():
            lexs[nid] = NodeProtoLexiconState(
                node_id=nid,
                committed_at_rev=snap.rev + 1,
                proto_forms_by_concept=pmap,
                reconstructed_concept_count=len(pmap),
                total_target_concepts=len(ws.wordlist_input.concept_ids),
                unaccounted_column_rate=0.0,
                status="verified",
            )
        return {"node_proto_lexicons": lexs}

    ws.commit_mutation("commit_test_protos", "Install test proto-lexicons.", _delta)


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


def _build_minimal_truth_bundle(
    *,
    rules: tuple[SynthPhyloBranchRule, ...],
    proto_forms_map: dict[str, tuple[str, ...]],
    rule_extensions: tuple[SynthPhyloRuleExtensionRecord, ...] | None = None,
) -> SynthPhyloTruthBundle:
    family_id = "V34_ORDERING_TEST"
    newick = "(tL01,tL02)N00;"
    proto_forms = tuple(
        _make_proto_form("N00", cid, toks)
        for cid, toks in sorted(proto_forms_map.items())
    )
    re_file = (
        SynthPhyloRuleExtensions(
            schema_version="synthphylo-truth-v1.1",
            family_id=family_id,
            rule_extensions=rule_extensions,
        )
        if rule_extensions is not None
        else None
    )
    return SynthPhyloTruthBundle(
        bundle_root="/tmp/v34_ordering_test",
        truth_dir="/tmp/v34_ordering_test/truth",
        family_id=family_id,
        tree_newick=newick,
        proto_lexicons=SynthPhyloProtoLexicons(
            schema_version="synthphylo-truth-v1.1",
            family_id=family_id,
            dataset_id=family_id,
            root_node_id="N00",
            newick=newick,
            proto_forms=proto_forms,
            blind_leaf_id_map={"L01": "tL01", "L02": "tL02"},
        ),
        branch_rules=SynthPhyloBranchRulesFile(
            schema_version="synthphylo-truth-v1.1",
            family_id=family_id,
            rules=rules,
        ),
        events=SynthPhyloEventsFile(
            schema_version="synthphylo-truth-v1.1",
            family_id=family_id,
            events=(),
        ),
        derivation_traces=SynthPhyloDerivationTracesFile(
            schema_version="synthphylo-truth-v1.1",
            family_id=family_id,
            edges=(),
        ),
        rule_extensions=re_file,
    )


# =============================================================================
# Item A — Weakref-safe revision cache, relic fallback, tone-map parity, run6 gate
# =============================================================================


def test_item_a_loan_stratum_cache_hit_invalidation_and_weakref_gc() -> None:
    """_LOAN_STRATUM_CACHE hits at same rev, invalidates on mutation, bounds size, and never blocks GC."""
    _LOAN_STRATUM_CACHE.clear()
    concept_forms = {
        "C1": {"L1": ("p", "a", "t", "a"), "L2": ("f", "a", "t", "a"), "L3": ("p", "a", "t", "a")},
        "C2": {"L1": ("k", "a", "n", "a"), "L2": ("k", "a", "n", "a"), "L3": ("k", "a", "n", "a")},
        "C3": {"L1": ("p", "i", "s", "a"), "L2": ("p", "i", "s", "a"), "L3": ("m", "o", "l", "u")},
    }
    ws = _make_workspace("item_a_cache", ("L1", "L2", "L3"), concept_forms, newick="(L1,L2,L3)Root;")
    _commit_protos(ws, {"Root": {"C1": ("p", "a", "t", "a"), "C2": ("k", "a", "n", "a"), "C3": ("m", "o", "l", "u")}})

    cons_calls = 0
    real_cons = contact_mod.compute_child_conservatism_reports

    def _counting_cons(*args, **kwargs):
        nonlocal cons_calls
        cons_calls += 1
        return real_cons(*args, **kwargs)

    with patch.object(contact_mod, "compute_child_conservatism_reports", side_effect=_counting_cons):
        r1 = check_loan_stratum(ws, form_id="F_L2_C3_01")
        r2 = check_loan_stratum(ws, form_id="F_L2_C3_01")
        r3 = check_loan_stratum(ws, form_id="F_L1_C3_01")
        assert cons_calls == 1
        assert r1 == r2
        assert r3.rev == ws.rev

        # Mutate workspace (rev bump) -> cache invalidates cleanly and reflects new rule!
        edit_branch_rules(
            EditBranchRulesArgs(
                rationale="Add p > f on Root->L2.",
                parent_id="Root",
                child_id="L2",
                action="batch_set",
                rules=(OrderedSoundRuleSpec(rationale="Spirantization.", rule_id="R1", dsl="p > f / _"),),
            ),
            ws,
            "edit-l2",
        )
        r4 = check_loan_stratum(ws, form_id="F_L2_C3_01")
        assert cons_calls == 2
        assert r4.rev == ws.rev
        assert "R1" in r4.recipient_lineage_rules

    # Weakref GC safety: deleting temporary workspace + snapshot frees both objects immediately!
    ws_tmp = _make_workspace("item_a_gc", ("L1", "L2", "L3"), concept_forms, newick="(L1,L2,L3)Root;")
    check_loan_stratum(ws_tmp, form_id="F_L1_C1_01")
    ws_ref = weakref.ref(ws_tmp)
    snap_ref = weakref.ref(ws_tmp.current_snapshot)
    del ws_tmp
    gc.collect()
    assert ws_ref() is None
    assert snap_ref() is None

    # Bounded LRU eviction keeps cache size <= _LOAN_STRATUM_CACHE_MAXSIZE
    live_workspaces = []
    for idx in range(_LOAN_STRATUM_CACHE_MAXSIZE + 4):
        w = _make_workspace(f"item_a_lru_{idx}", ("L1", "L2", "L3"), concept_forms, newick="(L1,L2,L3)Root;")
        live_workspaces.append(w)
        check_loan_stratum(w, form_id="F_L1_C1_01")
    assert len(_LOAN_STRATUM_CACHE) <= _LOAN_STRATUM_CACHE_MAXSIZE


def test_item_a_relic_archaism_fallback_and_forward_engine_chao_cache_parity() -> None:
    """Relic-archaism forms outside cached inv_tokens fall back cleanly; Chao tone cache is exact."""
    taxa = ("L1", "L2", "L3")
    cids = tuple(f"C{i:02d}" for i in range(1, 11))
    forms: list[InputForm] = []
    for i, cid in enumerate(cids):
        stem = _PAD_STEMS[i % len(_PAD_STEMS)]
        forms.append(
            InputForm(
                form_id=f"F_L1_{cid}_01",
                taxon_id="L1",
                concept_id=cid,
                segments=stem,
                origin="llm_reconstructed",
                candidate_rank=1,
                confidence=1.0,
                witness_role="primary_proto",
                witness_support_count=2,
            )
        )
        for tid in ("L2", "L3"):
            forms.append(
                InputForm(
                    form_id=f"F_{tid}_{cid}_01",
                    taxon_id=tid,
                    concept_id=cid,
                    segments=stem,
                )
            )
    # Add a relic_archaism form on L1 with a segment 'qʼ' absent from all active leaf forms!
    forms.append(
        InputForm(
            form_id="F_L1_C02_RELIC",
            taxon_id="L1",
            concept_id="C02",
            segments=("qʼ", "a", "n", "a"),
            origin="llm_reconstructed",
            witness_role="relic_archaism",
            candidate_rank=2,
            confidence=0.5,
            witness_support_count=1,
        )
    )
    wl = WordlistInput(
        dataset_id="item_a_relic",
        taxa=(
            TaxonSpec(
                taxon_id="L1",
                origin="llm_reconstructed",
                subsession_id="sub-1",
                member_leaf_ids=("M1", "M2"),
            ),
            TaxonSpec(taxon_id="L2"),
            TaxonSpec(taxon_id="L3"),
        ),
        concept_ids=cids,
        forms=tuple(forms),
        partial_priors=PartialStructuredPriors(initial_tree_newick="(L1,L2,L3)Root;"),
    )
    ws = FamilyWorkspace(wl)
    _LOAN_STRATUM_CACHE.clear()
    res_cold = check_loan_stratum(ws, form_id="F_L1_C02_RELIC")
    res_warm = check_loan_stratum(ws, form_id="F_L1_C02_RELIC")
    assert res_cold == res_warm
    assert res_cold.observed_segments == ("qʼ", "a", "n", "a")

    # ForwardRuleEngine._candidate_chao_tones parity on atonal & tonal inventories
    for inv, streams in (
        (("p", "a", "t", "k"), (("p", "a"), ("t", "i"))),
        (("p", "a", "⁵⁵", "²¹"), (("k", "a", "³³"), ("⁵⁵",))),
    ):
        eng = ForwardRuleEngine(candidate_inventory=inv)
        got = eng._resolve_active_tone_map(fallback_streams=streams)
        expected = _collect_attested_chao_tones(eng.candidate_inventory, *streams)
        assert got == expected
        assert list(got.items()) == list(expected.items())


@pytest.mark.skipif(
    RUN6_CHECKPOINT is None,
    reason="Real SYNTH_10LANG_ATONAL_100 run6 checkpoint not present on disk.",
)
def test_item_a_and_c_run6_checkpoint_cold_under_3s_and_zero_false_subclade_ned0() -> None:
    """Real run6 rev=61 checkpoint gate: cold scan < 3.0s, warm bit-identical, zero NED=0.00 false subclade flags."""
    assert RUN6_CHECKPOINT is not None
    cp = CheckpointStore(RUN6_CHECKPOINT).load()
    ws_sess = cp.workspace_session
    assert ws_sess is not None
    ws = FamilyWorkspace.from_checkpoint_state(
        wordlist_input=ws_sess.wordlist_input,
        latest_snapshot=ws_sess.latest_snapshot,
        delta_journal=ws_sess.delta_journal,
        id_counters=ws_sess.id_counters,
        stored_node_hypotheses=ws_sess.stored_node_hypotheses,
        units_v3_id_maps=ws_sess.units_v3_id_maps,
    )

    _LOAN_STRATUM_CACHE.clear()
    t0 = time.perf_counter()
    res_cold = inspect_cognate_candidates(ws, limit=25)
    t_cold = time.perf_counter() - t0

    res_warm = inspect_cognate_candidates(ws, limit=25)
    assert res_cold == res_warm
    assert t_cold < 3.0, f"Expected cold inspect_cognate_candidates < 3.0s on run6, took {t_cold:.3f}s"

    # Full scan Item C invariants on run6 rev=61
    res_full = inspect_cognate_candidates(ws, limit=200)
    subclade_hits = [o for o in res_full.cluster_outliers if o.inferred_recipient_clade is not None]
    for cid, native_clade in (
        ("CONCEPT_010", "Proto_L06_L07"),
        ("CONCEPT_043", "Proto_L06_L07"),
        ("CONCEPT_083", "Proto_L06_L07"),
        ("CONCEPT_004", "Proto_L06_L07"),
        ("CONCEPT_022", "Proto_L06_L07"),
        ("CONCEPT_026", "Proto_L03_L10"),
        ("CONCEPT_008", "Proto_L06_L07"),
        ("CONCEPT_008", "Proto_L03_L10"),
        ("CONCEPT_062", "Proto_L06_L07"),
        ("CONCEPT_062", "Proto_L03_L10"),
    ):
        assert not any(
            o.concept_id == cid and o.inferred_recipient_clade == native_clade
            for o in subclade_hits
        ), f"Native/shared subclade {native_clade} falsely accused on {cid}"

    # Zero 'failed derivation' reason strings when forward_feature_ned < OUTLIER_FORWARD_NED_THRESHOLD
    for o in res_full.cluster_outliers:
        if "failed derivation" in o.reason:
            assert (
                o.forward_feature_ned is not None
                and o.forward_feature_ned >= OUTLIER_FORWARD_NED_THRESHOLD
            ), f"Invalid 'failed derivation' reason for low NED: {o}"


# =============================================================================
# Item B — Strict non-commutativity in _rules_empirically_interact
# =============================================================================


def test_item_b_commuting_rules_with_shared_concepts_not_counted_as_interacting() -> None:
    """Commuting rules sharing contextual segments & affected concepts must NOT inflate interacting_pair_count."""
    proto_forms = {
        "C1": ("p", "a", "p", "a"),
        "C2": ("r", "a", "s", "a"),
        "C3": ("r", "o", "f", "a"),
        "C4": ("t", "a", "p", "a"),
    }
    # Pair 1: intervocalic p>b and final a>e share VOWEL context & concepts C1, C4, but commute 100%!
    # Pair 2: r>l and intervocalic {f,s}>{v,z} (with broad target_predicate+feature_delta) share concepts C2, C3,
    #         and previously triggered false alphabet_interaction + concepts_a & concepts_b, yet commute 100%!
    rules = (
        SynthPhyloBranchRule(
            rule_id="R_PV",
            branch_id="N00->tL01",
            step_order=0,
            time_from_root_ky=1.0,
            rule_family="voicing",
            dsl_projection="p > b / $VOWEL _ $VOWEL",
            target_symbols=("p",),
            explicit_mapping={"p": "b"},
            syllable_position="intervocalic",
        ),
        SynthPhyloBranchRule(
            rule_id="R_AE",
            branch_id="N00->tL01",
            step_order=1,
            time_from_root_ky=2.0,
            rule_family="raising",
            dsl_projection="a > e / _ #",
            target_symbols=("a",),
            explicit_mapping={"a": "e"},
            syllable_position="word_final",
        ),
        SynthPhyloBranchRule(
            rule_id="R_RL",
            branch_id="N00->tL01",
            step_order=2,
            time_from_root_ky=3.0,
            rule_family="liquid_shift",
            dsl_projection="r > l",
            target_symbols=("r",),
            explicit_mapping={"r": "l"},
        ),
        SynthPhyloBranchRule(
            rule_id="R_FSVZ",
            branch_id="N00->tL01",
            step_order=3,
            time_from_root_ky=4.0,
            rule_family="voicing",
            dsl_projection="{f, s} > {v, z} / $VOWEL _ $VOWEL",
            target_symbols=("f", "s"),
            target_predicate={"syllabic": "-"},
            feature_delta={"voice": "+"},
            explicit_mapping={"f": "v", "s": "z"},
            syllable_position="intervocalic",
        ),
    )
    truth = _build_minimal_truth_bundle(rules=rules, proto_forms_map=proto_forms)

    # Submit all 4 commuting rules in COMPLETELY REVERSED order!
    reversed_inf = (
        InferredBranchRule(rule_id="i4", parent_id="N00", child_id="tL01", step_order=0, dsl="{f, s} > {v, z} / $VOWEL _ $VOWEL"),
        InferredBranchRule(rule_id="i3", parent_id="N00", child_id="tL01", step_order=1, dsl="r > l"),
        InferredBranchRule(rule_id="i2", parent_id="N00", child_id="tL01", step_order=2, dsl="a > e / _ #"),
        InferredBranchRule(rule_id="i1", parent_id="N00", child_id="tL01", step_order=3, dsl="p > b / $VOWEL _ $VOWEL"),
    )
    ev = evaluate_branch_rules_axis(
        truth=truth,
        inferred_rules=reversed_inf,
        branch_to_true_path={("N00", "tL01"): ("N00->tL01",)},
        inferred_node_proto_forms={"N00": proto_forms},
        matched_node_map={"N00": "N00", "tL01": "tL01"},
    )
    assert ev.rule_extension_overall.true_positives == 4
    assert ev.interacting_pair_count == 0
    assert ev.matched_interacting_pair_count == 0
    assert ev.relative_order_precedence_accuracy is None


def test_item_b_intermediate_stage_feeding_detected_and_bled_pair_excluded() -> None:
    """stage_forms_before_rule[a] detects intermediate feeding (j>Ø -> a a>aː -> aː>a ə) and excludes bled pairs."""
    # Case 1: Intermediate feeding created by rule 0 (j > Ø / V_V produces 'a a' for rule 1 'a a > aː',
    #         which feeds rule 2 'aː > a ə'). On base_forms alone, 'a a' does not exist so (1, 2) commutes!
    #         Include rule_extensions sidecar so has_missing_ext=False also exercises interact_forms tracking.
    proto_feed = {"C1": ("p", "a", "j", "a"), "C2": ("m", "o", "l", "u")}
    feed_rules = (
        SynthPhyloBranchRule(
            rule_id="F0",
            branch_id="N00->tL01",
            step_order=0,
            time_from_root_ky=1.0,
            operation="delete",
            rule_family="lenition_deletion",
            dsl_projection="j > Ø / $VOWEL _ $VOWEL",
            target_symbols=("j",),
            syllable_position="intervocalic",
            affected_form_count=1,
        ),
        SynthPhyloBranchRule(
            rule_id="F1",
            branch_id="N00->tL01",
            step_order=1,
            time_from_root_ky=2.0,
            operation="coalesce",
            rule_family="coalescence",
            dsl_projection="a a > aː",
            target_symbols=("a",),
            affected_form_count=1,
        ),
        SynthPhyloBranchRule(
            rule_id="F2",
            branch_id="N00->tL01",
            step_order=2,
            time_from_root_ky=3.0,
            operation="split",
            rule_family="diphthongization",
            dsl_projection="aː > a ə",
            target_symbols=("aː",),
            split_outputs=("a", "ə"),
            affected_form_count=1,
        ),
    )
    feed_exts = (
        SynthPhyloRuleExtensionRecord(
            branch_id="N00->tL01",
            rule_id="F0",
            step_order=0,
            operation="delete",
            affected_concept_ids=("C1",),
            extension_triples=(("C1", "j", "Ø"),),
        ),
        SynthPhyloRuleExtensionRecord(
            branch_id="N00->tL01",
            rule_id="F1",
            step_order=1,
            operation="coalesce",
            affected_concept_ids=("C1",),
            extension_triples=(("C1", "a a", "aː"),),
        ),
        SynthPhyloRuleExtensionRecord(
            branch_id="N00->tL01",
            rule_id="F2",
            step_order=2,
            operation="split",
            affected_concept_ids=("C1",),
            extension_triples=(("C1", "aː", "a ə"),),
        ),
    )
    truth_feed = _build_minimal_truth_bundle(
        rules=feed_rules, proto_forms_map=proto_feed, rule_extensions=feed_exts
    )
    # Match ONLY F1 and F2 (omitting F0) in concordant vs reversed order -> proves (F1, F2) itself interacts!
    inf_f1 = InferredBranchRule(
        rule_id="iF1",
        parent_id="N00",
        child_id="tL01",
        step_order=0,
        operation="coalesce",
        dsl="a a > aː",
        affected_form_changes=(RuleFormChange(concept_id="C1", source_segment="a a", target_segment="aː"),),
    )
    inf_f2 = InferredBranchRule(
        rule_id="iF2",
        parent_id="N00",
        child_id="tL01",
        step_order=1,
        operation="split",
        dsl="aː > a ə",
        affected_form_changes=(RuleFormChange(concept_id="C1", source_segment="aː", target_segment="a ə"),),
    )
    ev_conc = evaluate_branch_rules_axis(
        truth=truth_feed,
        inferred_rules=(inf_f1, inf_f2),
        branch_to_true_path={("N00", "tL01"): ("N00->tL01",)},
        inferred_node_proto_forms={"N00": proto_feed},
        matched_node_map={"N00": "N00", "tL01": "tL01"},
    )
    assert ev_conc.matched_interacting_pair_count == 1
    assert ev_conc.relative_order_precedence_accuracy == pytest.approx(1.0)

    ev_rev = evaluate_branch_rules_axis(
        truth=truth_feed,
        inferred_rules=(
            inf_f2.model_copy(update={"step_order": 0}),
            inf_f1.model_copy(update={"step_order": 1}),
        ),
        branch_to_true_path={("N00", "tL01"): ("N00->tL01",)},
        inferred_node_proto_forms={"N00": proto_feed},
        matched_node_map={"N00": "N00", "tL01": "tL01"},
    )
    assert ev_rev.matched_interacting_pair_count == 1
    assert ev_rev.relative_order_precedence_accuracy == pytest.approx(0.0)

    # Case 2: Earlier rule bleeds potential feeding pair:
    #         [0] k > g / V_V removes EVERY intervocalic k before [1] k > h runs,
    #         so [1] k > h and [2] h > Ø / V_V genuinely commute at stage 1!
    proto_bled = {
        "C1": ("a", "k", "a"),
        "C2": ("k", "a", "t", "a"),
        "C3": ("a", "h", "a"),
    }
    bled_rules = (
        SynthPhyloBranchRule(
            rule_id="B0",
            branch_id="N00->tL01",
            step_order=0,
            time_from_root_ky=1.0,
            rule_family="voicing",
            dsl_projection="k > g / $VOWEL _ $VOWEL",
            target_symbols=("k",),
            explicit_mapping={"k": "g"},
            syllable_position="intervocalic",
        ),
        SynthPhyloBranchRule(
            rule_id="B1",
            branch_id="N00->tL01",
            step_order=1,
            time_from_root_ky=2.0,
            rule_family="debuccalization",
            dsl_projection="k > h",
            target_symbols=("k",),
            explicit_mapping={"k": "h"},
        ),
        SynthPhyloBranchRule(
            rule_id="B2",
            branch_id="N00->tL01",
            step_order=2,
            time_from_root_ky=3.0,
            operation="delete",
            rule_family="lenition_deletion",
            dsl_projection="h > Ø / $VOWEL _ $VOWEL",
            target_symbols=("h",),
            syllable_position="intervocalic",
        ),
    )
    truth_bled = _build_minimal_truth_bundle(rules=bled_rules, proto_forms_map=proto_bled)
    # Match ONLY B1 and B2 in reversed order -> must NOT be treated as an interacting pair!
    ev_bled = evaluate_branch_rules_axis(
        truth=truth_bled,
        inferred_rules=(
            InferredBranchRule(
                rule_id="iB2",
                parent_id="N00",
                child_id="tL01",
                step_order=0,
                operation="delete",
                dsl="h > Ø / $VOWEL _ $VOWEL",
                affected_form_changes=(RuleFormChange(concept_id="C3", source_segment="h", target_segment="Ø"),),
            ),
            InferredBranchRule(
                rule_id="iB1",
                parent_id="N00",
                child_id="tL01",
                step_order=1,
                dsl="k > h",
                affected_form_changes=(RuleFormChange(concept_id="C2", source_segment="k", target_segment="h"),),
            ),
        ),
        branch_to_true_path={("N00", "tL01"): ("N00->tL01",)},
        inferred_node_proto_forms={"N00": proto_bled},
        matched_node_map={"N00": "N00", "tL01": "tL01"},
    )
    # Only (B0, B1) interacts on truth; (B1, B2) is excluded because B0 bled intervocalic k!
    assert ev_bled.interacting_pair_count == 1
    assert ev_bled.matched_interacting_pair_count == 0
    assert ev_bled.relative_order_precedence_accuracy is None


def test_item_b_unparseable_non_dsl_and_empty_lexicon_fallbacks() -> None:
    """Unparseable non-DSL rules and empty-lexicon fixtures fall back safely to alphabet_interaction & shared concepts."""
    truth = _build_minimal_truth_bundle(rules=(), proto_forms_map={"C1": ("p", "a", "t", "a")})
    catalog = _build_class_catalog(truth)
    fsegs = frozenset({"p", "b", "a", "t"})

    r_unparseable = SynthPhyloBranchRule(
        rule_id="U1",
        branch_id="N00->tL01",
        step_order=0,
        time_from_root_ky=1.0,
        rule_family="prosodic_abstract",
        dsl_projection="NON_DSL_PROSODIC_ANNOTATION",
        target_symbols=("p",),
        explicit_mapping={"p": "b"},
    )
    r_valid = SynthPhyloBranchRule(
        rule_id="V1",
        branch_id="N00->tL01",
        step_order=1,
        time_from_root_ky=2.0,
        rule_family="devoicing",
        dsl_projection="b > p",
        target_symbols=("b",),
        explicit_mapping={"b": "p"},
    )
    al_u = _extract_true_rule_alphabets(r_unparseable, catalog, fsegs)
    al_v = _extract_true_rule_alphabets(r_valid, catalog, fsegs)

    # Unparseable rule falls back to alphabet_interaction & concepts_a & concepts_b
    assert _rules_empirically_interact(
        r_unparseable, r_valid, al_u, al_v, frozenset({"C1"}), frozenset({"C1"}), {"C1": ("p", "a")}, catalog
    ) is True
    assert _rules_empirically_interact(
        r_unparseable, r_valid, al_u, al_v, frozenset({"C1"}), frozenset({"C2"}), {"C1": ("p", "a")}, catalog
    ) is False

    # Empty parent_forms synthetic fixture fallback
    r_valid2 = SynthPhyloBranchRule(
        rule_id="V2",
        branch_id="N00->tL01",
        step_order=0,
        time_from_root_ky=0.5,
        rule_family="voicing",
        dsl_projection="p > b",
        target_symbols=("p",),
        explicit_mapping={"p": "b"},
    )
    al_v2 = _extract_true_rule_alphabets(r_valid2, catalog, fsegs)
    assert _rules_empirically_interact(
        r_valid2, r_valid, al_v2, al_v, frozenset({"C1"}), frozenset({"C1"}), {}, catalog
    ) is True
    assert _rules_empirically_interact(
        r_valid2, r_valid, al_v2, al_v, frozenset({"C1"}), frozenset({"C2"}), {}, catalog
    ) is False


# =============================================================================
# Item C — Subclade loan scanner direction guards & reason-string guard
# =============================================================================


def _build_proto_longv_subclade_workspace(
    *,
    commit_protos: bool = True,
    corrupt_proto_longv_on_c_loan: bool = False,
    intermediate_ned_on_c_loan: bool = False,
) -> FamilyWorkspace:
    """Build a 10-language workspace mirroring run6's Proto_LongV -> (Proto_L03_L10, Proto_L06_L07)."""
    taxa = ("L01", "L02", "L03", "L04", "L05", "L06", "L07", "L08", "L09", "L10")
    newick = (
        "((L01,L02)Proto_L01_L02,(L04,L08)Proto_L04_L08,L05,L09,"
        "((L03,L10)Proto_L03_L10,(L06,L07)Proto_L06_L07)Proto_LongV)Root;"
    )
    base_cognates = {
        f"C_BASE{i}": {t: stem for t in taxa}
        for i, stem in enumerate(
            (
                ("p", "a", "t", "a"),
                ("k", "a", "n", "a"),
                ("m", "o", "l", "u"),
                ("s", "e", "r", "i"),
                ("r", "o", "m", "a"),
                ("l", "u", "n", "a"),
            ),
            start=1,
        )
    }
    concept_forms = {
        **base_cognates,
        # Classic run6 CONCEPT_043: Proto_L03_L10 borrowed 'sisulu' from L09;
        # Proto_L06_L07 inherited native 'ladʒiː' (matching 3 independent outgroup clades: Proto_L01_L02, Proto_L04_L08, L05).
        "C_LOAN": {
            "L01": ("l", "a", "dʒ", "i"),
            "L02": ("l", "a", "dʒ", "i"),
            "L03": ("s", "i", "s", "u", "l", "u"),
            "L04": ("l", "a", "dʒ", "i"),
            "L05": ("l", "a", "dʒ", "i"),
            "L06": ("l", "a", "dʒ", "iː"),
            "L07": ("l", "a", "dʒ", "iː"),
            "L08": ("l", "a", "dʒ", "i"),
            "L09": ("s", "i", "s", "u", "l", "u"),
            "L10": ("s", "i", "s", "u", "l", "u"),
        },
        # Run6 CONCEPT_022 partial-sister retention: L06, L07, AND sister L03 all share native 'kutu';
        # only L10 has 'pasa' shared with outgroup L05!
        "C_PARTIAL_SIS": {
            "L01": ("k", "u", "t", "u"),
            "L02": ("k", "u", "t", "u"),
            "L03": ("k", "u", "t", "uː"),
            "L04": ("k", "u", "t", "u"),
            "L05": ("p", "a", "s", "a"),
            "L06": ("k", "u", "t", "uː"),
            "L07": ("k", "u", "t", "uː"),
            "L08": ("k", "u", "t", "u"),
            "L09": ("k", "u", "t", "u"),
            "L10": ("p", "a", "s", "a"),
        },
        # Run6 CONCEPT_008 superclade-wide native lexical replacement in ALL 4 leaves of Proto_LongV ('iʒiː'),
        # with ZERO external donor outside Proto_LongV!
        "C_SUPERCLADE_REPL": {
            "L01": ("s", "i", "n", "u"),
            "L02": ("s", "i", "n", "u"),
            "L03": ("i", "ʒ", "iː"),
            "L04": ("s", "i", "n", "u"),
            "L05": ("s", "i", "n", "u"),
            "L06": ("i", "ʒ", "iː"),
            "L07": ("i", "ʒ", "iː"),
            "L08": ("s", "i", "n", "u"),
            "L09": ("s", "i", "n", "u"),
            "L10": ("i", "ʒ", "iː"),
        },
        # Coordinator edge case: 1 independent 2-leaf outgroup donor clade (Proto_L04_L08: L04, L08 = 2 leaves, 1 clade)
        # vs 1 independent 1-leaf native outgroup (L05 = 1 leaf, 1 clade); others innovated distinctly.
        # Guard 2 MUST NOT break a 1-clade vs 1-clade tie by raw leaf count (2 > 1)!
        "C_ONE_VS_ONE_CLADE_TIE": {
            "L01": ("b", "e", "g", "o"),
            "L02": ("n", "i", "k", "u"),
            "L03": ("m", "a", "m", "a", "l", "u"),
            "L04": ("m", "a", "m", "a", "l", "u"),
            "L05": ("n", "a", "g", "a"),
            "L06": ("n", "a", "g", "aː"),
            "L07": ("n", "a", "g", "aː"),
            "L08": ("m", "a", "m", "a", "l", "u"),
            "L09": ("t", "o", "p", "i"),
            "L10": ("m", "a", "m", "a", "l", "u"),
        },
    }
    ws = _make_workspace("item_c_subclade", taxa, concept_forms, newick=newick)

    # Regular final vowel lengthening on Root -> Proto_LongV so Proto_L06_L07 derives with NED=0.00!
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Final vowel lengthening on Root->Proto_LongV.",
            parent_id="Root",
            child_id="Proto_LongV",
            action="batch_set",
            rules=(
                OrderedSoundRuleSpec(
                    rationale="Final vowel lengthening.",
                    rule_id="LV1",
                    dsl="{a, i, u} > {aː, iː, uː} / _ #",
                ),
            ),
        ),
        ws,
        "edit-longv",
    )

    # Install exact bootstrap cognate clusters for each test concept
    def _set_clusters(snap, alloc):
        next_cgs = {
            cid: cg
            for cid, cg in snap.cognate_clusters.items()
            if cg.concept_id
            not in {"C_LOAN", "C_PARTIAL_SIS", "C_SUPERCLADE_REPL", "C_ONE_VS_ONE_CLADE_TIE"}
        }
        cluster_specs = (
            ("C_LOAN", ("F_L03_C_LOAN_01", "F_L10_C_LOAN_01", "F_L09_C_LOAN_01")),
            ("C_LOAN", ("F_L01_C_LOAN_01", "F_L02_C_LOAN_01", "F_L04_C_LOAN_01", "F_L05_C_LOAN_01", "F_L06_C_LOAN_01", "F_L07_C_LOAN_01", "F_L08_C_LOAN_01")),
            ("C_PARTIAL_SIS", ("F_L01_C_PARTIAL_SIS_01", "F_L02_C_PARTIAL_SIS_01", "F_L03_C_PARTIAL_SIS_01", "F_L04_C_PARTIAL_SIS_01", "F_L06_C_PARTIAL_SIS_01", "F_L07_C_PARTIAL_SIS_01", "F_L08_C_PARTIAL_SIS_01", "F_L09_C_PARTIAL_SIS_01")),
            ("C_PARTIAL_SIS", ("F_L05_C_PARTIAL_SIS_01", "F_L10_C_PARTIAL_SIS_01")),
            ("C_SUPERCLADE_REPL", ("F_L03_C_SUPERCLADE_REPL_01", "F_L06_C_SUPERCLADE_REPL_01", "F_L07_C_SUPERCLADE_REPL_01", "F_L10_C_SUPERCLADE_REPL_01")),
            ("C_SUPERCLADE_REPL", ("F_L01_C_SUPERCLADE_REPL_01", "F_L02_C_SUPERCLADE_REPL_01", "F_L04_C_SUPERCLADE_REPL_01", "F_L05_C_SUPERCLADE_REPL_01", "F_L08_C_SUPERCLADE_REPL_01", "F_L09_C_SUPERCLADE_REPL_01")),
            ("C_ONE_VS_ONE_CLADE_TIE", ("F_L03_C_ONE_VS_ONE_CLADE_TIE_01", "F_L10_C_ONE_VS_ONE_CLADE_TIE_01", "F_L04_C_ONE_VS_ONE_CLADE_TIE_01", "F_L08_C_ONE_VS_ONE_CLADE_TIE_01")),
            ("C_ONE_VS_ONE_CLADE_TIE", ("F_L05_C_ONE_VS_ONE_CLADE_TIE_01", "F_L06_C_ONE_VS_ONE_CLADE_TIE_01", "F_L07_C_ONE_VS_ONE_CLADE_TIE_01")),
        )
        for cid, fids in cluster_specs:
            cg_id = alloc.next_cognate_cluster_id()
            next_cgs[cg_id] = CognateClusterState(
                cluster_id=cg_id,
                concept_id=cid,
                form_ids=fids,
                origin="bootstrap",
                rationale=f"Test cluster on {cid}.",
            )
        return {"cognate_clusters": next_cgs}

    ws.commit_mutation("set_item_c_clusters", "Install Item C test clusters.", _set_clusters)

    if commit_protos:
        base_root = {f"C_BASE{i}": concept_forms[f"C_BASE{i}"]["L01"] for i in range(1, 7)}
        # Intermediate NED (0.2258, strictly in [0.15, 0.30)) tests reason-string guard
        plv_c_loan = (
            ("s", "i", "s", "u", "l", "u")
            if corrupt_proto_longv_on_c_loan
            else (
                ("s", "i", "s", "u", "k")
                if intermediate_ned_on_c_loan
                else ("l", "a", "dʒ", "iː")
            )
        )
        root_c_loan = (
            ("s", "i", "s", "u", "k")
            if intermediate_ned_on_c_loan
            else ("l", "a", "dʒ", "i")
        )
        _commit_protos(
            ws,
            {
                "Root": {
                    **base_root,
                    "C_LOAN": root_c_loan,
                    "C_PARTIAL_SIS": ("k", "u", "t", "u"),
                    "C_SUPERCLADE_REPL": ("s", "i", "n", "u"),
                    "C_ONE_VS_ONE_CLADE_TIE": ("n", "a", "g", "a"),
                },
                "Proto_LongV": {
                    **base_root,
                    "C_LOAN": plv_c_loan,
                    "C_PARTIAL_SIS": ("k", "u", "t", "uː"),
                    "C_SUPERCLADE_REPL": ("i", "ʒ", "iː"),
                    "C_ONE_VS_ONE_CLADE_TIE": ("n", "a", "g", "aː"),
                },
            },
        )
    return ws


def test_item_c_native_sister_partial_sister_and_superclade_repl_never_falsely_accused() -> None:
    """Committed protos: Proto_L03_L10 detected; native Proto_L06_L07, partial-sister, and shared replacement protected."""
    ws = _build_proto_longv_subclade_workspace(commit_protos=True)
    scan = inspect_cognate_candidates(
        ws,
        concept_ids=("C_LOAN", "C_PARTIAL_SIS", "C_SUPERCLADE_REPL", "C_ONE_VS_ONE_CLADE_TIE"),
        include_cross_concept_shifts=False,
        limit=50,
    )
    clade_hits = {(o.concept_id, o.inferred_recipient_clade): o for o in scan.cluster_outliers if o.inferred_recipient_clade}

    # C_LOAN: Proto_L03_L10 detected with real failure NED >= 0.30; native sister Proto_L06_L07 NOT accused!
    assert ("C_LOAN", "Proto_L03_L10") in clade_hits
    assert ("C_LOAN", "Proto_L06_L07") not in clade_hits
    loan_hit = clade_hits[("C_LOAN", "Proto_L03_L10")]
    assert loan_hit.forward_feature_ned is not None and loan_hit.forward_feature_ned >= OUTLIER_FORWARD_NED_THRESHOLD
    assert "failed derivation from Proto_LongV" in loan_hit.reason

    # C_PARTIAL_SIS: native Proto_L06_L07 NOT accused!
    assert ("C_PARTIAL_SIS", "Proto_L06_L07") not in clade_hits

    # C_SUPERCLADE_REPL: neither Proto_L06_L07 nor Proto_L03_L10 falsely accused of borrowing from its own sister!
    assert ("C_SUPERCLADE_REPL", "Proto_L06_L07") not in clade_hits
    assert ("C_SUPERCLADE_REPL", "Proto_L03_L10") not in clade_hits

    # C_ONE_VS_ONE_CLADE_TIE: Proto_L03_L10 detected; native Proto_L06_L07 NOT accused!
    assert ("C_ONE_VS_ONE_CLADE_TIE", "Proto_L03_L10") in clade_hits
    assert ("C_ONE_VS_ONE_CLADE_TIE", "Proto_L06_L07") not in clade_hits


def test_item_c_pre_proto_guards_and_no_leaf_count_tiebreak() -> None:
    """Before any protos are committed: Guard 1 + Guard 2 protect native sisters without leaf-count tiebreaking."""
    ws = _build_proto_longv_subclade_workspace(commit_protos=False)
    scan = inspect_cognate_candidates(
        ws,
        concept_ids=("C_LOAN", "C_PARTIAL_SIS", "C_ONE_VS_ONE_CLADE_TIE"),
        include_cross_concept_shifts=False,
        limit=50,
    )
    clade_hits = {(o.concept_id, o.inferred_recipient_clade): o for o in scan.cluster_outliers if o.inferred_recipient_clade}

    # Guard 2 (3 independent outgroup clades > 1): Proto_L03_L10 flagged, native Proto_L06_L07 protected!
    assert ("C_LOAN", "Proto_L03_L10") in clade_hits
    assert ("C_LOAN", "Proto_L06_L07") not in clade_hits
    # No protos -> forward_feature_ned is None -> MUST NOT emit 'failed derivation'!
    assert "failed derivation" not in clade_hits[("C_LOAN", "Proto_L03_L10")].reason

    # Guard 1 (partial-sister retention): L03 retains native cluster -> Proto_L06_L07 protected even pre-proto!
    assert ("C_PARTIAL_SIS", "Proto_L06_L07") not in clade_hits

    # Coordinator surgical check: C_ONE_VS_ONE_CLADE_TIE has 1 independent donor clade (Proto_L04_L08, 2 leaves)
    # vs 1 independent native outgroup clade (L05, 1 leaf). Because Guard 2 compares independent clades strictly
    # (1 vs 1 tie, NOT raw leaf count 2 > 1), Proto_L03_L10 is NOT wrongly exempted before protos are committed!
    assert ("C_ONE_VS_ONE_CLADE_TIE", "Proto_L03_L10") in clade_hits


def test_item_c_corrupted_immediate_superclade_still_detected_and_reason_string_guarded() -> None:
    """Corrupted Proto_LongV falls back to failing Root; intermediate 0.15<=NED<0.30 omits 'failed derivation'."""
    # 1. Corrupted immediate superclade: Proto_LongV reconstructed as loan 'sisulu', Root retains native 'ladʒi'.
    ws_corrupt = _build_proto_longv_subclade_workspace(
        commit_protos=True, corrupt_proto_longv_on_c_loan=True
    )
    scan_c = inspect_cognate_candidates(
        ws_corrupt,
        concept_ids=("C_LOAN",),
        include_cross_concept_shifts=False,
        limit=50,
    )
    hits_c = {o.inferred_recipient_clade: o for o in scan_c.cluster_outliers if o.inferred_recipient_clade}
    assert "Proto_L03_L10" in hits_c
    assert "failed derivation from Root above Proto_L03_L10" in hits_c["Proto_L03_L10"].reason
    assert hits_c["Proto_L03_L10"].forward_feature_ned is not None
    assert hits_c["Proto_L03_L10"].forward_feature_ned >= OUTLIER_FORWARD_NED_THRESHOLD

    # 2. Intermediate NED (0.15 <= rep_fwd_ned < 0.30) flagged via c_replaced: MUST NOT say 'failed derivation'!
    ws_mid = _build_proto_longv_subclade_workspace(
        commit_protos=True, intermediate_ned_on_c_loan=True
    )
    scan_m = inspect_cognate_candidates(
        ws_mid,
        concept_ids=("C_LOAN",),
        include_cross_concept_shifts=False,
        limit=50,
    )
    hits_m = {o.inferred_recipient_clade: o for o in scan_m.cluster_outliers if o.inferred_recipient_clade}
    assert "Proto_L03_L10" in hits_m
    mid_hit = hits_m["Proto_L03_L10"]
    assert mid_hit.forward_feature_ned is not None
    assert 0.0 < mid_hit.forward_feature_ned < OUTLIER_FORWARD_NED_THRESHOLD
    assert "failed derivation" not in mid_hit.reason
