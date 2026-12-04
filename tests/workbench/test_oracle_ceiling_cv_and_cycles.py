"""Tests for greedy Tarjan-SCC cycle breaking and etymon-cluster-disjoint CV in tools/oracle_ceiling.py."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from cognate_reconstruction.schemas.historical import (
    HistoricalFormBinding,
    HistoricalFormRole,
)
from cognate_reconstruction.schemas.ingestion import WorkbenchPayload
from cognate_reconstruction.schemas.lexicon import LanguageLexicon, LexicalForm

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURE = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "polynesian_benchmark_segments.json"
)
POLYNESIAN_REAL = REPO_ROOT / "runs" / "benchmarks" / "polynesian.json"
BURMISH_REAL = REPO_ROOT / "runs" / "benchmarks" / "burmish.json"


def _oracle_module():
    tools = str(REPO_ROOT / "tools")
    if tools not in sys.path:
        sys.path.insert(0, tools)
    spec = importlib.util.spec_from_file_location(
        "oracle_ceiling", REPO_ROOT / "tools" / "oracle_ceiling.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def fixture_payload() -> WorkbenchPayload:
    return WorkbenchPayload.model_validate_json(
        FIXTURE.read_text(encoding="utf-8")
    )


def test_order_rules_and_order_sources_greedy_vs_drop_with_upstream_feeder(capsys) -> None:
    oc = _oracle_module()
    mapping = {"a": "b", "b": "a", "c": "a"}
    support = {"a": 10, "b": 2, "c": 5}

    # "drop" discards the cyclic SCC {"a", "b"} while preserving acyclic feeder "c".
    assert oc.order_rules(mapping) == [("c", "a")]
    captured = capsys.readouterr()
    assert "[cycle]" in captured.err
    assert "'a'" in captured.err and "'b'" in captured.err

    # "greedy" drops only min-support "b" (2 < 10), preserving "a > b" and feeder "c > a".
    greedy_rules = oc.order_rules(
        mapping, cycle_breaking="greedy", source_support=support
    )
    assert greedy_rules == [("a", "b"), ("c", "a")]
    assert capsys.readouterr().err == ""

    # Equal-support tie-break: (support_count, source) ascending -> drops "a" before "b".
    tie_rules = oc.order_rules(
        mapping,
        cycle_breaking="greedy",
        source_support={"a": 5, "b": 5, "c": 5},
    )
    assert tie_rules == [("b", "a"), ("c", "a")]


def test_order_sources_excludes_none_and_self_loops_and_handles_three_cycle() -> None:
    oc = _oracle_module()

    # Self-loops and None targets must not create spurious cycles.
    produced_dag = {"a": {"a", "b", None}, "b": {"c"}, "c": {None}}
    ordered, dropped = oc._order_sources_with_dropped(
        produced_dag, cycle_breaking="greedy"
    )
    assert ordered == ["c", "b", "a"]
    assert dropped == ()

    # 3-cycle a -> b -> d -> a with two feeders c -> a and e -> b; min-support d is dropped.
    produced_3cyc = {
        "a": {"b"},
        "b": {"d"},
        "d": {"a"},
        "c": {"a"},
        "e": {"b"},
    }
    ordered_3, dropped_3 = oc._order_sources_with_dropped(
        produced_3cyc,
        cycle_breaking="greedy",
        source_support={"a": 8, "b": 7, "d": 1, "c": 4, "e": 6},
    )
    assert dropped_3 == ("d",)
    assert set(ordered_3) == {"a", "b", "c", "e"}
    assert ordered_3.index("b") < ordered_3.index("a")
    assert ordered_3.index("a") < ordered_3.index("c")
    assert ordered_3.index("b") < ordered_3.index("e")


def test_contextual_greedy_reduces_fallbacks_to_zero_on_benchmarks(
    fixture_payload: WorkbenchPayload,
) -> None:
    oc = _oracle_module()
    cf_drop = oc.measure(fixture_payload, 5, oracle="context_free", cycle_breaking="drop")
    ctx_drop = oc.measure(fixture_payload, 5, oracle="contextual", cycle_breaking="drop")
    assert cf_drop.oracle_ceiling_version == "ceiling-v1"
    assert ctx_drop.oracle_ceiling_version == "ceiling-v1"
    assert ctx_drop.fallback_branches == 1

    cf_greedy = oc.measure(fixture_payload, 5, oracle="context_free", cycle_breaking="greedy")
    ctx_greedy = oc.measure(fixture_payload, 5, oracle="contextual", cycle_breaking="greedy")
    assert cf_greedy.oracle_ceiling_version == "ceiling-v2-greedy"
    assert ctx_greedy.oracle_ceiling_version == "ceiling-v2-greedy"
    assert ctx_greedy.cycle_breaking == "greedy"
    assert ctx_greedy.fallback_branches == 0
    assert ctx_greedy.top_exact >= cf_greedy.top_exact
    assert ctx_greedy.beam_exact >= cf_greedy.beam_exact

    if POLYNESIAN_REAL.exists():
        poly = WorkbenchPayload.model_validate_json(POLYNESIAN_REAL.read_text(encoding="utf-8"))
        poly_cf = oc.measure(poly, 5, oracle="context_free", cycle_breaking="greedy")
        poly_ctx = oc.measure(poly, 5, oracle="contextual", cycle_breaking="greedy")
        assert poly_ctx.fallback_branches == 0
        assert poly_ctx.top_exact >= poly_cf.top_exact
        assert poly_ctx.beam_exact >= poly_cf.beam_exact

    if BURMISH_REAL.exists():
        burm = WorkbenchPayload.model_validate_json(BURMISH_REAL.read_text(encoding="utf-8"))
        burm_cf = oc.measure(burm, 5, oracle="context_free", cycle_breaking="greedy")
        burm_ctx_drop = oc.measure(burm, 5, oracle="contextual", cycle_breaking="drop")
        burm_ctx_greedy = oc.measure(burm, 5, oracle="contextual", cycle_breaking="greedy")
        assert burm_ctx_drop.fallback_branches >= 1
        assert burm_ctx_greedy.fallback_branches == 0
        assert burm_ctx_greedy.top_exact >= burm_cf.top_exact
        assert burm_ctx_greedy.beam_exact >= burm_cf.beam_exact
        assert (
            burm_ctx_greedy.as_dict()["dropped_cycle_sources"]["total"]
            < burm_ctx_drop.as_dict()["dropped_cycle_sources"]["total"]
        )
        assert burm_ctx_greedy.rules_written > burm_ctx_drop.rules_written


def test_build_etymon_clusters_keeps_shared_cognate_concepts_together() -> None:
    oc = _oracle_module()

    # Synthetic check: concepts c1 and c2 share cog:shared across varieties; c3, c4 separate.
    synth = WorkbenchPayload(
        lexicons=(
            LanguageLexicon(
                variety_id="A",
                name="A",
                forms=(
                    LexicalForm(form_id="A:c1", variety_id="A", concept_id="c1", segments=("p", "a"), cognate_set_id="shared"),
                    LexicalForm(form_id="A:c2", variety_id="A", concept_id="c2", segments=("p", "a"), cognate_set_id="shared"),
                    LexicalForm(form_id="A:c3", variety_id="A", concept_id="c3", segments=("t", "a"), cognate_set_id="u3"),
                    LexicalForm(form_id="A:c4", variety_id="A", concept_id="c4", segments=("k", "a"), cognate_set_id="u4"),
                ),
            ),
            LanguageLexicon(
                variety_id="B",
                name="B",
                forms=(
                    LexicalForm(form_id="B:c1", variety_id="B", concept_id="c1", segments=("p", "a"), cognate_set_id="shared"),
                    LexicalForm(form_id="B:c2", variety_id="B", concept_id="c2", segments=("p", "a"), cognate_set_id="shared"),
                    LexicalForm(form_id="B:c3", variety_id="B", concept_id="c3", segments=("t", "a"), cognate_set_id="u3"),
                    LexicalForm(form_id="B:c4", variety_id="B", concept_id="c4", segments=("k", "a"), cognate_set_id="u4"),
                ),
            ),
        ),
        newick="(A,B)proto;",
    )
    clusters = oc.build_etymon_clusters(synth, ["c1", "c2", "c3", "c4"])
    assert clusters == (("c1", "c2"), ("c3",), ("c4",))
    folds = oc.assign_etymon_folds(clusters, cv_folds=3, seed="cv-v1")
    assert any({"c1", "c2"}.issubset(fold) for fold in folds)

    if BURMISH_REAL.exists():
        burm = WorkbenchPayload.model_validate_json(BURMISH_REAL.read_text(encoding="utf-8"))
        cids = sorted({
            form.concept_id
            for b in burm.historical_form_bindings
            if b.role.value == "target"
            for form in b.forms
        })
        burm_clusters = oc.build_etymon_clusters(burm, cids)
        assert len(burm_clusters) == 51
        expected_pairs = [{"1007", "938"}, {"1223", "1710"}, {"3549", "937"}]
        for pair in expected_pairs:
            assert any(pair == set(cluster) for cluster in burm_clusters)
        burm_folds = oc.assign_etymon_folds(burm_clusters, cv_folds=5, seed="cv-v1")
        for pair in expected_pairs:
            assert sum(1 for fold in burm_folds if pair.issubset(fold)) == 1


def test_measure_cv_validation_guards_and_determinism(
    fixture_payload: WorkbenchPayload,
) -> None:
    oc = _oracle_module()

    with pytest.raises(ValueError, match="branch oracles"):
        oc.measure_cv(fixture_payload, oracle="assembly", cv_folds=5)
    with pytest.raises(ValueError, match="cv_folds must be >= 2"):
        oc.measure_cv(fixture_payload, cv_folds=1)
    with pytest.raises(ValueError, match="cannot exceed"):
        oc.measure_cv(fixture_payload, cv_folds=100)

    cv_a = oc.measure_cv(fixture_payload, oracle="context_free", cv_folds=5)
    cv_b = oc.measure_cv(fixture_payload, oracle="context_free", cv_folds=5)
    assert cv_a == cv_b
    assert cv_a["evaluated_concepts"] == 46
    assert cv_a["cluster_count"] == 46
    assert cv_a["cv_folds"] == 5
    assert cv_a["cycle_breaking"] == "greedy"
    assert cv_a["oracle_ceiling_version"] == "ceiling-v2-greedy"
    assert len(cv_a["per_concept"]) == 46
    for entry in cv_a["per_concept"]:
        assert set(entry) == {
            "concept_id",
            "fold_index",
            "top_exact",
            "beam_exact",
            "top_ned",
            "beam_ned",
        }
        assert 0 <= entry["fold_index"] < 5


def test_measure_cv_rule_filters_on_polynesian_and_burmish(
    fixture_payload: WorkbenchPayload,
) -> None:
    oc = _oracle_module()

    targets: list[tuple[str, WorkbenchPayload, int, int]] = [
        ("fixture_poly", fixture_payload, 46, 46)
    ]
    if POLYNESIAN_REAL.exists():
        targets.append(
            (
                "polynesian",
                WorkbenchPayload.model_validate_json(POLYNESIAN_REAL.read_text(encoding="utf-8")),
                46,
                46,
            )
        )
    if BURMISH_REAL.exists():
        targets.append(
            (
                "burmish",
                WorkbenchPayload.model_validate_json(BURMISH_REAL.read_text(encoding="utf-8")),
                54,
                51,
            )
        )

    for name, payload, expected_concepts, expected_clusters in targets:
        for oracle in ("context_free", "contextual"):
            res_none = oc.measure_cv(
                payload,
                oracle=oracle,
                cv_folds=5,
                cycle_breaking="greedy",
                cv_rule_filter="none",
            )
            res_maj3 = oc.measure_cv(
                payload,
                oracle=oracle,
                cv_folds=5,
                cycle_breaking="greedy",
                cv_rule_filter="majority_min3",
            )
            res_ge2 = oc.measure_cv(
                payload,
                oracle=oracle,
                cv_folds=5,
                cycle_breaking="greedy",
                cv_rule_filter="ge2hit",
            )
            for res, filt in (
                (res_none, "none"),
                (res_maj3, "majority_min3"),
                (res_ge2, "ge2hit"),
            ):
                assert res["evaluated_concepts"] == expected_concepts, (name, oracle, filt)
                assert res["cluster_count"] == expected_clusters, (name, oracle, filt)
                assert res["cv_rule_filter"] == filt
                assert len(res["per_concept"]) == expected_concepts
            assert res_maj3["rules_written"] <= res_none["rules_written"]
            assert res_ge2["rules_written"] <= res_none["rules_written"]
            assert res_maj3["identity_fallback_count"] >= res_none["identity_fallback_count"]
            assert res_ge2["identity_fallback_count"] >= res_none["identity_fallback_count"]


def test_cli_cycle_breaking_and_cv_flags() -> None:
    script = str(REPO_ROOT / "tools" / "oracle_ceiling.py")

    greedy_proc = subprocess.run(
        [
            sys.executable,
            script,
            str(FIXTURE),
            "--oracle",
            "contextual",
            "--cycle-breaking",
            "greedy",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    greedy_json = json.loads(greedy_proc.stdout)
    assert greedy_json["cycle_breaking"] == "greedy"
    assert greedy_json["oracle_ceiling_version"] == "ceiling-v2-greedy"
    assert greedy_json["fallback_branches"] == 0

    cv_proc = subprocess.run(
        [
            sys.executable,
            script,
            str(FIXTURE),
            "--oracle",
            "contextual",
            "--cycle-breaking",
            "greedy",
            "--cv-folds",
            "5",
            "--cv-rule-filter",
            "majority_min3",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    cv_json = json.loads(cv_proc.stdout)
    assert cv_json["measurement"] == "oracle_ceiling_cv"
    assert cv_json["evaluated_concepts"] == 46
    assert cv_json["cv_folds"] == 5
    assert cv_json["cv_rule_filter"] == "majority_min3"

    bad_proc = subprocess.run(
        [
            sys.executable,
            script,
            str(FIXTURE),
            "--oracle",
            "assembly",
            "--cv-folds",
            "5",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_proc.returncode != 0
    assert "assembly" in bad_proc.stderr

    # [MED-10] CLI defaults to greedy under --cv-folds and drop under in-sample.
    cli_cv_default = subprocess.run(
        [sys.executable, script, str(FIXTURE), "--oracle", "contextual", "--cv-folds", "5", "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    cli_cv_json = json.loads(cli_cv_default.stdout)
    assert cli_cv_json["cycle_breaking"] == "greedy"
    assert cli_cv_json["oracle_ceiling_version"] == "ceiling-v2-greedy"

    cli_insample_default = subprocess.run(
        [sys.executable, script, str(FIXTURE), "--oracle", "contextual", "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    cli_insample_json = json.loads(cli_insample_default.stdout)
    assert cli_insample_json["cycle_breaking"] == "drop"
    assert cli_insample_json["oracle_ceiling_version"] == "ceiling-v1"

    # [LOW-7] Reject assembly + greedy and cv-folds + selection-overlap.
    bad_asm_greedy = subprocess.run(
        [sys.executable, script, str(FIXTURE), "--oracle", "assembly", "--cycle-breaking", "greedy"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_asm_greedy.returncode != 0
    assert "assembly" in bad_asm_greedy.stderr

    bad_overlap_cv = subprocess.run(
        [sys.executable, script, str(FIXTURE), "--cv-folds", "5", "--selection-overlap"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_overlap_cv.returncode != 0
    assert "selection-overlap" in bad_overlap_cv.stderr


def test_high7_plurality_reversion_preserves_pure_conditioned_rules(
    fixture_payload: WorkbenchPayload,
) -> None:
    oc = _oracle_module()

    occs = [
        *(oc.Occurrence("b", None, "a", True, False, etymon_id=f"e{i}") for i in range(4)),
        *(oc.Occurrence("f", None, "u", True, False, etymon_id=f"f{i}") for i in range(2)),
        *(oc.Occurrence("v", None, "i", True, False, etymon_id=f"v{i}") for i in range(2)),
    ]
    splits, default = oc.conditioned_rules("p", occs, cv_rule_filter="majority_min3")
    assert default == "p"
    assert splits == [("b", oc.Environment(word_initial=True, right="a"))]

    # On Polynesian fixture CV5, contextual + majority_min3 recovers conditioned rules above context_free.
    cf_maj3 = oc.measure_cv(
        fixture_payload, oracle="context_free", cv_folds=5, cycle_breaking="greedy", cv_rule_filter="majority_min3"
    )
    ctx_maj3 = oc.measure_cv(
        fixture_payload, oracle="contextual", cv_folds=5, cycle_breaking="greedy", cv_rule_filter="majority_min3"
    )
    assert ctx_maj3["rules_written"] > cf_maj3["rules_written"]


def test_med11_non_identity_cycle_support_etymon_target_and_separated_counts(
    fixture_payload: WorkbenchPayload,
) -> None:
    oc = _oracle_module()

    # Non-identity cycle support: t has 48 unchanged (t->t) + 2 shifted (t->k / _i),
    # while k has 10 genuine unconditioned shifts (k->t in _i, creating a true
    # attested feeding cycle with t->k / _i). Greedy must drop t, keeping k > t.
    forms = {
        **{f"u{i}": ("t", "a") for i in range(48)},
        "s0": ("t", "i"),
        "s1": ("t", "i"),
        **{f"y{i}": ("k", "i") for i in range(10)},
    }
    gold = {
        **{f"u{i}": ("t", "a") for i in range(48)},
        "s0": ("k", "i"),
        "s1": ("k", "i"),
        **{f"y{i}": ("t", "i") for i in range(10)},
    }
    rules = oc.build_contextual_rules("child", forms, gold, cycle_breaking="greedy")
    rendered = [
        f"{r.rule.target.tokens[0]}>{r.rule.replacement.tokens[0] if r.rule.replacement.tokens else 'Ø'}"
        for r in rules
    ]
    assert "k>t" in rendered
    assert all(not s.startswith("t>") for s in rendered)

    # Etymon-consistent context_free selection under reduplication:
    # e1, e2 have 1 token each p->b (2 etyma), e3 has 3 reduplicated tokens p->f (1 etymon).
    obs_redup = {
        "p": [
            oc.Occurrence("b", None, None, True, True, etymon_id="e1"),
            oc.Occurrence("b", None, None, True, True, etymon_id="e2"),
            oc.Occurrence("f", None, None, True, False, etymon_id="e3"),
            oc.Occurrence("f", None, None, False, False, etymon_id="e3"),
            oc.Occurrence("f", None, None, False, True, etymon_id="e3"),
        ]
    }
    etymon_map = oc._oracle_map_by_etymon(obs_redup)
    assert etymon_map["p"] == "b"

    # Cycle drops must NOT inflate identity_fallback_count under --cv-rule-filter none.
    cf_none = oc.measure_cv(
        fixture_payload, oracle="context_free", cv_folds=5, cycle_breaking="greedy", cv_rule_filter="none"
    )
    ctx_none = oc.measure_cv(
        fixture_payload, oracle="contextual", cv_folds=5, cycle_breaking="greedy", cv_rule_filter="none"
    )
    assert ctx_none["dropped_cycle_sources_total"] > 0
    assert ctx_none["identity_fallback_count"] <= cf_none["identity_fallback_count"]


def test_med12_non_root_gold_node_in_cv_and_allowed_shared_affix_units() -> None:
    oc = _oracle_module()

    # 3-leaf tree with target binding at non-root internal node `sub`; sibling `C` is outside `sub`.
    payload = WorkbenchPayload(
        lexicons=(
            LanguageLexicon(
                variety_id="A",
                name="A",
                forms=tuple(
                    LexicalForm(form_id=f"A:c{i}", variety_id="A", concept_id=f"c{i}", segments=("p", "a"))
                    for i in range(4)
                ),
            ),
            LanguageLexicon(
                variety_id="B",
                name="B",
                forms=tuple(
                    LexicalForm(form_id=f"B:c{i}", variety_id="B", concept_id=f"c{i}", segments=("b", "a"))
                    for i in range(4)
                ),
            ),
            LanguageLexicon(
                variety_id="C",
                name="C",
                forms=tuple(
                    LexicalForm(form_id=f"C:c{i}", variety_id="C", concept_id=f"c{i}", segments=("k", "u"))
                    for i in range(4)
                ),
            ),
        ),
        newick="((A,B)sub,C)root;",
        historical_form_bindings=(
            HistoricalFormBinding(
                node_id="sub",
                source_variety_id="proto_sub",
                role=HistoricalFormRole.TARGET,
                forms=tuple(
                    LexicalForm(form_id=f"sub:c{i}", variety_id="sub", concept_id=f"c{i}", segments=("p", "a"))
                    for i in range(4)
                ),
            ),
        ),
    )
    cv_sub = oc.measure_cv(payload, oracle="context_free", gold_node_id="sub", cv_folds=2)
    assert cv_sub["gold_node_id"] == "sub"
    assert cv_sub["root_node_id"] == "root"
    assert cv_sub["evaluated_concepts"] == 4
    # Only 2 branches under `sub` per fold (A->sub, B->sub), NOT C->root or sub->root.
    assert cv_sub["branches"] == 4

    # allowed_shared_affix_units keeps concepts sharing only an affix separate.
    affix_payload = WorkbenchPayload(
        lexicons=(
            LanguageLexicon(
                variety_id="A",
                name="A",
                forms=(
                    LexicalForm(form_id="A:c1", variety_id="A", concept_id="c1", segments=("p", "a"), cognate_set_id="affix_x"),
                    LexicalForm(form_id="A:c2", variety_id="A", concept_id="c2", segments=("t", "a"), cognate_set_id="affix_x"),
                ),
            ),
            LanguageLexicon(
                variety_id="B",
                name="B",
                forms=(
                    LexicalForm(form_id="B:c1", variety_id="B", concept_id="c1", segments=("p", "a"), cognate_set_id="affix_x"),
                    LexicalForm(form_id="B:c2", variety_id="B", concept_id="c2", segments=("t", "a"), cognate_set_id="affix_x"),
                ),
            ),
        ),
        newick="(A,B)proto;",
    )
    assert oc.build_etymon_clusters(affix_payload, ["c1", "c2"]) == (("c1", "c2"),)
    assert oc.build_etymon_clusters(
        affix_payload, ["c1", "c2"], allowed_shared_affix_units=("affix_x",)
    ) == (("c1",), ("c2",))


def test_low7_measure_rejects_assembly_with_greedy(
    fixture_payload: WorkbenchPayload,
) -> None:
    oc = _oracle_module()
    with pytest.raises(ValueError, match="branch oracles"):
        oc.measure(fixture_payload, 5, oracle="assembly", cycle_breaking="greedy")


def test_r2_high3_unwritable_noop_split_does_not_leak_minority_default_and_tie_breaks_identity() -> None:
    oc = _oracle_module()

    # [R2-HIGH-3] 3/6 etyma n -> ŋ (mixed contexts), 2/6 etyma n -> n / i_ (no-op split),
    # 1/6 etymon n -> t. Skipping unwritable n > n / i_ prevents remaining=4 from leaking 3/4 > 0.5.
    occs = [
        oc.Occurrence("ŋ", "a", "a", False, False, etymon_id="e0"),
        oc.Occurrence("ŋ", "u", "u", False, False, etymon_id="e1"),
        oc.Occurrence("ŋ", "o", "o", False, False, etymon_id="e2"),
        oc.Occurrence("n", "i", "a", False, False, etymon_id="e3"),
        oc.Occurrence("n", "i", "u", False, False, etymon_id="e4"),
        oc.Occurrence("t", "e", "e", False, False, etymon_id="e5"),
    ]
    splits, default, default_filtered, _ = oc._conditioned_rules_with_stats(
        "n", occs, cv_rule_filter="ge2hit"
    )
    assert splits == []
    assert default == "n"
    assert default_filtered is True

    # [R2-LOW-2] Exact 3-vs-3 tie between shifted target and identity prefers identity ("n").
    tied_occs = [
        oc.Occurrence("ŋ", "a", "a", False, False, etymon_id="e0"),
        oc.Occurrence("ŋ", "u", "u", False, False, etymon_id="e1"),
        oc.Occurrence("ŋ", "o", "o", False, False, etymon_id="e2"),
        oc.Occurrence("n", "i", "a", False, False, etymon_id="e3"),
        oc.Occurrence("n", "i", "u", False, False, etymon_id="e4"),
        oc.Occurrence("n", "e", "e", False, False, etymon_id="e5"),
    ]
    assert oc._oracle_map_by_etymon({"n": tied_occs})["n"] == "n"
    _, tied_default = oc.conditioned_rules("n", tied_occs, cv_rule_filter="ge2hit")
    assert tied_default == "n"
