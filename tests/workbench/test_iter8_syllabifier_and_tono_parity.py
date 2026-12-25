"""Iteration-8 SynthPhylo syllabifier, grammar modifiers, weight-sensitive cascade & tonogenesis parity tests.

Covers:
1. Golden syllabification parity against SynthPhylo across ALL forms in
   ``SYNTH_V9_FAM_01..07`` (proto forms, leaf forms, and paradigm cells: 0 diffs!).
2. Exact ``SyllableGrammar`` port: ``FAM_05`` (``m ˈe l j e t - i``, ``kʷ ˈa m - w a``,
   ``e w m p ˈi n ʔ - s i``), ``FAM_07`` (``k ˈɒ k l a n`` with ``@coda[max_onset=1]`` and
   ``SYLLABLE_GRAMMAR > max_onset=1``), ``FAM_02`` (``n ˈuː d r i r u`` with ``@onset[max_onset=1]``),
   ``medial_glide_only=true``, ``allow_medial_glide=false``, and ``sonority_sequencing=false``.
3. ``node_syllable_grammars`` threading in ``evaluate_branch_rules_axis`` (giving full credit to
   blind solvers writing plain ``@coda``/``@onset`` on ``max_onset=1`` branches and excluding
   ``SYLLABLE_GRAMMAR > ...`` directives from segmental FP counts).
4. ``weight_sensitive`` 2-syllable quantity parity and ``apply_cascade`` weight-sensitive
   stress re-sync after coda deletion / apocope (``FAM_05 N01->L03``).
5. ``TONOGENESIS_CODA:`` parsing and execution parity (``@coda``, ``@coda[max_onset=1]``,
   ``_ #``, Chao contours ``⁵³`` and category ``H``, remaining-coda docking, zero tone
   duplication, boundary cleanup, and lossless ``FormAnalysis`` remap).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

import pytest

from cognate_reconstruction.evaluation.synthphylo_rules import (
    InferredBranchRule,
    _apply_dsl_rule_to_tokens,
    evaluate_branch_rules_axis,
    is_stress_bookkeeper_rule,
)
from cognate_reconstruction.ingestion.synthphylo import load_synthphylo_truth_bundle
from cognate_reconstruction.phonology.features import is_tone_token, strip_stress_marks
from cognate_reconstruction.phonology.prosody import (
    DEFAULT_SYLLABLE_GRAMMAR,
    SyllableGrammar,
    _is_licit_coda_cluster,
    _is_licit_onset_cluster,
    analyze_prosodic_word,
    sonority_rank,
)
from cognate_reconstruction.rules.forward_engine import (
    ForwardRuleEngine,
    is_syllable_grammar_dsl,
    is_syllable_grammar_rule,
)
from cognate_reconstruction.schemas.evidence import EvidencePiece, FormAnalysis
from cognate_reconstruction.schemas.forward import (
    ForwardRuleOperation,
    ParsedForwardRule,
    ProsodicTier,
)
from cognate_reconstruction.schemas.rules import ApplicationStatus


_AUDIT_ROOT = Path("/Users/acraev/Work/cognate-reconstruction/runs/synthphylo_v9_audit")
_SYNTHPHYLO_SRC_CANDIDATES = (
    Path("/Users/acraev/Work/conlang_cognate_generation/src"),
    Path(__file__).resolve().parents[3] / "conlang_cognate_generation" / "src",
)


def _import_synthphylo_syllable():
    """Import SynthPhylo's ``syllable`` & ``word_state`` modules when available."""
    try:
        from conlang_cognate_generation.phonology import syllable as sp_syl
        from conlang_cognate_generation.schemas import word_state as sp_ws

        return sp_syl, sp_ws
    except ImportError:
        for cand in _SYNTHPHYLO_SRC_CANDIDATES:
            if cand.is_dir() and str(cand) not in sys.path:
                sys.path.insert(0, str(cand))
                try:
                    from conlang_cognate_generation.phonology import syllable as sp_syl
                    from conlang_cognate_generation.schemas import word_state as sp_ws

                    return sp_syl, sp_ws
                except ImportError:
                    continue
    return None, None


# ---------------------------------------------------------------------------
# 1. Golden Syllabification Parity Against SynthPhylo Across FAM_01..07
# ---------------------------------------------------------------------------


def test_golden_syllabification_parity_across_synth_v9_fam_01_to_07() -> None:
    """Zero syllabification diffs vs SynthPhylo across all proto, leaf, and paradigm forms in FAM_01..07."""
    if not _AUDIT_ROOT.is_dir():
        pytest.skip(f"Audit directory not present: {_AUDIT_ROOT}")
    sp_syl, sp_ws = _import_synthphylo_syllable()
    if sp_syl is None or sp_ws is None:
        pytest.skip("conlang_cognate_generation package not importable in this environment")

    fam_dirs = sorted(_AUDIT_ROOT.glob("SYNTH_V9_FAM_*"))
    assert len(fam_dirs) >= 7, f"Expected SYNTH_V9_FAM_01..07 under {_AUDIT_ROOT}"

    total_checked = 0
    diffs: list[str] = []

    def _compare_one(
        label: str,
        nid: str,
        fid: str,
        cid: str,
        toks: list[str],
        gdict: dict[str, object],
    ) -> None:
        nonlocal total_checked
        sp_gram = sp_syl.SyllabificationGrammar(
            max_onset=int(gdict.get("max_onset", 2)),
            max_coda=int(gdict.get("max_coda", 2)),
            allow_medial_glide=bool(gdict.get("allow_medial_glide", True)),
            allow_initial_geminates=bool(gdict.get("allow_initial_geminates", False)),
        )
        cr_gram = SyllableGrammar.from_mapping(gdict)

        slots = []
        boundaries = []
        slot_to_tok_idx: dict[str, int] = {}
        for idx, tok in enumerate(toks):
            if tok in ("+", "-"):
                if slots:
                    boundaries.append(
                        sp_ws.BoundarySlot(
                            boundary_id=f"b{len(boundaries)}",
                            symbol=tok,
                            after_slot_index=len(slots) - 1,
                            left_morph_id="m0",
                            right_morph_id="m0",
                        )
                    )
            elif is_tone_token(tok):
                continue
            else:
                sid = f"s{len(slots)}"
                slots.append(
                    sp_ws.SegSlot(
                        slot_id=sid,
                        symbol=strip_stress_marks(tok),
                        morph_id="m0",
                    )
                )
                slot_to_tok_idx[sid] = idx
        if not slots:
            return

        wf = sp_ws.WordForm(
            form_id=fid,
            variety_id=nid,
            concept_id=cid,
            etymon_id="E0",
            slots=tuple(slots),
            morphs=(sp_ws.Morph(morph_id="m0", role=sp_ws.MorphRole.ROOT, etymon_id="E0"),),
            boundaries=tuple(boundaries),
        )
        wf = sp_syl.syllabify_word(wf, grammar=sp_gram, stress_system="none")
        sp_roles: dict[int, str] = {}
        for syl in wf.syllables:
            for sid in syl.onset_slot_ids:
                sp_roles[slot_to_tok_idx[sid]] = "onset"
            for sid in syl.medial_slot_ids:
                sp_roles[slot_to_tok_idx[sid]] = "medial"
            for sid in syl.nucleus_slot_ids:
                sp_roles[slot_to_tok_idx[sid]] = "nucleus"
            for sid in syl.coda_slot_ids:
                sp_roles[slot_to_tok_idx[sid]] = "coda"

        pw = analyze_prosodic_word(toks, syllable_grammar=cr_gram)
        cr_roles = {i: pw.slot_roles[i] for i in sp_roles}
        total_checked += 1
        if sp_roles != cr_roles and len(diffs) < 20:
            mism = [
                (i, toks[i], sp_roles[i], cr_roles[i])
                for i in sorted(sp_roles)
                if sp_roles[i] != cr_roles[i]
            ]
            diffs.append(f"{label} {nid} {cid} g={gdict} toks={toks} mism={mism}")

    for fam in fam_dirs:
        pl = json.loads((fam / "truth" / "proto_lexicons.json").read_text(encoding="utf-8"))
        grammars = pl.get("node_syllable_grammars", {})
        blind_map = pl.get("blind_leaf_id_map", {})
        rev_blind = {v: k for k, v in blind_map.items()}
        for pf in pl["proto_forms"]:
            _compare_one(
                f"{fam.name}:proto",
                pf["node_id"],
                pf["form_id"],
                pf["concept_id"],
                pf["tokens"],
                grammars.get(pf["node_id"], {}),
            )
        for kind, rel in (
            ("leaf", "solver_input/cldf/forms.csv"),
            ("paradigm", "solver_input/cldf/paradigms.csv"),
        ):
            csv_path = fam / rel
            if csv_path.is_file():
                with csv_path.open(encoding="utf-8") as fh:
                    for row in csv.DictReader(fh):
                        lid = rev_blind.get(row["Language_ID"], row["Language_ID"])
                        toks = [t for t in row["Segments"].split() if t]
                        if toks:
                            _compare_one(
                                f"{fam.name}:{kind}",
                                lid,
                                row["ID"],
                                row.get("Parameter_ID", "C"),
                                toks,
                                grammars.get(lid, {}),
                            )

    assert total_checked >= 8000
    assert diffs == [], f"Found syllabification diffs vs SynthPhylo:\n" + "\n".join(diffs)


# ---------------------------------------------------------------------------
# 2. FAM_05, FAM_07, FAM_02 Syllabifier & @onset[...]/@coda[...] Grammar Parity
# ---------------------------------------------------------------------------


def test_fam05_sonorant_glide_and_laryngeal_cluster_syllabification() -> None:
    """FAM_05 regressions: `lj`, `mw` are onset+medial; `n ʔ - s` puts `n ʔ` in coda, `s` in onset."""
    eng = ForwardRuleEngine()

    # 1. `m ˈe l j e t - i`: sonorant + glide `l j` is onset + medial (NOT coda `l` + onset `j`)!
    pw_meljet = analyze_prosodic_word(("m", "ˈe", "l", "j", "e", "t", "-", "i"))
    assert pw_meljet.slot_roles == (
        "onset", "nucleus", "onset", "medial", "nucleus", "onset", "boundary", "nucleus"
    )
    r_cl_l = eng.parse(
        "{a, e, i, o, u} l > \\1[+long] / _ @coda",
        operation=ForwardRuleOperation.COMPENSATORY_LENGTHENING,
        rule_id="CL_L",
    )
    assert eng.apply_rule(r_cl_l, ("m", "ˈe", "l", "j", "e", "t", "-", "i")).applied is False

    # 2. `kʷ ˈa m - w a`: transparent `-` with nasal + glide `m w` is onset + medial!
    pw_kamwa = analyze_prosodic_word(("kʷ", "ˈa", "m", "-", "w", "a"))
    assert pw_kamwa.slot_roles == ("onset", "nucleus", "onset", "boundary", "medial", "nucleus")
    r_m_coda = eng.parse("m > n / _ @coda", rule_id="M_CODA")
    assert eng.apply_rule(r_m_coda, ("kʷ", "ˈa", "m", "-", "w", "a")).applied is False

    # 3. `e w m p ˈi n ʔ - s i`: `w m` are coda, `p` onset; `n ʔ` are coda (NOT `ʔ s` onset!), `s` onset!
    pw_ewmpin = analyze_prosodic_word(("e", "w", "m", "p", "ˈi", "n", "ʔ", "-", "s", "i"))
    assert pw_ewmpin.slot_roles == (
        "nucleus", "coda", "coda", "onset", "nucleus", "coda", "coda", "boundary", "onset", "nucleus"
    )
    r_del_glottal = eng.parse("ʔ > Ø / _ @coda", operation=ForwardRuleOperation.DELETE, rule_id="DEL_GLOT")
    step_glot = eng.apply_rule(r_del_glottal, ("e", "w", "m", "p", "ˈi", "n", "ʔ", "-", "s", "i"))
    assert step_glot.applied is True
    assert step_glot.output_segments == ("e", "w", "m", "p", "ˈi", "n", "-", "s", "i")

    # 4. Intervocalic `r s t` splits `r s . t` (s-appendix is word-initial only, never intervocalic).
    pw_rst = analyze_prosodic_word(("p", "a", "r", "s", "t", "a"))
    assert pw_rst.slot_roles == ("onset", "nucleus", "coda", "coda", "onset", "nucleus")
    assert _is_licit_onset_cluster(("s", "t"), DEFAULT_SYLLABLE_GRAMMAR, allow_s_appendix=False) is False
    assert _is_licit_onset_cluster(("s", "t"), DEFAULT_SYLLABLE_GRAMMAR, allow_s_appendix=True) is True
    assert _is_licit_onset_cluster(("s", "t"), SyllableGrammar(allow_s_appendix=False), allow_s_appendix=True) is False
    assert _is_licit_coda_cluster(("r", "s"), DEFAULT_SYLLABLE_GRAMMAR) is True
    assert _is_licit_coda_cluster(("s", "r"), DEFAULT_SYLLABLE_GRAMMAR) is False
    assert sonority_rank("ç") == 2


def test_fam07_and_fam02_bracketed_grammar_modifiers_and_directive() -> None:
    """FAM_07 (`k ˈɒ k l a n`) & FAM_02 (`n ˈuː d r i r u`) with `@coda[max_onset=1]`, `@onset[max_onset=1]`, and `SYLLABLE_GRAMMAR > ...`."""
    eng = ForwardRuleEngine()

    # FAM_07 `k ˈɒ k l a n`: under default max_onset=2, `k l` is onset; under max_onset=1, `k` is coda!
    r_k_plain = eng.parse("k > Ø / _ @coda", operation=ForwardRuleOperation.DELETE, rule_id="DEL_K")
    r_k_mo1 = eng.parse(
        "k > Ø / _ @coda[max_onset=1]",
        operation=ForwardRuleOperation.DELETE,
        rule_id="DEL_K_MO1",
    )
    assert r_k_mo1.syllable_grammar_overrides == (("max_onset", 1),)
    # Pydantic JSON roundtrip preserves typed overrides
    roundtripped = ParsedForwardRule.model_validate_json(r_k_mo1.model_dump_json())
    assert roundtripped.syllable_grammar_overrides == (("max_onset", 1),)

    assert eng.apply_rule(r_k_plain, ("k", "ˈɒ", "k", "l", "a", "n")).applied is False
    step_mo1 = eng.apply_rule(r_k_mo1, ("k", "ˈɒ", "k", "l", "a", "n"))
    assert step_mo1.applied is True
    assert step_mo1.output_segments == ("k", "ˈɒ", "l", "a", "n")

    # Under max_onset=1 + allow_medial_glide=True, `k w` stays onset+medial (CGV)!
    assert eng.apply_rule(r_k_mo1, ("k", "ˈɒ", "k", "w", "a", "n")).applied is False
    # Disabling medial glide splits `k w` -> `k . w`, so `k` IS coda!
    r_k_noglide = eng.parse(
        "k > Ø / _ @coda[max_onset=1,allow_medial_glide=false]",
        operation=ForwardRuleOperation.DELETE,
        rule_id="DEL_K_NG",
    )
    step_ng = eng.apply_rule(r_k_noglide, ("k", "ˈɒ", "k", "w", "a", "n"))
    assert step_ng.applied is True
    assert step_ng.output_segments == ("k", "ˈɒ", "w", "a", "n")

    # `SYLLABLE_GRAMMAR > max_onset=1` switches active grammar mid-cascade!
    r_sg1 = eng.parse("SYLLABLE_GRAMMAR > max_onset=1, max_coda=1, allow_medial_glide=true", rule_id="SG1")
    r_sg2 = eng.parse("SYLLABLE_GRAMMAR > max_onset=2 max_coda=2 medial_glide=+", rule_id="SG2")
    assert is_syllable_grammar_dsl(r_sg1.dsl)
    assert is_syllable_grammar_rule(r_sg1)
    assert r_sg1.tier == ProsodicTier.SYLLABLE
    assert dict(r_sg1.syllable_grammar_overrides) == {
        "allow_medial_glide": True,
        "max_coda": 1,
        "max_onset": 1,
    }
    assert dict(r_sg2.syllable_grammar_overrides) == {
        "allow_medial_glide": True,
        "max_coda": 2,
        "max_onset": 2,
    }

    trace_fam07 = eng.apply_cascade((r_sg1, r_k_plain), ("k", "ˈɒ", "k", "l", "a", "n"), concept_id="C14")
    assert trace_fam07.predicted_segments == ("k", "ˈɒ", "l", "a", "n")

    # Mid-cascade grammar raise: rule 1 under max_onset=1 deletes `k` in `k l`, then SG2 restores max_onset=2 so `p l` is onset!
    r_p_plain = eng.parse("p > Ø / _ @coda", operation=ForwardRuleOperation.DELETE, rule_id="DEL_P")
    trace_switch = eng.apply_cascade(
        (r_sg1, r_k_plain, r_sg2, r_p_plain),
        ("k", "ˈɒ", "k", "l", "a", "p", "l", "a"),
        concept_id="C_SW",
    )
    assert trace_switch.predicted_segments == ("k", "ˈɒ", "l", "a", "p", "l", "a")

    # FAM_02 `n ˈuː d r i r u`: under max_onset=2 `d r` is onset, so `d` devoices;
    # under `@onset[max_onset=1]`, `d` is coda (`n uː d . r i . r u`) and resists onset devoicing!
    r_reg_plain = eng.parse(
        "REGISTROGENESIS_ONSET: {b, d, g} > {p, t, k} / _ @onset & REGISTER:=L",
        rule_id="REG_PLAIN",
    )
    r_reg_mo1 = eng.parse(
        "REGISTROGENESIS_ONSET: {b, d, g} > {p, t, k} / _ @onset[max_onset=1] & REGISTER:=L",
        rule_id="REG_MO1",
    )
    assert eng.apply_rule(r_reg_plain, ("n", "ˈuː", "d", "r", "i", "r", "u")).output_segments == (
        "n", "ˈuː", "t", "r", "i", "L", "r", "u"
    )
    assert eng.apply_rule(r_reg_mo1, ("n", "ˈuː", "d", "r", "i", "r", "u")).applied is False
    # Meanwhile `d j` IS onset+medial even under `@onset[max_onset=1]` (allow_medial_glide=True)!
    assert eng.apply_rule(r_reg_mo1, ("n", "ˈuː", "d", "j", "i")).output_segments == (
        "n", "ˈuː", "t", "j", "i", "L"
    )

    # `medial_glide_only=true`: `k r` splits as `k . r` while `k w` stays onset+medial.
    r_mgo = eng.parse("k > g / _ @onset[medial_glide_only=true]", rule_id="MGO_K")
    assert eng.apply_rule(r_mgo, ("p", "a", "k", "r", "a")).applied is False
    assert eng.apply_rule(r_mgo, ("p", "a", "k", "w", "a")).output_segments == ("p", "a", "g", "w", "a")

    # Invalid grammar modifiers raise clear ValueError.
    with pytest.raises(ValueError, match="Unsupported syllable grammar parameter"):
        eng.parse("k > Ø / _ @coda[bad_param=1]")
    with pytest.raises(ValueError, match="must be >= 0"):
        eng.parse("k > Ø / _ @coda[max_onset=-1]")
    with pytest.raises(ValueError, match="must be boolean"):
        eng.parse("k > Ø / _ @coda[allow_medial_glide=maybe]")
    with pytest.raises(ValueError, match="does not accept segmental environment"):
        eng.parse("SYLLABLE_GRAMMAR > max_onset=1 / V _ V")


# ---------------------------------------------------------------------------
# 3. `evaluate_branch_rules_axis` Threading `node_syllable_grammars`
# ---------------------------------------------------------------------------


def test_evaluate_branch_rules_axis_threads_node_syllable_grammars(tmp_path: Path) -> None:
    """Blind solver writing plain `k > Ø / _ @coda` on a `max_onset=1` branch gets full credit."""
    from tests.workbench.test_wordlist_input_and_synthphylo_eval import (
        _build_synthetic_blind_bundle_for_eval,
    )

    bundle_root = _build_synthetic_blind_bundle_for_eval(tmp_path / "SYNTH_MO1_EVAL")
    # Update truth/proto_lexicons.json with max_onset=1 grammar and a form `k ɒ k l a n`.
    pl_path = bundle_root / "truth" / "proto_lexicons.json"
    pl_data = json.loads(pl_path.read_text(encoding="utf-8"))
    pl_data["node_syllable_grammars"] = {
        "N_Root": {"max_onset": 1, "max_coda": 1, "allow_medial_glide": True, "allow_initial_geminates": False},
        "N_West": {"max_onset": 1, "max_coda": 1, "allow_medial_glide": True, "allow_initial_geminates": False},
    }
    pl_data["proto_forms"] = [
        {
            "form_id": "PF_N_Root_C1",
            "node_id": "N_Root",
            "concept_id": "C1",
            "cell_id": "citation",
            "tokens": ["k", "ɒ", "k", "l", "a", "n"],
            "morpheme_slices": [
                {
                    "morph_id": "m1",
                    "etymon_id": "E1",
                    "role": "root",
                    "start_index": 1,
                    "end_index": 6,
                    "tokens": ["k", "ɒ", "k", "l", "a", "n"],
                }
            ],
            "etymon_id": "E1",
            "gold_evidence_kind": "synthetic",
            "validity_by_view": [],
        }
    ]
    pl_path.write_text(json.dumps(pl_data, indent=2), encoding="utf-8")

    # Set ground-truth branch rule to coda k-deletion on N_Root->N_West.
    br_path = bundle_root / "truth" / "branch_rules.json"
    br_data = json.loads(br_path.read_text(encoding="utf-8"))
    br_data["rules"] = [
        {
            "rule_id": "R_K_CODA",
            "branch_id": "N_Root->N_West",
            "step_order": 0,
            "time_from_root_ky": 0.5,
            "rule_family": "coda_deletion",
            "operation": "delete",
            "dsl_projection": "k > Ø / _ @coda[max_onset=1]",
            "syllable_position": "coda",
            "target_symbols": ["k"],
            "affected_form_count": 1,
        }
    ]
    br_path.write_text(json.dumps(br_data, indent=2), encoding="utf-8")

    re_path = bundle_root / "truth" / "rule_extensions.json"
    if re_path.exists():
        re_path.unlink()

    truth = load_synthphylo_truth_bundle(bundle_root)
    assert truth.proto_lexicons.node_syllable_grammars["N_Root"]["allow_medial_glide"] is True

    # 1. Blind solver submits PLAIN `k > Ø / _ @coda` (no `[max_onset=1]`) -> full F1 = 1.0!
    blind_res = evaluate_branch_rules_axis(
        truth=truth,
        inferred_rules=(
            InferredBranchRule(
                rule_id="r1",
                parent_id="Root",
                child_id="Proto_West",
                step_order=0,
                operation="delete",
                dsl="k > Ø / _ @coda",
            ),
        ),
        branch_to_true_path={("Root", "Proto_West"): ("N_Root->N_West",)},
        inferred_node_proto_forms={},
        matched_node_map={"Root": "N_Root", "Proto_West": "N_West"},
        forward_leaf_predictions={},
    )
    assert blind_res.rule_extension_overall.true_positives == 1
    assert blind_res.rule_extension_overall.false_positives == 0
    assert blind_res.rule_extension_overall.f1 == pytest.approx(1.0)

    # 2. Solver explicitly adding `SYLLABLE_GRAMMAR > max_onset=1` is NOT penalized as a segmental FP!
    sg_rule = InferredBranchRule(
        rule_id="sg0",
        parent_id="Root",
        child_id="Proto_West",
        step_order=0,
        operation="substitute",
        tier="syllable",
        dsl="SYLLABLE_GRAMMAR > max_onset=1, allow_medial_glide=true",
    )
    assert is_stress_bookkeeper_rule(sg_rule)
    dir_res = evaluate_branch_rules_axis(
        truth=truth,
        inferred_rules=(
            sg_rule,
            InferredBranchRule(
                rule_id="r1",
                parent_id="Root",
                child_id="Proto_West",
                step_order=1,
                operation="delete",
                dsl="k > Ø / _ @coda",
            ),
        ),
        branch_to_true_path={("Root", "Proto_West"): ("N_Root->N_West",)},
        inferred_node_proto_forms={},
        matched_node_map={"Root": "N_Root", "Proto_West": "N_West"},
        forward_leaf_predictions={},
    )
    assert dir_res.rule_extension_overall.true_positives == 1
    assert dir_res.rule_extension_overall.false_positives == 0
    assert dir_res.rule_extension_overall.f1 == pytest.approx(1.0)

    # Direct `_apply_dsl_rule_to_tokens` respects optional `syllable_grammar` kwarg too!
    out_mo1, ch_mo1 = _apply_dsl_rule_to_tokens(
        ("k", "ˈɒ", "k", "l", "a", "n"),
        "k > Ø / _ @coda",
        "delete",
        {},
        syllable_grammar=SyllableGrammar(max_onset=1),
    )
    assert out_mo1 == ("k", "ˈɒ", "l", "a", "n")
    assert ch_mo1 == [("k", "Ø")]


# ---------------------------------------------------------------------------
# 4. Weight-Sensitive Stress (2-Syl Parity + Cascade Re-Sync on FAM_05 N01->L03)
# ---------------------------------------------------------------------------


def test_weight_sensitive_two_syllable_and_cascade_resync_fam05() -> None:
    """`STRESS > weight_sensitive` matches SynthPhylo on 2-syl words and re-syncs after coda loss in `apply_cascade`."""
    eng = ForwardRuleEngine()
    r_ws = eng.parse("STRESS > weight_sensitive", rule_id="ST_WS")
    r_apoc = eng.parse(
        "a > Ø / $VOWEL $CONSONANT _ @unstressed #",
        operation=ForwardRuleOperation.DELETE,
        rule_id="R0_APOC",
    )
    r_coda_del = eng.parse(
        "$CONSONANT > Ø / $VOWEL _ $OBSTRUENT",
        operation=ForwardRuleOperation.DELETE,
        rule_id="R2_CDEL",
    )
    r_len_st = eng.parse(
        "{a, i, u} > {aː, iː, uː} / _ @stressed",
        rule_id="R3_LEN",
    )

    # 2-syllable quantity-sensitive rule matching SynthPhylo _pick_stressed_index:
    # - Light + Heavy -> final (syl 1)
    assert eng.apply_rule(r_ws, ("k", "i", "p", "u", "n")).output_segments == ("k", "i", "p", "ˈu", "n")
    assert eng.apply_rule(r_ws, ("l", "i", "p", "l", "u", "-", "t")).output_segments == (
        "l", "i", "p", "l", "ˈu", "-", "t"
    )
    # - Heavy + Heavy -> initial (syl 0)
    assert eng.apply_rule(r_ws, ("l", "i", "k", "p", "l", "u", "m", "-", "t")).output_segments == (
        "l", "ˈi", "k", "p", "l", "u", "m", "-", "t"
    )
    # - Light + Light -> initial (syl 0)
    assert eng.apply_rule(r_ws, ("p", "a", "t", "a")).output_segments == ("p", "ˈa", "t", "a")

    # FAM_05 N01->L03 CONCEPT_011: `t u s k j i k - s i` (heavy penult `kjik` -> syl 1)
    # -> coda deletion yields `t u k j i - s i` (light penult `kji` -> stress shifts to antepenult `tu`!)
    # -> stressed lengthening lengthens `u -> uː` (`t ˈuː k j i - s i`)!
    t_c11 = eng.apply_cascade(
        (r_ws, r_coda_del, r_len_st),
        ("t", "u", "s", "k", "j", "i", "k", "-", "s", "i"),
        concept_id="CONCEPT_011",
    )
    assert t_c11.steps[0].output_segments == ("t", "u", "s", "k", "j", "ˈi", "k", "-", "s", "i")
    assert t_c11.steps[1].output_segments == ("t", "ˈu", "k", "j", "i", "-", "s", "i")
    assert t_c11.predicted_segments == ("t", "ˈuː", "k", "j", "i", "-", "s", "i")

    # FAM_05 N01->L03 CONCEPT_007: `l i k p l u m - t` (heavy+heavy -> syl 0 `ˈi`)
    # -> coda deletions yield `l i p l u - t` (light+heavy -> stress shifts to syl 1 `ˈu`!)
    # -> lengthens `u -> uː`!
    t_c07 = eng.apply_cascade(
        (r_ws, r_coda_del, r_len_st),
        ("l", "i", "k", "p", "l", "u", "m", "-", "t"),
        concept_id="CONCEPT_007",
    )
    assert t_c07.steps[1].output_segments == ("l", "i", "p", "l", "ˈu", "-", "t")
    assert t_c07.predicted_segments == ("l", "i", "p", "l", "ˈuː", "-", "t")

    # FAM_05 N01->L03 CONCEPT_010: `k i p u n - a` (`ki.pu.na`, light penult -> syl 0 `ˈi`)
    # -> apocope yields `k i p u n` (light+heavy -> stress shifts to syl 1 `ˈu`!)
    # -> lengthens `u -> uː`!
    t_c10 = eng.apply_cascade(
        (r_ws, r_apoc, r_len_st),
        ("k", "i", "p", "u", "n", "-", "a"),
        concept_id="CONCEPT_010",
    )
    assert t_c10.steps[1].output_segments == ("k", "i", "p", "ˈu", "n")
    assert t_c10.predicted_segments == ("k", "i", "p", "ˈuː", "n")

    # Active stress policy passed directly to apply_cascade on unmarked forms also works!
    t_kwarg = eng.apply_cascade(
        (r_coda_del, r_len_st),
        ("t", "u", "s", "k", "j", "i", "k", "-", "s", "i"),
        concept_id="CONCEPT_011_KW",
        active_stress_policy="weight_sensitive",
    )
    assert t_kwarg.predicted_segments == ("t", "ˈuː", "k", "j", "i", "-", "s", "i")

    # Opt-out (`resync_weight_sensitive_stress=False`) preserves original stressed syllable!
    t_no_resync = eng.apply_cascade(
        (r_ws, r_coda_del, r_len_st),
        ("t", "u", "s", "k", "j", "i", "k", "-", "s", "i"),
        concept_id="CONCEPT_011_NO",
        resync_weight_sensitive_stress=False,
    )
    assert t_no_resync.predicted_segments == ("t", "u", "k", "j", "ˈiː", "-", "s", "i")


# ---------------------------------------------------------------------------
# 5. `TONOGENESIS_CODA:` Parsing & Execution Parity with SynthPhylo
# ---------------------------------------------------------------------------


def test_tonogenesis_coda_parsing_and_execution_parity() -> None:
    """Verify `TONOGENESIS_CODA:` across `@coda`, `@coda[...]`, `_ #`, Chao `⁵³` & `H`, remaining codas, and `FormAnalysis`."""
    eng = ForwardRuleEngine()

    r_chao = eng.parse(
        "TONOGENESIS_CODA: {ʔ, h} > Ø / _ @coda & TONE:=⁵³",
        rule_id="TONO_CHAO",
    )
    assert r_chao.operation == ForwardRuleOperation.TONOGENESIS_CODA
    assert r_chao.coupled_tone_value == "⁵³"
    assert r_chao.environment_prosodic_anchor == "coda"

    r_high = eng.parse(
        "TONOGENESIS_CODA: {ʔ, h} > Ø / _ @coda & TONE:=H",
        rule_id="TONO_H",
    )
    assert r_high.operation == ForwardRuleOperation.TONOGENESIS_CODA
    assert r_high.coupled_tone_value == "H"

    # 1. FAM_02 CONCEPT_051 (`uː h k u k -> uː ⁵³ k u k`): medial coda `h` deletes & docks `⁵³` on syl 0!
    step_fam02 = eng.apply_rule(r_chao, ("uː", "h", "k", "u", "k"))
    assert step_fam02.applied is True
    assert step_fam02.output_segments == ("uː", "⁵³", "k", "u", "k")

    # 2. Word-final vs word-medial with `/ _ #`:
    r_final = eng.parse(
        "TONOGENESIS_CODA: {ʔ, h} > Ø / _ # & TONE:=⁵³",
        rule_id="TONO_FINAL",
    )
    assert eng.apply_rule(r_final, ("uː", "h", "k", "u", "k")).applied is False
    assert eng.apply_rule(r_final, ("p", "a", "ʔ")).output_segments == ("p", "a", "⁵³")

    # 3. Remaining coda before/after deleted laryngeal: tone docks at END of syllable after remaining coda!
    assert eng.apply_rule(r_high, ("p", "a", "r", "ʔ")).output_segments == ("p", "a", "r", "H")
    assert eng.apply_rule(r_high, ("p", "a", "ʔ", "t")).output_segments == ("p", "a", "t", "H")

    # 4. Existing syllable tone is replaced cleanly without duplicating tone tokens!
    assert eng.apply_rule(r_chao, ("p", "a", "h", "³³")).output_segments == ("p", "a", "⁵³")
    assert eng.apply_rule(r_chao, ("p", "a", "h", "⁵³")).output_segments == ("p", "a", "⁵³")
    assert eng.apply_rule(r_high, ("p", "a", "ʔ", "L")).output_segments == ("p", "a", "H")

    # 5. Multi-syllable with two laryngeal codas docks one tone per affected syllable!
    assert eng.apply_rule(r_chao, ("k", "a", "h", "t", "u", "ʔ")).output_segments == (
        "k", "a", "⁵³", "t", "u", "⁵³"
    )

    # 6. Transparent `-` affix boundaries:
    # - Emptied affix `p a - h` drops orphaned `-` and docks `⁵³` cleanly with lossless FormAnalysis remap.
    fa_aff = FormAnalysis(
        pieces=(
            EvidencePiece(unit_id="stem", cognate_set_id="stem", kind="cognate", segment_indices=(0, 1)),
            EvidencePiece(unit_id="bnd:-", kind="boundary", segment_indices=(2,)),
            EvidencePiece(unit_id="aff:h", cognate_set_id="aff", kind="cognate", segment_indices=(3,)),
        ),
        claim="source",
    )
    step_aff = eng.apply_rule(r_chao, ("p", "a", "-", "h"), analysis=fa_aff)
    assert step_aff.applied is True
    assert step_aff.output_segments == ("p", "a", "⁵³")
    assert step_aff.remapped_analysis is not None
    step_aff.remapped_analysis.validate_segments(len(step_aff.output_segments))
    assert step_aff.remapped_analysis.pieces[0].segment_indices == (0, 1, 2)

    # - Continuing affix `p a - h t a` keeps `-` after the docked tone on syl 0!
    assert eng.apply_rule(r_chao, ("p", "a", "-", "h", "t", "a")).output_segments == (
        "p", "a", "⁵³", "-", "t", "a"
    )

    # 7. Bracketed grammar override on `TONOGENESIS_CODA`:
    r_tono_ng = eng.parse(
        "TONOGENESIS_CODA: {ʔ, h} > Ø / _ @coda[max_onset=1,allow_medial_glide=false] & TONE:=⁵³",
        rule_id="TONO_MO1_NG",
    )
    # Under default allow_medial_glide=True, `h j` is onset+medial so `h` is NOT coda;
    # under allow_medial_glide=False, `h j` splits `h . j` so `h` IS coda and undergoes tonogenesis!
    assert eng.apply_rule(r_chao, ("k", "a", "h", "j", "a")).applied is False
    assert eng.apply_rule(r_tono_ng, ("k", "a", "h", "j", "a")).output_segments == (
        "k", "a", "⁵³", "j", "a"
    )

    # 8. Bare vowelless laryngeal token `("ʔ",)` is never deleted (remains safe non-empty form):
    step_bare = eng.apply_rule(r_chao, ("ʔ",))
    assert step_bare.applied is False
    assert step_bare.output_segments == ("ʔ",)
