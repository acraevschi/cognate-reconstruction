"""Regression tests for v4 conservatism Bug 2 (fusional apocope vs. coda-erosion witness inversion)."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import pytest

from cognate_reconstruction.agent.tools.node_assembly_tools import (
    SurveyNodeDossierArgs,
    survey_node_dossier,
)
from cognate_reconstruction.phonology.conservatism import (
    _is_apocope_exposed_pair,
    _is_predictable_paragoge_peer,
    compute_child_conservatism_reports,
)
from cognate_reconstruction.traversal.checkpoint import FamilyCheckpoint
from cognate_reconstruction.workspace.state import FamilyWorkspace
from cognate_reconstruction.workspace.topology import revert_workspace

REPO_ROOT = Path(__file__).resolve().parents[2]
RUN1_V4_CP = (
    REPO_ROOT
    / "runs"
    / "bench_muse_diverse"
    / "run1_v4_helium_high_500k_div1_fusional_iso_10l"
    / "checkpoint.json"
)
SYNTH_DIV1_DIR = REPO_ROOT / "runs" / "bench_muse_diverse" / "SYNTH_DIV1_FUSIONAL_ISO_10L"
SYNTH_DIV1_PHY = (
    REPO_ROOT / "runs" / "bench_muse_diverse" / "SYNTH_DIV1_FUSIONAL_ISO_10L_phylogeny.json"
)


# ---------------------------------------------------------------------------
# (a) Paragoge open-syllable gate (>= 70% V-final) vs fusional -s/-a languages
# ---------------------------------------------------------------------------


def test_paragoge_gate_rejects_fusional_37pct_vfinal_and_keeps_open_syllable_paragoge() -> None:
    """Fusional -s/-a (~37% V-final) is never marked paragogic; >=70% uniform/echo paragoge stays True."""
    onsets = ("p", "t", "k", "m", "n", "l", "r", "s")
    vowels = ("a", "e", "i", "o", "u")
    medials = ("p", "t", "k", "b", "d", "g", "m", "n", "ŋ", "l", "r")

    # 37% V-final (all uniform -a) + 63% C-final (-s), modeling DIV1 L08 / SCALE4 L02.
    fusional_forms: list[tuple[str, ...]] = []
    for i in range(100):
        c1 = onsets[i % len(onsets)]
        v1 = vowels[i % len(vowels)]
        c2 = medials[i % len(medials)]
        if i < 37:
            fusional_forms.append((c1, v1, c2, "a"))
        else:
            fusional_forms.append((c1, v1, c2, "s"))
    assert _is_predictable_paragoge_peer(fusional_forms) is False

    # Boundary check: 69% uniform V-final -> False; 70% uniform V-final -> True.
    forms_69 = [
        (onsets[i % len(onsets)], vowels[i % len(vowels)], medials[i % len(medials)], "a" if i < 69 else "s")
        for i in range(100)
    ]
    forms_70 = [
        (onsets[i % len(onsets)], vowels[i % len(vowels)], medials[i % len(medials)], "a" if i < 70 else "s")
        for i in range(100)
    ]
    assert _is_predictable_paragoge_peer(forms_69) is False
    assert _is_predictable_paragoge_peer(forms_70) is True

    # Open-syllable uniform paragoge (100% V-final, uniform -ə) -> True.
    uniform_paragoge = [
        (onsets[i % len(onsets)], vowels[i % len(vowels)], medials[i % len(medials)], "ə")
        for i in range(20)
    ]
    assert _is_predictable_paragoge_peer(uniform_paragoge) is True

    # Open-syllable echo-vowel paragoge (85% V-final, 100% echo vowel matching V1) -> True.
    echo_paragoge: list[tuple[str, ...]] = []
    for i in range(20):
        c1 = onsets[i % len(onsets)]
        v1 = vowels[i % len(vowels)]
        c2 = medials[i % len(medials)]
        if i < 17:
            echo_paragoge.append((c1, v1, c2, v1))
        else:
            echo_paragoge.append((c1, v1, c2))
    assert _is_predictable_paragoge_peer(echo_paragoge) is True

    # Empty / blank forms safely return False.
    assert _is_predictable_paragoge_peer([]) is False
    assert _is_predictable_paragoge_peer([(), ()]) is False


# ---------------------------------------------------------------------------
# (b) Non-cognate rejection (ned_trim <= 0.25) & sister-apocope non-dilution
# ---------------------------------------------------------------------------


def test_apocope_pair_rejects_unrelated_lexical_replacement_and_accepts_true_cognate() -> None:
    """Tightened ned_trim <= 0.25 rejects non-cognate replacements like salaŋ/kogadena."""
    # Unrelated replacement pair that previously leaked through ned_trim <= 0.40 (ned_trim=0.378).
    assert _is_apocope_exposed_pair(
        ("s", "a", "l", "a", "ŋ"),
        ("k", "o", "g", "a", "d", "e", "n", "a"),
    ) is False

    # Genuine cognate apocope pairs (identical or mildly lenited stem consonant) pass cleanly.
    assert _is_apocope_exposed_pair(
        ("t", "e", "ŋ", "a", "m"),
        ("t", "e", "ŋ", "a", "m", "a"),
    ) is True
    assert _is_apocope_exposed_pair(
        ("k", "a", "l", "p", "i", "n"),
        ("k", "a", "l", "b", "i", "n", "a"),
    ) is True


def test_fusional_sister_apocope_non_dilution_and_coda_entropy_neutralization() -> None:
    """Two apocopating fusional sisters with lexical replacements cannot invert clean -s/-a witness."""
    onsets = ("p", "t", "k", "b", "d", "g", "m", "n", "s", "l")
    vowels = ("a", "e", "i", "o", "u")
    stem_c = ("p", "t", "k", "b", "d", "g", "m", "n", "ŋ", "l", "r", "f")

    # 80 concepts total:
    # - Concepts 0..49 (50 cognates shared across all 3 taxa):
    #     * 19 vowel-final (-a, 38%): Clean retains -a; Apoc_A & Apoc_B apocopate -a exposing
    #       12 distinct stem consonants (inflating raw coda_entropy_bits!).
    #     * 31 consonant-final (-s, 62%): all 3 taxa retain -s.
    # - Concepts 50..79 (30 non-cognate replacements in Clean vs shared innovative -s forms
    #   between Apoc_A and Apoc_B, simulating union-denominator dilution across apocopated sisters!).
    cforms: dict[str, dict[str, tuple[str, ...]]] = {
        "Clean_L": {},
        "Apoc_A": {},
        "Apoc_B": {},
    }
    for i in range(50):
        cid = f"C{i:03d}"
        c1 = onsets[i % len(onsets)]
        v1 = vowels[i % len(vowels)]
        c2 = stem_c[i % len(stem_c)]
        v2 = vowels[(i + 2) % len(vowels)]
        if i < 19:
            cforms["Clean_L"][cid] = (c1, v1, c2, v2, stem_c[(i + 3) % len(stem_c)], "a")
            cforms["Apoc_A"][cid] = (c1, v1, c2, v2, stem_c[(i + 3) % len(stem_c)])
            cforms["Apoc_B"][cid] = (c1, v1, c2, v2, stem_c[(i + 3) % len(stem_c)])
        else:
            cforms["Clean_L"][cid] = (c1, v1, c2, v2, "s")
            cforms["Apoc_A"][cid] = (c1, v1, c2, v2, "s")
            cforms["Apoc_B"][cid] = (c1, v1, c2, v2, "s")

    # 30 concepts where Clean_L has unrelated lexical replacements (same 38% -a / 62% -s profile,
    # genuinely non-cognate with edge_aware_dist > 0.25) while Apoc_A and Apoc_B share cognate -s
    # forms with each other (diluting union_slots to 80 while pairwise cognates with Clean_L stay 50).
    for i in range(50, 80):
        cid = f"C{i:03d}"
        c1 = onsets[(i + 1) % len(onsets)]
        v1 = vowels[(i + 1) % len(vowels)]
        c2 = stem_c[(i + 4) % len(stem_c)]
        clean_tail = "a" if i < 61 else "s"
        cforms["Clean_L"][cid] = ("q", "u", "χ", "o", "ɬ", "u", "w", clean_tail)
        cforms["Apoc_A"][cid] = (c1, v1, c2, "i", "s")
        cforms["Apoc_B"][cid] = (c1, v1, c2, "i", "s")

    reports = {
        r.taxon_id: r
        for r in compute_child_conservatism_reports(
            {t: list(m.values()) for t, m in cforms.items()},
            taxon_order=("Apoc_A", "Apoc_B", "Clean_L"),
            concept_forms_by_taxon=cforms,
        )
    }

    clean = reports["Clean_L"]
    apoc_a = reports["Apoc_A"]
    apoc_b = reports["Apoc_B"]

    # Clean_L is NOT falsely flagged with coda_erosion and is recommended_witness!
    assert clean.recommended_witness is True
    assert clean.erosion_flags == ()

    # Both apocopating sisters are flagged with vowel_apocope despite union/non-cognate dilution.
    assert "vowel_apocope" in apoc_a.erosion_flags
    assert "vowel_apocope" in apoc_b.erosion_flags
    assert apoc_a.final_apocope_exposure_rate >= 0.30
    assert apoc_b.final_apocope_exposure_rate >= 0.30

    # Raw coda_entropy_bits stays preserved on ChildConservatismReport (higher on apocopated taxa
    # because exposed stem consonants inflate raw surface entropy), while Clean_L still outscores both.
    assert apoc_a.coda_entropy_bits > clean.coda_entropy_bits + 1.0
    assert clean.conservatism_score > apoc_a.conservatism_score + 0.3
    assert clean.conservatism_score > apoc_b.conservatism_score + 0.3


# ---------------------------------------------------------------------------
# (c) Edge case: 90% real CVC + 5% vowel-final apocope must NOT fire vowel_apocope
# ---------------------------------------------------------------------------


def test_real_cvc_with_5pct_vowel_final_apocope_does_not_falsely_flag_vowel_apocope() -> None:
    """90% real CVC + 5% apocopated V-final (cond_apoc >= 0.40, n_apoc >= 5, rate=0.05 < 0.12) stays clean."""
    onsets = ("p", "t", "k", "b", "d", "g", "m", "n", "s", "l")
    vowels = ("a", "e", "i", "o", "u")
    codas = ("p", "t", "k", "m", "n", "ŋ", "l", "r", "s")

    cforms: dict[str, dict[str, tuple[str, ...]]] = {
        "KeepV": {},
        "MinorApoc": {},
    }
    # 100 cognate concepts:
    # - 94 genuine CVC forms retained identically in both taxa (high coda entropy).
    # - 6 vowel-final forms (CVCV) in KeepV, of which 5 apocopate in MinorApoc:
    #   n_apoc_slots = 5 (>= 5), n_pvf_cog = 6 (>= 6), final_cond_apoc = 5/6 = 0.833 (>= 0.40),
    #   BUT final_apocope_rate = 5/100 = 0.05 (< 0.12)!
    for i in range(100):
        cid = f"C{i:03d}"
        c1 = onsets[i % len(onsets)]
        v1 = vowels[i % len(vowels)]
        c2 = codas[i % len(codas)]
        v2 = vowels[(i + 1) % len(vowels)]
        if i < 94:
            form = (c1, v1, c2)
            cforms["KeepV"][cid] = form
            cforms["MinorApoc"][cid] = form
        elif i < 99:
            cforms["KeepV"][cid] = (c1, v1, c2, v2)
            cforms["MinorApoc"][cid] = (c1, v1, c2)
        else:
            form = (c1, v1, c2, v2)
            cforms["KeepV"][cid] = form
            cforms["MinorApoc"][cid] = form

    reports = {
        r.taxon_id: r
        for r in compute_child_conservatism_reports(
            {t: list(m.values()) for t, m in cforms.items()},
            taxon_order=("KeepV", "MinorApoc"),
            concept_forms_by_taxon=cforms,
        )
    }
    assert "vowel_apocope" not in reports["MinorApoc"].erosion_flags
    assert reports["MinorApoc"].final_apocope_exposure_rate == pytest.approx(0.05, abs=0.005)
    assert "coda_erosion" not in reports["KeepV"].erosion_flags


# ---------------------------------------------------------------------------
# (d) Genuine place neutralization (-p/-t/-k > -t, -m/-n/-ŋ > -n) keeps coda_erosion
# ---------------------------------------------------------------------------


def test_coda_place_neutralization_without_deletion_still_flags_coda_erosion() -> None:
    """Merging -p/-t/-k > -t and -m/-n/-ŋ > -n (pair_closs == 0) still triggers coda_erosion."""
    onsets = ("p", "t", "k", "b", "d", "g", "m", "n")
    vowels = ("a", "e", "i", "o", "u")
    proto_codas = ("p", "t", "k", "m", "n", "ŋ")
    neutralize = {"p": "t", "t": "t", "k": "t", "m": "n", "n": "n", "ŋ": "n"}

    cforms: dict[str, dict[str, tuple[str, ...]]] = {
        "Conservative": {},
        "Neutralizer": {},
    }
    for i in range(48):
        cid = f"C{i:03d}"
        c1 = onsets[i % len(onsets)]
        v1 = vowels[i % len(vowels)]
        coda = proto_codas[i % len(proto_codas)]
        cforms["Conservative"][cid] = (c1, v1, coda)
        cforms["Neutralizer"][cid] = (c1, v1, neutralize[coda])

    reports = {
        r.taxon_id: r
        for r in compute_child_conservatism_reports(
            {t: list(m.values()) for t, m in cforms.items()},
            taxon_order=("Conservative", "Neutralizer"),
            concept_forms_by_taxon=cforms,
        )
    }

    assert reports["Conservative"].recommended_witness is True
    assert reports["Conservative"].erosion_flags == ()
    assert "coda_erosion" in reports["Neutralizer"].erosion_flags
    assert reports["Neutralizer"].final_coda_loss_rate == 0.0
    assert reports["Conservative"].conservatism_score > reports["Neutralizer"].conservatism_score


# ---------------------------------------------------------------------------
# (e) Live checkpoint replay: run1_v4 rev=19 & SYNTH_DIV1 true N00
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not RUN1_V4_CP.exists(),
    reason=f"run1_v4 checkpoint not present on disk: {RUN1_V4_CP}",
)
def test_live_replay_run1_v4_rev19_root_recommends_clean_l08_and_flags_apocopated_clades() -> None:
    """Replaying run1_v4 at rev=19 recommends clean L08 and flags Proto_West & Proto_SouthEast."""
    cp = FamilyCheckpoint.model_validate_json(RUN1_V4_CP.read_text(encoding="utf-8"))
    ss = cp.workspace_session
    assert ss is not None
    ws = FamilyWorkspace.from_checkpoint_state(
        ss.wordlist_input,
        latest_snapshot=ss.latest_snapshot,
        delta_journal=ss.delta_journal,
        id_counters=ss.id_counters,
        stored_node_hypotheses=ss.stored_node_hypotheses,
        units_v3_id_maps=ss.units_v3_id_maps,
    )
    revert_workspace(ws, to_rev=19, rationale="replay rev=19 Root dossier")
    dossier = survey_node_dossier(SurveyNodeDossierArgs(node_id="Root"), ws, "replay-r19")
    by_tid = {r.taxon_id: r for r in dossier.conservatism_reports}

    assert set(by_tid) == {"Proto_West", "Proto_SouthEast", "L08"}
    assert by_tid["L08"].recommended_witness is True
    assert by_tid["L08"].erosion_flags == ()
    assert "vowel_apocope" in by_tid["Proto_West"].erosion_flags
    assert "vowel_apocope" in by_tid["Proto_SouthEast"].erosion_flags
    assert by_tid["Proto_West"].recommended_witness is False
    assert by_tid["Proto_SouthEast"].recommended_witness is False
    assert by_tid["L08"].conservatism_score > by_tid["Proto_West"].conservatism_score + 0.5
    assert by_tid["L08"].conservatism_score > by_tid["Proto_SouthEast"].conservatism_score + 0.8


@pytest.mark.skipif(
    not (SYNTH_DIV1_DIR.exists() and SYNTH_DIV1_PHY.exists()),
    reason=f"SYNTH_DIV1 benchmark not present on disk: {SYNTH_DIV1_DIR}",
)
def test_live_replay_synth_div1_true_n00_recommends_n01() -> None:
    """On true SYNTH_DIV1 Root N00 (N01, N04, L10), conservative N01 is recommended_witness."""
    pl = json.loads((SYNTH_DIV1_DIR / "truth" / "proto_lexicons.json").read_text(encoding="utf-8"))
    phy = json.loads(SYNTH_DIV1_PHY.read_text(encoding="utf-8"))
    by_node: dict[str, dict[str, tuple[str, ...]]] = defaultdict(dict)
    for row in pl["proto_forms"]:
        by_node[row["node_id"]][row["concept_id"]] = tuple(row["tokens"])
    inv_leaf = {v: k for k, v in pl.get("blind_leaf_id_map", {}).items()}
    with (SYNTH_DIV1_DIR / "solver_input" / "cldf" / "forms.csv").open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            tid = inv_leaf.get(row["Language_ID"], row["Language_ID"])
            by_node[tid].setdefault(row["Parameter_ID"], tuple(row["Segments"].split()))

    children = [e["child_id"] for e in phy["edges"] if e["parent_id"] == "N00"]
    assert set(children) == {"N01", "N04", "L10"}
    reports = {
        r.taxon_id: r
        for r in compute_child_conservatism_reports(
            {t: list(by_node[t].values()) for t in children},
            taxon_order=children,
            concept_forms_by_taxon={t: by_node[t] for t in children},
        )
    }

    assert reports["N01"].recommended_witness is True
    assert reports["N01"].erosion_flags == ()
    assert "vowel_apocope" in reports["N04"].erosion_flags
    assert "vowel_apocope" in reports["L10"].erosion_flags
    assert reports["N01"].conservatism_score > reports["N04"].conservatism_score + 0.5
    assert reports["N01"].conservatism_score > reports["L10"].conservatism_score + 0.5
