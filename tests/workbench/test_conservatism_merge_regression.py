"""Regression tests for conservatism environment-profile merging and low-vowel conditioning."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from cognate_reconstruction.agent.tools.node_assembly_tools import (
    SurveyNodeDossierArgs,
    survey_node_dossier,
)
from cognate_reconstruction.ingestion.cldf import load_cldf_wordlist_input
from cognate_reconstruction.phonology.conservatism import (
    _build_taxon_segment_env_profiles,
    _is_conditioned_split_in_taxon,
    compute_child_conservatism_reports,
)
from cognate_reconstruction.workspace.state import FamilyWorkspace

REPO_ROOT = Path(__file__).resolve().parents[2]
DAVLETSHINAZTECAN = REPO_ROOT / "data" / "lexibank" / "davletshinaztecan"


def test_vowel_to_glide_partner_does_not_crash_or_fold_in_conservatism() -> None:
    """Singleton vowel `'aː'` aligning with glide `'j'` must neither KeyError nor fold into `'j'`."""
    # Construct a taxon T1 where:
    # - `'aː'` is a singleton vowel (absent in T2, T3) occurring exclusively before consonants (C),
    # - `'j'` is a glide occurring exclusively before vowels (V),
    # - `'aː'` and `'j'` appear together as column partners in T1 across cognate columns.
    # Previously Pass 3 folded `'aː'` -> `'j'` and crashed in `_merge_env_profiles` with
    # `KeyError: 'adj_vowel_front'` (vowel-only view missing on consonant `'j'`).
    forms_t1 = (
        ("p", "aː", "t", "i"),
        ("k", "aː", "m", "o"),
        ("t", "aː", "n", "u"),
        ("s", "aː", "l", "e"),
        ("j", "e", "p", "i"),
        ("j", "o", "k", "u"),
        ("j", "i", "m", "a"),
        ("j", "u", "n", "o"),
        # Genuine vowel-to-vowel length split (eː exclusively word-final vs e medial) should still fold.
        ("p", "e", "t", "a"),
        ("k", "e", "m", "a"),
        ("t", "e", "n", "a"),
        ("s", "e", "l", "a"),
        ("m", "e", "k", "a"),
        ("p", "o", "m", "eː"),
        ("k", "a", "t", "eː"),
        ("t", "u", "n", "eː"),
        ("s", "i", "l", "eː"),
    )
    forms_t2 = (
        ("p", "a", "t", "i"),
        ("k", "a", "m", "o"),
        ("t", "a", "n", "u"),
        ("s", "a", "l", "e"),
        ("j", "e", "p", "i"),
        ("j", "o", "k", "u"),
        ("j", "i", "m", "a"),
        ("j", "u", "n", "o"),
        ("p", "e", "t", "a"),
        ("k", "e", "m", "a"),
        ("t", "e", "n", "a"),
        ("s", "e", "l", "a"),
        ("m", "e", "k", "a"),
        ("p", "o", "m", "e"),
        ("k", "a", "t", "e"),
        ("t", "u", "n", "e"),
        ("s", "i", "l", "e"),
    )
    forms_t3 = forms_t2

    # Build correspondence tuples `(T1, T2, T3)` pairing T1's 'aː' with T2/T3's 'j' and T1's 'j'
    # with T2/T3's 'j', so `split_candidates_by_taxon["T1"]["aː"]` explicitly includes `'j'`.
    corr_tuples = [
        ("aː", "j", "j"),
        ("aː", "j", "j"),
        ("aː", "j", "j"),
        ("aː", "j", "j"),
        ("j", "j", "j"),
        ("j", "j", "j"),
        ("j", "j", "j"),
        ("j", "j", "j"),
        ("eː", "e", "e"),
        ("eː", "e", "e"),
        ("eː", "e", "e"),
        ("eː", "e", "e"),
        ("e", "e", "e"),
        ("e", "e", "e"),
        ("e", "e", "e"),
        ("e", "e", "e"),
    ]

    reports = compute_child_conservatism_reports(
        {"T1": forms_t1, "T2": forms_t2, "T3": forms_t3},
        correspondence_tuples=corr_tuples,
        taxon_order=("T1", "T2", "T3"),
    )
    by_tid = {r.taxon_id: r for r in reports}
    assert set(by_tid) == {"T1", "T2", "T3"}
    # T1 has 1 extra vowel `'aː'` over T2/T3 (`eː` folds into `e`, `'aː'` MUST NOT fold into `'j'`).
    raw_t1_unique = len({seg for form in forms_t1 for seg in form})
    assert by_tid["T1"].unique_segment_count == raw_t1_unique
    assert any(r.recommended_witness for r in reports)


def test_conservatism_low_vowel_view_gates_small_samples_and_detects_supported_split() -> None:
    """`right_low`/`left_low` in `_is_conditioned_split_in_taxon` require `min(t1, t2) >= 3` + Fisher p < 0.02."""
    # 2 vs 2 chance low-vowel coincidence: MUST NOT use the `min >= 2` complete-complementarity shortcut!
    small_forms = (
        ("p", "tɬ", "a", "k"),
        ("m", "tɬ", "a", "n"),
        ("p", "t", "o", "k"),
        ("m", "t", "u", "n"),
    )
    small_prof, small_stress = _build_taxon_segment_env_profiles(small_forms)
    assert (
        _is_conditioned_split_in_taxon(
            small_prof,
            small_stress,
            "t",
            "tɬ",
            min_n=2,
            p_thresh=0.02,
            tvd_thresh=0.50,
            allow_complete_comp=True,
        )
        is False
    )

    # 5 vs 5 clean `*t > tɬ / _ a` conditioning (shared C _ V coarse env and non-front vowels so
    # ONLY `right_low` separates `tɬ` before `a/aː` from `t` before `o/u`; exact Fisher p = 0.0079 < 0.02).
    supported_forms = (
        ("p", "tɬ", "a", "k"),
        ("m", "tɬ", "a", "n"),
        ("k", "tɬ", "aː", "l"),
        ("s", "tɬ", "a", "p"),
        ("l", "tɬ", "aː", "m"),
        ("p", "t", "o", "k"),
        ("m", "t", "u", "n"),
        ("k", "t", "oː", "l"),
        ("s", "t", "u", "p"),
        ("l", "t", "o", "m"),
    )
    sup_prof, sup_stress = _build_taxon_segment_env_profiles(supported_forms)
    assert sup_prof["tɬ"]["right_low"] == Counter({"V_low": 5})
    assert sup_prof["t"]["right_low"] == Counter({"other": 5})
    assert (
        _is_conditioned_split_in_taxon(
            sup_prof,
            sup_stress,
            "t",
            "tɬ",
            min_n=2,
            p_thresh=0.02,
            tvd_thresh=0.50,
            allow_complete_comp=True,
        )
        is True
    )


def test_davletshinaztecan_survey_node_dossier_root_succeeds_without_ui() -> None:
    """End-to-end `davletshinaztecan` -> `FamilyWorkspace` -> `survey_node_dossier(Root)` regression."""
    wl = load_cldf_wordlist_input(DAVLETSHINAZTECAN, strip_dataset_prefix=True)
    leaf_wl = wl.model_copy(
        update={
            "taxa": tuple(t for t in wl.taxa if t.taxon_id != "ProtoAztecan"),
            "forms": tuple(f for f in wl.forms if f.taxon_id != "ProtoAztecan"),
        }
    )
    ws = FamilyWorkspace(leaf_wl)
    dossier = survey_node_dossier(
        SurveyNodeDossierArgs(node_id="Root"),
        ws,
        "azt-regression-root",
    )
    assert dossier.node_id == "Root"
    assert len(dossier.conservatism_reports) == 8
    assert any(r.recommended_witness for r in dossier.conservatism_reports)
    assert all(r.form_count > 0 and r.unique_segment_count > 0 for r in dossier.conservatism_reports)
