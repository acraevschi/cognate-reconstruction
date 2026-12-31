"""Regression tests for conservatism environment-profile merging and low-vowel conditioning."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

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
from cognate_reconstruction.schemas.wordlist_input import WordlistInput
from cognate_reconstruction.ui.dataset_api import materialize_run_input_wordlist
from cognate_reconstruction.workspace.state import FamilyWorkspace

def _resolve_lexibank_dir() -> Path:
    local = REPO_ROOT / "data" / "lexibank"
    if local.is_dir():
        return local
    git_entry = REPO_ROOT / ".git"
    if git_entry.is_file():
        text = git_entry.read_text(encoding="utf-8").strip()
        if text.startswith("gitdir:"):
            gitdir = Path(text.split(":", 1)[1].strip())
            if not gitdir.is_absolute():
                gitdir = (REPO_ROOT / gitdir).resolve()
            if gitdir.parent.name == "worktrees":
                main_repo = gitdir.parent.parent.parent
                candidate = main_repo / "data" / "lexibank"
                if candidate.is_dir():
                    return candidate
    return local


REPO_ROOT = Path(__file__).resolve().parents[2]
DAVLETSHINAZTECAN = _resolve_lexibank_dir() / "davletshinaztecan"


def test_conservatism_merge_env_profiles_handles_mismatched_view_keys() -> None:
    """Folding a vowel split ('aː', has vowel-only views like 'adj_vowel_front')
    into a non-vowel correspondence partner ('j', lacks vowel-only views) must not
    raise ``KeyError`` in ``_merge_env_profiles``.
    """
    forms = {
        "T1": [
            ["k", "aː", "i"],
            ["k", "aː", "i"],
            ["k", "aː", "i"],
            ["k", "j", "u"],
            ["k", "j", "u"],
            ["k", "j", "u"],
        ],
        "T2": [
            ["k", "a", "i"],
            ["k", "a", "i"],
            ["k", "a", "i"],
            ["k", "a", "u"],
            ["k", "a", "u"],
            ["k", "a", "u"],
        ],
    }
    corr_tuples = [("aː", "a"), ("j", "a")]

    reports = compute_child_conservatism_reports(
        forms,
        correspondence_tuples=corr_tuples,
        taxon_order=["T1", "T2"],
    )

    assert [r.taxon_id for r in reports] == ["T1", "T2"]
    assert sum(1 for r in reports if r.recommended_witness) == 1


def test_vowel_to_glide_partner_does_not_crash_or_fold_in_conservatism() -> None:
    """Singleton vowel `'aː'` aligning with glide `'j'` must neither KeyError nor fold into `'j'`."""
    forms_t1 = (
        ("p", "aː", "t", "i"),
        ("k", "aː", "m", "o"),
        ("t", "aː", "n", "u"),
        ("s", "aː", "l", "e"),
        ("j", "e", "p", "i"),
        ("j", "o", "k", "u"),
        ("j", "i", "m", "a"),
        ("j", "u", "n", "o"),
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
    raw_t1_unique = len({seg for form in forms_t1 for seg in form})
    assert by_tid["T1"].unique_segment_count == raw_t1_unique
    assert any(r.recommended_witness for r in reports)


def test_conservatism_low_vowel_view_gates_small_samples_and_detects_supported_split() -> None:
    """`right_low`/`left_low` in `_is_conditioned_split_in_taxon` require `min(t1, t2) >= 3` + Fisher p < 0.02."""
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


@pytest.mark.skipif(
    not (DAVLETSHINAZTECAN / "cldf" / "cldf-metadata.json").is_file(),
    reason="Real davletshinaztecan CLDF dataset not present on host",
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


@pytest.mark.skipif(
    not (DAVLETSHINAZTECAN / "cldf" / "cldf-metadata.json").is_file(),
    reason="Real davletshinaztecan CLDF dataset not present on host",
)
def test_conservatism_survey_node_dossier_davletshinaztecan(tmp_path: Path) -> None:
    """Run ``survey_node_dossier`` on a UI-materialized davletshinaztecan workspace in ``tmp_path``."""
    run_dir = tmp_path / "run_aztecan_dossier"
    mat_path = materialize_run_input_wordlist(
        dataset_path=DAVLETSHINAZTECAN,
        run_dir=run_dir,
    )
    wl = WordlistInput.model_validate_json(mat_path.read_text(encoding="utf-8"))
    ws = FamilyWorkspace(wl)

    dossier = survey_node_dossier(
        SurveyNodeDossierArgs(node_id="Root"),
        ws,
        "call-davletshinaztecan-dossier",
    )

    assert dossier.node_id == "Root"
    assert len(dossier.child_node_ids) == 8
    assert len(dossier.conservatism_reports) == 8
    assert sum(1 for r in dossier.conservatism_reports if r.recommended_witness) == 1

    # Verify UI CLDF materialization applies affix '-', Pochutec acute stress 'ˈ', and Boas ejective 'ʼ'
    by_tc = {(f.taxon_id, f.concept_id): f.segments for f in wl.forms}
    assert by_tc[("ClassicalNahuatl", "BONE")] == ("o", "m", "i", "-", "tɬ")
    assert by_tc[("Pochutec", "ALL")] == ("n", "o", "tʃ", "ˈo")
    assert by_tc[("Pochutec", "WOMAN")] == ("gʼ", "l", "a", "s", "-", "t")
