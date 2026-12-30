"""Regression tests for ``_merge_env_profiles`` mismatched view keys."""

from __future__ import annotations

from pathlib import Path

import pytest

from cognate_reconstruction.agent.tools.node_assembly_tools import (
    SurveyNodeDossierArgs,
    survey_node_dossier,
)
from cognate_reconstruction.phonology.conservatism import (
    compute_child_conservatism_reports,
)
from cognate_reconstruction.schemas.wordlist_input import WordlistInput
from cognate_reconstruction.ui.dataset_api import materialize_run_input_wordlist
from cognate_reconstruction.workspace.state import FamilyWorkspace

REAL_AZTECAN_DIR = Path(
    "/Users/acraev/Work/cognate-reconstruction/data/lexibank/davletshinaztecan"
)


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


@pytest.mark.skipif(
    not (REAL_AZTECAN_DIR / "cldf" / "cldf-metadata.json").is_file(),
    reason="Real davletshinaztecan CLDF dataset not present on host",
)
def test_conservatism_survey_node_dossier_davletshinaztecan(tmp_path: Path) -> None:
    """Run ``survey_node_dossier`` on a materialized davletshinaztecan workspace
    in ``tmp_path`` (strictly read-only on ``data/lexibank/davletshinaztecan``).
    """
    run_dir = tmp_path / "run_aztecan_dossier"
    mat_path = materialize_run_input_wordlist(
        dataset_path=REAL_AZTECAN_DIR,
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
