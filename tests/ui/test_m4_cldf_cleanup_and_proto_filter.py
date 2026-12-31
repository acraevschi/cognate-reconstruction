"""M4 tests: CLDF proto-language detection & auto-exclusion, readable Concepticon
gloss slugs with collision disambiguation, Turn-1 prompt canonicalization
(stripped prefixes, canonical ``F_<taxon>_<concept>_<k:02d>`` IDs, zero inline
``[form_id]`` tags, ``cldf_id_map.json`` traceability), and SynthPhylo zero-leakage
invariance."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from cognate_reconstruction.agent.family_orchestrator import (
    _estimate_inline_lexicon_tokens,
    build_initial_family_user_message,
)
from cognate_reconstruction.agent.tools.workspace_tools import format_forms_grid_row
from cognate_reconstruction.ingestion.cldf import load_cldf_wordlist_input
from cognate_reconstruction.ingestion.synthphylo import compute_cldf_directory_sha256
from cognate_reconstruction.schemas.wordlist_input import (
    InputForm,
    TaxonSpec,
    WordlistInput,
)
from cognate_reconstruction.ui import dataset_api
from cognate_reconstruction.ui.dataset_api import (
    detect_looks_like_proto,
    inspect_dataset,
    materialize_run_input_wordlist,
)
from cognate_reconstruction.ui.schemas import DatasetInspectRequest
from cognate_reconstruction.ui.server import create_app
from cognate_reconstruction.workspace.state import FamilyWorkspace

BASE_URL = "http://127.0.0.1:8765"
TOKEN = "test-m4-cldf-cleanup-token-0123456789abcdef"
HEADERS = {"X-Workbench-Token": TOKEN}
REAL_AZTECAN_DIR = (
    Path(__file__).resolve().parents[2] / "data" / "lexibank" / "davletshinaztecan"
)


def _write_rich_mock_cldf(
    target_dir: Path,
    *,
    taxa_rows: list[tuple[str, str, str, str]],
    param_rows: list[tuple[str, str, str, str]],
    include_doublet: bool = True,
    include_paradigms: bool = False,
) -> Path:
    """Create a realistic CLDF Wordlist with Glottocode, historical, Concepticon_ID/Gloss."""
    cldf_dir = target_dir / "cldf"
    cldf_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "@context": ["http://www.w3.org/ns/csvw", {"@language": "en"}],
        "dc:conformsTo": "http://cldf.clld.org/v1.0/terms.rdf#Wordlist",
        "tables": [
            {
                "url": "languages.csv",
                "dc:conformsTo": "http://cldf.clld.org/v1.0/terms.rdf#LanguageTable",
                "tableSchema": {
                    "columns": [
                        {"name": "ID", "propertyUrl": "http://cldf.clld.org/v1.0/terms.rdf#id"},
                        {"name": "Name", "propertyUrl": "http://cldf.clld.org/v1.0/terms.rdf#name"},
                        {
                            "name": "Glottocode",
                            "propertyUrl": "http://cldf.clld.org/v1.0/terms.rdf#glottocode",
                        },
                        {"name": "historical"},
                    ]
                },
            },
            {
                "url": "parameters.csv",
                "dc:conformsTo": "http://cldf.clld.org/v1.0/terms.rdf#ParameterTable",
                "tableSchema": {
                    "columns": [
                        {"name": "ID", "propertyUrl": "http://cldf.clld.org/v1.0/terms.rdf#id"},
                        {"name": "Name", "propertyUrl": "http://cldf.clld.org/v1.0/terms.rdf#name"},
                        {
                            "name": "Concepticon_ID",
                            "propertyUrl": "http://cldf.clld.org/v1.0/terms.rdf#concepticonReference",
                        },
                        {"name": "Concepticon_Gloss"},
                    ]
                },
            },
            {
                "url": "forms.csv",
                "dc:conformsTo": "http://cldf.clld.org/v1.0/terms.rdf#FormTable",
                "tableSchema": {
                    "columns": [
                        {"name": "ID", "propertyUrl": "http://cldf.clld.org/v1.0/terms.rdf#id"},
                        {
                            "name": "Language_ID",
                            "propertyUrl": "http://cldf.clld.org/v1.0/terms.rdf#languageReference",
                        },
                        {
                            "name": "Parameter_ID",
                            "propertyUrl": "http://cldf.clld.org/v1.0/terms.rdf#parameterReference",
                        },
                        {"name": "Form", "propertyUrl": "http://cldf.clld.org/v1.0/terms.rdf#form"},
                        {
                            "name": "Segments",
                            "propertyUrl": "http://cldf.clld.org/v1.0/terms.rdf#segments",
                            "separator": " ",
                        },
                    ]
                },
            },
        ],
    }
    if include_paradigms:
        metadata["tables"].append(
            {
                "url": "paradigms.csv",
                "tableSchema": {
                    "columns": [
                        {"name": "ID"},
                        {"name": "Language_ID"},
                        {"name": "Parameter_ID"},
                        {"name": "Cell_ID"},
                        {"name": "Is_Citation"},
                        {"name": "Segments", "separator": " "},
                    ]
                },
            }
        )

    (cldf_dir / "cldf-metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    lang_lines = ["ID,Name,Glottocode,historical"]
    for lid, name, glotto, hist in taxa_rows:
        lang_lines.append(f"{lid},{name},{glotto},{hist}")
    (cldf_dir / "languages.csv").write_text("\n".join(lang_lines) + "\n", encoding="utf-8")

    param_lines = ["ID,Name,Concepticon_ID,Concepticon_Gloss"]
    for pid, pname, cc_id, cc_gloss in param_rows:
        param_lines.append(f'"{pid}","{pname}","{cc_id}","{cc_gloss}"')
    (cldf_dir / "parameters.csv").write_text("\n".join(param_lines) + "\n", encoding="utf-8")

    form_lines = ["ID,Language_ID,Parameter_ID,Form,Segments"]
    first_modern_lang = next(
        (lid for lid, _, _, hist in taxa_rows if not hist and not lid.startswith("Proto")),
        taxa_rows[0][0],
    )
    first_param = param_rows[0][0]
    for pid, _, _, _ in param_rows:
        for idx, (lid, _, _, _) in enumerate(taxa_rows):
            segs = f"p a t {'a' if idx % 2 == 0 else 'e'}"
            form_lines.append(f"{lid}-{pid}-1,{lid},{pid},pata,{segs}")
            if include_doublet and lid == first_modern_lang and pid == first_param:
                form_lines.append(f"{lid}-{pid}-2,{lid},{pid},pati,p a t i")
    (cldf_dir / "forms.csv").write_text("\n".join(form_lines) + "\n", encoding="utf-8")

    if include_paradigms:
        par_lines = [
            "ID,Language_ID,Parameter_ID,Cell_ID,Is_Citation,Segments",
            f"{first_modern_lang}-{first_param}-1,{first_modern_lang},{first_param},NOM.SG,true,p a t a",
            f"{first_modern_lang}-{first_param}-gen,{first_modern_lang},{first_param},GEN.SG,false,p a t a - s",
        ]
        (cldf_dir / "paradigms.csv").write_text("\n".join(par_lines) + "\n", encoding="utf-8")

    return target_dir


def _default_mock_params() -> list[tuple[str, str, str, str]]:
    return [
        ("1_good", "good", "1035", "GOOD"),
        ("2_all", "all (todos)", "98", "ALL"),
        ("3_ash", "ashes", "646", "ASH"),
        ("4_burntr", "burn tr.", "141", "BURN (SOMETHING)"),
        ("5_burn_a", "burn (tr)", "1042", "BURN"),
        ("6_burn_b", "burn (intr)", "1043", "BURN"),
        ("7_sky", "sky (heaven)", "2001", ""),
        ("8_hair", "hair", "1040", "HAIR"),
        ("9_many", "many", "1198", "MANY"),
        ("10_water", "water", "948", "WATER"),
        ("11_fire", "fire", "221", "FIRE"),
        ("12_stone", "stone", "857", "STONE"),
    ]


def _extract_forms_grid_data_rows(msg: str) -> list[str]:
    assert "[FORMS_GRID]" in msg
    grid_section = msg.split("[FORMS_GRID]", 1)[1]
    lines: list[str] = []
    for raw_line in grid_section.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            break
        if line.startswith("[FORMS_GRID_OVERFLOW"):
            break
        lines.append(line)
    return lines


# ---------------------------------------------------------------------------
# 1. Unit tests for proto-language detection patterns
# ---------------------------------------------------------------------------


def test_detect_looks_like_proto_patterns() -> None:
    # Positive matches
    assert detect_looks_like_proto(taxon_id="ProtoAztecan", name="Proto-Aztecan") is True
    assert detect_looks_like_proto(taxon_id="davletshinaztecan:ProtoAztecan", dataset_id="davletshinaztecan") is True
    assert detect_looks_like_proto(taxon_id="267", name="Proto-Central Eastern Malayo Polynesian") is True
    assert detect_looks_like_proto(taxon_id="proto_turkish", name="Turkish") is True
    assert detect_looks_like_proto(taxon_id="*ProtoSlavic", name="*Proto-Slavic") is True
    assert detect_looks_like_proto(taxon_id="Proto", name="Proto") is True
    assert detect_looks_like_proto(taxon_id="Pre-Proto-Oceanic", name="Pre-Proto-Oceanic") is True
    assert detect_looks_like_proto(taxon_id="Hittite", name="Hittite", is_historical=True) is True

    # Negative matches (must NOT false-positive!)
    assert detect_looks_like_proto(taxon_id="ClassicalNahuatl", name="Classical Nahuatl") is False
    assert detect_looks_like_proto(taxon_id="Pipil", name="Pipil") is False
    assert detect_looks_like_proto(taxon_id="Proton", name="Proton") is False
    assert detect_looks_like_proto(taxon_id="Protocol", name="Protocol") is False
    assert detect_looks_like_proto(taxon_id="L01", name="L01") is False
    assert detect_looks_like_proto(taxon_id="110", name="Greek: Ancient", is_historical=False) is False


# ---------------------------------------------------------------------------
# 2. Mock CLDF: proto auto-exclusion, explicit re-inclusion, gloss collisions
# ---------------------------------------------------------------------------


def test_mock_cldf_proto_auto_exclusion_re_inclusion_and_gloss_collisions(
    tmp_path: Path,
) -> None:
    ds_root = tmp_path / "datasets"
    mock_cldf = _write_rich_mock_cldf(
        ds_root / "mock_aztec",
        taxa_rows=[
            ("ProtoMock", "Proto-Mock", "prot1234", ""),
            ("OldHist", "Old Historical", "hist1234", "true"),
            ("LangA", "Language A", "lang1001", ""),
            ("LangB", "Language B", "lang1002", ""),
            ("LangC", "Language C", "lang1003", ""),
        ],
        param_rows=_default_mock_params(),
        include_doublet=True,
        include_paradigms=True,
    )

    app = create_app(
        runs_dir=tmp_path / "runs",
        datasets_dir=ds_root,
        auth_token=TOKEN,
    )
    client = TestClient(app, base_url=BASE_URL)

    # Default inspect (selected_taxa=None): ProtoMock and OldHist auto-excluded!
    resp = client.post(
        "/api/datasets/inspect",
        headers=HEADERS,
        json={"dataset_path": str(mock_cldf), "include_paradigms": True},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["valid"] is True
    assert body["total_available_taxa"] == 5
    assert body["taxon_count"] == 3
    assert set(body["auto_excluded_proto_taxa"]) == {"ProtoMock", "OldHist"}

    varieties_by_id = {v["taxon_id"]: v for v in body["varieties"]}
    assert set(varieties_by_id.keys()) == {"ProtoMock", "OldHist", "LangA", "LangB", "LangC"}
    assert varieties_by_id["ProtoMock"]["looks_like_proto"] is True
    assert varieties_by_id["ProtoMock"]["is_historical"] is False
    assert varieties_by_id["ProtoMock"]["glottocode"] == "prot1234"
    assert varieties_by_id["ProtoMock"]["name"] == "Proto-Mock"
    assert varieties_by_id["OldHist"]["looks_like_proto"] is True
    assert varieties_by_id["OldHist"]["is_historical"] is True
    assert varieties_by_id["OldHist"]["glottocode"] == "hist1234"
    assert varieties_by_id["LangA"]["looks_like_proto"] is False
    assert varieties_by_id["LangA"]["glottocode"] == "lang1001"

    # Preview excludes auto-excluded proto taxa & uses readable uppercase glosses
    assert set(body["preview_taxa"]) == {"LangA", "LangB", "LangC"}
    concept_ids = {c["concept_id"] for c in body["top_shared_concepts"]}
    assert {"GOOD", "ALL", "ASH", "BURN_SOMETHING", "BURN_1042", "BURN_1043", "SKY_HEAVEN"} <= concept_ids
    assert all(not cid.isdigit() for cid in concept_ids)
    assert all(not row["concept_id"].isdigit() for row in body["preview_rows"])
    assert body["paradigm_count"] == 1

    # Explicit selected_taxa re-includes ProtoMock (even with <dataset>: prefix!)
    resp_re = client.post(
        "/api/datasets/inspect",
        headers=HEADERS,
        json={
            "dataset_path": str(mock_cldf),
            "selected_taxa": ["mock_aztec:ProtoMock", "LangA", "LangB"],
        },
    )
    assert resp_re.status_code == 200
    body_re = resp_re.json()
    assert body_re["valid"] is True
    assert body_re["taxon_count"] == 3
    assert body_re["auto_excluded_proto_taxa"] == []
    assert set(body_re["preview_taxa"]) == {"ProtoMock", "LangA", "LangB"}

    # Guard: if fewer than 2 non-proto taxa would remain, do NOT auto-exclude!
    two_taxa_cldf = _write_rich_mock_cldf(
        ds_root / "two_taxa_proto",
        taxa_rows=[
            ("ProtoOnly", "Proto-Only", "prot9999", ""),
            ("SoleDaughter", "Sole Daughter", "sole1111", ""),
        ],
        param_rows=_default_mock_params()[:10],
        include_doublet=False,
    )
    resp_two = client.post(
        "/api/datasets/inspect",
        headers=HEADERS,
        json={"dataset_path": str(two_taxa_cldf)},
    )
    assert resp_two.status_code == 200
    body_two = resp_two.json()
    assert body_two["valid"] is True
    assert body_two["taxon_count"] == 2
    assert body_two["auto_excluded_proto_taxa"] == []
    v_two = {v["taxon_id"]: v for v in body_two["varieties"]}
    assert v_two["ProtoOnly"]["looks_like_proto"] is True


# ---------------------------------------------------------------------------
# 3. Mock CLDF materialization: canonical form_ids, priors/paradigms remapping,
#    cldf_id_map.json, and zero inline [form_id] tags
# ---------------------------------------------------------------------------


def test_mock_cldf_materialization_canonical_forms_priors_paradigms_and_id_map(
    tmp_path: Path,
) -> None:
    ds_root = tmp_path / "datasets"
    mock_cldf = _write_rich_mock_cldf(
        ds_root / "mock_aztec",
        taxa_rows=[
            ("ProtoMock", "Proto-Mock", "prot1234", ""),
            ("LangA", "Language A", "lang1001", ""),
            ("LangB", "Language B", "lang1002", ""),
            ("LangC", "Language C", "lang1003", ""),
        ],
        param_rows=_default_mock_params(),
        include_doublet=True,
        include_paradigms=True,
    )
    run_dir = tmp_path / "run_out"

    mat_path = materialize_run_input_wordlist(
        dataset_path=mock_cldf,
        run_dir=run_dir,
        include_paradigms=True,
        partial_priors={
            "known_loan_form_ids": [
                "mock_aztec:LangC-1_good-1",
                "ProtoMock-1_good-1",  # excluded proto form -> dropped cleanly
            ],
            "cognate_clusters": {
                "1035": [
                    "LangA-1_good-1",
                    "mock_aztec:LangA-1_good-2",
                    "LangB-1_good-1",
                    "ProtoMock-1_good-1",
                ]
            },
        },
    )
    assert mat_path == run_dir / "input_wordlist.json"
    id_map_path = run_dir / "cldf_id_map.json"
    assert id_map_path.is_file()

    wl = WordlistInput.model_validate_json(mat_path.read_text(encoding="utf-8"))
    id_map = json.loads(id_map_path.read_text(encoding="utf-8"))

    # ProtoMock auto-excluded by default; prefixes stripped; readable glosses applied
    assert wl.taxon_ids == ("LangA", "LangB", "LangC")
    assert all("mock_aztec:" not in t for t in wl.taxon_ids)
    assert {"GOOD", "ALL", "BURN_SOMETHING", "BURN_1042", "BURN_1043", "SKY_HEAVEN"} <= set(
        wl.concept_ids
    )
    assert all(not c.isdigit() for c in wl.concept_ids)

    # Canonical 1-based F_<taxon>_<concept>_<k:02d> form IDs (including doublet 01/02)
    lang_a_good = [f.form_id for f in wl.forms if f.taxon_id == "LangA" and f.concept_id == "GOOD"]
    assert lang_a_good == ["F_LangA_GOOD_01", "F_LangA_GOOD_02"]
    for f in wl.forms:
        assert re.fullmatch(
            rf"F_{re.escape(f.taxon_id)}_{re.escape(f.concept_id)}_\d{{2,}}",
            f.form_id,
        ), f"Non-canonical form_id: {f.form_id}"

    # Partial priors remapped cleanly to canonical form_ids and readable gloss concept_id
    assert wl.partial_priors is not None
    assert wl.partial_priors.known_loan_form_ids == frozenset({"F_LangC_GOOD_01"})
    assert wl.partial_priors.cognate_clusters == {
        "GOOD": ("F_LangA_GOOD_01", "F_LangA_GOOD_02", "F_LangB_GOOD_01")
    }

    # Paradigm concept_id and citation_form_id / cell_form_id remapped cleanly
    assert len(wl.paradigms) == 1
    par = wl.paradigms[0]
    assert par.variety_id == "LangA"
    assert par.concept_id == "GOOD"
    assert par.citation_form_id == "F_LangA_GOOD_01"
    assert par.cells[0].cell_form_id == "F_LangA_GOOD_01"

    # cldf_id_map.json full audit traceability
    assert id_map["dataset_id"] == "mock_aztec"
    assert id_map["taxa"] == {"LangA": "LangA", "LangB": "LangB", "LangC": "LangC"}
    assert id_map["concepts"]["GOOD"] == "1035"
    assert id_map["concepts"]["BURN_1042"] == "1042"
    assert id_map["concepts"]["BURN_1043"] == "1043"
    assert id_map["concepts"]["SKY_HEAVEN"] == "2001"
    assert id_map["forms"]["F_LangA_GOOD_01"] == "LangA-1_good-1"
    assert id_map["forms"]["F_LangA_GOOD_02"] == "LangA-1_good-2"
    assert len(id_map["forms"]) == len(wl.forms)

    # FamilyWorkspace + build_initial_family_user_message -> ZERO inline [form_id] tags!
    ws = FamilyWorkspace(wl)
    msg = build_initial_family_user_message(ws)
    grid_rows = _extract_forms_grid_data_rows(msg)
    assert len(grid_rows) == len(wl.concept_ids)
    assert all("[" not in row for row in grid_rows), (
        f"Found unexpected inline [form_id] tag in grid: {[r for r in grid_rows if '[' in r]}"
    )
    good_row = next(r for r in grid_rows if r.startswith("GOOD:"))
    assert "LangA = p a t e / p a t i" in good_row


# ---------------------------------------------------------------------------
# 4. Large CLDF Stage-A & Stage-B streaming consistency
# ---------------------------------------------------------------------------


def test_large_cldf_stage_a_and_stage_b_proto_metadata_glosses_and_canonical_ids(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ds_root = tmp_path / "datasets"
    taxa_rows = [
        ("ProtoBig", "Proto-Big", "prot0001", ""),
        ("HistBig", "Historical Big", "hist0001", "true"),
    ] + [(f"L{i:02d}", f"Variety {i:02d}", f"glot{i:04d}", "") for i in range(1, 29)]
    large_cldf = _write_rich_mock_cldf(
        ds_root / "big_cldf",
        taxa_rows=taxa_rows,
        param_rows=_default_mock_params(),
        include_doublet=True,
    )

    def _fail_if_called(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("load_cldf_dataset must NOT be called on large CLDF fast path!")

    monkeypatch.setattr(dataset_api, "load_cldf_dataset", _fail_if_called)

    # Stage-A: fast header only
    res_a = inspect_dataset(
        DatasetInspectRequest(dataset_path=str(large_cldf)),
        allowed_roots=(ds_root,),
    )
    assert res_a.valid is False
    assert res_a.needs_taxon_selection is True
    assert res_a.total_available_taxa == 30
    v_a = {v.taxon_id: v for v in res_a.varieties}
    assert v_a["ProtoBig"].looks_like_proto is True
    assert v_a["ProtoBig"].glottocode == "prot0001"
    assert v_a["HistBig"].is_historical is True
    assert v_a["HistBig"].looks_like_proto is True
    assert v_a["L01"].looks_like_proto is False
    c_a = {c.concept_id for c in res_a.top_shared_concepts}
    assert {"GOOD", "BURN_1042", "BURN_1043", "SKY_HEAVEN"} <= c_a

    # Stage-B: streaming filter + materialization with explicit prefixed taxon
    run_dir = tmp_path / "run_big"
    mat_path = materialize_run_input_wordlist(
        dataset_path=large_cldf,
        run_dir=run_dir,
        selected_taxa=["big_cldf:ProtoBig", "L01", "L02", "L03"],
    )
    wl = WordlistInput.model_validate_json(mat_path.read_text(encoding="utf-8"))
    assert set(wl.taxon_ids) == {"ProtoBig", "L01", "L02", "L03"}
    assert {"GOOD", "BURN_1042", "BURN_1043"} <= set(wl.concept_ids)
    assert (run_dir / "cldf_id_map.json").is_file()

    msg = build_initial_family_user_message(FamilyWorkspace(wl))
    grid_rows = _extract_forms_grid_data_rows(msg)
    assert grid_rows and all("[" not in row for row in grid_rows)


# ---------------------------------------------------------------------------
# 5. WordlistInput JSON proto auto-exclusion & re-inclusion
# ---------------------------------------------------------------------------


def test_wordlist_json_proto_auto_exclusion_and_re_inclusion(tmp_path: Path) -> None:
    ds_root = tmp_path / "datasets"
    ds_root.mkdir()
    taxa = (
        TaxonSpec(taxon_id="ProtoDemo", origin="attested"),
        TaxonSpec(taxon_id="LangA", origin="attested"),
        TaxonSpec(taxon_id="LangB", origin="attested"),
        TaxonSpec(taxon_id="LangC", origin="attested"),
    )
    concepts = tuple(f"C{i:02d}" for i in range(1, 11))
    forms = tuple(
        InputForm(
            form_id=f"F_{t.taxon_id}_{c}_01",
            taxon_id=t.taxon_id,
            concept_id=c,
            segments=("p", "a", "t", "a"),
            origin="attested",
        )
        for t in taxa
        for c in concepts
    )
    wl_path = ds_root / "demo_with_proto.json"
    wl_path.write_text(
        WordlistInput(
            dataset_id="demo_with_proto",
            taxa=taxa,
            concept_ids=concepts,
            forms=forms,
        ).model_dump_json(indent=2),
        encoding="utf-8",
    )

    insp = inspect_dataset(
        DatasetInspectRequest(dataset_path=str(wl_path)),
        allowed_roots=(ds_root,),
    )
    assert insp.valid is True
    assert insp.taxon_count == 3
    assert insp.total_available_taxa == 4
    assert insp.auto_excluded_proto_taxa == ["ProtoDemo"]
    assert "ProtoDemo" not in insp.preview_taxa

    # Materialize without selected_taxa excludes ProtoDemo (no cldf_id_map.json for JSON wordlist)
    run_dir = tmp_path / "run_json"
    mat_path = materialize_run_input_wordlist(dataset_path=wl_path, run_dir=run_dir)
    assert mat_path == run_dir / "input_wordlist.json"
    assert not (run_dir / "cldf_id_map.json").exists()
    mat_wl = WordlistInput.model_validate_json(mat_path.read_text(encoding="utf-8"))
    assert mat_wl.taxon_ids == ("LangA", "LangB", "LangC")

    # Explicit selected_taxa including ProtoDemo honors it verbatim
    run_dir2 = tmp_path / "run_json_re"
    mat_path2 = materialize_run_input_wordlist(
        dataset_path=wl_path,
        run_dir=run_dir2,
        selected_taxa=["ProtoDemo", "LangA", "LangB"],
    )
    mat_wl2 = WordlistInput.model_validate_json(mat_path2.read_text(encoding="utf-8"))
    assert mat_wl2.taxon_ids == ("ProtoDemo", "LangA", "LangB")


# ---------------------------------------------------------------------------
# 6. SynthPhylo blind bundle remains 100% untouched (opaque CONCEPT_001, zero leakage)
# ---------------------------------------------------------------------------


def test_synthphylo_blind_bundle_remains_untouched_zero_leakage(tmp_path: Path) -> None:
    ds_root = tmp_path / "datasets"
    sp_dir = ds_root / "sp_blind_fam" / "solver_input"
    cldf_dir = sp_dir / "cldf"
    cldf_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "@context": ["http://www.w3.org/ns/csvw", {"@language": "en"}],
        "dc:conformsTo": "http://cldf.clld.org/v1.0/terms.rdf#Wordlist",
        "tables": [
            {
                "url": "languages.csv",
                "dc:conformsTo": "http://cldf.clld.org/v1.0/terms.rdf#LanguageTable",
                "tableSchema": {
                    "columns": [
                        {"name": "ID", "propertyUrl": "http://cldf.clld.org/v1.0/terms.rdf#id"},
                        {"name": "Name", "propertyUrl": "http://cldf.clld.org/v1.0/terms.rdf#name"},
                    ]
                },
            },
            {
                "url": "parameters.csv",
                "dc:conformsTo": "http://cldf.clld.org/v1.0/terms.rdf#ParameterTable",
                "tableSchema": {
                    "columns": [
                        {"name": "ID", "propertyUrl": "http://cldf.clld.org/v1.0/terms.rdf#id"},
                        {"name": "Name", "propertyUrl": "http://cldf.clld.org/v1.0/terms.rdf#name"},
                    ]
                },
            },
            {
                "url": "forms.csv",
                "dc:conformsTo": "http://cldf.clld.org/v1.0/terms.rdf#FormTable",
                "tableSchema": {
                    "columns": [
                        {"name": "ID", "propertyUrl": "http://cldf.clld.org/v1.0/terms.rdf#id"},
                        {
                            "name": "Language_ID",
                            "propertyUrl": "http://cldf.clld.org/v1.0/terms.rdf#languageReference",
                        },
                        {
                            "name": "Parameter_ID",
                            "propertyUrl": "http://cldf.clld.org/v1.0/terms.rdf#parameterReference",
                        },
                        {"name": "Form", "propertyUrl": "http://cldf.clld.org/v1.0/terms.rdf#form"},
                        {
                            "name": "Segments",
                            "propertyUrl": "http://cldf.clld.org/v1.0/terms.rdf#segments",
                            "separator": " ",
                        },
                    ]
                },
            },
        ],
    }
    (cldf_dir / "Wordlist-metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    (cldf_dir / "languages.csv").write_text(
        "ID,Name\nL01,L01\nL02,L02\nL03,L03\n", encoding="utf-8"
    )
    (cldf_dir / "parameters.csv").write_text(
        "ID,Name\n" + "\n".join(f"CONCEPT_{c:03d},CONCEPT_{c:03d}" for c in range(1, 13)) + "\n",
        encoding="utf-8",
    )
    f_lines = ["ID,Language_ID,Parameter_ID,Form,Segments"]
    for c in range(1, 13):
        for t in range(1, 4):
            f_lines.append(f"F_L{t:02d}_CONCEPT_{c:03d}_01,L{t:02d},CONCEPT_{c:03d},pata,p a t a")
    (cldf_dir / "forms.csv").write_text("\n".join(f_lines) + "\n", encoding="utf-8")
    (sp_dir / "blind_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "synthphylo-blind-input-v1",
                "dataset_id": "sp_blind_fam",
                "cldf_sha256": compute_cldf_directory_sha256(cldf_dir),
                "has_leaf_phoneme_classes": False,
                "include_paradigms": False,
                "taxon_count": 3,
                "concept_count": 12,
                "form_count": 36,
            }
        ),
        encoding="utf-8",
    )

    insp = inspect_dataset(
        DatasetInspectRequest(dataset_path=str(sp_dir)),
        allowed_roots=(ds_root,),
    )
    assert insp.valid is True
    assert insp.is_synthphylo_blind_bundle is True
    assert insp.zero_leakage_verified is True
    assert insp.auto_excluded_proto_taxa == []
    assert all(not v.looks_like_proto for v in insp.varieties)
    assert [r.concept_id for r in insp.preview_rows] == [
        f"CONCEPT_{c:03d}" for c in range(1, 6)
    ]

    # Unmodified materialization passes solver_input/ directly and writes NO cldf_id_map.json
    run_dir = tmp_path / "run_sp"
    mat_path = materialize_run_input_wordlist(dataset_path=sp_dir, run_dir=run_dir)
    assert mat_path == sp_dir
    assert not (run_dir / "cldf_id_map.json").exists()

    # Even with initial_prior_text, opaque CONCEPT_001 preserved and NO cldf_id_map.json
    run_dir2 = tmp_path / "run_sp_prior"
    mat_path2 = materialize_run_input_wordlist(
        dataset_path=sp_dir,
        run_dir=run_dir2,
        initial_prior_text="L01 and L02 share an innovation.",
    )
    assert mat_path2 == run_dir2 / "input_wordlist.json"
    assert not (run_dir2 / "cldf_id_map.json").exists()
    wl_sp = WordlistInput.model_validate_json(mat_path2.read_text(encoding="utf-8"))
    assert wl_sp.concept_ids[0] == "CONCEPT_001"


# ---------------------------------------------------------------------------
# 7. Real davletshinaztecan end-to-end verification (strictly read-only!)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not (REAL_AZTECAN_DIR / "cldf" / "cldf-metadata.json").is_file(),
    reason="Real davletshinaztecan CLDF dataset not present on host",
)
def test_real_davletshinaztecan_proto_filter_glosses_and_turn1_prompt_reduction(
    tmp_path: Path,
) -> None:
    # 1. Inspect with selected_taxa=None -> ProtoAztecan flagged & auto-excluded (8 taxa)
    insp = inspect_dataset(
        DatasetInspectRequest(dataset_path=str(REAL_AZTECAN_DIR)),
        allowed_roots=(REAL_AZTECAN_DIR.parent,),
    )
    assert insp.valid is True
    assert insp.is_synthphylo_blind_bundle is False
    assert insp.zero_leakage_verified is False
    assert insp.total_available_taxa == 9
    assert insp.taxon_count == 8
    assert insp.auto_excluded_proto_taxa == ["ProtoAztecan"]
    assert "ProtoAztecan" not in insp.preview_taxa
    assert all("davletshinaztecan:" not in t for t in insp.preview_taxa)

    v_map = {v.taxon_id: v for v in insp.varieties}
    assert v_map["ProtoAztecan"].looks_like_proto is True
    assert v_map["ProtoAztecan"].name == "Proto-Aztecan"
    assert v_map["ProtoAztecan"].glottocode == "azte1234"
    assert v_map["ClassicalNahuatl"].looks_like_proto is False
    assert v_map["ClassicalNahuatl"].glottocode == "clas1250"

    # Readable uppercase Concepticon glosses instead of numeric Concepticon IDs
    top_cids = {c.concept_id for c in insp.top_shared_concepts}
    assert {"GOOD", "ALL", "ASH", "BURN_SOMETHING", "HAIR", "MANY"} <= top_cids
    assert all(not cid.isdigit() for cid in top_cids)
    assert all(not row.concept_id.isdigit() for row in insp.preview_rows)

    # 2. Re-include ProtoAztecan explicitly -> honored verbatim (9 taxa)
    all_9_with_prefix = ["davletshinaztecan:ProtoAztecan"] + [
        v.taxon_id for v in insp.varieties if v.taxon_id != "ProtoAztecan"
    ]
    insp_all9 = inspect_dataset(
        DatasetInspectRequest(
            dataset_path=str(REAL_AZTECAN_DIR),
            selected_taxa=all_9_with_prefix,
        ),
        allowed_roots=(REAL_AZTECAN_DIR.parent,),
    )
    assert insp_all9.valid is True
    assert insp_all9.taxon_count == 9
    assert insp_all9.auto_excluded_proto_taxa == []

    # 3. Materialize default run (tmp_path only, NEVER live runs/)
    run_dir = tmp_path / "run_aztecan_clean"
    mat_path = materialize_run_input_wordlist(
        dataset_path=REAL_AZTECAN_DIR,
        run_dir=run_dir,
    )
    assert mat_path == run_dir / "input_wordlist.json"
    id_map_path = run_dir / "cldf_id_map.json"
    assert id_map_path.is_file()

    wl_clean = WordlistInput.model_validate_json(mat_path.read_text(encoding="utf-8"))
    id_map = json.loads(id_map_path.read_text(encoding="utf-8"))

    assert len(wl_clean.taxa) == 8
    assert "ProtoAztecan" not in wl_clean.taxon_ids
    assert all("davletshinaztecan:" not in t for t in wl_clean.taxon_ids)
    assert {"GOOD", "ALL", "ASH", "BURN_SOMETHING", "HAIR", "MANY"} <= set(wl_clean.concept_ids)
    assert all(not cid.isdigit() for cid in wl_clean.concept_ids)

    # Traceability map checks
    assert id_map["dataset_id"] == "davletshinaztecan"
    assert len(id_map["taxa"]) == 8
    assert id_map["concepts"]["GOOD"] == "1035"
    assert id_map["concepts"]["ALL"] == "98"
    assert id_map["concepts"]["ASH"] == "646"
    assert id_map["forms"]["F_ClassicalNahuatl_ALL_01"] == "ClassicalNahuatl-1_alltodos-1"
    assert len(id_map["forms"]) == len(wl_clean.forms)

    # Direct format_forms_grid_row check on every concept -> ZERO inline [form_id] tags!
    taxa_order = list(wl_clean.taxon_ids)
    by_concept: dict[str, dict[str, list[tuple[str, tuple[str, ...], str]]]] = {}
    for form in wl_clean.forms:
        by_concept.setdefault(form.concept_id, {}).setdefault(form.taxon_id, []).append(
            (form.form_id, form.segments, "")
        )
    for cid in wl_clean.concept_ids:
        row = format_forms_grid_row(cid, taxa_order, by_concept[cid])
        assert row is not None
        assert "[" not in row, f"Unexpected inline [form_id] in row: {row}"

    # Full Turn-1 prompt check & dramatic token reduction vs raw CLDF baseline
    wl_raw = load_cldf_wordlist_input(REAL_AZTECAN_DIR, strip_dataset_prefix=False)
    msg_raw = build_initial_family_user_message(FamilyWorkspace(wl_raw))
    msg_clean = build_initial_family_user_message(FamilyWorkspace(wl_clean))

    grid_rows_clean = _extract_forms_grid_data_rows(msg_clean)
    assert len(grid_rows_clean) == 100
    assert all("[" not in row for row in grid_rows_clean)
    assert "davletshinaztecan:" not in msg_clean

    tok_raw = _estimate_inline_lexicon_tokens(msg_raw)
    tok_clean = _estimate_inline_lexicon_tokens(msg_clean)
    assert tok_clean < tok_raw * 0.45, (
        f"Expected >55% Turn-1 prompt token reduction, got {tok_raw} -> {tok_clean}"
    )

    # Even with all 9 taxa re-included, formatting cleanup alone cuts tokens by >55%
    run_dir9 = tmp_path / "run_aztecan_all9"
    mat9 = materialize_run_input_wordlist(
        dataset_path=REAL_AZTECAN_DIR,
        run_dir=run_dir9,
        selected_taxa=all_9_with_prefix,
    )
    wl9 = WordlistInput.model_validate_json(mat9.read_text(encoding="utf-8"))
    assert len(wl9.taxa) == 9
    assert "ProtoAztecan" in wl9.taxon_ids
    msg9 = build_initial_family_user_message(FamilyWorkspace(wl9))
    grid_rows_9 = _extract_forms_grid_data_rows(msg9)
    assert len(grid_rows_9) == 100
    assert all("[" not in row for row in grid_rows_9)
    tok9 = _estimate_inline_lexicon_tokens(msg9)
    assert tok9 < tok_raw * 0.45
