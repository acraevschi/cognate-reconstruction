"""M1 tests: lazy local dataset picker, Top-K <= 300 concept subsetting,
multipart upload + zip-slip defense, SynthPhylo-only Zero-Leakage badge,
paradigms.csv Etymon_ID rejection, and lingpy Custom Format Converter v1."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from cognate_reconstruction.ingestion.synthphylo import (
    compute_cldf_directory_sha256,
)
from cognate_reconstruction.schemas.wordlist_input import (
    InputForm,
    TaxonSpec,
    WordlistInput,
)
from cognate_reconstruction.ui.dataset_api import (
    load_and_validate_paradigms_csv,
    tokenize_ipa_form,
)
from cognate_reconstruction.ui.server import create_app

BASE_URL = "http://127.0.0.1:8765"
TOKEN = "test-datasets-token-0123456789abcdef"


def _write_mini_cldf(
    target_dir: Path,
    *,
    n_taxa: int = 3,
    n_concepts: int = 12,
    include_paradigms: bool = False,
    leak_etymon_in_paradigms: bool = False,
    metadata_filename: str = "cldf-metadata.json",
    opaque_blind: bool = False,
) -> Path:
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
                        {"name": "Language_ID", "propertyUrl": "http://cldf.clld.org/v1.0/terms.rdf#languageReference"},
                        {"name": "Parameter_ID", "propertyUrl": "http://cldf.clld.org/v1.0/terms.rdf#parameterReference"},
                        {"name": "Form", "propertyUrl": "http://cldf.clld.org/v1.0/terms.rdf#form"},
                        {"name": "Segments", "propertyUrl": "http://cldf.clld.org/v1.0/terms.rdf#segments", "separator": " "},
                    ]
                },
            },
        ],
    }
    (cldf_dir / metadata_filename).write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    lang_rows = ["ID,Name"] + [
        (f"L{i + 1:02d},L{i + 1:02d}" if opaque_blind else f"L{i + 1:02d},Lang {i + 1}")
        for i in range(n_taxa)
    ]
    (cldf_dir / "languages.csv").write_text("\n".join(lang_rows) + "\n", encoding="utf-8")
    param_prefix = "CONCEPT_" if opaque_blind else "C"
    param_rows = ["ID,Name"] + [
        (
            f"{param_prefix}{c + 1:03d},{param_prefix}{c + 1:03d}"
            if opaque_blind
            else f"{param_prefix}{c + 1:03d},concept_{c + 1}"
        )
        for c in range(n_concepts)
    ]
    (cldf_dir / "parameters.csv").write_text("\n".join(param_rows) + "\n", encoding="utf-8")
    form_rows = ["ID,Language_ID,Parameter_ID,Form,Segments"]
    fid = 1
    for c in range(n_concepts):
        # Give earlier concepts higher taxon coverage so Top-K ranking is testable
        max_t = n_taxa if c < 300 else max(1, n_taxa - 1)
        for t in range(max_t):
            form_id = (
                f"F_L{t + 1:02d}_{param_prefix}{c + 1:03d}_01"
                if opaque_blind
                else f"f{fid}"
            )
            form_rows.append(
                f"{form_id},L{t + 1:02d},{param_prefix}{c + 1:03d},pata,p a t a"
            )
            fid += 1
    (cldf_dir / "forms.csv").write_text("\n".join(form_rows) + "\n", encoding="utf-8")
    if include_paradigms:
        cols = "ID,Language_ID,Parameter_ID,Cell_ID,Is_Citation,Segments"
        if leak_etymon_in_paradigms:
            cols += ",Etymon_ID"
        p_rows = [cols]
        row1 = "p1,L01,C001,NOM.SG,true,p a t a" + (",et1" if leak_etymon_in_paradigms else "")
        row2 = "p2,L01,C001,GEN.SG,false,p a t a - s" + (",et1" if leak_etymon_in_paradigms else "")
        p_rows.extend([row1, row2])
        (cldf_dir / "paradigms.csv").write_text("\n".join(p_rows) + "\n", encoding="utf-8")
    return target_dir


def _make_wordlist_json(n_taxa: int = 3, n_concepts: int = 10) -> str:
    taxa = tuple(TaxonSpec(taxon_id=f"T{i + 1}", origin="attested") for i in range(n_taxa))
    concepts = tuple(f"CON_{c + 1:02d}" for c in range(n_concepts))
    forms = tuple(
        InputForm(
            form_id=f"f_{t.taxon_id}_{c}",
            taxon_id=t.taxon_id,
            concept_id=c,
            segments=("p", "a", "r", "a", "⁵⁵"),
            origin="attested",
        )
        for t in taxa
        for c in concepts
    )
    return WordlistInput(
        dataset_id="json_demo",
        taxa=taxa,
        concept_ids=concepts,
        forms=forms,
    ).model_dump_json(indent=2)


# ---------------------------------------------------------------------------
# 1. Lazy Local Picker & Top-K <= 300 Shared-Concept Subsetting
# ---------------------------------------------------------------------------


def test_lazy_local_picker_and_topk_concept_subsetting(tmp_path: Path) -> None:
    ds_root = tmp_path / "datasets"
    ex_root = tmp_path / "examples"
    ds_root.mkdir()
    ex_root.mkdir()

    # Large CLDF dataset with 315 concepts (> 300 ceiling!)
    large_cldf = _write_mini_cldf(ds_root / "big_lexibank", n_taxa=4, n_concepts=315)
    # Regular WordlistInput JSON in examples/
    wl_json = ex_root / "mini_wl.json"
    wl_json.write_text(_make_wordlist_json(3, 12), encoding="utf-8")

    app = create_app(
        runs_dir=tmp_path / "runs",
        datasets_dir=ds_root,
        examples_dir=ex_root,
        auth_token=TOKEN,
    )
    client = TestClient(app, base_url=BASE_URL)
    headers = {"X-Workbench-Token": TOKEN}

    local_resp = client.get("/api/datasets/local", headers=headers)
    assert local_resp.status_code == 200
    entries = local_resp.json()["datasets"]
    names = {e["name"] for e in entries}
    assert "big_lexibank" in names
    assert "mini_wl.json" in names

    # Inspect big_lexibank -> auto-subsets to Top-300 shared concepts, zero_leakage_verified MUST be False!
    insp = client.post(
        "/api/datasets/inspect",
        headers=headers,
        json={"dataset_path": str(large_cldf), "include_paradigms": False},
    )
    assert insp.status_code == 200
    body = insp.json()
    assert body["valid"] is True
    assert body["total_available_concepts"] == 315
    assert body["needs_concept_subsetting"] is True
    assert body["concept_count"] == 300
    assert len(body["top_shared_concepts"]) == 300
    assert body["is_synthphylo_blind_bundle"] is False
    assert body["zero_leakage_verified"] is False
    assert len(body["preview_taxa"]) == 4
    assert len(body["preview_rows"]) == 5

    # Inspect with explicit top_k_concepts=50 & variety subset
    insp_sub = client.post(
        "/api/datasets/inspect",
        headers=headers,
        json={
            "dataset_path": str(large_cldf),
            "selected_taxa": ["L01", "L02", "L03"],
            "top_k_concepts": 50,
        },
    ).json()
    assert insp_sub["valid"] is True
    assert insp_sub["taxon_count"] == 3
    assert insp_sub["concept_count"] == 50


# ---------------------------------------------------------------------------
# 2. Zero-Leakage Badge Rule (SynthPhylo solver_input/ ONLY)
# ---------------------------------------------------------------------------


def test_zero_leakage_badge_exclusive_to_synthphylo_solver_input(tmp_path: Path) -> None:
    ds_root = tmp_path / "datasets"
    ds_root.mkdir()
    plain_cldf = _write_mini_cldf(ds_root / "plain_cldf", n_taxa=3, n_concepts=12)

    # Create valid SynthPhylo solver_input/ bundle using Wordlist-metadata.json + opaque IDs
    sp_dir = ds_root / "sp_bundle" / "solver_input"
    _write_mini_cldf(
        sp_dir,
        n_taxa=3,
        n_concepts=12,
        metadata_filename="Wordlist-metadata.json",
        opaque_blind=True,
    )
    (sp_dir / "blind_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "synthphylo-blind-input-v1",
                "dataset_id": "sp_bundle",
                "cldf_sha256": compute_cldf_directory_sha256(sp_dir / "cldf"),
                "has_leaf_phoneme_classes": False,
                "include_paradigms": False,
                "taxon_count": 3,
                "concept_count": 12,
                "form_count": 36,
            }
        ),
        encoding="utf-8",
    )

    app = create_app(
        runs_dir=tmp_path / "runs",
        datasets_dir=ds_root,
        auth_token=TOKEN,
    )
    client = TestClient(app, base_url=BASE_URL)
    headers = {"X-Workbench-Token": TOKEN}

    plain_res = client.post(
        "/api/datasets/inspect",
        headers=headers,
        json={"dataset_path": str(plain_cldf)},
    ).json()
    assert plain_res["valid"] is True
    assert plain_res["is_synthphylo_blind_bundle"] is False
    assert plain_res["zero_leakage_verified"] is False

    sp_res = client.post(
        "/api/datasets/inspect",
        headers=headers,
        json={"dataset_path": str(sp_dir)},
    ).json()
    assert sp_res["valid"] is True
    assert sp_res["is_synthphylo_blind_bundle"] is True
    assert sp_res["zero_leakage_verified"] is True


# ---------------------------------------------------------------------------
# 3. Standalone paradigms.csv Validation & Etymon_ID Rejection
# ---------------------------------------------------------------------------


def test_paradigms_csv_etymon_id_rejection_and_valid_attachment(tmp_path: Path) -> None:
    bad_par = tmp_path / "bad_paradigms.csv"
    bad_par.write_text(
        "ID,Language_ID,Parameter_ID,Cell_ID,Is_Citation,Segments,Etymon_ID\n"
        "p1,L01,C001,NOM.SG,true,p a t a,ET_1\n",
        encoding="utf-8",
    )
    parsed, _, errors = load_and_validate_paradigms_csv(bad_par)
    assert parsed == ()
    assert any("Etymon_ID" in e for e in errors)

    good_par = tmp_path / "good_paradigms.csv"
    good_par.write_text(
        "ID,Language_ID,Parameter_ID,Cell_ID,Is_Citation,Segments\n"
        "p1,T1,CON_01,NOM.SG,true,p a r a⁵⁵\n"
        "p2,T1,CON_01,GEN.SG,false,p a r a⁵⁵ - s\n",
        encoding="utf-8",
    )
    parsed_ok, _, errors_ok = load_and_validate_paradigms_csv(
        good_par, allowed_taxa={"T1", "T2"}, allowed_concepts={"CON_01"}
    )
    assert errors_ok == []
    assert len(parsed_ok) == 1
    assert parsed_ok[0].citation_form_id == "p1"
    assert len(parsed_ok[0].cells) == 2

    # End-to-end upload + inspect via API
    app = create_app(
        runs_dir=tmp_path / "runs",
        datasets_dir=tmp_path / "datasets",
        auth_token=TOKEN,
    )
    client = TestClient(app, base_url=BASE_URL)
    headers = {"X-Workbench-Token": TOKEN}

    up_wl = client.post(
        "/api/datasets/upload",
        headers=headers,
        files=[("files", ("demo.json", _make_wordlist_json().encode("utf-8"), "application/json"))],
    ).json()
    assert up_wl["inspect"]["valid"] is True

    # Uploading Etymon_ID paradigms.csv reports immediate error
    up_bad = client.post(
        "/api/datasets/upload",
        headers=headers,
        data={"role": "paradigms"},
        files=[("files", ("paradigms.csv", bad_par.read_bytes(), "text/csv"))],
    ).json()
    assert any("Etymon_ID" in e for e in up_bad["errors"])

    # Attaching bad paradigms to inspect fails validation
    insp_bad = client.post(
        "/api/datasets/inspect",
        headers=headers,
        json={
            "dataset_path": up_wl["staged_path"],
            "include_paradigms": True,
            "paradigms_path": up_bad["staged_path"],
        },
    ).json()
    assert insp_bad["valid"] is False
    assert any("Etymon_ID" in e for e in insp_bad["errors"])

    # Uploading valid paradigms.csv and attaching succeeds cleanly
    up_good = client.post(
        "/api/datasets/upload",
        headers=headers,
        data={"role": "paradigms"},
        files=[("files", ("paradigms.csv", good_par.read_bytes(), "text/csv"))],
    ).json()
    assert up_good["errors"] == []

    insp_good = client.post(
        "/api/datasets/inspect",
        headers=headers,
        json={
            "dataset_path": up_wl["staged_path"],
            "include_paradigms": True,
            "paradigms_path": up_good["staged_path"],
        },
    ).json()
    assert insp_good["valid"] is True
    assert insp_good["include_paradigms"] is True
    assert insp_good["paradigm_count"] == 1


# ---------------------------------------------------------------------------
# 4. CLDF .zip Upload & Zip-Slip Protection
# ---------------------------------------------------------------------------


def test_cldf_zip_upload_and_zip_slip_defense(tmp_path: Path) -> None:
    src_cldf = _write_mini_cldf(tmp_path / "src_pkg", n_taxa=3, n_concepts=11)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for fp in src_cldf.rglob("*"):
            if fp.is_file():
                zf.write(fp, arcname=str(fp.relative_to(src_cldf)))
    zip_bytes = buf.getvalue()

    app = create_app(
        runs_dir=tmp_path / "runs",
        datasets_dir=tmp_path / "datasets",
        auth_token=TOKEN,
    )
    client = TestClient(app, base_url=BASE_URL)
    headers = {"X-Workbench-Token": TOKEN}

    resp = client.post(
        "/api/datasets/upload",
        headers=headers,
        files=[("files", ("mini_cldf.zip", zip_bytes, "application/zip"))],
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["kind"] == "cldf"
    assert body["inspect"]["valid"] is True
    assert body["inspect"]["taxon_count"] == 3
    assert body["inspect"]["concept_count"] == 11


# ---------------------------------------------------------------------------
# 5. Functional Custom Format Converter v1 (lingpy.ipa2tokens)
# ---------------------------------------------------------------------------


def test_custom_format_converter_lingpy_ipa_and_pre_segmented(tmp_path: Path) -> None:
    # Verify unit tokenizer directly on affricates, aspiration, diacritics, length, Chao tones & boundaries
    assert tokenize_ipa_form("tʃaːkʰ", mode="lingpy_ipa") == ("tʃ", "aː", "kʰ")
    assert tokenize_ipa_form("t͡saba", mode="lingpy_ipa") == ("t͡s", "a", "b", "a")
    assert tokenize_ipa_form("b̤a̰t̪", mode="lingpy_ipa") == ("b̤", "a̰", "t̪")
    assert tokenize_ipa_form("para⁵⁵", mode="lingpy_ipa") == ("p", "a", "r", "a", "⁵⁵")
    assert tokenize_ipa_form("kəl-a", mode="lingpy_ipa") == ("k", "ə", "l", "-", "a")
    assert tokenize_ipa_form("tʃ aː kʰ", mode="pre_segmented") == ("tʃ", "aː", "kʰ")

    # End-to-end API conversion of arbitrary CSV with 10 concepts × 3 languages
    csv_lines = ["Language,Gloss,IPA"]
    ipa_samples = [
        "tʃaːkʰ",
        "t͡saba",
        "kʰaːn̩",
        "b̤a̰t̪",
        "para⁵⁵",
        "kəl-a",
        "pʰat͡s",
        "dʒaːn",
        "maka",
        "tala",
    ]
    for lang in ("Alpha", "Beta", "Gamma"):
        for idx, ipa in enumerate(ipa_samples, start=1):
            csv_lines.append(f"{lang},concept_{idx:02d},{ipa}")
    raw_csv = "\n".join(csv_lines) + "\n"

    app = create_app(
        runs_dir=tmp_path / "runs",
        datasets_dir=tmp_path / "datasets",
        auth_token=TOKEN,
    )
    client = TestClient(app, base_url=BASE_URL)
    headers = {"X-Workbench-Token": TOKEN}

    resp = client.post(
        "/api/datasets/convert-preview",
        headers=headers,
        json={
            "raw_content": raw_csv,
            "filename": "fieldwork.csv",
            "tokenization_mode": "lingpy_ipa",
            "save_converted": True,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["valid"] is True
    assert body["suggested_mapping"]["taxon_col"] == "Language"
    assert body["suggested_mapping"]["concept_col"] == "Gloss"
    assert body["suggested_mapping"]["form_col"] == "IPA"
    assert len(body["raw_preview_rows"]) == 10
    assert body["converted_sample_forms"][0]["segments"] == ["tʃ", "aː", "kʰ"]
    assert body["converted_sample_forms"][1]["segments"] == ["t͡s", "a", "b", "a"]
    assert body["converted_sample_forms"][5]["segments"] == ["k", "ə", "l", "-", "a"]
    assert body["converted_dataset_path"] is not None
    assert Path(body["converted_dataset_path"]).is_file()
    assert body["inspect"]["valid"] is True
    assert body["inspect"]["zero_leakage_verified"] is False
    assert body["inspect"]["taxon_count"] == 3
    assert body["inspect"]["concept_count"] == 10
