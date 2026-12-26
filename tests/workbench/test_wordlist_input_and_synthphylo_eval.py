"""Tests for WordlistInput provenance, cognate-free CLDF ingestion, zero-leakage isolation, and SynthPhylo evaluation."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pycldf
import pydantic
import pytest

from cognate_reconstruction.evaluation.synthphylo_eval import (
    SYNTHPHYLO_EVAL_SCHEMA_VERSION,
    InferredBorrowing,
    InferredCognateSpan,
    InferredOrthographyEmendation,
    InferredPromotedProtoRevision,
    InferredSemanticShift,
    SynthPhyloRunSubmission,
    compare_paired_paradigm_runs,
    evaluate_synthphylo_reconstruction,
)
from cognate_reconstruction.evaluation.synthphylo_rules import (
    InferredBranchRule,
    RuleFormChange,
    evaluate_branch_rules_axis,
    hungarian_max_weight_matching,
    kendall_tau_b,
)
from cognate_reconstruction.ingestion.cldf import (
    CLDFIngestionError,
    load_cldf_dataset,
    load_cldf_wordlist_input,
)
from cognate_reconstruction.ingestion.synthphylo import (
    SynthPhyloOracleNodeConceptSummary,
    SynthPhyloOracleSummary,
    compute_cldf_directory_sha256,
    load_synthphylo_solver_input,
    load_synthphylo_truth_bundle,
    verify_zero_leakage_bundle,
)
from cognate_reconstruction.schemas.lexicon import LexicalForm
from cognate_reconstruction.schemas.phoneme_classes import (
    PhonemeClassDefinition,
    PhonemeClassFileSpec,
    PhonemeEntrySpec,
)
from cognate_reconstruction.schemas.wordlist_input import (
    InitialPromptPriors,
    InputForm,
    LexemeParadigm,
    ParadigmCellForm,
    PartialStructuredPriors,
    TaxonSpec,
    WordlistInput,
    lexicons_to_wordlist_input,
    wordlist_input_to_lexicons,
)


def _sample_concepts(n: int = 12) -> tuple[str, ...]:
    return tuple(f"CONCEPT_{i:03d}" for i in range(1, n + 1))


def _write_minimal_cognate_free_cldf(
    target_dir: Path,
    *,
    dataset_id: str = "TEST_COG_FREE",
    num_concepts: int = 12,
    include_paradigms: bool = False,
    include_loans: bool = False,
    include_trees: bool = False,
    include_etymon_in_paradigms: bool = False,
) -> Path:
    cldf_dir = target_dir / "cldf"
    cldf_dir.mkdir(parents=True, exist_ok=True)
    ds = pycldf.Wordlist.in_dir(cldf_dir)
    ds.properties["dc:identifier"] = dataset_id
    ds.properties["dc:title"] = "Blind lexical wordlist"
    ds.add_component("LanguageTable")
    ds.remove_columns(
        "LanguageTable",
        "Latitude",
        "Longitude",
        "ISO639P3code",
        "Glottocode",
        "Macroarea",
    )
    ds.add_component("ParameterTable")
    ds.remove_columns("ParameterTable", "Description", "ColumnSpec")
    ds.remove_columns("FormTable", "Comment", "Source")

    if include_loans:
        ds.add_columns("FormTable", {"name": "Loan", "datatype": "boolean"})
    if include_trees:
        ds.add_table(
            "trees.csv",
            {"name": "ID", "datatype": "string", "required": True},
            {"name": "Name", "datatype": "string", "required": True},
            {"name": "Newick", "datatype": "string", "required": True},
            primaryKey="ID",
        )
    if include_paradigms:
        par_cols: list[dict[str, object]] = [
            {"name": "ID", "datatype": "string", "required": True},
            {"name": "Language_ID", "datatype": "string", "required": True},
            {"name": "Parameter_ID", "datatype": "string", "required": True},
            {"name": "Cell_ID", "datatype": "string", "required": True},
            {"name": "Is_Citation", "datatype": "boolean", "required": True},
            {"name": "Form", "datatype": "string", "required": True},
            {"name": "Segments", "datatype": "string", "separator": " ", "required": True},
        ]
        if include_etymon_in_paradigms:
            par_cols.append({"name": "Etymon_ID", "datatype": "string", "required": True})
        ds.add_table("paradigms.csv", *par_cols, primaryKey="ID")
        ds.add_foreign_key("paradigms.csv", "Language_ID", "languages.csv", "ID")
        ds.add_foreign_key("paradigms.csv", "Parameter_ID", "parameters.csv", "ID")

    concepts = _sample_concepts(num_concepts)
    langs = ["L01", "L02", "L03", "L04"]
    lang_rows = [{"ID": lid, "Name": lid} for lid in langs]
    param_rows = [{"ID": cid, "Name": cid} for cid in concepts]
    form_rows: list[dict[str, object]] = []
    par_rows: list[dict[str, object]] = []

    for lid in langs:
        for idx, cid in enumerate(concepts, start=1):
            segs = ["p", "a", "t", "a"] if lid in {"L01", "L02"} else ["f", "a", "s", "a"]
            row: dict[str, object] = {
                "ID": f"F_{lid}_{cid}_01",
                "Language_ID": lid,
                "Parameter_ID": cid,
                "Form": "".join(segs),
                "Segments": segs,
            }
            if include_loans:
                row["Loan"] = (lid == "L01" and idx == 1)
            form_rows.append(row)
            if include_paradigms and idx <= 2:
                for c_idx, (cell_id, is_cit, cell_segs) in enumerate(
                    [("CELL_01", True, segs), ("CELL_02", False, [*segs, "-", "n", "i"])],
                    start=1,
                ):
                    prow: dict[str, object] = {
                        "ID": f"P_{lid}_{cid}_{cell_id}",
                        "Language_ID": lid,
                        "Parameter_ID": cid,
                        "Cell_ID": cell_id,
                        "Is_Citation": is_cit,
                        "Form": "".join(s for s in cell_segs if s != "-"),
                        "Segments": cell_segs,
                    }
                    if include_etymon_in_paradigms:
                        prow["Etymon_ID"] = f"COG_{idx:04d}"
                    par_rows.append(prow)

    payload: dict[str, list[dict[str, object]]] = {
        "LanguageTable": lang_rows,
        "ParameterTable": param_rows,
        "FormTable": form_rows,
    }
    if include_trees:
        payload["trees.csv"] = [
            {"ID": "T01", "Name": "TEST", "Newick": "((L01,L02)N01,(L03,L04)N02)N00;"}
        ]
    if include_paradigms:
        payload["paradigms.csv"] = par_rows

    ds.write(**payload)
    return cldf_dir / "Wordlist-metadata.json"


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _build_synthetic_blind_bundle_for_eval(bundle_root: Path) -> Path:
    """Create a complete zero-leakage blind bundle (solver_input/ + truth/) with zero cross-repo imports.

    True topology: ``((T_A,T_B)N_West,(T_C,T_D)N_East)N_Root;``
    Shuffled solver leaf IDs (including intentional permutation collision L01<->L02 style):
      L01 -> T_B, L02 -> T_D, L03 -> T_A, L04 -> T_C
    """
    solver_dir = bundle_root / "solver_input"
    truth_dir = bundle_root / "truth"
    cldf_truth_dir = truth_dir / "cldf_truth"
    solver_dir.mkdir(parents=True, exist_ok=True)
    cldf_truth_dir.mkdir(parents=True, exist_ok=True)

    blind_leaf_id_map = {
        "L01": "T_B",
        "L02": "T_D",
        "L03": "T_A",
        "L04": "T_C",
    }
    raw_to_blind_leaf = {v: k for k, v in blind_leaf_id_map.items()}

    concepts = _sample_concepts(12)
    # Construct proto-lexicons & leaves matching canonical counterbleeding & loan strata
    # N_Root -> N_West: W1 (p > f), W2 (t > θ), W3 (q > k)
    # N_West -> T_A: A1 (θ > ð / V _ V, t=1.0) >> A2 (V > Ø / _ #, t=2.0) >> A3 (k > ʃ / _ i, t=3.0)
    # N_West -> T_B: B1 (θ > t / _ #, t=1.2)
    # N_Root -> N_East: E1 (t > s, t=0.5), E2 (q > χ, t=0.8)
    # N_East -> T_C: C1 (k > ʃ / _ i, t=2.2)
    root_forms: dict[str, tuple[str, ...]] = {
        "CONCEPT_001": ("p", "a", "t", "a"),       # West: f a θ a -> T_A: f a ð (A1>>A2!), T_B: f a θ a; East: p a s a
        "CONCEPT_002": ("m", "o", "t", "u"),       # West: m o θ u -> T_A: m o ð (A1>>A2!), T_B: m o θ u; East: m o s u
        "CONCEPT_003": ("k", "i", "n", "a"),       # West: k i n a -> T_A: ʃ i n (A2, A3), T_B: k i n a; East: k i n a -> T_C: ʃ i n a
        "CONCEPT_004": ("q", "a", "l", "u"),       # West: k a l u -> T_A: k a l (shifted to C005!), T_B: k a l u; East: χ a l u
        "CONCEPT_005": ("p", "u", "n", "a"),       # Semantic shift in T_A: T_A uses reflex of C004 ("k a l")
        "CONCEPT_006": ("p", "i", "s", "a"),       # Late internal loan in T_A from T_C at t=2.5 (after A2!)
        "CONCEPT_007": ("p", "a", "t", "i"),       # Early cryptic loan in T_A from T_C at t=1.5 (between A1=1.0 and A2=2.0!)
        "CONCEPT_008": ("t", "a", "n", "a"),       # External substrate loan in T_B at t=2.8
        "CONCEPT_009": ("k", "a", "m", "a"),       # Wanderwort loan in T_D from T_B at t=2.6
        "CONCEPT_010": ("f", "a", "n", "-", "t", "a"),  # Explicit morpheme boundary (at phonetic index 2)
        "CONCEPT_011": ("m", "a", "l", "n", "i"),  # Fused morpheme boundary (slices 1:3 + 4:5 -> fused at phonetic idx 2!)
        "CONCEPT_012": ("p", "a", "k", "a", "⁵⁵"), # Clean vs typo form (T_B has noise slip) + tone for suprasegmental-stripped!
    }
    west_forms: dict[str, tuple[str, ...]] = {
        "CONCEPT_001": ("f", "a", "θ", "a"),
        "CONCEPT_002": ("m", "o", "θ", "u"),
        "CONCEPT_003": ("k", "i", "n", "a"),
        "CONCEPT_004": ("k", "a", "l", "u"),
        "CONCEPT_005": ("f", "u", "n", "a"),
        "CONCEPT_006": ("f", "i", "s", "a"),
        "CONCEPT_007": ("f", "a", "θ", "i"),
        "CONCEPT_008": ("θ", "a", "n", "a"),
        "CONCEPT_009": ("k", "a", "m", "a"),
        "CONCEPT_010": ("f", "a", "n", "-", "θ", "a"),
        "CONCEPT_011": ("m", "a", "l", "n", "i"),
        "CONCEPT_012": ("f", "a", "k", "a", "⁵⁵"),
    }
    east_forms: dict[str, tuple[str, ...]] = {
        "CONCEPT_001": ("p", "a", "s", "a"),
        "CONCEPT_002": ("m", "o", "s", "u"),
        "CONCEPT_003": ("k", "i", "n", "a"),
        "CONCEPT_004": ("χ", "a", "l", "u"),
        "CONCEPT_005": ("p", "u", "n", "a"),
        "CONCEPT_006": ("p", "i", "s", "a"),
        "CONCEPT_007": ("p", "a", "s", "i"),
        "CONCEPT_008": ("s", "a", "n", "a"),
        "CONCEPT_009": ("k", "a", "m", "a"),
        "CONCEPT_010": ("p", "a", "n", "-", "s", "a"),
        "CONCEPT_011": ("m", "a", "l", "n", "i"),
        "CONCEPT_012": ("p", "a", "k", "a", "⁵⁵"),
    }

    leaf_forms_spec: dict[tuple[str, str], tuple[str, ...]] = {}
    for cid in concepts:
        # T_A
        if cid == "CONCEPT_001":
            leaf_forms_spec[("T_A", cid)] = ("f", "a", "ð")
        elif cid == "CONCEPT_002":
            leaf_forms_spec[("T_A", cid)] = ("m", "o", "ð")
        elif cid == "CONCEPT_003":
            leaf_forms_spec[("T_A", cid)] = ("ʃ", "i", "n")
        elif cid == "CONCEPT_004":
            leaf_forms_spec[("T_A", cid)] = ("n", "e", "p")  # replaced in C004
        elif cid == "CONCEPT_005":
            leaf_forms_spec[("T_A", cid)] = ("k", "a", "l")  # semantic shift from C004!
        elif cid == "CONCEPT_006":
            leaf_forms_spec[("T_A", cid)] = ("p", "i", "s", "a")  # late_internal loan from T_C!
        elif cid == "CONCEPT_007":
            leaf_forms_spec[("T_A", cid)] = ("p", "a", "s")  # early_cryptic loan from T_C (underwent A2 apocope!)
        else:
            leaf_forms_spec[("T_A", cid)] = west_forms[cid]
        # T_B
        if cid == "CONCEPT_008":
            leaf_forms_spec[("T_B", cid)] = ("z", "u", "r", "a")  # external_substrate loan
        elif cid == "CONCEPT_012":
            leaf_forms_spec[("T_B", cid)] = ("f", "a", "x", "a", "⁵⁵")  # noise slip
        else:
            leaf_forms_spec[("T_B", cid)] = west_forms[cid]
        # T_C
        if cid == "CONCEPT_003":
            leaf_forms_spec[("T_C", cid)] = ("ʃ", "i", "n", "a")
        else:
            leaf_forms_spec[("T_C", cid)] = east_forms[cid]
        # T_D
        if cid == "CONCEPT_009":
            leaf_forms_spec[("T_D", cid)] = ("k", "a", "m", "a")  # wanderwort from T_B
        else:
            leaf_forms_spec[("T_D", cid)] = east_forms[cid]

    # Write solver_input/cldf
    cldf_dir = solver_dir / "cldf"
    cldf_dir.mkdir(parents=True, exist_ok=True)
    ds = pycldf.Wordlist.in_dir(cldf_dir)
    ds.properties["dc:identifier"] = "SYNTH_EVAL_V2"
    ds.properties["dc:title"] = "Blind lexical wordlist"
    ds.add_component("LanguageTable")
    ds.remove_columns(
        "LanguageTable",
        "Latitude",
        "Longitude",
        "ISO639P3code",
        "Glottocode",
        "Macroarea",
    )
    ds.add_component("ParameterTable")
    ds.remove_columns("ParameterTable", "Description", "ColumnSpec")
    ds.remove_columns("FormTable", "Comment", "Source")

    lang_rows = [{"ID": lid, "Name": lid} for lid in sorted(blind_leaf_id_map)]
    param_rows = [{"ID": cid, "Name": cid} for cid in concepts]
    solver_form_rows: list[dict[str, object]] = []
    truth_loan_rows: list[dict[str, object]] = []
    truth_cog_rows: list[dict[str, object]] = []
    blind_form_id_map: dict[str, str] = {}
    blind_cog_map: dict[str, str] = {}

    loan_lookup = {
        ("T_A", "CONCEPT_006"): "EV_LOAN_LATE",
        ("T_A", "CONCEPT_007"): "EV_LOAN_EARLY",
        ("T_B", "CONCEPT_008"): "EV_LOAN_EXT",
        ("T_D", "CONCEPT_009"): "EV_LOAN_WANDER",
    }

    cog_counter = 1
    etymon_to_cog: dict[str, str] = {}

    def _cog_for(raw_et: str) -> str:
        nonlocal cog_counter
        if raw_et not in etymon_to_cog:
            cid_str = f"COG_{cog_counter:04d}"
            cog_counter += 1
            etymon_to_cog[raw_et] = cid_str
            blind_cog_map[cid_str] = raw_et
        return etymon_to_cog[raw_et]

    for blind_lid in sorted(blind_leaf_id_map):
        raw_lid = blind_leaf_id_map[blind_lid]
        for cid in concepts:
            segs = leaf_forms_spec[(raw_lid, cid)]
            blind_fid = f"F_{blind_lid}_{cid}_01"
            raw_fid = f"RAW_{raw_lid}_{cid}"
            blind_form_id_map[blind_fid] = raw_fid
            solver_form_rows.append(
                {
                    "ID": blind_fid,
                    "Language_ID": blind_lid,
                    "Parameter_ID": cid,
                    "Form": "".join(s for s in segs if s not in {"+", "-"}),
                    "Segments": list(segs),
                }
            )
            ev_id = loan_lookup.get((raw_lid, cid), "")
            truth_loan_rows.append(
                {
                    "Form_ID": blind_fid,
                    "Raw_Form_ID": raw_fid,
                    "Language_ID": blind_lid,
                    "Raw_Language_ID": raw_lid,
                    "Parameter_ID": cid,
                    "Loan": "true" if ev_id else "false",
                    "Loan_Event_ID": ev_id,
                    "Segments": " ".join(segs),
                }
            )

            # Determine true morpheme slices & etymons
            if cid == "CONCEPT_010":
                # Explicit boundary at index 4 ("-") -> slices 1:3 and 5:6
                et1 = "ETY_010_STEM"
                et2 = "ETY_AFFIX_TA"
                truth_cog_rows.append(
                    {
                        "ID": f"COG_{blind_fid}_01",
                        "Form_ID": blind_fid,
                        "Raw_Form_ID": raw_fid,
                        "Cognateset_ID": _cog_for(et1),
                        "Raw_Etymon_ID": et1,
                        "Segment_Slice": "1:3",
                        "Doubt": "false",
                    }
                )
                truth_cog_rows.append(
                    {
                        "ID": f"COG_{blind_fid}_02",
                        "Form_ID": blind_fid,
                        "Raw_Form_ID": raw_fid,
                        "Cognateset_ID": _cog_for(et2),
                        "Raw_Etymon_ID": et2,
                        "Segment_Slice": "5:6",
                        "Doubt": "false",
                    }
                )
            elif cid == "CONCEPT_011":
                # Fused boundary between 1:3 and 4:5 (no '-' in surface segs!)
                et1 = "ETY_011_STEM"
                et2 = "ETY_AFFIX_NI"
                truth_cog_rows.append(
                    {
                        "ID": f"COG_{blind_fid}_01",
                        "Form_ID": blind_fid,
                        "Raw_Form_ID": raw_fid,
                        "Cognateset_ID": _cog_for(et1),
                        "Raw_Etymon_ID": et1,
                        "Segment_Slice": "1:3",
                        "Doubt": "false",
                    }
                )
                truth_cog_rows.append(
                    {
                        "ID": f"COG_{blind_fid}_02",
                        "Form_ID": blind_fid,
                        "Raw_Form_ID": raw_fid,
                        "Cognateset_ID": _cog_for(et2),
                        "Raw_Etymon_ID": et2,
                        "Segment_Slice": "4:5",
                        "Doubt": "false",
                    }
                )
            else:
                if raw_lid == "T_A" and cid == "CONCEPT_004":
                    raw_et = "ETY_COIN_TA_004"
                elif raw_lid == "T_A" and cid == "CONCEPT_005":
                    raw_et = "ETY_CONCEPT_004"  # cross-concept shift from C004!
                elif raw_lid == "T_B" and cid == "CONCEPT_008":
                    raw_et = "ETY_EXTLOAN_008"
                else:
                    raw_et = f"ETY_{cid}"
                truth_cog_rows.append(
                    {
                        "ID": f"COG_{blind_fid}_01",
                        "Form_ID": blind_fid,
                        "Raw_Form_ID": raw_fid,
                        "Cognateset_ID": _cog_for(raw_et),
                        "Raw_Etymon_ID": raw_et,
                        "Segment_Slice": f"1:{len(segs)}",
                        "Doubt": "false",
                    }
                )

    ds.write(
        LanguageTable=lang_rows,
        ParameterTable=param_rows,
        FormTable=solver_form_rows,
    )

    # Write solver_input/leaf_phoneme_classes.json strictly from leaf surface tokens (NO *q!)
    leaf_tokens = sorted(
        {
            tok
            for row in solver_form_rows
            for tok in row["Segments"]  # type: ignore[union-attr]
            if tok not in {"+", "-", "⁵⁵"}
        }
    )
    assert "q" not in leaf_tokens
    vowels = [t for t in leaf_tokens if t in {"a", "e", "i", "o", "u"}]
    leaf_pc_payload = {
        "schema_version": "phoneme-classes-v1",
        "family_id": "SYNTH_EVAL_V2",
        "classes": [
            {
                "class_id": "VOWEL",
                "features": ["+syllabic"],
                "members": vowels,
                "scope_node_ids": [],
                "description": "Leaf-attested vowels",
            }
        ],
        "phonemes": [
            {"token": tok, "classes": [], "features": [], "scope_node_ids": []}
            for tok in leaf_tokens
        ],
    }
    (solver_dir / "leaf_phoneme_classes.json").write_text(
        json.dumps(leaf_pc_payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    cldf_sha = compute_cldf_directory_sha256(cldf_dir)
    (solver_dir / "blind_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "synthphylo-blind-input-v1",
                "dataset_id": "SYNTH_EVAL_V2",
                "taxon_count": 4,
                "concept_count": 12,
                "form_count": len(solver_form_rows),
                "include_paradigms": False,
                "has_leaf_phoneme_classes": True,
                "cldf_sha256": cldf_sha,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    # Write truth/ files
    true_newick = "((T_A:1.0,T_B:1.0)N_West:1.0,(T_C:1.0,T_D:1.0)N_East:1.0)N_Root;"
    (truth_dir / "tree.nwk").write_text(true_newick + "\n", encoding="utf-8")

    _write_csv(
        cldf_truth_dir / "trees.csv",
        ["ID", "Name", "Description", "Newick"],
        [{"ID": "T01", "Name": "SYNTH_EVAL_V2", "Description": "True tree", "Newick": true_newick}],
    )
    _write_csv(
        cldf_truth_dir / "cognates.csv",
        ["ID", "Form_ID", "Raw_Form_ID", "Cognateset_ID", "Raw_Etymon_ID", "Segment_Slice", "Doubt"],
        truth_cog_rows,
    )
    _write_csv(
        cldf_truth_dir / "forms_loans.csv",
        ["Form_ID", "Raw_Form_ID", "Language_ID", "Raw_Language_ID", "Parameter_ID", "Loan", "Loan_Event_ID", "Segments"],
        truth_loan_rows,
    )
    _write_csv(
        cldf_truth_dir / "paradigms_etymons.csv",
        ["ID", "Language_ID", "Raw_Language_ID", "Parameter_ID", "Cell_ID", "Raw_Cell_ID", "Is_Citation", "Etymon_ID", "Raw_Etymon_ID"],
        [],
    )

    # Proto lexicons (synthphylo-truth-v1.1)
    proto_forms_json: list[dict[str, object]] = []
    for nid, fmap in (
        ("N_Root", root_forms),
        ("N_West", west_forms),
        ("N_East", east_forms),
    ):
        for cid, toks in fmap.items():
            if cid == "CONCEPT_010":
                slices = [
                    {"morph_id": "m1", "etymon_id": "ETY_010_STEM", "role": "root", "start_index": 1, "end_index": 3, "tokens": list(toks[:3])},
                    {"morph_id": "m2", "etymon_id": "ETY_AFFIX_TA", "role": "suffix", "start_index": 5, "end_index": 6, "tokens": list(toks[4:6])},
                ]
            elif cid == "CONCEPT_011":
                slices = [
                    {"morph_id": "m1", "etymon_id": "ETY_011_STEM", "role": "root", "start_index": 1, "end_index": 3, "tokens": list(toks[:3])},
                    {"morph_id": "m2", "etymon_id": "ETY_AFFIX_NI", "role": "suffix", "start_index": 4, "end_index": 5, "tokens": list(toks[3:5])},
                ]
            else:
                slices = [
                    {"morph_id": "m1", "etymon_id": f"ETY_{cid}", "role": "root", "start_index": 1, "end_index": len(toks), "tokens": list(toks)},
                ]
            validity = "underdetermined" if (nid == "N_Root" and cid == "CONCEPT_004") else "validated_target"
            tie_alts = [list(toks), ["k", "a", "l", "u"]] if validity == "underdetermined" else []
            proto_forms_json.append(
                {
                    "form_id": f"PF_{nid}_{cid}",
                    "node_id": nid,
                    "concept_id": cid,
                    "cell_id": "citation",
                    "tokens": list(toks),
                    "morpheme_slices": slices,
                    "etymon_id": f"ETY_{cid}",
                    "gold_evidence_kind": "synthetic",
                    "validity_by_view": [
                        {
                            "regime": "blind_observed__subtree_only",
                            "view": "raw_tokens",
                            "validity": validity,
                            "note": None,
                            "tie_alternatives": tie_alts,
                        }
                    ],
                }
            )

    (truth_dir / "proto_lexicons.json").write_text(
        json.dumps(
            {
                "schema_version": "synthphylo-truth-v1.1",
                "family_id": "SYNTH_EVAL_V2",
                "dataset_id": "SYNTH_EVAL_V2",
                "root_node_id": "N_Root",
                "newick": true_newick,
                "proto_forms": proto_forms_json,
                "node_inventories": {
                    "N_Root": sorted({*leaf_tokens, "q"}),
                    "N_West": sorted(leaf_tokens),
                    "N_East": sorted(leaf_tokens),
                },
                "blind_leaf_id_map": blind_leaf_id_map,
                "blind_cognateset_map": blind_cog_map,
                "blind_form_id_map": blind_form_id_map,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    # Branch rules (synthphylo-truth-v1.1) with counterbleeding A1 >> A2 and independent A3!
    branch_rules_json = {
        "schema_version": "synthphylo-truth-v1.1",
        "family_id": "SYNTH_EVAL_V2",
        "rules": [
            {
                "rule_id": "W1",
                "branch_id": "N_Root->N_West",
                "step_order": 0,
                "time_from_root_ky": 0.3,
                "rule_family": "lenition",
                "operation": "substitute",
                "target_predicate": {"labial": "+", "continuant": "-", "voice": "-"},
                "feature_delta": {"continuant": "+"},
                "target_symbols": ["p"],
                "explicit_mapping": {"p": "f"},
                "dsl_projection": "p > f",
                "affected_form_count": 4,
            },
            {
                "rule_id": "W2",
                "branch_id": "N_Root->N_West",
                "step_order": 1,
                "time_from_root_ky": 0.5,
                "rule_family": "lenition",
                "operation": "substitute",
                "target_predicate": {"coronal": "+", "continuant": "-", "voice": "-"},
                "feature_delta": {"continuant": "+"},
                "target_symbols": ["t"],
                "explicit_mapping": {"t": "θ"},
                "dsl_projection": "t > θ",
                "affected_form_count": 5,
            },
            {
                "rule_id": "W3",
                "branch_id": "N_Root->N_West",
                "step_order": 2,
                "time_from_root_ky": 0.7,
                "rule_family": "merger_split",
                "operation": "substitute",
                "target_predicate": {"dorsal": "+", "high": "-", "continuant": "-"},
                "feature_delta": {"high": "+"},
                "target_symbols": ["q"],
                "explicit_mapping": {"q": "k"},
                "dsl_projection": "q > k",
                "caused_merger": True,
                "affected_form_count": 1,
            },
            {
                "rule_id": "A1",
                "branch_id": "N_West->T_A",
                "step_order": 0,
                "time_from_root_ky": 1.0,
                "rule_family": "lenition",
                "operation": "substitute",
                "target_predicate": {"coronal": "+", "continuant": "+", "voice": "-"},
                "feature_delta": {"voice": "+"},
                "left_context_predicate": {"syllabic": "+"},
                "right_context_predicate": {"syllabic": "+"},
                "syllable_position": "intervocalic",
                "target_symbols": ["θ"],
                "explicit_mapping": {"θ": "ð"},
                "dsl_projection": "θ > ð / $VOWEL _ $VOWEL",
                "referenced_class_ids": ["VOWEL"],
                "affected_form_count": 2,
            },
            {
                "rule_id": "A2",
                "branch_id": "N_West->T_A",
                "step_order": 1,
                "time_from_root_ky": 2.0,
                "rule_family": "deletion_epenthesis",
                "operation": "delete",
                "target_predicate": {"syllabic": "+"},
                "feature_delta": {},
                "syllable_position": "word_final",
                "target_symbols": ["a", "u"],
                "dsl_projection": "{a, u} > Ø / _ #",
                "affected_form_count": 3,
            },
            {
                "rule_id": "A3",
                "branch_id": "N_West->T_A",
                "step_order": 2,
                "time_from_root_ky": 3.0,
                "rule_family": "palatalization",
                "operation": "substitute",
                "target_predicate": {"dorsal": "+", "continuant": "-", "voice": "-"},
                "feature_delta": {"coronal": "+", "continuant": "+"},
                "right_context_predicate": {"syllabic": "+", "high": "+", "back": "-"},
                "target_symbols": ["k"],
                "explicit_mapping": {"k": "ʃ"},
                "dsl_projection": "k > ʃ / _ i",
                "affected_form_count": 1,
            },
            {
                "rule_id": "E1",
                "branch_id": "N_Root->N_East",
                "step_order": 0,
                "time_from_root_ky": 0.4,
                "rule_family": "lenition",
                "operation": "substitute",
                "target_predicate": {"coronal": "+", "continuant": "-", "voice": "-"},
                "feature_delta": {"continuant": "+", "strident": "+"},
                "target_symbols": ["t"],
                "explicit_mapping": {"t": "s"},
                "dsl_projection": "t > s",
                "affected_form_count": 5,
            },
            {
                "rule_id": "E2",
                "branch_id": "N_Root->N_East",
                "step_order": 1,
                "time_from_root_ky": 0.6,
                "rule_family": "lenition",
                "operation": "substitute",
                "target_predicate": {"dorsal": "+", "high": "-", "continuant": "-"},
                "feature_delta": {"continuant": "+"},
                "target_symbols": ["q"],
                "explicit_mapping": {"q": "χ"},
                "dsl_projection": "q > χ",
                "affected_form_count": 1,
            },
            {
                "rule_id": "C1",
                "branch_id": "N_East->T_C",
                "step_order": 0,
                "time_from_root_ky": 2.2,
                "rule_family": "palatalization",
                "operation": "substitute",
                "target_predicate": {"dorsal": "+", "continuant": "-", "voice": "-"},
                "feature_delta": {"coronal": "+", "continuant": "+"},
                "target_symbols": ["k"],
                "explicit_mapping": {"k": "ʃ"},
                "dsl_projection": "k > ʃ / _ i",
                "affected_form_count": 1,
            },
        ],
    }
    (truth_dir / "branch_rules.json").write_text(
        json.dumps(branch_rules_json, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    # Events (borrowing strata + rule events + semantic shift + noise slip)
    events_json = {
        "schema_version": "synthphylo-truth-v1.1",
        "family_id": "SYNTH_EVAL_V2",
        "events": [
            {
                "event_id": "EV_A1",
                "branch_id": "N_West->T_A",
                "step_order": 0,
                "time_from_root_ky": 1.0,
                "event_kind": "sound_change",
                "rule_id": "A1",
                "affected_concept_ids": ["CONCEPT_001", "CONCEPT_002"],
                "affected_form_ids": ["RAW_T_A_CONCEPT_001", "RAW_T_A_CONCEPT_002"],
                "details": {},
            },
            {
                "event_id": "EV_LOAN_EARLY",
                "branch_id": "N_West->T_A",
                "step_order": 1,
                "time_from_root_ky": 1.5,
                "event_kind": "borrowing",
                "donor_node_id": "T_C",
                "affected_concept_ids": ["CONCEPT_007"],
                "affected_form_ids": ["RAW_T_A_CONCEPT_007"],
                "details": {"is_cryptic": True, "loan_age_fraction": 0.50, "is_external_substrate": False},
            },
            {
                "event_id": "EV_A2",
                "branch_id": "N_West->T_A",
                "step_order": 2,
                "time_from_root_ky": 2.0,
                "event_kind": "sound_change",
                "rule_id": "A2",
                "affected_concept_ids": ["CONCEPT_001", "CONCEPT_002", "CONCEPT_003"],
                "affected_form_ids": ["RAW_T_A_CONCEPT_001", "RAW_T_A_CONCEPT_002", "RAW_T_A_CONCEPT_003"],
                "details": {},
            },
            {
                "event_id": "EV_LOAN_LATE",
                "branch_id": "N_West->T_A",
                "step_order": 3,
                "time_from_root_ky": 2.5,
                "event_kind": "borrowing",
                "donor_node_id": "T_C",
                "affected_concept_ids": ["CONCEPT_006"],
                "affected_form_ids": ["RAW_T_A_CONCEPT_006"],
                "details": {"is_cryptic": False, "loan_age_fraction": 0.15, "is_external_substrate": False},
            },
            {
                "event_id": "EV_LOAN_WANDER",
                "branch_id": "N_East->T_D",
                "step_order": 4,
                "time_from_root_ky": 2.6,
                "event_kind": "borrowing",
                "donor_node_id": "T_B",
                "affected_concept_ids": ["CONCEPT_009"],
                "affected_form_ids": ["RAW_T_D_CONCEPT_009"],
                "details": {"wanderwort_chain_id": "WW_01", "wanderwort_hop": 2},
            },
            {
                "event_id": "EV_LOAN_EXT",
                "branch_id": "N_West->T_B",
                "step_order": 5,
                "time_from_root_ky": 2.8,
                "event_kind": "borrowing",
                "donor_node_id": "EXT_SUBSTRATE",
                "affected_concept_ids": ["CONCEPT_008"],
                "affected_form_ids": ["RAW_T_B_CONCEPT_008"],
                "details": {"is_external_substrate": True},
            },
            {
                "event_id": "EV_A3",
                "branch_id": "N_West->T_A",
                "step_order": 6,
                "time_from_root_ky": 3.0,
                "event_kind": "sound_change",
                "rule_id": "A3",
                "affected_concept_ids": ["CONCEPT_003"],
                "affected_form_ids": ["RAW_T_A_CONCEPT_003"],
                "details": {},
            },
            {
                "event_id": "EV_SEM_SHIFT",
                "branch_id": "N_West->T_A",
                "step_order": 7,
                "time_from_root_ky": 2.9,
                "event_kind": "semantic_shift",
                "affected_concept_ids": ["CONCEPT_004", "CONCEPT_005"],
                "affected_form_ids": ["RAW_T_A_CONCEPT_005"],
                "details": {"source_concept_id": "CONCEPT_004", "target_concept_id": "CONCEPT_005"},
            },
            {
                "event_id": "EV_NOISE_SLIP",
                "branch_id": "N_West->T_B",
                "step_order": 8,
                "time_from_root_ky": 3.1,
                "event_kind": "noise",
                "affected_concept_ids": ["CONCEPT_012"],
                "affected_form_ids": ["RAW_T_B_CONCEPT_012"],
                "details": {"noise_kind": "transcription_slip"},
            },
        ],
    }
    (truth_dir / "events.json").write_text(
        json.dumps(events_json, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (truth_dir / "derivation_traces.json").write_text(
        json.dumps(
            {"schema_version": "synthphylo-truth-v1.1", "family_id": "SYNTH_EVAL_V2", "edges": []},
            indent=2,
        ),
        encoding="utf-8",
    )
    (truth_dir / "paradigms.json").write_text(
        json.dumps(
            {
                "schema_version": "synthphylo-truth-v1.1",
                "family_id": "SYNTH_EVAL_V2",
                "morphology_profile": "fusional",
                "paradigms": [],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Oracle with Level 0, Level I, Level II & ParadigmRecoverabilityComparison!
    oracle_records: list[dict[str, object]] = []
    for nid, fmap in (("N_Root", root_forms), ("N_West", west_forms), ("N_East", east_forms)):
        for cid in fmap:
            is_resolvable = (nid == "N_Root" and cid in {"CONCEPT_001", "CONCEPT_002"})
            is_underdet = (nid == "N_Root" and cid == "CONCEPT_004")
            oracle_records.append(
                {
                    "node_id": nid,
                    "concept_id": cid,
                    "level_0": {
                        "etymon_identifiable": True,
                        "num_competing_etymons": 1,
                        "etymon_tie_probability": 1.0,
                        "parallel_semantic_shift_homoplasy": False,
                        "fully_cognate_across_children": cid not in {"CONCEPT_004", "CONCEPT_006", "CONCEPT_008"},
                        "cognate_leaf_fraction": 1.0 if cid not in {"CONCEPT_004", "CONCEPT_006", "CONCEPT_008"} else 0.75,
                    },
                    "level_i_by_view": [
                        {
                            "regime": "blind_observed__subtree_only",
                            "view": "raw_tokens",
                            "candidate_inventory_size": 15,
                            "exact_fiber_size": 2 if is_underdet else 1,
                            "consistent_tie_upper_bound": 1.0,
                            "bayes_tie_expectation": 0.5 if is_underdet else 1.0,
                            "dominant_failure_modes": ["pan_clade_merger"] if is_underdet else ["identifiable"],
                            "recommended_validity": "underdetermined" if is_underdet else "validated_target",
                        }
                    ],
                    "level_ii_by_view": [
                        {
                            "regime": "blind_observed__subtree_only",
                            "view": "raw_tokens",
                            "sankoff_exact_match": False,
                            "sankoff_ned": 0.25,
                            "loo_ctmc_exact_match": False,
                            "loo_ctmc_ned": 0.20,
                            "loo_ctmc_posterior_of_truth": 0.60,
                            "bcubed_f1": 0.90,
                        }
                    ],
                    "paradigm_comparison": {
                        "citation_only_fiber_size": 2 if is_resolvable else 1,
                        "with_paradigms_fiber_size": 1,
                        "citation_only_loo_ctmc_posterior": 0.50 if is_resolvable else 0.95,
                        "with_paradigms_loo_ctmc_posterior": 0.98,
                        "paradigm_resolves_ambiguity": is_resolvable,
                    },
                }
            )

    (truth_dir / "identifiability_oracle.json").write_text(
        json.dumps(
            {
                "schema_version": "identifiability-oracle-v1",
                "family_id": "SYNTH_EVAL_V2",
                "dataset_id": "SYNTH_EVAL_V2",
                "k_max_alternatives": 4,
                "summaries": [],
                "records": oracle_records,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    return bundle_root


# ---------------------------------------------------------------------------
# WordlistInput, Cognate-Free CLDF, Zero-Leakage & SynthPhylo Evaluation Tests
# ---------------------------------------------------------------------------


def test_wordlist_input_rejects_leaked_phonemes_and_validates_provenance() -> None:
    """Validate 3-way provenance, NFC normalization, concept bounds, and zero-leakage phoneme classes."""
    concepts = _sample_concepts(12)
    taxa_ok = (
        TaxonSpec(taxon_id="L01", origin="attested"),
        TaxonSpec(
            taxon_id="Proto_West",
            origin="llm_reconstructed",
            subsession_id="s1",
            member_leaf_ids=("L02", "L03"),
            subsession_checkpoint_ref="runs/s1/checkpoint.json",
            promoted_inventory=("p", "a", "t"),
        ),
    )
    # Include NFD decomposed vowel ("a\u0303") to verify NFC normalization!
    forms_ok = (
        InputForm(
            form_id="L01:C1",
            taxon_id="L01",
            concept_id="CONCEPT_001",
            segments=("p", "a\u0303", "t", "a"),
            pos="noun",
            origin="attested",
        ),
        InputForm(
            form_id="Proto_West:C1:k1",
            taxon_id="Proto_West",
            concept_id="CONCEPT_001",
            segments=("p", "a", "t", "a"),
            origin="llm_reconstructed",
            candidate_rank=1,
            confidence=0.85,
            ambiguous_slots={1: ("a\u0303", "o")},
            witness_role="primary_proto",
            witness_support_count=2,
        ),
    )
    clean_pc = PhonemeClassFileSpec(
        family_id="TEST_WL",
        classes=(
            PhonemeClassDefinition(
                class_id="STOP",
                members=("p", "t"),
                scope_node_ids=("L01",),
            ),
        ),
        phonemes=(PhonemeEntrySpec(token="p"), PhonemeEntrySpec(token="a")),
    )
    wl = WordlistInput(
        dataset_id="TEST_WL",
        taxa=taxa_ok,
        concept_ids=concepts,
        forms=forms_ok,
        leaf_phoneme_classes=clean_pc,
        include_paradigms=False,
        partial_priors=PartialStructuredPriors(known_loan_form_ids=frozenset({"L01:C1"})),
        prompt_priors=InitialPromptPriors(free_text="Treat L01 as conservative."),
    )
    assert wl.schema_version == "wordlist-input-v1"
    assert wl.language_ids == ("L01", "Proto_West")
    assert wl.forms[0].segments[1] == "\u00e3"  # NFC normalized!
    assert wl.forms[1].ambiguous_slots[1][0] == "\u00e3"  # NFC normalized!

    # Positive check: all 3 provenance origins (attested, llm_reconstructed, human_steered) validate cleanly
    wl_three_way = WordlistInput(
        dataset_id="TEST_WL_3WAY",
        taxa=(
            *taxa_ok,
            TaxonSpec(
                taxon_id="Proto_Human",
                origin="human_steered",
                member_leaf_ids=("L01", "L02"),
                promoted_inventory=("p", "a", "t"),
            ),
        ),
        concept_ids=concepts,
        forms=(
            *forms_ok,
            InputForm(
                form_id="Proto_Human:C1",
                taxon_id="Proto_Human",
                concept_id="CONCEPT_001",
                segments=("p", "a", "t", "a"),
                origin="human_steered",
                candidate_rank=1,
                confidence=0.95,
                witness_role="primary_proto",
                witness_support_count=1,
            ),
        ),
    )
    assert wl_three_way.taxa_by_id["Proto_Human"].origin == "human_steered"

    # Roundtrip conversion bridge with LanguageLexicon / LexicalForm (pos preserved, omitted when None)
    lexicons = wordlist_input_to_lexicons(wl)
    assert len(lexicons) == 2
    assert lexicons[0].forms[0].pos == "noun"
    no_pos_lf = LexicalForm(
        form_id="F0", variety_id="L01", concept_id="CONCEPT_001", segments=("p", "a")
    )
    assert "pos" not in no_pos_lf.model_dump(mode="json")

    rebuilt_wl = lexicons_to_wordlist_input("TEST_WL", lexicons, concept_ids=concepts)
    assert rebuilt_wl.taxon_ids == ("L01", "Proto_West")

    # 1. Rejects leaked non-input phoneme (*q) in leaf_phoneme_classes
    leaked_pc = PhonemeClassFileSpec(
        family_id="TEST_WL",
        classes=(PhonemeClassDefinition(class_id="STOP", members=("p", "q", "t")),),
    )
    with pytest.raises(pydantic.ValidationError, match="Leaked non-input phonemes"):
        WordlistInput(
            dataset_id="TEST_WL",
            taxa=taxa_ok,
            concept_ids=concepts,
            forms=forms_ok,
            leaf_phoneme_classes=leaked_pc,
        )

    # 2. Rejects leaked internal scope_node_ids (N00)
    leaked_scope_pc = PhonemeClassFileSpec(
        family_id="TEST_WL",
        classes=(
            PhonemeClassDefinition(
                class_id="STOP", members=("p", "t"), scope_node_ids=("N00",)
            ),
        ),
    )
    with pytest.raises(pydantic.ValidationError, match="Leaked internal scope_node_ids"):
        WordlistInput(
            dataset_id="TEST_WL",
            taxa=taxa_ok,
            concept_ids=concepts,
            forms=forms_ok,
            leaf_phoneme_classes=leaked_scope_pc,
        )

    # 3. Rejects invalid TaxonSpec provenance
    with pytest.raises(pydantic.ValidationError, match="subsession_id is required"):
        TaxonSpec(taxon_id="Proto_X", origin="llm_reconstructed", member_leaf_ids=("L01", "L02"))
    with pytest.raises(pydantic.ValidationError, match=">= 2 member_leaf_ids"):
        TaxonSpec(taxon_id="Proto_X", origin="llm_reconstructed", subsession_id="s1", member_leaf_ids=("L01",))
    with pytest.raises(pydantic.ValidationError, match="attested taxa must not carry"):
        TaxonSpec(taxon_id="L01", origin="attested", promoted_inventory=("p",))
    with pytest.raises(pydantic.ValidationError, match="subsession_id is only allowed"):
        TaxonSpec(taxon_id="L01", origin="human_steered", subsession_id="s1")

    # 4. Rejects invalid InputForm provenance & cross-origin taxon mismatches
    with pytest.raises(pydantic.ValidationError, match="attested InputForm must leave all hypothesis"):
        InputForm(
            form_id="F_BAD",
            taxon_id="L01",
            concept_id="CONCEPT_001",
            segments=("p", "a"),
            origin="attested",
            confidence=0.9,
        )
    with pytest.raises(pydantic.ValidationError, match="llm_reconstructed InputForm requires"):
        InputForm(
            form_id="F_BAD2",
            taxon_id="Proto_West",
            concept_id="CONCEPT_001",
            segments=("p", "a"),
            origin="llm_reconstructed",
            candidate_rank=1,
        )
    with pytest.raises(pydantic.ValidationError, match="out of bounds"):
        InputForm(
            form_id="F_BAD3",
            taxon_id="Proto_West",
            concept_id="CONCEPT_001",
            segments=("p", "a"),
            origin="llm_reconstructed",
            candidate_rank=1,
            confidence=0.9,
            witness_role="primary_proto",
            witness_support_count=2,
            ambiguous_slots={5: ("a", "o")},
        )
    with pytest.raises(pydantic.ValidationError, match="Attested taxon L01 cannot contain"):
        WordlistInput(
            dataset_id="TEST_WL",
            taxa=(TaxonSpec(taxon_id="L01"), TaxonSpec(taxon_id="L02")),
            concept_ids=concepts,
            forms=(
                InputForm(
                    form_id="F1",
                    taxon_id="L01",
                    concept_id="CONCEPT_001",
                    segments=("p", "a"),
                    origin="llm_reconstructed",
                    candidate_rank=1,
                    confidence=0.8,
                    witness_role="primary_proto",
                    witness_support_count=2,
                ),
                InputForm(
                    form_id="F2",
                    taxon_id="L02",
                    concept_id="CONCEPT_001",
                    segments=("p", "a"),
                    origin="attested",
                ),
            ),
        )
    with pytest.raises(pydantic.ValidationError, match="Promoted clade Proto_West forms must carry"):
        WordlistInput(
            dataset_id="TEST_WL",
            taxa=taxa_ok,
            concept_ids=concepts,
            forms=(
                forms_ok[0],
                InputForm(
                    form_id="F_WRONG_ORIG",
                    taxon_id="Proto_West",
                    concept_id="CONCEPT_001",
                    segments=("p", "a"),
                    origin="attested",
                ),
            ),
        )

    # 5. Rejects paradigms when include_paradigms=False & concept_ids outside [10, 300]
    with pytest.raises(pydantic.ValidationError, match="paradigms must be empty"):
        WordlistInput(
            dataset_id="TEST_WL",
            taxa=taxa_ok,
            concept_ids=concepts,
            forms=forms_ok,
            include_paradigms=False,
            paradigms=(
                LexemeParadigm(
                    variety_id="L01",
                    concept_id="CONCEPT_001",
                    cells=(ParadigmCellForm(cell_form_id="P1", cell_id="C1", segments=("p", "a")),),
                ),
            ),
        )
    with pytest.raises(pydantic.ValidationError):
        WordlistInput(
            dataset_id="TEST_WL",
            taxa=taxa_ok,
            concept_ids=_sample_concepts(5),  # < 10
            forms=forms_ok,
        )


def test_cldf_cognate_free_ingestion(tmp_path: Path) -> None:
    """Cognate-free CLDF ingestion succeeds with require_cognates=False while default remains strict."""
    meta = _write_minimal_cognate_free_cldf(
        tmp_path / "cog_free",
        num_concepts=12,
        include_paradigms=True,
        include_loans=True,
        include_trees=True,
        include_etymon_in_paradigms=True,
    )

    # 1. Backward-compatible default require_cognates=True still rejects cognate-free datasets
    with pytest.raises(CLDFIngestionError, match="requires cognate evidence"):
        load_cldf_dataset(meta)

    # 2. require_cognates=False ingests all forms without dropping unannotated rows
    loaded = load_cldf_dataset(
        meta,
        require_cognates=False,
        include_paradigms=True,
        read_loan_metadata=True,
        read_tree_table=True,
    )
    assert len(loaded.lexicons) == 4
    assert loaded.num_forms == 48
    assert all(f.cognate_set_id is None and f.cognate_memberships == () for lex in loaded.lexicons for f in lex.forms)
    assert len(loaded.paradigms) == 8  # 4 langs x 2 concepts
    assert all(len(p.cells) == 2 for p in loaded.paradigms)
    assert loaded.loan_form_ids == frozenset({"cog_free:F_L01_CONCEPT_001_01"})
    assert "T01" in loaded.trees

    # Default flags leave loan_form_ids and trees empty and paradigms empty
    loaded_clean = load_cldf_dataset(meta, require_cognates=False)
    assert loaded_clean.paradigms == ()
    assert loaded_clean.loan_form_ids == frozenset()
    assert loaded_clean.trees == {}

    # 3. Direct WordlistInput ingestion strips cognacy/loan/tree/Etymon_ID cleanly
    wl_no_par = load_cldf_wordlist_input(meta, strip_dataset_prefix=True, include_paradigms=False)
    assert wl_no_par.include_paradigms is False
    assert wl_no_par.paradigms == ()
    assert len(wl_no_par.taxa) == 4
    assert len(wl_no_par.concept_ids) == 12
    assert len(wl_no_par.forms) == 48

    wl_par = load_cldf_wordlist_input(meta, strip_dataset_prefix=True, include_paradigms=True)
    assert wl_par.include_paradigms is True
    assert len(wl_par.paradigms) == 8


def test_zero_leakage_bundle_static_audit(tmp_path: Path) -> None:
    """Verify physically segregated solver_input/ loader never reads truth/ and catches all leaks."""
    bundle_root = _build_synthetic_blind_bundle_for_eval(tmp_path / "SYNTH_EVAL_V2")

    audit = verify_zero_leakage_bundle(bundle_root)
    assert audit.ok is True
    assert audit.errors == ()

    # Prove physical isolation: copy ONLY solver_input/ (ZERO truth/ directory!) and load cleanly
    isolated_copy = tmp_path / "isolated_solver_only"
    shutil.copytree(bundle_root / "solver_input", isolated_copy / "solver_input")
    assert not (isolated_copy / "truth").exists()
    wl = load_synthphylo_solver_input(isolated_copy)
    assert wl.dataset_id == "SYNTH_EVAL_V2"
    assert wl.partial_priors is None
    assert wl.prompt_priors is None
    assert all(t.origin == "attested" for t in wl.taxa)
    assert all(f.origin == "attested" for f in wl.forms)
    assert wl.leaf_phoneme_classes is not None

    # Verify tampering raises CLDFIngestionError
    tampered = tmp_path / "tampered_bundle"
    shutil.copytree(isolated_copy, tampered)
    (tampered / "solver_input" / "cldf" / "trees.csv").write_text("ID,Newick\nT01,(L01,L02);\n", encoding="utf-8")
    with pytest.raises(CLDFIngestionError):
        load_synthphylo_solver_input(tampered)

    def _rehash_manifest(root: Path) -> None:
        mpath = root / "solver_input" / "blind_manifest.json"
        obj = json.loads(mpath.read_text(encoding="utf-8"))
        obj["cldf_sha256"] = compute_cldf_directory_sha256(root / "solver_input" / "cldf")
        mpath.write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf-8")

    # Raw physical CSV ',Loan' header bypass caught even when manifest SHA-256 is updated
    t_raw_loan = tmp_path / "tampered_raw_loan"
    shutil.copytree(isolated_copy, t_raw_loan)
    fcsv = t_raw_loan / "solver_input" / "cldf" / "forms.csv"
    flines = fcsv.read_text(encoding="utf-8").splitlines()
    fcsv.write_text(
        "\n".join([flines[0] + ",Loan", *(ln + ",false" for ln in flines[1:])]) + "\n",
        encoding="utf-8",
    )
    _rehash_manifest(t_raw_loan)
    with pytest.raises(CLDFIngestionError, match=r"forms\.csv contains forbidden columns.*Loan"):
        verify_zero_leakage_bundle(t_raw_loan)

    # Underscore-embedded OUT01 and N01 IDs caught even when manifest SHA-256 is updated
    t_out = tmp_path / "tampered_out01"
    shutil.copytree(isolated_copy, t_out)
    t_out_csv = t_out / "solver_input" / "cldf" / "forms.csv"
    t_out_lines = t_out_csv.read_text(encoding="utf-8").splitlines()
    cols_out = t_out_lines[1].split(",")
    cols_out[0] = "F_OUT01_CONCEPT_001_01"
    t_out_lines[1] = ",".join(cols_out)
    t_out_csv.write_text("\n".join(t_out_lines) + "\n", encoding="utf-8")
    _rehash_manifest(t_out)
    with pytest.raises(CLDFIngestionError, match=r"outgroup label \(OUT#\)"):
        verify_zero_leakage_bundle(t_out)

    t_n01 = tmp_path / "tampered_n01"
    shutil.copytree(isolated_copy, t_n01)
    t_n01_csv = t_n01 / "solver_input" / "cldf" / "forms.csv"
    t_n01_lines = t_n01_csv.read_text(encoding="utf-8").splitlines()
    cols_n01 = t_n01_lines[1].split(",")
    cols_n01[0] = "F_N01_CONCEPT_001_01"
    t_n01_lines[1] = ",".join(cols_n01)
    t_n01_csv.write_text("\n".join(t_n01_lines) + "\n", encoding="utf-8")
    _rehash_manifest(t_n01)
    with pytest.raises(CLDFIngestionError, match=r"internal node label \(N#\)"):
        verify_zero_leakage_bundle(t_n01)

    # Unexpected paradigms.csv on disk when blind_manifest.json sets include_paradigms=False
    t_unexp_par = tmp_path / "tampered_unexpected_paradigms"
    shutil.copytree(isolated_copy, t_unexp_par)
    (t_unexp_par / "solver_input" / "cldf" / "paradigms.csv").write_text(
        "ID,Language_ID,Parameter_ID,Cell_ID,Is_Citation,Form,Segments\n",
        encoding="utf-8",
    )
    _rehash_manifest(t_unexp_par)
    with pytest.raises(CLDFIngestionError, match=r"include_paradigms=False but paradigms\.csv exists"):
        verify_zero_leakage_bundle(t_unexp_par)

    # Paired paradigm ablation projection: paradigm-only token ("ɲ") is retained with include_paradigms=True
    # and cleanly projected out of leaf_phoneme_classes when loading the same bundle with include_paradigms=False
    par_bundle = tmp_path / "paired_paradigm_bundle"
    par_solver = par_bundle / "solver_input"
    _write_minimal_cognate_free_cldf(
        par_solver,
        dataset_id="TEST_PAIRED_PAR",
        num_concepts=12,
        include_paradigms=True,
        include_loans=False,
        include_trees=False,
        include_etymon_in_paradigms=False,
    )
    # Inject a paradigm-only phoneme ("ɲ") into paradigms.csv (absent from forms.csv)
    par_csv = par_solver / "cldf" / "paradigms.csv"
    par_csv.write_text(
        par_csv.read_text(encoding="utf-8").replace("- n i", "- ɲ i", 1),
        encoding="utf-8",
    )
    par_lpc = {
        "schema_version": "phoneme-classes-v1",
        "family_id": "TEST_PAIRED_PAR",
        "classes": [
            {
                "class_id": "NASAL",
                "features": ["+nasal"],
                "members": ["n", "ɲ"],
                "scope_node_ids": [],
            },
            {
                "class_id": "STOP",
                "features": ["-continuant"],
                "members": ["p", "t"],
                "scope_node_ids": [],
            },
        ],
        "phonemes": [
            {"token": tok, "classes": [], "features": [], "scope_node_ids": []}
            for tok in ("p", "a", "t", "f", "s", "n", "ɲ", "i")
        ],
    }
    (par_solver / "leaf_phoneme_classes.json").write_text(
        json.dumps(par_lpc, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (par_solver / "blind_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "synthphylo-blind-input-v1",
                "dataset_id": "TEST_PAIRED_PAR",
                "taxon_count": 4,
                "concept_count": 12,
                "form_count": 48,
                "include_paradigms": True,
                "has_leaf_phoneme_classes": True,
                "cldf_sha256": compute_cldf_directory_sha256(par_solver / "cldf"),
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    wl_with_par = load_synthphylo_solver_input(par_bundle, include_paradigms=True)
    assert wl_with_par.leaf_phoneme_classes is not None
    assert "ɲ" in {p.token for p in wl_with_par.leaf_phoneme_classes.phonemes}
    wl_without_par = load_synthphylo_solver_input(par_bundle, include_paradigms=False)
    assert wl_without_par.include_paradigms is False and wl_without_par.paradigms == ()
    assert wl_without_par.leaf_phoneme_classes is not None
    assert "ɲ" not in {p.token for p in wl_without_par.leaf_phoneme_classes.phonemes}
    assert "ɲ" not in {
        m for cls in wl_without_par.leaf_phoneme_classes.resolved_classes() for m in cls.members
    }

    # Confirm zero runtime import of conlang_cognate_generation across our cognate_reconstruction modules
    repo_root = Path(__file__).resolve().parents[2]
    for rel_mod in (
        "cognate_reconstruction/schemas/wordlist_input.py",
        "cognate_reconstruction/ingestion/cldf.py",
        "cognate_reconstruction/ingestion/synthphylo.py",
        "cognate_reconstruction/evaluation/synthphylo_rules.py",
        "cognate_reconstruction/evaluation/synthphylo_eval.py",
    ):
        src = (repo_root / rel_mod).read_text(encoding="utf-8")
        assert "import conlang_cognate_generation" not in src
        assert "from conlang_cognate_generation" not in src


def test_synthphylo_eval_v2_polytomy_rf_chronology_and_loans(tmp_path: Path) -> None:
    """Comprehensive end-to-end test of all 6 synthphylo-eval-v2 axes + CLI script."""
    # Sanity check pure-Python Hungarian & Kendall tau_b
    assign = hungarian_max_weight_matching([[0.9, 0.1], [0.2, 0.8]])
    assert [(r, c) for r, c, _ in assign] == [(0, 0), (1, 1)]
    assert kendall_tau_b([0, 1, 2], [0, 1, 2]) == pytest.approx(1.0)
    assert kendall_tau_b([0, 1, 2], [2, 1, 0]) == pytest.approx(-1.0)

    bundle_root = _build_synthetic_blind_bundle_for_eval(tmp_path / "SYNTH_EVAL_V2")
    truth = load_synthphylo_truth_bundle(bundle_root)
    assert truth.proto_lexicons.schema_version == "synthphylo-truth-v1.1"
    assert truth.branch_rules.schema_version == "synthphylo-truth-v1.1"
    assert truth.blind_leaf_id_map == {"L01": "T_B", "L02": "T_D", "L03": "T_A", "L04": "T_C"}

    # Recall blind mapping: L03=T_A, L01=T_B (West), L04=T_C, L02=T_D (East)
    true_proto_by_node: dict[str, dict[str, tuple[str, ...]]] = {
        "Root": {},
        "Proto_West": {},
        "Proto_East": {},
    }
    node_alias = {"N_Root": "Root", "N_West": "Proto_West", "N_East": "Proto_East"}
    for pf in truth.proto_lexicons.proto_forms:
        true_proto_by_node[node_alias[pf.node_id]][pf.concept_id] = pf.tokens

    # Build true cognacy clusters in blind solver form IDs
    cog_clusters: dict[str, list[str]] = {}
    for row in truth.cldf_truth.cognates:
        if "AFFIX" not in row.raw_etymon_id:
            cog_clusters.setdefault(row.cognateset_id, []).append(row.form_id)

    # 1. Exact reconstruction with counterbleeding [A1, A2, A3], all 4 loan strata, boundaries, shift & macro promotion
    exact_sub = SynthPhyloRunSubmission(
        dataset_id="SYNTH_EVAL_V2",
        inferred_newick="((L03,L01)Proto_West,(L04,L02)Proto_East)Root;",
        branch_rules=(
            InferredBranchRule(rule_id="rW1", parent_id="Root", child_id="Proto_West", step_order=0, dsl="p > f"),
            InferredBranchRule(rule_id="rW2", parent_id="Root", child_id="Proto_West", step_order=1, dsl="t > θ"),
            InferredBranchRule(rule_id="rW3", parent_id="Root", child_id="Proto_West", step_order=2, dsl="q > k"),
            InferredBranchRule(
                rule_id="rA1",
                parent_id="Proto_West",
                child_id="L03",
                step_order=0,
                dsl="θ > ð / $VOWEL _ $VOWEL",
                referenced_class_ids=("VOWEL",),
            ),
            InferredBranchRule(
                rule_id="rA2",
                parent_id="Proto_West",
                child_id="L03",
                step_order=1,
                operation="delete",
                dsl="{a, u} > Ø / _ #",
            ),
            InferredBranchRule(
                rule_id="rA3",
                parent_id="Proto_West",
                child_id="L03",
                step_order=2,
                dsl="k > ʃ / _ i",
            ),
            InferredBranchRule(rule_id="rE1", parent_id="Root", child_id="Proto_East", step_order=0, dsl="t > s"),
            InferredBranchRule(rule_id="rE2", parent_id="Root", child_id="Proto_East", step_order=1, dsl="q > χ"),
            InferredBranchRule(rule_id="rC1", parent_id="Proto_East", child_id="L04", step_order=0, dsl="k > ʃ / _ i"),
        ),
        node_proto_forms=true_proto_by_node,
        forward_leaf_predictions={
            "L03": {"CONCEPT_001": ("f", "a", "ð"), "CONCEPT_002": ("m", "o", "ð")},
            "L04": {"CONCEPT_003": ("ʃ", "i", "n", "a")},
        },
        borrowings=(
            # Late internal loan at t=2.5 bracketed after rA2 (t=2.0) and before rA3 (t=3.0)!
            InferredBorrowing(
                form_id="F_L03_CONCEPT_006_01",
                status="borrowed",
                donor="L04",
                after_rule="rA2",
                before_rule="rA3",
                stratum_label="late_internal",
            ),
            # Early cryptic loan at t=1.5 bracketed after rA1 (t=1.0) and before rA2 (t=2.0)!
            InferredBorrowing(
                form_id="F_L03_CONCEPT_007_01",
                status="borrowed",
                donor="L04",
                after_rule="rA1",
                before_rule="rA2",
                stratum_label="early_cryptic",
            ),
            # External substrate quarantined with exact EXT_SUBSTRATE donor
            InferredBorrowing(
                form_id="F_L01_CONCEPT_008_01",
                status="borrowed",
                donor="EXT_SUBSTRATE",
                stratum_label="external_substrate",
            ),
            # Wanderwort isolated with unknown donor "?" (credited separately!)
            InferredBorrowing(
                form_id="F_L02_CONCEPT_009_01",
                status="borrowed",
                donor="?",
                stratum_label="wanderwort",
            ),
        ),
        cognate_clusters={k: tuple(v) for k, v in cog_clusters.items()},
        morpheme_boundaries={
            f"F_{lid}_CONCEPT_011_01": (2,) for lid in ("L01", "L02", "L03", "L04")
        },
        semantic_shifts=(
            InferredSemanticShift(
                source_concept_id="CONCEPT_004",
                target_concept_id="CONCEPT_005",
                linked_form_ids=("F_L03_CONCEPT_005_01", "F_L01_CONCEPT_004_01"),
                root_concept_candidates=("CONCEPT_004", "CONCEPT_005"),
                preferred_root_concept_id="CONCEPT_004",
            ),
        ),
        orthography_emendations=(
            # Recover true transcription slip on T_B (L01) CONCEPT_012 without false emendations!
            InferredOrthographyEmendation(
                form_id="F_L01_CONCEPT_012_01",
                original_segments=("f", "a", "x", "a", "⁵⁵"),
                emended_segments=("f", "a", "k", "a", "⁵⁵"),
            ),
        ),
        promoted_proto_revisions=(
            InferredPromotedProtoRevision(
                taxon_id="Proto_West",
                concept_id="CONCEPT_001",
                member_leaf_ids=("L03", "L01"),
                before_segments=("p", "a", "t", "a"),  # Stage 2 NED=0.50 vs *faθa
                after_segments=("f", "a", "θ", "a"),   # Stage 3 NED=0.00 -> net gain +0.50!
            ),
        ),
    )

    rep_exact = evaluate_synthphylo_reconstruction(truth, exact_sub)
    assert rep_exact.schema_version == SYNTHPHYLO_EVAL_SCHEMA_VERSION

    # Axis 1 checks
    assert rep_exact.phylogeny.generalized_rf_cid == pytest.approx(0.0)
    assert rep_exact.phylogeny.unrooted_splits.f1 == pytest.approx(1.0)
    assert rep_exact.phylogeny.rooted_splits.f1 == pytest.approx(1.0)
    assert rep_exact.phylogeny.quartets.f1 == pytest.approx(1.0)
    assert rep_exact.phylogeny.clade_matched_node_coverage == pytest.approx(1.0)
    assert rep_exact.phylogeny.root_exact is True
    assert rep_exact.phylogeny.root_distance_edges == 0

    # Axis 2 checks (including counterbleeding A1 >> A2)
    assert rep_exact.rules_chronology.rule_extension_overall.f1 == pytest.approx(1.0)
    assert rep_exact.rules_chronology.per_operation["delete"].f1 == pytest.approx(1.0)
    assert rep_exact.rules_chronology.interacting_pair_count >= 1
    assert rep_exact.rules_chronology.relative_order_precedence_accuracy == pytest.approx(1.0)
    assert rep_exact.rules_chronology.relative_order_kendall_tau_b == pytest.approx(1.0)
    assert rep_exact.rules_chronology.forward_leaf_exact_rate == pytest.approx(1.0)
    assert rep_exact.rules_chronology.forward_leaf_feature_ned == pytest.approx(0.0)

    # Axis 3 checks (all 4 strata + unknown donor quarantine + donor exact + relative stratum containment!)
    assert rep_exact.borrowing.loan_detection.f1 == pytest.approx(1.0)
    for st in ("late_internal", "early_cryptic", "external_substrate", "wanderwort"):
        assert rep_exact.borrowing.stratum_recall[st] == pytest.approx(1.0)
    assert rep_exact.borrowing.unknown_donor_quarantine_rate == pytest.approx(0.25)
    assert rep_exact.borrowing.donor_clade_exact_rate == pytest.approx(1.0)
    assert rep_exact.borrowing.direction_accuracy == pytest.approx(1.0)
    assert rep_exact.borrowing.relative_stratum_containment_rate == pytest.approx(1.0)

    # Axis 4 checks
    assert rep_exact.cognacy_morphology_orthography.form_cognacy_bcubed.f1 == pytest.approx(1.0)
    assert rep_exact.cognacy_morphology_orthography.morpheme_boundary_explicit.f1 == pytest.approx(1.0)
    assert rep_exact.cognacy_morphology_orthography.morpheme_boundary_fused.f1 == pytest.approx(1.0)
    assert rep_exact.cognacy_morphology_orthography.cross_concept_shift.f1 == pytest.approx(1.0)
    assert rep_exact.cognacy_morphology_orthography.root_concept_candidate_recall == pytest.approx(1.0)
    assert rep_exact.cognacy_morphology_orthography.orthography_false_emendation_rate == pytest.approx(0.0)
    assert rep_exact.cognacy_morphology_orthography.typo_recovery is not None
    assert rep_exact.cognacy_morphology_orthography.typo_recovery.f1 == pytest.approx(1.0)

    # Axis 5 checks
    assert rep_exact.proto_reconstruction.overall.raw_exact_rate == pytest.approx(1.0)
    assert rep_exact.proto_reconstruction.overall.suprasegmental_stripped_exact_rate == pytest.approx(1.0)
    assert rep_exact.proto_reconstruction.overall.raw_relabel_invariant_corpus_bcubed_f1 == pytest.approx(1.0)
    assert "validated_target" in rep_exact.proto_reconstruction.by_target_validity
    assert "underdetermined" in rep_exact.proto_reconstruction.by_target_validity
    assert rep_exact.proto_reconstruction.level_i_efficiency_ratio is not None
    assert rep_exact.proto_reconstruction.delta_ned_vs_sankoff == pytest.approx(-0.25)
    assert rep_exact.proto_reconstruction.delta_ned_vs_loo_ctmc == pytest.approx(-0.20)

    # Axis 6 (Part B): macro-family promotion net gain
    assert rep_exact.macro_promotion is not None
    assert rep_exact.macro_promotion.promoted_proto_revision_net_gain == pytest.approx(0.50)

    # 2. Honest Polytomy vs. False Binary Split + Reversed Chronology + Inverted Loan Stratum + Misrooting
    honest_polytomy_sub = SynthPhyloRunSubmission(
        dataset_id="SYNTH_EVAL_V2",
        inferred_newick="((L03,L01)Proto_West,L04,L02)Root;",  # Honest polytomy on East!
        branch_rules=(
            # Reversed bleeding order [rA2, rA1] on Proto_West -> L03!
            InferredBranchRule(
                rule_id="rA2",
                parent_id="Proto_West",
                child_id="L03",
                step_order=0,
                operation="delete",
                dsl="{a, u} > Ø / _ #",
                affected_form_changes=(
                    RuleFormChange(concept_id="CONCEPT_001", source_segment="a", target_segment="Ø"),
                    RuleFormChange(concept_id="CONCEPT_002", source_segment="u", target_segment="Ø"),
                    RuleFormChange(concept_id="CONCEPT_003", source_segment="a", target_segment="Ø"),
                    RuleFormChange(concept_id="CONCEPT_004", source_segment="u", target_segment="Ø"),
                ),
            ),
            InferredBranchRule(
                rule_id="rA1",
                parent_id="Proto_West",
                child_id="L03",
                step_order=1,
                dsl="θ > ð / $VOWEL _ $VOWEL",
                affected_form_changes=(
                    RuleFormChange(concept_id="CONCEPT_001", source_segment="θ", target_segment="ð"),
                    RuleFormChange(concept_id="CONCEPT_002", source_segment="θ", target_segment="ð"),
                ),
            ),
            # Compressed path rule on Root -> L04 (P* = N_Root->N_East, N_East->T_C!)
            InferredBranchRule(
                rule_id="rE1_comp",
                parent_id="Root",
                child_id="L04",
                step_order=0,
                dsl="t > s",
            ),
        ),
        borrowings=(
            # Wrong stratum bracket: claims late loan (t=2.5) happened BEFORE rA2 (t=2.0)!
            InferredBorrowing(
                form_id="F_L03_CONCEPT_006_01",
                status="borrowed",
                donor="L04",
                before_rule="rA2",
            ),
        ),
        orthography_emendations=(
            # False emendation on clean form!
            InferredOrthographyEmendation(
                form_id="F_L01_CONCEPT_001_01",
                original_segments=("f", "a", "θ", "a"),
                emended_segments=("p", "a", "t", "a"),
            ),
        ),
    )
    false_binary_sub = SynthPhyloRunSubmission(
        dataset_id="SYNTH_EVAL_V2",
        inferred_newick="((L03,L04)Bad_AC,(L01,L02)Bad_BD)Root;",  # Wrong binary split!
    )
    misrooted_sub = SynthPhyloRunSubmission(
        dataset_id="SYNTH_EVAL_V2",
        inferred_newick="(L03,(L01,(L04,L02)Proto_East)InnerX)Root;",  # True unrooted topology, wrong root (1 edge away!)
    )

    rep_poly = evaluate_synthphylo_reconstruction(truth, honest_polytomy_sub)
    rep_bad = evaluate_synthphylo_reconstruction(truth, false_binary_sub)
    rep_misroot = evaluate_synthphylo_reconstruction(truth, misrooted_sub)

    # Honest polytomy keeps high rooted precision (1.0) vs false binary split (0.0) & lower CID!
    assert rep_poly.phylogeny.rooted_splits.precision == pytest.approx(1.0)
    assert rep_poly.phylogeny.rooted_splits.recall == pytest.approx(0.5)
    assert rep_bad.phylogeny.rooted_splits.precision == pytest.approx(0.0)
    assert rep_bad.phylogeny.unrooted_splits.precision == pytest.approx(0.0)
    assert rep_poly.phylogeny.generalized_rf_cid < rep_bad.phylogeny.generalized_rf_cid
    assert rep_poly.phylogeny.compressed_branch_paths["Root->L04"] == (
        "N_Root->N_East",
        "N_East->T_C",
    )

    # Misrooted tree preserves unrooted_splits F1 == 1.0 but flags root_exact=False, dist=1
    assert rep_misroot.phylogeny.unrooted_splits.f1 == pytest.approx(1.0)
    assert rep_misroot.phylogeny.root_exact is False
    assert rep_misroot.phylogeny.root_distance_edges == 1

    # Reversed counterbleeding order caught cleanly!
    assert rep_poly.rules_chronology.relative_order_precedence_accuracy == pytest.approx(0.0)
    assert rep_poly.rules_chronology.relative_order_kendall_tau_b == pytest.approx(-1.0)
    # Compressed path rule rE1_comp matched true E1!
    assert rep_poly.rules_chronology.inferred_to_true_rule_map["rE1_comp"] == "N_Root->N_East:E1"
    # Wrong loan stratum bracket rejected!
    assert rep_poly.borrowing.relative_stratum_containment_rate == pytest.approx(0.0)
    # False orthography emendation caught!
    assert rep_poly.cognacy_morphology_orthography.orthography_false_emendation_count == 1
    assert rep_poly.cognacy_morphology_orthography.orthography_false_emendation_rate > 0.0

    # 3. Axis 6 (Part A): Paired Paradigm Ablation comparison
    wo_proto = {
        k: dict(v) for k, v in true_proto_by_node.items()
    }
    wo_proto["Root"]["CONCEPT_001"] = ("p", "a", "d", "a")  # Missed without paradigms
    wo_proto["Root"]["CONCEPT_002"] = ("m", "o", "d", "u")  # Missed without paradigms
    sub_without = exact_sub.model_copy(
        update={"node_proto_forms": wo_proto, "include_paradigms": False}
    )
    sub_with = exact_sub.model_copy(update={"include_paradigms": True})
    rep_wo = evaluate_synthphylo_reconstruction(truth, sub_without)
    rep_w = evaluate_synthphylo_reconstruction(truth, sub_with)
    ablation = compare_paired_paradigm_runs(rep_wo, rep_w, truth)
    assert ablation.resolvable_item_count == 2
    assert ablation.delta_resolvable_top1_exact == pytest.approx(1.0)
    assert ablation.delta_resolvable_ned is not None and ablation.delta_resolvable_ned < 0.0
    assert ablation.delta_root_exact == 0
    assert ablation.control_subset_delta == pytest.approx(0.0)

    # 4. CLI script tools/evaluate_synthphylo_run.py smoke & paired ablation check
    sub_wo_path = tmp_path / "sub_wo.json"
    sub_w_path = tmp_path / "sub_w.json"
    out_json_path = tmp_path / "eval_report.json"
    sub_wo_path.write_text(sub_without.model_dump_json(indent=2), encoding="utf-8")
    sub_w_path.write_text(sub_with.model_dump_json(indent=2), encoding="utf-8")

    repo_root = Path(__file__).resolve().parents[2]
    proc = subprocess.run(
        [
            sys.executable,
            str(repo_root / "tools" / "evaluate_synthphylo_run.py"),
            "--bundle",
            str(bundle_root),
            "--submission",
            str(sub_wo_path),
            "--paired-with-paradigms",
            str(sub_w_path),
            "--output",
            str(out_json_path),
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    cli_out = json.loads(proc.stdout)
    assert cli_out["report"]["schema_version"] == SYNTHPHYLO_EVAL_SCHEMA_VERSION
    assert cli_out["paired_paradigm_ablation"]["delta_resolvable_top1_exact"] == pytest.approx(1.0)
    # 5. Regression checks for Axis 2 cross-op precision, sub-threshold Hungarian edge stealing,
    #    family-prefixed RuleFormChange.concept_id, and Axis 3 by_stratum FP non-double-counting
    # 5a. Sub-threshold Hungarian edge stealing: sim matrix [[0.60, 0.40, 0.0], [0.40, 0.0, 0.0]]
    #     on N_Root->N_West where W1 (p>f) affects 5 concepts and W2 (t>θ) affects 5 concepts.
    #     Two sub-threshold edges (0.40 + 0.40 = 0.80 > 0.60) MUST NOT steal the valid 0.60 match!
    steal_rules = (
        InferredBranchRule(
            rule_id="rSteal_1",
            parent_id="Root",
            child_id="Proto_West",
            step_order=0,
            dsl="p > f",
            affected_form_changes=(
                # 3 from W1 + 2 from W2 -> Dice(W1)=0.60, Dice(W2)=0.40
                RuleFormChange(concept_id="SYNTH_EVAL_V2:CONCEPT_001", source_segment="p", target_segment="f"),
                RuleFormChange(concept_id="CONCEPT_005", source_segment="p", target_segment="f"),
                RuleFormChange(concept_id="CONCEPT_006", source_segment="p", target_segment="f"),
                RuleFormChange(concept_id="CONCEPT_002", source_segment="t", target_segment="θ"),
                RuleFormChange(concept_id="CONCEPT_008", source_segment="t", target_segment="θ"),
            ),
        ),
        InferredBranchRule(
            rule_id="rSteal_2",
            parent_id="Root",
            child_id="Proto_West",
            step_order=1,
            dsl="p > f",
            affected_form_changes=(
                # 2 from W1 + 3 unmatched -> Dice(W1)=0.40, Dice(W2)=0.00
                RuleFormChange(concept_id="CONCEPT_007", source_segment="p", target_segment="f"),
                RuleFormChange(concept_id="CONCEPT_012", source_segment="p", target_segment="f"),
                RuleFormChange(concept_id="CONCEPT_003", source_segment="x", target_segment="y"),
                RuleFormChange(concept_id="CONCEPT_004", source_segment="x", target_segment="y"),
                RuleFormChange(concept_id="CONCEPT_009", source_segment="x", target_segment="y"),
            ),
        ),
    )
    steal_eval = evaluate_branch_rules_axis(
        truth=truth,
        inferred_rules=steal_rules,
        branch_to_true_path={("Root", "Proto_West"): ("N_Root->N_West",)},
        matched_node_map={"Root": "N_Root", "Proto_West": "N_West"},
        inferred_node_proto_forms=true_proto_by_node,
        forward_leaf_predictions={},
        match_threshold=0.50,
    )
    assert steal_eval.inferred_to_true_rule_map.get("rSteal_1") == "N_Root->N_West:W1"
    assert "rSteal_2" not in steal_eval.inferred_to_true_rule_map
    assert len(steal_eval.matched_rules) == 1
    assert steal_eval.matched_rules[0].similarity == pytest.approx(0.60)

    # 5b. Cross-operation rule extension match: 2 true delete rules matched by 1 inferred delete +
    #     1 inferred substitute MUST NOT raise ValidationError (precision <= 1.0 for every op!)
    second_del_rule = truth.branch_rules.rules[4].model_copy(
        update={
            "rule_id": "E_DEL",
            "branch_id": "N_Root->N_East",
            "step_order": 2,
            "time_from_root_ky": 0.9,
            "dsl_projection": "a > Ø / _ #",
            "target_symbols": ("a",),
        }
    )
    truth_two_del = truth.model_copy(
        update={
            "branch_rules": truth.branch_rules.model_copy(
                update={"rules": (*truth.branch_rules.rules, second_del_rule)}
            )
        }
    )
    cross_op_rules = (
        InferredBranchRule(
            rule_id="rA2_del",
            parent_id="Proto_West",
            child_id="L03",
            step_order=0,
            operation="delete",
            dsl="{a, u} > Ø / _ #",
            affected_form_changes=(
                RuleFormChange(concept_id="SYNTH_EVAL_V2:CONCEPT_001", source_segment="a", target_segment="Ø"),
                RuleFormChange(concept_id="CONCEPT_002", source_segment="u", target_segment="Ø"),
                RuleFormChange(concept_id="CONCEPT_003", source_segment="a", target_segment="Ø"),
                RuleFormChange(concept_id="CONCEPT_004", source_segment="u", target_segment="Ø"),
            ),
        ),
        InferredBranchRule(
            rule_id="rE_del_as_sub",
            parent_id="Root",
            child_id="Proto_East",
            step_order=0,
            operation="substitute",
            dsl="a > Ø / _ #",
            affected_form_changes=(
                RuleFormChange(concept_id="CONCEPT_001", source_segment="a", target_segment="Ø"),
                RuleFormChange(concept_id="CONCEPT_003", source_segment="a", target_segment="Ø"),
                RuleFormChange(concept_id="CONCEPT_005", source_segment="a", target_segment="Ø"),
                RuleFormChange(concept_id="CONCEPT_006", source_segment="a", target_segment="Ø"),
                RuleFormChange(concept_id="CONCEPT_008", source_segment="a", target_segment="Ø"),
                RuleFormChange(concept_id="CONCEPT_009", source_segment="a", target_segment="Ø"),
                RuleFormChange(concept_id="CONCEPT_010", source_segment="a", target_segment="Ø"),
            ),
        ),
    )
    cross_op_eval = evaluate_branch_rules_axis(
        truth=truth_two_del,
        inferred_rules=cross_op_rules,
        branch_to_true_path={
            ("Proto_West", "L03"): ("N_West->T_A",),
            ("Root", "Proto_East"): ("N_Root->N_East",),
        },
        matched_node_map={"Root": "N_Root", "Proto_West": "N_West", "Proto_East": "N_East"},
        inferred_node_proto_forms=true_proto_by_node,
        forward_leaf_predictions={},
        match_threshold=0.50,
    )
    assert cross_op_eval.inferred_to_true_rule_map["rA2_del"] == "N_West->T_A:A2"
    assert cross_op_eval.inferred_to_true_rule_map["rE_del_as_sub"] == "N_Root->N_East:E_DEL"
    assert cross_op_eval.per_operation["delete"].precision == pytest.approx(1.0)
    assert cross_op_eval.per_operation["delete"].recall == pytest.approx(1.0)
    assert cross_op_eval.per_operation["substitute"].precision == pytest.approx(1.0)
    for op_prf in cross_op_eval.per_operation.values():
        assert 0.0 <= op_prf.precision <= 1.0
        assert 0.0 <= op_prf.recall <= 1.0
        assert 0.0 <= op_prf.f1 <= 1.0

    # 5c. Axis 3 by_stratum FP non-double-counting when FP carries both donor="EXT_SUBSTRATE"
    #     and stratum_label="early_cryptic"
    fp_loan_sub = exact_sub.model_copy(
        update={
            "borrowings": (
                *exact_sub.borrowings,
                InferredBorrowing(
                    form_id="F_L01_CONCEPT_001_01",
                    status="borrowed",
                    donor="EXT_SUBSTRATE",
                    stratum_label="early_cryptic",
                ),
            )
        }
    )
    rep_fp_loan = evaluate_synthphylo_reconstruction(truth, fp_loan_sub)
    assert rep_fp_loan.borrowing.by_stratum["external_substrate"].false_positives == 1
    assert rep_fp_loan.borrowing.by_stratum["early_cryptic"].false_positives == 0

    assert out_json_path.is_file()


def _enrich_bundle_with_multi_regime_oracle(bundle_root: Path) -> None:
    """Populate proto_lexicons.json & identifiability_oracle.json with 3 regimes x 3 views.

    Specifically:
    - ``N_West:CONCEPT_001`` has a subtree-only false tie alternative ``["b", "a", "t", "a"]``
      with ``bayes_tie_expectation = 0.25`` under ``blind_observed__subtree_only``, which
      outgroups refute under ``blind_observed__with_outgroups`` (``validated_target``,
      ``bayes_tie_expectation = 1.0``, no tie alternative).
    - ``N_Root:CONCEPT_004`` stays partially merged under ``blind_observed__with_outgroups``
      (``bayes_tie_expectation = 0.5``, ``consistent_tie_upper_bound = 0.8``,
      ``tie_alternatives = [["b", "a", "k", "u"]]``) while ``oracle_cognacy`` raises it to ``1.0``.
    - ``N_East:CONCEPT_002`` stays partially merged under ``blind_observed__with_outgroups``
      (``bayes_tie_expectation = 0.5``, ``consistent_tie_upper_bound = 0.75``) so every clade
      carries non-trivial ceilings and dropping ``N_East`` clearly separates full-tree vs.
      matched-clade ceilings and efficiencies.
    """
    truth_dir = bundle_root / "truth"
    proto_path = truth_dir / "proto_lexicons.json"
    oracle_path = truth_dir / "identifiability_oracle.json"

    proto_raw = json.loads(proto_path.read_text(encoding="utf-8"))
    for pf in proto_raw["proto_forms"]:
        nid = pf["node_id"]
        cid = pf["concept_id"]
        vbv: list[dict[str, object]] = []
        for view in ("raw_tokens", "segmental_only", "boundary_stripped_relabel"):
            for regime in (
                "blind_observed__subtree_only",
                "blind_observed__with_outgroups",
                "oracle_cognacy",
            ):
                if nid == "N_West" and cid == "CONCEPT_001" and regime == "blind_observed__subtree_only":
                    vbv.append(
                        {
                            "regime": regime,
                            "view": view,
                            "validity": "underdetermined",
                            "note": "subtree-only false tie refuted by outgroup",
                            "tie_alternatives": [["b", "a", "t", "a"]],
                        }
                    )
                elif nid == "N_Root" and cid == "CONCEPT_004" and regime != "oracle_cognacy":
                    vbv.append(
                        {
                            "regime": regime,
                            "view": view,
                            "validity": "underdetermined",
                            "note": "partially merged under blind regimes",
                            "tie_alternatives": [["b", "a", "k", "u"]],
                        }
                    )
                elif nid == "N_East" and cid == "CONCEPT_002" and regime != "oracle_cognacy":
                    vbv.append(
                        {
                            "regime": regime,
                            "view": view,
                            "validity": "underdetermined",
                            "note": "partially merged subclade slot",
                            "tie_alternatives": [],
                        }
                    )
                else:
                    vbv.append(
                        {
                            "regime": regime,
                            "view": view,
                            "validity": "validated_target",
                            "note": None,
                            "tie_alternatives": [],
                        }
                    )
        pf["validity_by_view"] = vbv
    proto_path.write_text(json.dumps(proto_raw, indent=2, sort_keys=True), encoding="utf-8")

    oracle_raw = json.loads(oracle_path.read_text(encoding="utf-8"))
    for rec in oracle_raw["records"]:
        nid = rec["node_id"]
        cid = rec["concept_id"]
        l1_entries: list[dict[str, object]] = []
        l2_entries: list[dict[str, object]] = []
        for view in ("raw_tokens", "segmental_only", "boundary_stripped_relabel"):
            view_bonus = 0.0 if view == "raw_tokens" else (-0.05 if view == "segmental_only" else -0.10)
            for regime in (
                "blind_observed__subtree_only",
                "blind_observed__with_outgroups",
                "oracle_cognacy",
            ):
                if regime == "blind_observed__subtree_only":
                    if nid == "N_West" and cid == "CONCEPT_001":
                        bayes, cons, val = 0.25, 0.50, "underdetermined"
                    elif nid == "N_Root" and cid == "CONCEPT_004":
                        bayes, cons, val = 0.25, 0.60, "underdetermined"
                    elif nid == "N_East" and cid == "CONCEPT_002":
                        bayes, cons, val = 0.40, 0.70, "underdetermined"
                    else:
                        bayes, cons, val = 0.60, 0.80, "validated_target"
                elif regime == "blind_observed__with_outgroups":
                    if nid == "N_Root" and cid == "CONCEPT_004":
                        bayes, cons, val = 0.50, 0.80, "underdetermined"
                    elif nid == "N_East" and cid == "CONCEPT_002":
                        bayes, cons, val = 0.50, 0.75, "underdetermined"
                    elif nid == "N_East":
                        bayes, cons, val = 0.80, 0.90, "validated_target"
                    else:
                        bayes, cons, val = 1.00, 1.00, "validated_target"
                else:  # oracle_cognacy
                    bayes, cons, val = 1.00, 1.00, "validated_target"

                bayes_v = max(0.10, round(bayes + view_bonus, 6))
                cons_v = max(bayes_v, min(1.0, round(cons + view_bonus, 6)))
                l1_entries.append(
                    {
                        "regime": regime,
                        "view": view,
                        "candidate_inventory_size": 15,
                        "exact_fiber_size": 1 if val == "validated_target" else 2,
                        "consistent_tie_upper_bound": cons_v,
                        "bayes_tie_expectation": bayes_v,
                        "dominant_failure_modes": (
                            ["identifiable"] if val == "validated_target" else ["pan_clade_merger"]
                        ),
                        "recommended_validity": val,
                    }
                )
                l2_entries.append(
                    {
                        "regime": regime,
                        "view": view,
                        "sankoff_exact_match": False,
                        "sankoff_ned": 0.25,
                        "loo_ctmc_exact_match": False,
                        "loo_ctmc_ned": 0.20,
                        "loo_ctmc_posterior_of_truth": 0.60,
                        "bcubed_f1": 0.90,
                    }
                )
        rec["level_i_by_view"] = l1_entries
        rec["level_ii_by_view"] = l2_entries
    oracle_path.write_text(json.dumps(oracle_raw, indent=2, sort_keys=True), encoding="utf-8")


def test_outgroup_oracle_efficiency_no_survivorship_bias_on_dropped_clade(tmp_path: Path) -> None:
    """Dropping a true subclade into a polytomy strictly penalizes full-tree outgroup oracle efficiency."""
    bundle_root = _build_synthetic_blind_bundle_for_eval(tmp_path / "SYNTH_OUTGROUP_BIAS")
    _enrich_bundle_with_multi_regime_oracle(bundle_root)
    truth = load_synthphylo_truth_bundle(bundle_root)  # default regime = blind_observed__subtree_only

    node_alias = {"N_Root": "Root", "N_West": "Proto_West", "N_East": "Proto_East"}
    full_proto: dict[str, dict[str, tuple[str, ...]]] = {
        "Root": {},
        "Proto_West": {},
        "Proto_East": {},
    }
    for pf in truth.proto_lexicons.proto_forms:
        full_proto[node_alias[pf.node_id]][pf.concept_id] = pf.tokens

    full_sub = SynthPhyloRunSubmission(
        dataset_id="SYNTH_EVAL_V2",
        inferred_newick="((L03,L01)Proto_West,(L04,L02)Proto_East)Root;",
        node_proto_forms=full_proto,
    )
    # Drop Proto_East into a polytomy while keeping Root & Proto_West predictions 100% exact.
    poly_sub = SynthPhyloRunSubmission(
        dataset_id="SYNTH_EVAL_V2",
        inferred_newick="((L03,L01)Proto_West,L04,L02)Root;",
        node_proto_forms={
            "Root": dict(full_proto["Root"]),
            "Proto_West": dict(full_proto["Proto_West"]),
        },
    )

    rep_full = evaluate_synthphylo_reconstruction(truth, full_sub)
    rep_poly = evaluate_synthphylo_reconstruction(truth, poly_sub)

    pr_full = rep_full.proto_reconstruction
    pr_poly = rep_poly.proto_reconstruction

    # Hand-compute exact expected denominators across all 36 (node, concept) targets:
    # - N_Root (12): 11 * 1.0 + 1 * 0.5 = 11.5  (cons: 11 * 1.0 + 1 * 0.8 = 11.8)
    # - N_West (12): 12 * 1.0 = 12.0            (cons: 12 * 1.0 = 12.0)
    # - N_East (12): 11 * 0.8 + 1 * 0.5 = 9.3   (cons: 11 * 0.9 + 1 * 0.75 = 10.65)
    # Full-tree total bayes = 32.8 / 36, total cons = 34.45 / 36
    # Matched (Root + West) total bayes = 23.5 / 24
    expected_ft_ceiling = (11.5 + 12.0 + 9.3) / 36.0
    expected_ft_cons_ub = (11.8 + 12.0 + 10.65) / 36.0
    expected_mc_poly_ceiling = (11.5 + 12.0) / 24.0

    # Full-tree ceiling is invariant to dropping a clade (unmatched N_East stays in denominator!)
    assert pr_full.full_tree_oracle_ceiling == pytest.approx(expected_ft_ceiling)
    assert pr_poly.full_tree_oracle_ceiling == pytest.approx(expected_ft_ceiling)
    assert pr_full.full_tree_outgroup_oracle_ceiling == pytest.approx(pr_full.full_tree_oracle_ceiling)
    assert pr_poly.full_tree_outgroup_oracle_ceiling == pytest.approx(pr_poly.full_tree_oracle_ceiling)

    # Full-tree Oracle-Normalized Accuracy drops sharply when N_East is dropped (unmatched clade scores 0.0)
    assert pr_full.full_tree_oracle_normalized_accuracy == pytest.approx(
        (36.0 / 36.0) / expected_ft_ceiling
    )
    assert pr_poly.full_tree_oracle_normalized_accuracy == pytest.approx(
        (24.0 / 36.0) / expected_ft_ceiling
    )
    assert pr_poly.full_tree_oracle_normalized_accuracy < pr_full.full_tree_oracle_normalized_accuracy
    assert pr_full.full_tree_outgroup_oracle_efficiency == pytest.approx(
        pr_full.full_tree_oracle_normalized_accuracy
    )
    assert pr_poly.full_tree_outgroup_oracle_efficiency == pytest.approx(
        pr_poly.full_tree_oracle_normalized_accuracy
    )

    # Full-tree Consistent-Tie Normalized Accuracy also strictly penalizes dropping N_East
    assert pr_full.full_tree_consistent_tie_normalized_accuracy == pytest.approx(
        (36.0 / 36.0) / expected_ft_cons_ub
    )
    assert pr_poly.full_tree_consistent_tie_normalized_accuracy == pytest.approx(
        (24.0 / 36.0) / expected_ft_cons_ub
    )
    assert (
        pr_poly.full_tree_consistent_tie_normalized_accuracy
        < pr_full.full_tree_consistent_tie_normalized_accuracy
    )
    assert pr_full.full_tree_outgroup_consistent_tie_efficiency == pytest.approx(
        pr_full.full_tree_consistent_tie_normalized_accuracy
    )
    assert pr_poly.full_tree_outgroup_consistent_tie_efficiency == pytest.approx(
        pr_poly.full_tree_consistent_tie_normalized_accuracy
    )

    # Matched-clade Oracle-Normalized Accuracy isolates accuracy inside recovered clades (Root + West)
    assert pr_full.matched_clade_oracle_ceiling == pytest.approx(expected_ft_ceiling)
    assert pr_poly.matched_clade_oracle_ceiling == pytest.approx(expected_mc_poly_ceiling)
    assert pr_poly.matched_clade_oracle_normalized_accuracy == pytest.approx(
        (24.0 / 24.0) / expected_mc_poly_ceiling
    )
    assert (
        pr_poly.matched_clade_oracle_normalized_accuracy
        > pr_poly.full_tree_oracle_normalized_accuracy
    )
    assert pr_full.matched_clade_outgroup_oracle_ceiling == pytest.approx(
        pr_full.matched_clade_oracle_ceiling
    )
    assert pr_poly.matched_clade_outgroup_oracle_ceiling == pytest.approx(
        pr_poly.matched_clade_oracle_ceiling
    )
    assert pr_full.matched_clade_outgroup_oracle_efficiency == pytest.approx(
        pr_full.matched_clade_oracle_normalized_accuracy
    )
    assert pr_poly.matched_clade_outgroup_oracle_efficiency == pytest.approx(
        pr_poly.matched_clade_oracle_normalized_accuracy
    )

    # Legacy level_i_efficiency_ratio remains populated for backward compatibility
    assert pr_full.level_i_efficiency_ratio is not None
    assert pr_poly.level_i_efficiency_ratio is not None


def test_outgroup_oracle_efficiency_regime_invariance_views_and_in_memory_fallback(
    tmp_path: Path,
) -> None:
    """All 5 *_outgroup_* metrics are strictly invariant to --regime and work across views & fixtures."""
    bundle_root = _build_synthetic_blind_bundle_for_eval(tmp_path / "SYNTH_OUTGROUP_INV")
    _enrich_bundle_with_multi_regime_oracle(bundle_root)

    truth_default = load_synthphylo_truth_bundle(bundle_root)
    truth_outgroup = load_synthphylo_truth_bundle(
        bundle_root, regime="blind_observed__with_outgroups"
    )
    truth_oracle_cog = load_synthphylo_truth_bundle(bundle_root, regime="oracle_cognacy")

    assert truth_default.oracle_summary is not None
    assert truth_default.oracle_summary.regime == "blind_observed__subtree_only"
    assert len(truth_default.oracle_summary.all_regime_view_records) == 36 * 9

    node_alias = {"N_Root": "Root", "N_West": "Proto_West", "N_East": "Proto_East"}
    proto_by_node: dict[str, dict[str, tuple[str, ...]]] = {
        "Root": {},
        "Proto_West": {},
        "Proto_East": {},
    }
    for pf in truth_default.proto_lexicons.proto_forms:
        proto_by_node[node_alias[pf.node_id]][pf.concept_id] = pf.tokens

    # Predict the subtree-only false tie ["b", "a", "t", "a"] on Proto_West:CONCEPT_001
    # (valid under subtree_only, refuted by outgroups under blind_observed__with_outgroups!).
    # Also predict a genuine miss on Proto_East:CONCEPT_003, while keeping partially merged
    # Root:CONCEPT_004 exact via its outgroup-valid tie alternative ["b", "a", "k", "u"] and
    # Proto_East:CONCEPT_002 exact via its gold tokens.
    proto_by_node["Proto_West"]["CONCEPT_001"] = ("b", "a", "t", "a")
    proto_by_node["Root"]["CONCEPT_004"] = ("b", "a", "k", "u")
    proto_by_node["Proto_East"]["CONCEPT_003"] = ("x", "x", "x")

    sub = SynthPhyloRunSubmission(
        dataset_id="SYNTH_EVAL_V2",
        inferred_newick="((L03,L01)Proto_West,(L04,L02)Proto_East)Root;",
        node_proto_forms=proto_by_node,
    )

    rep_default = evaluate_synthphylo_reconstruction(truth_default, sub)
    rep_outgroup = evaluate_synthphylo_reconstruction(
        truth_outgroup, sub, regime="blind_observed__with_outgroups"
    )
    rep_oracle_cog = evaluate_synthphylo_reconstruction(
        truth_oracle_cog, sub, regime="oracle_cognacy"
    )
    rep_mixed = evaluate_synthphylo_reconstruction(
        truth_default, sub, regime="oracle_cognacy"
    )

    # Expected outgroup numerator = 34/36:
    # - Proto_West:CONCEPT_001 scores 0.0 (subtree false tie refuted by outgroups!)
    # - Proto_East:CONCEPT_003 scores 0.0 (miss)
    # - Root:CONCEPT_004 scores 1.0 (partially merged slot kept in play; outgroup tie alt valid)
    # - Proto_East:CONCEPT_002 scores 1.0 (partially merged slot kept in play; exact gold tokens)
    expected_out_ceiling = (11.5 + 12.0 + 9.3) / 36.0
    expected_out_cons_ub = (11.8 + 12.0 + 10.65) / 36.0
    expected_out_eff = (34.0 / 36.0) / expected_out_ceiling
    expected_out_cons_eff = (34.0 / 36.0) / expected_out_cons_ub

    # Confirm the legacy subtree_only score DID credit the false tie (35/36) and used lower ceiling
    assert rep_default.proto_reconstruction.overall.raw_exact_rate == pytest.approx(35.0 / 36.0)
    assert rep_default.proto_reconstruction.level_i_efficiency_ratio != pytest.approx(
        expected_out_eff
    )

    for rep in (rep_default, rep_outgroup, rep_oracle_cog, rep_mixed):
        pr = rep.proto_reconstruction
        # Canonical Oracle-normalized fields
        assert pr.full_tree_oracle_ceiling == pytest.approx(expected_out_ceiling)
        assert pr.full_tree_oracle_normalized_accuracy == pytest.approx(expected_out_eff)
        assert pr.full_tree_consistent_tie_normalized_accuracy == pytest.approx(
            expected_out_cons_eff
        )
        assert pr.matched_clade_oracle_ceiling == pytest.approx(expected_out_ceiling)
        assert pr.matched_clade_oracle_normalized_accuracy == pytest.approx(expected_out_eff)
        # Deprecated backward-compatible aliases match identically
        assert pr.full_tree_outgroup_oracle_ceiling == pytest.approx(expected_out_ceiling)
        assert pr.full_tree_outgroup_oracle_efficiency == pytest.approx(expected_out_eff)
        assert pr.full_tree_outgroup_consistent_tie_efficiency == pytest.approx(
            expected_out_cons_eff
        )
        assert pr.matched_clade_outgroup_oracle_ceiling == pytest.approx(expected_out_ceiling)
        assert pr.matched_clade_outgroup_oracle_efficiency == pytest.approx(expected_out_eff)

    # Non-raw views (segmental_only strips tone; boundary_stripped_relabel strips tone + boundaries)
    # CONCEPT_012 has tone ⁵⁵ (*p a k a ⁵⁵) and CONCEPT_010 has explicit boundary '-' (*f a n - t a).
    proto_stripped = {k: dict(v) for k, v in proto_by_node.items()}
    proto_stripped["Root"]["CONCEPT_012"] = ("p", "a", "k", "a")
    proto_stripped["Root"]["CONCEPT_010"] = ("f", "a", "n", "t", "a")
    sub_stripped = sub.model_copy(update={"node_proto_forms": proto_stripped})

    rep_raw = evaluate_synthphylo_reconstruction(truth_default, sub_stripped, view="raw_tokens")
    rep_seg = evaluate_synthphylo_reconstruction(truth_default, sub_stripped, view="segmental_only")
    rep_bnd = evaluate_synthphylo_reconstruction(
        truth_default, sub_stripped, view="boundary_stripped_relabel"
    )
    # raw_tokens misses both CONCEPT_012 & CONCEPT_010 (32/36);
    # segmental_only recovers CONCEPT_012 (tone stripped) but still requires '-' on CONCEPT_010 (33/36);
    # boundary_stripped_relabel recovers both (34/36).
    assert rep_raw.proto_reconstruction.full_tree_oracle_normalized_accuracy == pytest.approx(
        (32.0 / 36.0) / rep_raw.proto_reconstruction.full_tree_oracle_ceiling
    )
    assert rep_seg.proto_reconstruction.full_tree_oracle_normalized_accuracy == pytest.approx(
        (33.0 / 36.0) / rep_seg.proto_reconstruction.full_tree_oracle_ceiling
    )
    assert rep_bnd.proto_reconstruction.full_tree_oracle_normalized_accuracy == pytest.approx(
        (34.0 / 36.0) / rep_bnd.proto_reconstruction.full_tree_oracle_ceiling
    )
    assert (
        rep_seg.proto_reconstruction.full_tree_oracle_ceiling
        != pytest.approx(rep_raw.proto_reconstruction.full_tree_oracle_ceiling)
    )
    assert rep_raw.proto_reconstruction.full_tree_outgroup_oracle_efficiency == pytest.approx(
        rep_raw.proto_reconstruction.full_tree_oracle_normalized_accuracy
    )
    assert rep_seg.proto_reconstruction.full_tree_outgroup_oracle_efficiency == pytest.approx(
        rep_seg.proto_reconstruction.full_tree_oracle_normalized_accuracy
    )
    assert rep_bnd.proto_reconstruction.full_tree_outgroup_oracle_efficiency == pytest.approx(
        rep_bnd.proto_reconstruction.full_tree_oracle_normalized_accuracy
    )

    # Round-trip deserialization of legacy-only and canonical-only payloads synchronizes aliases cleanly
    from cognate_reconstruction.evaluation.synthphylo_eval import (
        ProtoReconstructionEvaluation,
    )

    full_proto_dump = rep_default.proto_reconstruction.model_dump(mode="json")
    canonical_keys = (
        "full_tree_oracle_normalized_accuracy",
        "full_tree_oracle_ceiling",
        "matched_clade_oracle_normalized_accuracy",
        "matched_clade_oracle_ceiling",
        "full_tree_consistent_tie_normalized_accuracy",
    )
    legacy_keys = (
        "full_tree_outgroup_oracle_efficiency",
        "full_tree_outgroup_oracle_ceiling",
        "matched_clade_outgroup_oracle_efficiency",
        "matched_clade_outgroup_oracle_ceiling",
        "full_tree_outgroup_consistent_tie_efficiency",
    )
    legacy_only_dump = {k: v for k, v in full_proto_dump.items() if k not in canonical_keys}
    reloaded_from_legacy = ProtoReconstructionEvaluation.model_validate_json(
        json.dumps(legacy_only_dump)
    )
    assert reloaded_from_legacy.full_tree_oracle_normalized_accuracy == pytest.approx(expected_out_eff)
    assert reloaded_from_legacy.full_tree_oracle_ceiling == pytest.approx(expected_out_ceiling)
    assert reloaded_from_legacy.matched_clade_oracle_normalized_accuracy == pytest.approx(expected_out_eff)
    assert reloaded_from_legacy.matched_clade_oracle_ceiling == pytest.approx(expected_out_ceiling)
    assert reloaded_from_legacy.full_tree_consistent_tie_normalized_accuracy == pytest.approx(expected_out_cons_eff)

    canonical_only_dump = {k: v for k, v in full_proto_dump.items() if k not in legacy_keys}
    reloaded_from_canonical = ProtoReconstructionEvaluation.model_validate_json(
        json.dumps(canonical_only_dump)
    )
    assert reloaded_from_canonical.full_tree_outgroup_oracle_efficiency == pytest.approx(expected_out_eff)
    assert reloaded_from_canonical.full_tree_outgroup_oracle_ceiling == pytest.approx(expected_out_ceiling)
    assert reloaded_from_canonical.matched_clade_outgroup_oracle_efficiency == pytest.approx(expected_out_eff)
    assert reloaded_from_canonical.matched_clade_outgroup_oracle_ceiling == pytest.approx(expected_out_ceiling)
    assert reloaded_from_canonical.full_tree_outgroup_consistent_tie_efficiency == pytest.approx(expected_out_cons_eff)

    # CLI summary printer surfaces Full-Tree Oracle-Normalized Accuracy & Matched Oracle-Norm Acc
    sub_path = tmp_path / "sub_cli_oracle.json"
    sub_path.write_text(sub.model_dump_json(indent=2), encoding="utf-8")
    repo_root = Path(__file__).resolve().parents[2]
    cli_res = subprocess.run(
        [
            sys.executable,
            str(repo_root / "tools" / "evaluate_synthphylo_run.py"),
            "--bundle",
            str(bundle_root),
            "--submission",
            str(sub_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Full-Tree Oracle-Normalized Accuracy" in cli_res.stdout
    assert "Oracle-Norm Acc=" in cli_res.stdout
    assert "Matched Oracle-Norm Acc=" in cli_res.stdout
    assert "Consistent-Tie Norm Acc=" in cli_res.stdout

    # Synthetic in-memory SynthPhyloOracleSummary fixture fallback:
    # 1) Directly constructed with regime="blind_observed__with_outgroups" & empty all_regime_view_records
    rec_out = SynthPhyloOracleNodeConceptSummary(
        node_id="FAM:N_Root",
        raw_node_id="N_Root",
        concept_id="FAM:CONCEPT_001",
        raw_concept_id="CONCEPT_001",
        regime="blind_observed__with_outgroups",
        view="raw_tokens",
        etymon_identifiable=True,
        num_competing_etymons=1,
        etymon_tie_probability=1.0,
        fully_cognate_across_children=True,
        cognate_leaf_fraction=1.0,
        bayes_tie_expectation=0.85,
        consistent_tie_upper_bound=0.95,
    )
    in_mem_out = SynthPhyloOracleSummary(
        schema_version="identifiability-oracle-v1",
        family_id="FAM",
        dataset_id="FAM",
        regime="blind_observed__with_outgroups",
        view="raw_tokens",
        k_max_alternatives=4,
        records=(rec_out,),
    )
    assert (
        in_mem_out.record_for(
            "N_Root",
            "CONCEPT_001",
            regime="blind_observed__with_outgroups",
            view="raw_tokens",
        )
        == rec_out
    )
    assert (
        in_mem_out.record_for(
            "N_Root",
            "CONCEPT_001",
            regime="blind_observed__subtree_only",
            view="raw_tokens",
        )
        is None
    )

    # 2) Directly constructed with regime="blind_observed__subtree_only" MUST NOT return subtree record
    #    when caller asks for regime="blind_observed__with_outgroups".
    rec_sub = rec_out.model_copy(update={"regime": "blind_observed__subtree_only", "bayes_tie_expectation": 0.4})
    in_mem_sub = SynthPhyloOracleSummary(
        schema_version="identifiability-oracle-v1",
        family_id="FAM",
        dataset_id="FAM",
        regime="blind_observed__subtree_only",
        view="raw_tokens",
        k_max_alternatives=4,
        records=(rec_sub,),
    )
    assert in_mem_sub.record_for("N_Root", "CONCEPT_001") == rec_sub
    assert (
        in_mem_sub.record_for(
            "N_Root",
            "CONCEPT_001",
            regime="blind_observed__with_outgroups",
            view="raw_tokens",
        )
        is None
    )
