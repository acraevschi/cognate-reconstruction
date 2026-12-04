"""Stage 1 Wave 1A regression tests for CLDF ingestion, tree induction/normalization,
DistanceMatrix validation, and direct WorkbenchPayload historical-binding guards.
"""

from __future__ import annotations

import csv
import json
import math
import shutil
from pathlib import Path

import pytest
from pydantic import ValidationError

from cognate_reconstruction.ingestion import (
    CLDFIngestionError,
    induce_tree,
    ingest_payload,
    load_cldf_dataset,
    normalize_tree,
    to_newick,
)
from cognate_reconstruction.ingestion.cldf import GRAPHEME_PHONEME_RULE_ID
from cognate_reconstruction.ingestion.preparation import assert_targets_are_hidden
from cognate_reconstruction.schemas.historical import (
    HistoricalFormBinding,
    HistoricalFormRole,
)
from cognate_reconstruction.schemas.ingestion import DistanceMatrix, WorkbenchPayload
from cognate_reconstruction.schemas.lexicon import (
    FormProvenance,
    LanguageLexicon,
    LexicalForm,
)
from cognate_reconstruction.tree import parse_newick

FIXTURE = Path(__file__).resolve().parents[2] / "examples" / "lexibank_fixture"


def _lexicon(
    variety_id: str,
    forms: tuple[tuple[str, tuple[str, ...]], ...],
    *,
    cognate_prefix: str | None = None,
) -> LanguageLexicon:
    return LanguageLexicon(
        variety_id=variety_id,
        name=variety_id,
        forms=tuple(
            LexicalForm(
                form_id=f"{variety_id}:{concept_id}:{idx}",
                variety_id=variety_id,
                concept_id=concept_id,
                segments=segments,
                cognate_set_id=(
                    f"{cognate_prefix}:{concept_id}"
                    if cognate_prefix is not None
                    else None
                ),
            )
            for idx, (concept_id, segments) in enumerate(forms)
        ),
    )


def _historical_binding(
    *,
    node_id: str,
    role: HistoricalFormRole,
    source_variety_id: str,
    concept_id: str = "water",
    segments: tuple[str, ...] = ("p", "a"),
) -> HistoricalFormBinding:
    return HistoricalFormBinding(
        node_id=node_id,
        role=role,
        source_variety_id=source_variety_id,
        source_declared_historical=True,
        forms=(
            LexicalForm(
                form_id=f"{source_variety_id}:{concept_id}",
                variety_id=node_id,
                concept_id=concept_id,
                segments=segments,
                provenance=FormProvenance(
                    dataset_id="fixture",
                    source_language_id=source_variety_id,
                    source_form_id=f"{source_variety_id}:{concept_id}",
                ),
            ),
        ),
    )


# ---------------------------------------------------------------------------
# 1. Duplicate Concepticon_ID deduplication in CLDF ingestion
# ---------------------------------------------------------------------------


def test_cldf_deduplicates_shared_concepticon_ids_deterministically(
    tmp_path: Path,
) -> None:
    root = tmp_path / "dup_concepticon"
    shutil.copytree(FIXTURE, root)
    cldf = root / "cldf"

    # Two distinct Parameter_IDs sharing Concepticon_ID=948 (one missing
    # Concepticon_Gloss so we also verify deterministic gloss preference), plus
    # a second duplicate Concepticon_ID=221 with both glosses present.
    (cldf / "parameters.csv").write_text(
        "ID,Name,Concepticon_ID,Concepticon_Gloss\n"
        "water_alt,water fallback,948,\n"
        "water,water,948,WATER\n"
        "fire_b,fire b,221,FIRE\n"
        "fire_a,fire a,221,FIRE\n",
        encoding="utf-8",
    )
    (cldf / "forms.csv").write_text(
        "ID,Language_ID,Parameter_ID,Form,Segments\n"
        "a-water,A,water,pa,p a\n"
        "a-water-alt,A,water_alt,paka,p a k a\n"
        "b-water,B,water_alt,ba,b a\n"
        "a-fire,A,fire_a,ta,t a\n"
        "b-fire,B,fire_b,da,d a\n",
        encoding="utf-8",
    )
    (cldf / "cognates.csv").write_text(
        "ID,Form_ID,Cognateset_ID,Segment_Slice,Alignment\n"
        "c1,a-water,water-1,,p a\n"
        "c2,a-water-alt,water-1,,p a k a\n"
        "c3,b-water,water-1,,b a\n"
        "c4,a-fire,fire-1,,t a\n"
        "c5,b-fire,fire-1,,d a\n",
        encoding="utf-8",
    )

    loaded = load_cldf_dataset(root)
    payload = loaded.to_payload()
    assert [(c.concept_id, c.gloss, c.concepticon_id) for c in payload.concepts] == [
        ("221", "FIRE", "221"),
        ("948", "WATER", "948"),
    ]


def test_cldf_stays_strict_and_does_not_fallback_to_formtable_cognacy(
    tmp_path: Path,
) -> None:
    root = tmp_path / "cognacy_only"
    shutil.copytree(FIXTURE, root)
    cldf = root / "cldf"
    metadata = json.loads((cldf / "cldf-metadata.json").read_text(encoding="utf-8"))
    metadata["tables"] = [
        t for t in metadata["tables"] if t["url"] != "cognates.csv"
    ]
    for table in metadata["tables"]:
        if table["url"] == "forms.csv":
            table["tableSchema"]["columns"].append(
                {"name": "Cognacy", "datatype": "string"}
            )
    (cldf / "cognates.csv").unlink()
    (cldf / "cldf-metadata.json").write_text(
        json.dumps(metadata), encoding="utf-8"
    )
    (cldf / "forms.csv").write_text(
        "ID,Language_ID,Parameter_ID,Form,Segments,Cognacy\n"
        "a-water,A,water,pa,p a,1\n"
        "b-water,B,water,ba,b a,1\n",
        encoding="utf-8",
    )
    with pytest.raises(CLDFIngestionError, match="requires cognate evidence"):
        load_cldf_dataset(root)


# ---------------------------------------------------------------------------
# 2. grapheme/phoneme slash-token reduction on CognateMembershipProvenance.alignment
# ---------------------------------------------------------------------------


def test_cldf_reduces_grapheme_phoneme_tokens_in_membership_alignment(
    tmp_path: Path,
) -> None:
    root = tmp_path / "alignment_slash"
    shutil.copytree(FIXTURE, root)
    cldf = root / "cldf"
    (cldf / "forms.csv").write_text(
        "ID,Language_ID,Parameter_ID,Form,Segments\n"
        "a-water,A,water,ṅuŋ,ɲ i~u/u ṅ/ŋ\n"
        "b-water,B,water,hu,/h u\n",
        encoding="utf-8",
    )
    (cldf / "cognates.csv").write_text(
        "ID,Form_ID,Cognateset_ID,Segment_Slice,Alignment\n"
        "c1,a-water,water-1,,ɲ i~u/u - ṅ/ŋ\n"
        "c2,b-water,water-1,,/h u - -\n",
        encoding="utf-8",
    )

    loaded = load_cldf_dataset(root)
    forms = {
        form.provenance.source_form_id: form
        for lexicon in loaded.lexicons
        for form in lexicon.forms
    }
    assert forms["a-water"].segments == ("ɲ", "u", "ŋ")
    assert forms["a-water"].cognate_memberships[0].provenance.alignment == (
        "ɲ",
        "u",
        "-",
        "ŋ",
    )
    assert (
        GRAPHEME_PHONEME_RULE_ID
        in forms["a-water"].cognate_memberships[0].provenance.compatibility_rule_ids
    )
    assert forms["b-water"].segments == ("h", "u")
    assert forms["b-water"].cognate_memberships[0].provenance.alignment == (
        "h",
        "u",
        "-",
        "-",
    )
    assert (
        GRAPHEME_PHONEME_RULE_ID
        in forms["b-water"].cognate_memberships[0].provenance.compatibility_rule_ids
    )


def test_cldf_rejects_malformed_slash_in_membership_alignment(
    tmp_path: Path,
) -> None:
    root = tmp_path / "bad_alignment_slash"
    shutil.copytree(FIXTURE, root)
    cldf = root / "cldf"
    with (cldf / "cognates.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
        fields = list(rows[0])
    rows[0]["Alignment"] = "p/ a"
    with (cldf / "cognates.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    with pytest.raises(CLDFIngestionError, match="grapheme/phoneme"):
        load_cldf_dataset(root)


# ---------------------------------------------------------------------------
# 3. induce_tree & DistanceMatrix hardening
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["neighbor", "upgma"])
def test_induce_tree_handles_disjoint_concept_pairs_with_maximal_distance(
    method: str,
) -> None:
    lexicons = (
        _lexicon("lang:A", (("c1", ("p", "a")),)),
        _lexicon("lang:B", (("c2", ("t", "i")),)),
        _lexicon("lang:C", (("c1", ("p", "a")), ("c2", ("t", "i")))),
    )
    artifact = induce_tree(lexicons, method=method)  # type: ignore[arg-type]
    assert artifact.distance_matrix is not None
    taxa = artifact.distance_matrix.taxa
    assert taxa == ("lang:A", "lang:B", "lang:C")
    idx_a, idx_b, idx_c = taxa.index("lang:A"), taxa.index("lang:B"), taxa.index("lang:C")
    assert artifact.distance_matrix.values[idx_a][idx_b] == 1.0
    assert artifact.distance_matrix.values[idx_b][idx_a] == 1.0
    assert artifact.distance_matrix.values[idx_a][idx_c] == 0.0
    assert artifact.distance_matrix.values[idx_b][idx_c] == 0.0
    parsed = parse_newick(artifact.newick)
    assert parsed.get_leaf_labels() == {"lang:A", "lang:B", "lang:C"}


def test_induce_tree_guards_boundary_only_and_null_symbol_forms() -> None:
    # Mix of valid and degenerate forms inside lexicons
    mixed = (
        _lexicon(
            "A",
            (
                ("c_boundary", ("+",)),
                ("c_hyphen", ("-",)),
                ("c_null", ("Ø",)),
                ("c_mixed_null", ("p", "Ø", "a")),
                ("c_ok", ("k", "a")),
            ),
        ),
        _lexicon(
            "B",
            (
                ("c_boundary", ("p", "a")),
                ("c_null", ("t", "a")),
                ("c_mixed_null", ("p", "a")),
                ("c_ok", ("k", "a")),
            ),
        ),
    )
    artifact = induce_tree(mixed)
    assert artifact.distance_matrix is not None
    assert artifact.distance_matrix.taxa == ("A", "B")
    assert artifact.distance_matrix.values[0][1] == 0.0

    # A lexicon whose ONLY form is boundary-only or "Ø" still induces cleanly
    only_degenerate = (
        _lexicon("A", (("c1", ("+",)),)),
        _lexicon("B", (("c1", ("Ø",)),)),
        _lexicon("C", (("c1", ("p", "a")),)),
    )
    artifact_deg = induce_tree(only_degenerate)
    assert artifact_deg.distance_matrix is not None
    assert artifact_deg.distance_matrix.values == (
        (0.0, 1.0, 1.0),
        (1.0, 0.0, 1.0),
        (1.0, 1.0, 0.0),
    )
    assert parse_newick(artifact_deg.newick).get_leaf_labels() == {"A", "B", "C"}


@pytest.mark.parametrize(
    "bad_values",
    [
        ((0.0, math.nan), (math.nan, 0.0)),
        ((math.nan, 0.5), (0.5, 0.0)),
        ((0.0, math.inf), (math.inf, 0.0)),
        ((0.0, -math.inf), (-math.inf, 0.0)),
        ((math.inf, 0.0), (0.0, 0.0)),
    ],
)
def test_distance_matrix_rejects_nan_and_inf(
    bad_values: tuple[tuple[float, ...], ...],
) -> None:
    with pytest.raises(ValidationError):
        DistanceMatrix(taxa=("A", "B"), values=bad_values, method="lexstat-sca")


# ---------------------------------------------------------------------------
# 4. Direct WorkbenchPayload ingestion guards & unconditional assign_node_ids
# ---------------------------------------------------------------------------


def test_ingest_payload_rejects_target_source_variety_in_lexicons() -> None:
    payload = WorkbenchPayload(
        lexicons=(
            _lexicon("A", (("water", ("p", "a")),)),
            _lexicon("B", (("water", ("b", "a")),)),
            _lexicon("GOLD", (("water", ("p", "a")),)),
        ),
        newick="(A,B,GOLD)PROTO;",
        historical_form_bindings=(
            _historical_binding(
                node_id="PROTO",
                role=HistoricalFormRole.TARGET,
                source_variety_id="GOLD",
            ),
        ),
    )
    with pytest.raises(ValueError, match="still present in the lexicons"):
        ingest_payload(payload)


def test_ingest_payload_and_guard_reject_anchor_source_variety_in_lexicons() -> None:
    payload = WorkbenchPayload(
        lexicons=(
            _lexicon("A", (("water", ("p", "a")),)),
            _lexicon("B", (("water", ("b", "a")),)),
            _lexicon("ANC", (("water", ("p", "a")),)),
        ),
        newick="(A,B,ANC)PROTO;",
        historical_form_bindings=(
            _historical_binding(
                node_id="PROTO",
                role=HistoricalFormRole.ANCHOR,
                source_variety_id="ANC",
            ),
        ),
    )
    with pytest.raises(ValueError, match="anchor source varieties"):
        assert_targets_are_hidden(payload)
    with pytest.raises(ValueError, match="anchor source varieties"):
        ingest_payload(payload)


def test_ingest_payload_and_guard_reject_same_node_holding_target_and_anchor() -> None:
    payload = WorkbenchPayload(
        lexicons=(
            _lexicon("A", (("water", ("p", "a")),)),
            _lexicon("B", (("water", ("b", "a")),)),
        ),
        newick="(A,B)PROTO;",
        historical_form_bindings=(
            _historical_binding(
                node_id="PROTO",
                role=HistoricalFormRole.TARGET,
                source_variety_id="SRC_TARGET",
            ),
            _historical_binding(
                node_id="PROTO",
                role=HistoricalFormRole.ANCHOR,
                source_variety_id="SRC_ANCHOR",
            ),
        ),
    )
    with pytest.raises(ValueError, match="both target and anchor roles"):
        assert_targets_are_hidden(payload)
    with pytest.raises(ValueError, match="both target and anchor roles"):
        ingest_payload(payload)


def test_ingest_payload_rejects_duplicate_internal_node_ids_without_bindings() -> None:
    payload = WorkbenchPayload(
        lexicons=(
            _lexicon("A", (("water", ("p", "a")),)),
            _lexicon("B", (("water", ("b", "a")),)),
            _lexicon("C", (("water", ("f", "a")),)),
            _lexicon("D", (("water", ("v", "a")),)),
        ),
        newick="((A,B)DUP,(C,D)DUP)ROOT;",
    )
    with pytest.raises(ValueError, match="not unique"):
        ingest_payload(payload)


def test_ingest_payload_rejects_internal_node_colliding_with_leaf_without_bindings() -> None:
    payload = WorkbenchPayload(
        lexicons=(
            _lexicon("A", (("water", ("p", "a")),)),
            _lexicon("B", (("water", ("b", "a")),)),
            _lexicon("C", (("water", ("f", "a")),)),
        ),
        newick="((A,B)A,C)ROOT;",
    )
    with pytest.raises(ValueError, match="not unique"):
        ingest_payload(payload)


# ---------------------------------------------------------------------------
# 5. normalize_tree & tree/core.py branch length preservation
# ---------------------------------------------------------------------------


def test_parse_and_serialize_distinguish_omitted_vs_explicit_zero_lengths() -> None:
    unlengthed = parse_newick("(A,B)PROTO;")
    assert unlengthed.branch_length is None
    assert all(child.branch_length is None for child in unlengthed.children)
    assert to_newick(unlengthed) == "(A,B)PROTO;"

    explicit_zero = parse_newick("(A:0.0,B:0.5)PROTO;")
    assert explicit_zero.branch_length is None
    assert explicit_zero.children[0].branch_length == 0.0
    assert explicit_zero.children[1].branch_length == 0.5
    assert to_newick(explicit_zero) == "(A:0,B:0.5)PROTO;"

    normalized = normalize_tree(explicit_zero, {"A", "B"})
    assert normalized.children[0].branch_length == 0.0
    assert to_newick(normalized) == "(A:0,B:0.5)PROTO;"


def test_normalize_tree_unary_collapse_preserves_mixed_and_zero_branch_lengths() -> None:
    # Both known floats -> summed
    both_known = normalize_tree(
        parse_newick("((A:0.3,X:0.2)U:0.4,B:0.5)PROTO;"),
        {"A", "B"},
    )
    assert both_known.children[0].branch_length == pytest.approx(0.7)
    assert to_newick(both_known) == "(A:0.7,B:0.5)PROTO;"

    # Upper is None, lower is float -> preserves lower float (0.3)
    upper_none = normalize_tree(
        parse_newick("((A:0.3,X:0.2)U,B:0.5)PROTO;"),
        {"A", "B"},
    )
    assert upper_none.children[0].branch_length == pytest.approx(0.3)
    assert to_newick(upper_none) == "(A:0.3,B:0.5)PROTO;"

    # Upper is float, lower is None -> preserves upper float (0.4)
    lower_none = normalize_tree(
        parse_newick("((A,X)U:0.4,B:0.5)PROTO;"),
        {"A", "B"},
    )
    assert lower_none.children[0].branch_length == pytest.approx(0.4)
    assert to_newick(lower_none) == "(A:0.4,B:0.5)PROTO;"

    # Both explicit zero -> preserves 0.0
    both_zero = normalize_tree(
        parse_newick("((A:0.0,X:0.2)U:0.0,B:0.5)PROTO;"),
        {"A", "B"},
    )
    assert both_zero.children[0].branch_length == 0.0
    assert to_newick(both_zero) == "(A:0,B:0.5)PROTO;"

    # Both omitted (None) -> remains None
    both_none = normalize_tree(
        parse_newick("((A,X)U,B)PROTO;"),
        {"A", "B"},
    )
    assert both_none.children[0].branch_length is None
    assert to_newick(both_none) == "(A,B)PROTO;"
