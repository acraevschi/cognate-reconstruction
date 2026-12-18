"""Strict CLDF/Lexibank ingestion into workbench-native lexical schemas."""

from __future__ import annotations

import unicodedata
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from pydantic import Field, field_serializer
from pycldf import Dataset

from cognate_reconstruction.schemas.common import (
    MORPHOLOGICAL_BOUNDARY_TOKENS,
    NonEmptyStr,
    WorkbenchModel,
    sorted_token_set,
)
from cognate_reconstruction.schemas.ingestion import WorkbenchPayload
from cognate_reconstruction.schemas.lexicon import (
    CognateMembership,
    CognateMembershipInterpretation,
    CognateMembershipProvenance,
    CognateMembershipScope,
    ConceptMetadata,
    FormProvenance,
    LanguageLexicon,
    LexicalForm,
)
from cognate_reconstruction.schemas.phoneme_classes import PhonemeClassFileSpec
from cognate_reconstruction.schemas.wordlist_input import (
    InitialPromptPriors,
    InputForm,
    LexemeParadigm,
    ParadigmCellForm,
    PartialStructuredPriors,
    TaxonSpec,
    WordlistInput,
)
from cognate_reconstruction.ingestion.compatibility import tree_glottocode_for


class CLDFIngestionError(ValueError):
    """A user-actionable failure while adapting local CLDF data."""


class CLDFLoadResult(WorkbenchModel):
    """One local dataset adapted without depending on legacy generator models."""

    dataset_id: NonEmptyStr
    metadata_path: NonEmptyStr
    lexicons: tuple[LanguageLexicon, ...]
    concepts: tuple[ConceptMetadata, ...] = ()
    paradigms: tuple[LexemeParadigm, ...] = ()
    loan_form_ids: frozenset[NonEmptyStr] = frozenset()
    trees: dict[NonEmptyStr, NonEmptyStr] = Field(default_factory=dict)

    @field_serializer("loan_form_ids", when_used="json")
    def serialize_loan_form_ids(self, value: frozenset[str]) -> list[str]:
        return sorted_token_set(value)

    @property
    def num_forms(self) -> int:
        return sum(len(lexicon.forms) for lexicon in self.lexicons)

    def to_payload(self, *, newick: str | None = None) -> WorkbenchPayload:
        return WorkbenchPayload(
            lexicons=self.lexicons,
            concepts=self.concepts,
            newick=newick,
        )


def _safe_str(value: Any) -> str:
    return str(value) if value is not None else ""


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return _safe_str(value).strip().lower() in {"1", "true", "yes"}


def _nullable_bool(value: Any) -> bool | None:
    if value is None or _safe_str(value).strip() == "":
        return None
    return _as_bool(value)


def _tokens(value: Any) -> tuple[str, ...]:
    """Use existing CLDF tokens only; raw orthography is never segmented."""
    if isinstance(value, (list, tuple)):
        items = value
    elif isinstance(value, str):
        items = value.split()
    else:
        return ()
    return tuple(
        unicodedata.normalize("NFC", token)
        for item in items
        if (token := _safe_str(item).strip())
    )


def _values(value: Any, *, split_whitespace: bool = False) -> tuple[str, ...]:
    if isinstance(value, (list, tuple)):
        items = value
    elif isinstance(value, str):
        items = value.split() if split_whitespace else (value,)
    else:
        return ()
    return tuple(
        text
        for item in items
        if (text := _safe_str(item).strip())
    )


_SEGMENT_SLICE = re.compile(r"^(\d+)(?::(\d+))?$")

PARTIAL_COGNACY_COLUMN = "Partial_Cognacy"
"""The Lexibank column that codes cognacy one morpheme at a time.

It is not a CLDF term and carries no `propertyUrl`, which is why a loader that
looks for `Cognateset_ID` or a `CognateTable` sees a dataset with no cognate
evidence at all. On `hillburmish` that is the whole signal: `Cognacy` is empty
in 4032 of 4032 rows and `Partial_Cognacy` is populated in 4032 of 4032.

The value is whitespace-separated set IDs, one per morpheme, in the order the
morphemes appear. `Rangoon-962_alleverything-1` has segments
`m̥ ɑ̃ ²² + tθ ɑ ⁵³ + m̥ j ɑ ⁵³` and `Partial_Cognacy = 3078 536 3079`.
"""


GRAPHEME_PHONEME_RULE_ID = "lexibank-grapheme-phoneme-split"
"""Recorded on every form whose tokens carried a `pylexibank` slash.

`pylexibank` writes one segment as `grapheme/phoneme` when an orthography
profile mapped a written character to a different sound. `ṅ/ŋ` is one token,
not two, and the harness used to carry it whole.

That is wrong twice over. The contract is a phonemicized lexicon, and on
`hillburmish` the left side is not a phoneme at all: measured over all 4032
rows, `ṅ`, `ḥ`, `ñ`, `ch`, `o₁` and `o₂` never occur as a segment of their own,
while `ŋ` occurs 930 times and `ɔ` 542. The left side is a letter of a script.
Carried whole, the token also corresponds with nothing, so 24 of the 37
`burmic` gold concepts and 182 of the 900 `romance` gold concepts had no
alternative any daughter could reach.

Taking the right side is not a choice between two readings. It is the value the
profile mapped to, and it is what the daughter says. Where both sides happen to
be sounds of the language — `meloniromance` writes `ɪ/j`, `u/w` and `w/u`, and
both directions occur — the right side is still the realized form, which is the
observation the comparative method compares. Whether a model reconstructing the
underlying value instead deserves a gold alternative is a separate question,
and `docs/benchmarks.md` records that it is unmeasured rather than settled.
"""


def _phoneme_side(token: str, *, raw_form_id: str) -> str:
    """The phoneme of a `grapheme/phoneme` token, or the token unchanged.

    Refuses rather than guesses. A token with two separators, or with nothing
    after the separator, is a data problem with no safe reading, and there is
    none in the local corpus: measured over the 174 checked-in CLDF datasets,
    zero segments carry either shape. Sixteen carry an *empty* grapheme, such
    as `/h`, which this reads as `h` because the phoneme is intact.
    """
    if "/" not in token:
        return token
    parts = token.split("/")
    if len(parts) != 2 or not parts[1]:
        raise CLDFIngestionError(
            f"form {raw_form_id!r} has segment {token!r}, which is neither a "
            "plain token nor a grapheme/phoneme pair"
        )
    return parts[1]


def _morpheme_groups(segments: tuple[str, ...]) -> tuple[tuple[int, ...], ...]:
    """Zero-based segment positions per morpheme, boundaries excluded.

    Cutting at a boundary the data records is mechanical. Deciding *which*
    morpheme answers which is not, and this function never does it.
    """
    groups: list[list[int]] = [[]]
    for index, segment in enumerate(segments):
        if segment in MORPHOLOGICAL_BOUNDARY_TOKENS:
            if groups[-1]:
                groups.append([])
            continue
        groups[-1].append(index)
    return tuple(tuple(group) for group in groups if group)


def _segment_indices(
    specifications: tuple[str, ...],
    *,
    segments: tuple[str, ...],
    slice_unit: str,
    membership_id: str,
) -> tuple[int, ...]:
    """Normalize one-based inclusive source slices to segment positions."""
    if slice_unit == "segment":
        units = tuple((index,) for index in range(len(segments)))
    elif slice_unit == "morpheme":
        units = _morpheme_groups(segments)
    else:
        raise ValueError(f"unknown cognate slice unit {slice_unit!r}")
    indices: list[int] = []
    for specification in specifications:
        match = _SEGMENT_SLICE.fullmatch(specification)
        if match is None:
            raise CLDFIngestionError(
                f"cognate membership {membership_id!r} has malformed "
                f"Segment_Slice value {specification!r}"
            )
        start = int(match.group(1))
        stop = int(match.group(2) or start)
        if start < 1 or stop < start or stop > len(units):
            raise CLDFIngestionError(
                f"cognate membership {membership_id!r} has Segment_Slice "
                f"{specification!r} outside a {len(units)}-{slice_unit} form"
            )
        for unit in units[start - 1 : stop]:
            indices.extend(unit)
    if len(indices) != len(set(indices)):
        raise CLDFIngestionError(
            f"cognate membership {membership_id!r} has overlapping "
            "Segment_Slice ranges"
        )
    return tuple(indices)


def _partial_cognacy_rows(
    value: Any,
    *,
    segments: tuple[str, ...],
    dataset_id: str,
    raw_form_id: str,
    row_number: int,
    sources: tuple[str, ...],
    comment: str | None,
) -> list[dict[str, Any]]:
    """One membership row per morpheme, in the order the morphemes appear.

    The IDs and the morphemes are matched position by position, which is the
    only reading the column defines. A row whose counts disagree is a data
    problem and stops the load, naming the form: zipping the shorter of the two
    would silently attach a set ID to a morpheme nobody said it belonged to,
    and that is how a corpus acquires a fiction. Measured on `hillburmish`, all
    4032 rows agree.
    """
    cognate_ids = _values(value, split_whitespace=True)
    if not cognate_ids:
        return []
    groups = _morpheme_groups(segments)
    if len(cognate_ids) != len(groups):
        raise CLDFIngestionError(
            f"form {raw_form_id!r} has {len(cognate_ids)} "
            f"{PARTIAL_COGNACY_COLUMN} IDs but {len(groups)} morphemes: "
            f"{' '.join(cognate_ids)} against {' '.join(segments)}"
        )
    return [
        {
            "membership_id": (
                f"{dataset_id}:partial-cognacy:{raw_form_id}:{position}"
            ),
            "source_membership_id": raw_form_id,
            "raw_cognate_id": cognate_id,
            # One-based inclusive, the same spelling a CognateTable
            # `Segment_Slice` uses, so both sources reach `_segment_indices`
            # through one path and cannot drift apart.
            "segment_slice": (str(position),),
            "alignment": (),
            "sources": sources,
            "cognate_detection_method": None,
            "alignment_method": None,
            "alignment_source": None,
            "doubt": None,
            "comment": comment,
            "source_table": "FormTable",
            "source_row": row_number,
        }
        for position, cognate_id in enumerate(cognate_ids, start=1)
    ]


def _find_metadata(dataset_path: Path) -> Path:
    if dataset_path.is_file():
        return dataset_path
    cldf_dir = dataset_path / "cldf"
    candidates = (
        sorted(cldf_dir.glob("*-metadata.json"))
        if cldf_dir.is_dir()
        else []
    )
    if not candidates:
        candidates = sorted(dataset_path.glob("*-metadata.json"))
    if not candidates:
        raise CLDFIngestionError(
            f"{dataset_path} contains no CLDF metadata JSON; pass a Lexibank "
            "dataset directory or a *-metadata.json file"
        )
    return candidates[0]


def _table_has_column(
    dataset: Dataset,
    table_name: str,
    column_name: str,
) -> bool:
    try:
        table = dataset[table_name]
    except KeyError:
        return False
    return any(
        column.name == column_name or column.header == column_name
        for column in table.tableSchema.columns
    )


def _column_property_url(
    dataset: Dataset,
    table_name: str,
    column_name: str,
) -> str | None:
    try:
        table = dataset[table_name]
    except KeyError:
        return None
    for column in table.tableSchema.columns:
        if column.name == column_name or column.header == column_name:
            return str(column.propertyUrl) if column.propertyUrl else None
    return None


def _has_table(dataset: Dataset, table_name: str) -> bool:
    try:
        dataset[table_name]
    except KeyError:
        return False
    return True


def _concept_id(dataset_id: str, parameter_id: str, concepticon_id: str) -> str:
    return concepticon_id or f"{dataset_id}:{parameter_id}"


def _read_paradigms_table(
    dataset: Dataset,
    *,
    dataset_id: str,
    languages: dict[str, dict[str, Any]],
    parameters: dict[str, dict[str, Any]],
    strip_dataset_prefix: bool = False,
) -> tuple[LexemeParadigm, ...]:
    """Read optional ``paradigms.csv`` / ``ParadigmTable`` (never reading ``Etymon_ID``)."""
    table = None
    for candidate in ("paradigms.csv", "ParadigmTable"):
        try:
            table = dataset[candidate]
            break
        except KeyError:
            continue
    if table is None:
        return ()

    grouped: dict[tuple[str, str], list[ParadigmCellForm]] = defaultdict(list)
    citation_by_pair: dict[tuple[str, str], str] = {}

    for row_number, row in enumerate(table, start=2):
        raw_cell_form_id = _safe_str(row.get("ID")).strip() or f"par-row-{row_number}"
        source_language_id = _safe_str(row.get("Language_ID")).strip()
        parameter_id = _safe_str(row.get("Parameter_ID")).strip()
        cell_id = _safe_str(row.get("Cell_ID")).strip()
        language = languages.get(source_language_id)
        if language is None or not parameter_id or not cell_id:
            continue
        raw_segments = _tokens(row.get("Segments"))
        if not raw_segments:
            continue
        segments = tuple(
            _phoneme_side(token, raw_form_id=raw_cell_form_id)
            for token in raw_segments
        )
        parameter = parameters.get(parameter_id)
        if strip_dataset_prefix:
            variety_id = source_language_id
            concept_id = parameter_id
            cell_form_id = raw_cell_form_id
        else:
            variety_id = str(language["variety_id"])
            concept_id = (
                str(parameter["concept_id"])
                if parameter is not None
                else f"{dataset_id}:{parameter_id}"
            )
            cell_form_id = f"{dataset_id}:{raw_cell_form_id}"
        is_citation = _as_bool(row.get("Is_Citation"))
        cell = ParadigmCellForm(
            cell_form_id=cell_form_id,
            cell_id=cell_id,
            is_citation=is_citation,
            segments=segments,
        )
        key = (variety_id, concept_id)
        grouped[key].append(cell)
        if is_citation and key not in citation_by_pair:
            citation_by_pair[key] = cell_form_id

    paradigms: list[LexemeParadigm] = []
    for (variety_id, concept_id), cells in sorted(grouped.items()):
        paradigms.append(
            LexemeParadigm(
                variety_id=variety_id,
                concept_id=concept_id,
                citation_form_id=citation_by_pair.get((variety_id, concept_id)),
                cells=tuple(cells),
            )
        )
    return tuple(paradigms)


def _read_tree_table(dataset: Dataset) -> dict[str, str]:
    """Read optional ``trees.csv`` / ``TreeTable`` rows into ``{tree_id: newick}``."""
    table = None
    for candidate in ("trees.csv", "TreeTable"):
        try:
            table = dataset[candidate]
            break
        except KeyError:
            continue
    if table is None:
        return {}
    trees: dict[str, str] = {}
    for idx, row in enumerate(table, start=1):
        raw_newick = _safe_str(row.get("Newick")).strip()
        if not raw_newick:
            continue
        tree_id = _safe_str(row.get("ID")).strip() or f"T{idx:02d}"
        trees[tree_id] = raw_newick
    return trees


def load_cldf_dataset(
    dataset_path: str | Path,
    *,
    dataset_id: str | None = None,
    require_cognates: bool = True,
    include_paradigms: bool = False,
    read_loan_metadata: bool = False,
    read_tree_table: bool = False,
) -> CLDFLoadResult:
    """Load a local Lexibank/CLDF wordlist with tokenized forms and optional cognates/paradigms/loans/trees.

    Identity is dataset scoped. ``source_glottocode`` records the language
    table value, while ``tree_glottocode`` remains a separate field that a
    later classification adapter may explicitly override.

    When ``require_cognates=True`` (the default), preserves strict backward-compatible
    behavior requiring pre-supplied cognate annotations and dropping unannotated forms.
    When ``require_cognates=False``, ingests cognate-free CLDF wordlists cleanly without
    dropping unannotated forms.
    """
    requested_path = Path(dataset_path).expanduser().resolve()
    metadata_path = _find_metadata(requested_path)
    dataset_root = (
        metadata_path.parent.parent
        if metadata_path.parent.name == "cldf"
        else metadata_path.parent
    )
    if dataset_id is None:
        resolved_dataset_id = dataset_root.name
    else:
        if not isinstance(dataset_id, str) or not dataset_id.strip():
            raise CLDFIngestionError("dataset_id must be a non-empty string")
        resolved_dataset_id = dataset_id.strip()
    dataset_id = resolved_dataset_id
    try:
        dataset = Dataset.from_metadata(metadata_path)
    except Exception as error:
        raise CLDFIngestionError(
            f"could not read CLDF metadata {metadata_path}: {error}"
        ) from error

    has_inline_cognates = _table_has_column(
        dataset, "FormTable", "Cognateset_ID"
    )
    has_cognate_table = _has_table(dataset, "CognateTable")
    cognate_slice_unit = (
        "segment"
        if _column_property_url(
            dataset,
            "CognateTable",
            "Segment_Slice",
        )
        == "http://cldf.clld.org/v1.0/terms.rdf#segmentSlice"
        else "morpheme"
    )
    has_partial_cognacy = (
        not has_inline_cognates
        and not has_cognate_table
        and _table_has_column(dataset, "FormTable", PARTIAL_COGNACY_COLUMN)
    )
    """Whether this dataset's cognacy is read one morpheme at a time.

    Deliberately last, and deliberately exclusive. `Partial_Cognacy` is a
    Lexibank custom column; a `CognateTable` and a FormTable `Cognateset_ID`
    are CLDF terms, and a dataset that publishes one of those has said where
    its cognacy lives. Reading both would put two ID namespaces into one
    `cognate_set_id` space: measured over the twelve local datasets that carry
    `Partial_Cognacy`, four also populate `Cognacy`, and on `crossandean` the
    two columns disagree on 7511 of 7518 rows because they number different
    things. One dataset, one reading.

    `Cognacy` itself stays unread here, as it always has been. It is not a CLDF
    term either, and no form in `hillburmish` carries a value in it.
    """
    if require_cognates and not has_inline_cognates and not has_cognate_table and not has_partial_cognacy:
        raise CLDFIngestionError(
            f"{dataset_id!r} has neither FormTable Cognateset_ID values, a "
            f"CognateTable, nor FormTable {PARTIAL_COGNACY_COLUMN} values; "
            "the reconstruction harness requires cognate evidence"
        )

    languages: dict[str, dict[str, Any]] = {}
    try:
        language_rows = dataset["LanguageTable"]
    except KeyError as error:
        raise CLDFIngestionError(
            f"{dataset_id!r} has no CLDF LanguageTable"
        ) from error
    for row in language_rows:
        source_id = _safe_str(row.get("ID")).strip()
        if not source_id:
            continue
        source_glottocode = _safe_str(row.get("Glottocode")).strip() or None
        language_name = _safe_str(row.get("Name")).strip() or source_id
        tree_glottocode, compatibility_rule_ids = tree_glottocode_for(
            dataset_id=dataset_id,
            source_language_id=source_id,
            language_name=language_name,
            source_glottocode=source_glottocode,
        )
        languages[source_id] = {
            "variety_id": f"{dataset_id}:{source_id}",
            "name": language_name,
            "source_glottocode": source_glottocode,
            "tree_glottocode": tree_glottocode,
            "compatibility_rule_ids": compatibility_rule_ids,
            "family": (
                _safe_str(row.get("Family") or row.get("family")).strip() or None
            ),
            "is_historical": _as_bool(
                row.get("historical", row.get("Historical"))
            ),
        }

    parameters: dict[str, dict[str, Any]] = {}
    try:
        for row in dataset["ParameterTable"]:
            parameter_id = _safe_str(row.get("ID")).strip()
            if not parameter_id:
                continue
            concepticon_id = (
                _safe_str(row.get("Concepticon_ID")).strip() or None
            )
            concepticon_gloss = (
                _safe_str(row.get("Concepticon_Gloss")).strip() or None
            )
            gloss = (
                _safe_str(
                    concepticon_gloss or row.get("Name") or parameter_id
                ).strip()
                or parameter_id
            )
            parameters[parameter_id] = {
                "concept_id": _concept_id(
                    dataset_id,
                    parameter_id,
                    concepticon_id or "",
                ),
                "concepticon_id": concepticon_id,
                "gloss": gloss,
                "has_concepticon_gloss": concepticon_gloss is not None,
                "pos": (
                    _safe_str(row.get("POS") or row.get("Part_Of_Speech")).strip() or None
                ),
            }
    except KeyError:
        pass

    cognate_rows_by_form: dict[str, list[dict[str, Any]]] = defaultdict(list)
    if has_cognate_table:
        for row_number, row in enumerate(dataset["CognateTable"], start=2):
            form_id = _safe_str(row.get("Form_ID")).strip()
            raw_cognate_id = _safe_str(row.get("Cognateset_ID")).strip()
            if not form_id or not raw_cognate_id:
                continue
            source_membership_id = (
                _safe_str(row.get("ID")).strip() or f"row-{row_number}"
            )
            cognate_rows_by_form[form_id].append(
                {
                    "membership_id": (
                        f"{dataset_id}:cognate-membership:{source_membership_id}"
                    ),
                    "source_membership_id": source_membership_id,
                    "raw_cognate_id": raw_cognate_id,
                    "segment_slice": _values(
                        row.get("Segment_Slice"),
                        split_whitespace=True,
                    ),
                    "alignment": _tokens(row.get("Alignment")),
                    "sources": _values(row.get("Source")),
                    "cognate_detection_method": (
                        _safe_str(row.get("Cognate_Detection_Method")).strip()
                        or None
                    ),
                    "alignment_method": (
                        _safe_str(row.get("Alignment_Method")).strip() or None
                    ),
                    "alignment_source": (
                        _safe_str(row.get("Alignment_Source")).strip() or None
                    ),
                    "doubt": _nullable_bool(row.get("Doubt")),
                    "comment": _safe_str(row.get("Comment")).strip() or None,
                    "source_table": "CognateTable",
                    "source_row": row_number,
                }
            )

    has_segments = _table_has_column(dataset, "FormTable", "Segments")
    has_phonemic_segments = _table_has_column(
        dataset, "FormTable", "Phonemic_Segments"
    )
    if not has_segments and not has_phonemic_segments:
        raise CLDFIngestionError(
            f"{dataset_id!r} exposes neither CLDF Segments nor "
            "Phonemic_Segments. Raw Form orthography is not split automatically; "
            "supply profile-tokenized segments first"
        )

    has_loan_col = _table_has_column(dataset, "FormTable", "Loan")
    has_borrowing_col = _table_has_column(dataset, "FormTable", "Borrowing")
    has_form_pos_col = _table_has_column(dataset, "FormTable", "POS") or _table_has_column(
        dataset, "FormTable", "Part_Of_Speech"
    )

    forms_by_variety: dict[str, list[LexicalForm]] = defaultdict(list)
    loan_form_ids: set[str] = set()
    for row_number, row in enumerate(dataset["FormTable"], start=2):
        raw_form_id = _safe_str(row.get("ID")).strip()
        source_language_id = _safe_str(row.get("Language_ID")).strip()
        parameter_id = _safe_str(row.get("Parameter_ID")).strip()
        language = languages.get(source_language_id)
        if language is None or not raw_form_id or not parameter_id:
            continue

        segments = _tokens(row.get("Segments")) if has_segments else ()
        segment_source = "Segments"
        if not segments and has_phonemic_segments:
            segments = _tokens(row.get("Phonemic_Segments"))
            segment_source = "Phonemic_Segments"
        if not segments:
            continue
        # Before anything reads them. The reduction is one token in, one token
        # out, so every later index into `segments` means the same position
        # either way — but the boundary scan and the aligner both have to see
        # the phoneme rather than the spelling.
        source_segments = segments
        segments = tuple(
            _phoneme_side(token, raw_form_id=raw_form_id) for token in segments
        )
        rewrote_segments = segments != source_segments

        membership_rows = list(cognate_rows_by_form.get(raw_form_id, ()))
        if has_inline_cognates:
            inline_ids = _values(row.get("Cognateset_ID"))
            for index, raw_cognate_id in enumerate(inline_ids, start=1):
                membership_rows.append(
                    {
                        "membership_id": (
                            f"{dataset_id}:form-membership:{raw_form_id}:{index}"
                        ),
                        "source_membership_id": raw_form_id,
                        "raw_cognate_id": raw_cognate_id,
                        "segment_slice": (),
                        "alignment": (),
                        "sources": _values(row.get("Source")),
                        "cognate_detection_method": None,
                        "alignment_method": None,
                        "alignment_source": None,
                        "doubt": None,
                        "comment": _safe_str(row.get("Comment")).strip() or None,
                        "source_table": "FormTable",
                        "source_row": row_number,
                    }
                )
        if has_partial_cognacy:
            membership_rows.extend(
                _partial_cognacy_rows(
                    row.get(PARTIAL_COGNACY_COLUMN),
                    segments=segments,
                    dataset_id=dataset_id,
                    raw_form_id=raw_form_id,
                    row_number=row_number,
                    sources=_values(row.get("Source")),
                    comment=_safe_str(row.get("Comment")).strip() or None,
                )
            )
        if require_cognates and not membership_rows:
            continue

        whole_form_cognate_ids = {
            str(item["raw_cognate_id"])
            for item in membership_rows
            if not item["segment_slice"]
        }
        whole_form_alternatives = len(whole_form_cognate_ids) > 1
        memberships = []
        for item in membership_rows:
            membership_id = str(item["membership_id"])
            raw_slice = tuple(item["segment_slice"])
            if raw_slice:
                scope = CognateMembershipScope.SEGMENT_SLICE
                interpretation = (
                    CognateMembershipInterpretation.PARTIAL_COGNATE
                )
                segment_indices = _segment_indices(
                    raw_slice,
                    segments=segments,
                    slice_unit=cognate_slice_unit,
                    membership_id=membership_id,
                )
            else:
                scope = CognateMembershipScope.WHOLE_FORM
                interpretation = (
                    CognateMembershipInterpretation.ALTERNATIVE_ANALYSIS
                    if whole_form_alternatives
                    else CognateMembershipInterpretation.ASSERTED
                )
                segment_indices = ()
            raw_cognate_id = str(item["raw_cognate_id"])
            source_alignment = tuple(item["alignment"])
            alignment = tuple(
                _phoneme_side(token, raw_form_id=raw_form_id)
                for token in source_alignment
            )
            membership_compatibility_rules: list[str] = []
            if raw_slice and cognate_slice_unit == "morpheme":
                membership_compatibility_rules.append(
                    "lexibank-custom-morpheme-slice"
                )
            if alignment != source_alignment:
                membership_compatibility_rules.append(GRAPHEME_PHONEME_RULE_ID)
            memberships.append(
                CognateMembership(
                    membership_id=membership_id,
                    cognate_set_id=f"{dataset_id}:{raw_cognate_id}",
                    scope=scope,
                    interpretation=interpretation,
                    segment_indices=segment_indices,
                    slice_unit=cognate_slice_unit if raw_slice else None,
                    provenance=CognateMembershipProvenance(
                        dataset_id=dataset_id,
                        source_table=item["source_table"],
                        source_row=int(item["source_row"]),
                        source_membership_id=item["source_membership_id"],
                        source_cognateset_id=raw_cognate_id,
                        source_segment_slice=raw_slice,
                        source_slice_unit=(
                            cognate_slice_unit if raw_slice else None
                        ),
                        alignment=alignment,
                        sources=tuple(item["sources"]),
                        cognate_detection_method=item[
                            "cognate_detection_method"
                        ],
                        alignment_method=item["alignment_method"],
                        alignment_source=item["alignment_source"],
                        doubt=item["doubt"],
                        comment=item["comment"],
                        source_reference=str(metadata_path),
                        compatibility_rule_ids=tuple(
                            membership_compatibility_rules
                        ),
                    ),
                )
            )
        unique_sets = {item.cognate_set_id for item in memberships}
        cognate_set_id = (
            next(iter(unique_sets))
            if len(unique_sets) == 1
            and all(
                item.scope is CognateMembershipScope.WHOLE_FORM
                and item.interpretation
                is CognateMembershipInterpretation.ASSERTED
                for item in memberships
            )
            else None
        )

        parameter = parameters.get(parameter_id)
        concept_id = (
            str(parameter["concept_id"])
            if parameter is not None
            else f"{dataset_id}:{parameter_id}"
        )
        variety_id = str(language["variety_id"])
        scoped_form_id = f"{dataset_id}:{raw_form_id}"
        if read_loan_metadata:
            is_loan_row = False
            if has_loan_col and _as_bool(row.get("Loan")):
                is_loan_row = True
            elif has_borrowing_col and _as_bool(row.get("Borrowing")):
                is_loan_row = True
            if is_loan_row:
                loan_form_ids.add(scoped_form_id)
        form_pos: str | None = None
        if has_form_pos_col:
            form_pos = (
                _safe_str(row.get("POS") or row.get("Part_Of_Speech")).strip() or None
            )
        if form_pos is None and parameter is not None:
            form_pos = parameter.get("pos")

        forms_by_variety[variety_id].append(
            LexicalForm(
                form_id=scoped_form_id,
                variety_id=variety_id,
                concept_id=concept_id,
                segments=segments,
                pos=form_pos,
                cognate_set_id=cognate_set_id,
                cognate_memberships=tuple(memberships),
                provenance=FormProvenance(
                    dataset_id=dataset_id,
                    source_form_id=raw_form_id,
                    source_language_id=source_language_id,
                    source_glottocode=language["source_glottocode"],
                    tree_glottocode=language["tree_glottocode"],
                    source_row=row_number,
                    segment_source=segment_source,
                    source_segments=source_segments if rewrote_segments else (),
                    source_reference=str(metadata_path),
                    compatibility_rule_ids=(
                        (*language["compatibility_rule_ids"], GRAPHEME_PHONEME_RULE_ID)
                        if rewrote_segments
                        else language["compatibility_rule_ids"]
                    ),
                ),
            )
        )

    lexicons = tuple(
        LanguageLexicon(
            variety_id=str(language["variety_id"]),
            name=str(language["name"]),
            forms=tuple(forms_by_variety[str(language["variety_id"])]),
            dataset_id=dataset_id,
            source_language_id=source_id,
            source_glottocode=language["source_glottocode"],
            tree_glottocode=language["tree_glottocode"],
            compatibility_rule_ids=language["compatibility_rule_ids"],
            family=language["family"],
            is_historical=bool(language["is_historical"]),
        )
        for source_id, language in sorted(languages.items())
        if forms_by_variety.get(str(language["variety_id"]))
    )
    if not lexicons:
        if require_cognates:
            raise CLDFIngestionError(
                f"{dataset_id!r} has no usable tokenized forms with cognate "
                "assignments. The harness uses Segments, then Phonemic_Segments, "
                "and never guesses tokens from raw Form orthography"
            )
        raise CLDFIngestionError(
            f"{dataset_id!r} has no usable tokenized forms. The harness uses "
            "Segments, then Phonemic_Segments, and never guesses tokens from "
            "raw Form orthography"
        )

    used_concepts = {
        form.concept_id for lexicon in lexicons for form in lexicon.forms
    }
    concepts_by_id: dict[str, tuple[bool, ConceptMetadata]] = {}
    for _, parameter in sorted(parameters.items()):
        concept_id = str(parameter["concept_id"])
        if concept_id not in used_concepts:
            continue
        has_concepticon_gloss = bool(parameter.get("has_concepticon_gloss"))
        candidate = ConceptMetadata(
            concept_id=concept_id,
            gloss=str(parameter["gloss"]),
            concepticon_id=parameter["concepticon_id"],
        )
        existing = concepts_by_id.get(concept_id)
        if existing is None or (has_concepticon_gloss and not existing[0]):
            concepts_by_id[concept_id] = (has_concepticon_gloss, candidate)
    concepts = tuple(
        concepts_by_id[concept_id][1]
        for concept_id in sorted(concepts_by_id)
    )

    loaded_paradigms: tuple[LexemeParadigm, ...] = ()
    if include_paradigms:
        loaded_paradigms = _read_paradigms_table(
            dataset,
            dataset_id=dataset_id,
            languages=languages,
            parameters=parameters,
            strip_dataset_prefix=False,
        )

    loaded_trees: dict[str, str] = {}
    if read_tree_table:
        loaded_trees = _read_tree_table(dataset)

    return CLDFLoadResult(
        dataset_id=dataset_id,
        metadata_path=str(metadata_path),
        lexicons=lexicons,
        concepts=concepts,
        paradigms=loaded_paradigms,
        loan_form_ids=frozenset(loan_form_ids),
        trees=loaded_trees,
    )


def load_cldf_wordlist_input(
    dataset_path: str | Path,
    *,
    dataset_id: str | None = None,
    include_paradigms: bool = False,
    strip_dataset_prefix: bool = False,
    leaf_phoneme_classes: PhonemeClassFileSpec | None = None,
    partial_priors: PartialStructuredPriors | None = None,
    prompt_priors: InitialPromptPriors | None = None,
) -> WordlistInput:
    """Ingest a cognate-free (or annotated) CLDF wordlist directly into ``WordlistInput``."""
    loaded = load_cldf_dataset(
        dataset_path,
        dataset_id=dataset_id,
        require_cognates=False,
        include_paradigms=include_paradigms,
        read_loan_metadata=False,
        read_tree_table=False,
    )
    prefix = f"{loaded.dataset_id}:"

    def _maybe_strip(value: str) -> str:
        if strip_dataset_prefix and value.startswith(prefix):
            return value[len(prefix) :]
        return value

    taxa = tuple(
        TaxonSpec(
            taxon_id=_maybe_strip(lex.variety_id),
            origin="attested",
        )
        for lex in loaded.lexicons
    )
    forms = tuple(
        InputForm(
            form_id=_maybe_strip(form.form_id),
            taxon_id=_maybe_strip(form.variety_id),
            concept_id=_maybe_strip(form.concept_id),
            segments=form.segments,
            pos=form.pos,
            morphological_boundary_tokens=form.morphological_boundary_tokens,
            origin="attested",
        )
        for lex in loaded.lexicons
        for form in lex.forms
    )
    concept_ids = tuple(sorted({f.concept_id for f in forms}))
    paradigms = (
        tuple(
            LexemeParadigm(
                variety_id=_maybe_strip(p.variety_id),
                concept_id=_maybe_strip(p.concept_id),
                citation_form_id=(
                    _maybe_strip(p.citation_form_id)
                    if p.citation_form_id is not None
                    else None
                ),
                cells=tuple(
                    ParadigmCellForm(
                        cell_form_id=_maybe_strip(c.cell_form_id),
                        cell_id=c.cell_id,
                        is_citation=c.is_citation,
                        segments=c.segments,
                        morphological_boundary_tokens=c.morphological_boundary_tokens,
                    )
                    for c in p.cells
                ),
            )
            for p in loaded.paradigms
        )
        if include_paradigms
        else ()
    )
    return WordlistInput(
        dataset_id=loaded.dataset_id,
        taxa=taxa,
        concept_ids=concept_ids,
        forms=forms,
        leaf_phoneme_classes=leaf_phoneme_classes,
        include_paradigms=include_paradigms,
        paradigms=paradigms,
        partial_priors=partial_priors,
        prompt_priors=prompt_priors,
    )
