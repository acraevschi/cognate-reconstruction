"""Lazy dataset picker, upload staging, paradigms validation, and Custom Format Converter v1.

Implements §6 and §7.4 path allow-listing of ``ui_specification.md``:
- Lazy local dataset indexer across ``--datasets-dir``, ``examples/``, and SynthPhylo roots.
- Strict symlink-resolved path allow-listing (403 on escape).
- Dry-run validation via real harness loaders (``load_synthphylo_solver_input``,
  ``load_cldf_dataset`` / ``load_cldf_wordlist_input``, ``WordlistInput``) with
  Zero-Leakage badge enabled EXCLUSIVELY on SynthPhylo ``solver_input/`` bundles.
- Top-K ``<= 300`` shared-concept subsetting for large Lexibank datasets.
- Standalone ``paradigms.csv`` validation strictly rejecting ``Etymon_ID`` leakage.
- Functional Custom Format Converter v1 powered by ``lingpy.ipa2tokens`` (preserving
  affricates, aspiration, diacritics, length, Chao tones, and ``-``/``+`` boundaries).
"""

from __future__ import annotations

import csv
import io
import json
import re
import threading
import unicodedata
import uuid
import zipfile
from collections import Counter, OrderedDict, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lingpy

from cognate_reconstruction.ingestion.cldf import (
    _phoneme_side,
    load_cldf_dataset,
)
from cognate_reconstruction.ingestion.synthphylo import (
    load_synthphylo_solver_input,
    verify_zero_leakage_bundle,
)
from cognate_reconstruction.schemas.wordlist_input import (
    InitialPromptPriors,
    InputForm,
    LexemeParadigm,
    ParadigmCellForm,
    PartialStructuredPriors,
    TaxonSpec,
    WordlistInput,
)
from cognate_reconstruction.ui.schemas import (
    ConvertedFormSampleDTO,
    CustomColumnMapping,
    CustomConvertPreviewRequest,
    CustomConvertPreviewResponse,
    DatasetConceptStatDTO,
    DatasetInspectRequest,
    DatasetInspectResponse,
    DatasetKind,
    DatasetPreviewRowDTO,
    DatasetSourceRoot,
    DatasetUploadResponse,
    DatasetVarietyStatDTO,
    LocalDatasetEntryDTO,
    LocalDatasetsResponse,
    TokenizationMode,
)

FORBIDDEN_PARADIGM_COLUMNS: frozenset[str] = frozenset(
    {"Etymon_ID", "Cognateset_ID", "Loan", "Borrowing"}
)
REQUIRED_PARADIGM_COLUMNS: frozenset[str] = frozenset(
    {"ID", "Language_ID", "Parameter_ID", "Cell_ID", "Is_Citation", "Segments"}
)
_MORPHEME_SPLIT_RE = re.compile(r"([-+])")
_LINGPY_AFFRICATE_SEMI_DIACRITICS = "shzʃʒɕʑʂʐ"

LARGE_CLDF_FORMS_BYTES = 1_500_000  # 1.5 MB
LARGE_CLDF_TAXA_THRESHOLD = 25
_CLDF_HEADER_CACHE_MAX_ENTRIES = 32

_CLDF_PROP_ID = "http://cldf.clld.org/v1.0/terms.rdf#id"
_CLDF_PROP_NAME = "http://cldf.clld.org/v1.0/terms.rdf#name"
_CLDF_PROP_LANG_REF = "http://cldf.clld.org/v1.0/terms.rdf#languageReference"
_CLDF_PROP_PARAM_REF = "http://cldf.clld.org/v1.0/terms.rdf#parameterReference"
_CLDF_PROP_SEGMENTS = "http://cldf.clld.org/v1.0/terms.rdf#segments"
_CLDF_PROP_CONCEPTICON = "http://cldf.clld.org/v1.0/terms.rdf#concepticonReference"
_CLDF_TABLE_LANG = "http://cldf.clld.org/v1.0/terms.rdf#LanguageTable"
_CLDF_TABLE_PARAM = "http://cldf.clld.org/v1.0/terms.rdf#ParameterTable"
_CLDF_TABLE_FORM = "http://cldf.clld.org/v1.0/terms.rdf#FormTable"


@dataclass(frozen=True)
class _CLDFHeaderInfo:
    dataset_id: str
    metadata_path: Path
    cldf_dir: Path
    forms_path: Path | None
    forms_size_bytes: int
    total_forms_estimate: int | None
    total_taxa: int
    total_concepts: int
    has_paradigms: bool
    language_names: Mapping[str, str]
    parameters: Mapping[str, tuple[str, str, str | None]]  # param_id -> (concept_id, gloss, pos)
    varieties: tuple[DatasetVarietyStatDTO, ...]
    top_shared_concepts: tuple[DatasetConceptStatDTO, ...]
    form_col_hints: Mapping[str, str]


_CLDF_HEADER_CACHE_LOCK = threading.RLock()
_CLDF_HEADER_CACHE: OrderedDict[tuple[Any, ...], _CLDFHeaderInfo] = OrderedDict()


class PathNotAllowedError(PermissionError):
    """Raised when a requested filesystem path resolves outside allow-listed roots."""


# ---------------------------------------------------------------------------
# Strict Symlink-Resolved Path Allow-Listing
# ---------------------------------------------------------------------------


def resolve_allowed_path(
    raw_path: str | Path,
    allowed_roots: Sequence[Path],
) -> Path:
    """Resolve symlinks and verify ``raw_path`` stays strictly within ``allowed_roots``."""
    candidate = Path(raw_path).expanduser().resolve()
    for root in allowed_roots:
        resolved_root = root.expanduser().resolve()
        if candidate == resolved_root or resolved_root in candidate.parents:
            return candidate
    raise PathNotAllowedError(
        f"Access denied: path {str(raw_path)!r} resolves outside allow-listed directories."
    )


def _is_synthphylo_solver_dir(path: Path) -> bool:
    """Detect whether ``path`` is a SynthPhylo blind ``solver_input/`` bundle (or its parent)."""
    if not path.is_dir():
        return False
    if (path / "blind_manifest.json").is_file() and (
        (path / "cldf" / "Wordlist-metadata.json").is_file()
        or (path / "cldf" / "cldf-metadata.json").is_file()
        or (path / "Wordlist-metadata.json").is_file()
        or (path / "cldf-metadata.json").is_file()
    ):
        return True
    sub = path / "solver_input"
    if sub.is_dir() and (sub / "blind_manifest.json").is_file():
        return True
    return False


def _find_cldf_metadata_quick(path: Path) -> Path | None:
    if path.is_file() and path.name.endswith("-metadata.json"):
        return path
    if not path.is_dir():
        return None
    for candidate in (
        path / "cldf-metadata.json",
        path / "cldf" / "cldf-metadata.json",
        path / "Wordlist-metadata.json",
        path / "cldf" / "Wordlist-metadata.json",
    ):
        if candidate.is_file():
            return candidate
    for child in sorted(path.iterdir()):
        if child.is_file() and child.name.endswith("-metadata.json"):
            return child
    cldf_dir = path / "cldf"
    if cldf_dir.is_dir():
        for child in sorted(cldf_dir.iterdir()):
            if child.is_file() and child.name.endswith("-metadata.json"):
                return child
    return None


def _has_paradigms_file_quick(path: Path) -> bool:
    if path.is_file():
        if path.name.lower() == "paradigms.csv":
            return True
        if path.suffix.lower() == ".json":
            return False
        return (path.parent / "paradigms.csv").is_file()
    if not path.is_dir():
        return False
    for candidate in (
        path / "paradigms.csv",
        path / "cldf" / "paradigms.csv",
        path / "solver_input" / "cldf" / "paradigms.csv",
        path / "solver_input" / "paradigms.csv",
    ):
        if candidate.is_file():
            return True
    return False


# ---------------------------------------------------------------------------
# Fast Stage-A CLDF Header Reader & Stage-B Streaming Forms Filter
# ---------------------------------------------------------------------------


def _stat_mtime_size(path: Path | None) -> tuple[int, int]:
    if path is None:
        return (0, 0)
    try:
        st = path.stat()
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return (0, 0)


def _estimate_csv_row_count(path: Path, size_bytes: int) -> int | None:
    if size_bytes <= 0 or not path.is_file():
        return 0
    try:
        with path.open("rb") as handle:
            sample = handle.read(8192)
    except OSError:
        return None
    if not sample:
        return 0
    newlines = sample.count(b"\n")
    if newlines <= 1:
        return 1
    avg_line_bytes = len(sample) / newlines
    if avg_line_bytes <= 1.0:
        return None
    return max(1, int(size_bytes / avg_line_bytes) - 1)


def _extract_table_col_hints(table_spec: Mapping[str, Any]) -> dict[str, str]:
    hints: dict[str, str] = {}
    schema = table_spec.get("tableSchema")
    if not isinstance(schema, Mapping):
        return hints
    columns = schema.get("columns")
    if not isinstance(columns, list):
        return hints
    for col in columns:
        if not isinstance(col, Mapping):
            continue
        prop = str(col.get("propertyUrl") or "").strip()
        name = str(col.get("name") or "").strip()
        if prop and name:
            hints[prop] = name
    return hints


def _read_cldf_header_fast(dataset_path: Path) -> _CLDFHeaderInfo | None:
    """Read ONLY ``cldf-metadata.json``, ``languages.csv``, and ``parameters.csv`` (<50ms).

    Cached by ``(metadata_path, mtimes, forms_size)`` in a bounded LRU dict so
    repeated inspections on large Lexibank families (e.g. ABVD, ASJP) never
    re-parse headers or touch ``forms.csv``.
    """
    metadata_path = _find_cldf_metadata_quick(dataset_path)
    if metadata_path is None:
        return None
    cldf_dir = metadata_path.parent
    dataset_root = cldf_dir.parent if cldf_dir.name == "cldf" else cldf_dir
    dataset_id = dataset_root.name

    try:
        meta_obj = json.loads(metadata_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(meta_obj, Mapping):
        return None

    lang_file: Path | None = None
    param_file: Path | None = None
    forms_file: Path | None = None
    forms_extent: int | None = None
    form_col_hints: dict[str, str] = {}
    lang_col_hints: dict[str, str] = {}
    param_col_hints: dict[str, str] = {}

    tables = meta_obj.get("tables")
    if isinstance(tables, list):
        for tbl in tables:
            if not isinstance(tbl, Mapping):
                continue
            conforms = str(tbl.get("dc:conformsTo") or "")
            raw_url = str(tbl.get("url") or "").strip()
            resolved_tbl = (cldf_dir / raw_url) if raw_url else None
            if conforms == _CLDF_TABLE_LANG or raw_url.lower() == "languages.csv":
                if resolved_tbl is not None:
                    lang_file = resolved_tbl
                lang_col_hints = _extract_table_col_hints(tbl)
            elif conforms == _CLDF_TABLE_PARAM or raw_url.lower() == "parameters.csv":
                if resolved_tbl is not None:
                    param_file = resolved_tbl
                param_col_hints = _extract_table_col_hints(tbl)
            elif conforms == _CLDF_TABLE_FORM or raw_url.lower() == "forms.csv":
                if resolved_tbl is not None:
                    forms_file = resolved_tbl
                form_col_hints = _extract_table_col_hints(tbl)
                raw_ext = tbl.get("dc:extent")
                if isinstance(raw_ext, int) and not isinstance(raw_ext, bool) and raw_ext >= 0:
                    forms_extent = raw_ext

    if lang_file is None and (cldf_dir / "languages.csv").is_file():
        lang_file = cldf_dir / "languages.csv"
    if param_file is None and (cldf_dir / "parameters.csv").is_file():
        param_file = cldf_dir / "parameters.csv"
    if forms_file is None and (cldf_dir / "forms.csv").is_file():
        forms_file = cldf_dir / "forms.csv"

    meta_mtime, _ = _stat_mtime_size(metadata_path)
    lang_mtime, _ = _stat_mtime_size(lang_file)
    param_mtime, _ = _stat_mtime_size(param_file)
    forms_mtime, forms_size = _stat_mtime_size(forms_file)
    cache_key = (
        str(metadata_path.resolve()),
        meta_mtime,
        lang_mtime,
        param_mtime,
        forms_mtime,
        forms_size,
    )

    with _CLDF_HEADER_CACHE_LOCK:
        cached = _CLDF_HEADER_CACHE.get(cache_key)
        if cached is not None:
            _CLDF_HEADER_CACHE.move_to_end(cache_key)
            return cached

    language_names: dict[str, str] = {}
    varieties: list[DatasetVarietyStatDTO] = []
    if lang_file is not None and lang_file.is_file():
        id_col = lang_col_hints.get(_CLDF_PROP_ID, "ID")
        name_col = lang_col_hints.get(_CLDF_PROP_NAME, "Name")
        try:
            with lang_file.open("r", encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle)
                for row in reader:
                    sid = str(row.get(id_col) or row.get("ID") or "").strip()
                    if not sid or sid in language_names:
                        continue
                    lname = str(row.get(name_col) or row.get("Name") or sid).strip() or sid
                    language_names[sid] = lname
                    varieties.append(
                        DatasetVarietyStatDTO(
                            taxon_id=sid,
                            name=lname,
                            form_count=0,
                            concept_count=0,
                        )
                    )
        except OSError:
            return None

    parameters: dict[str, tuple[str, str, str | None]] = {}
    top_concepts: list[DatasetConceptStatDTO] = []
    seen_concept_ids: set[str] = set()
    if param_file is not None and param_file.is_file():
        pid_col = param_col_hints.get(_CLDF_PROP_ID, "ID")
        pname_col = param_col_hints.get(_CLDF_PROP_NAME, "Name")
        cc_col = param_col_hints.get(_CLDF_PROP_CONCEPTICON, "Concepticon_ID")
        try:
            with param_file.open("r", encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle)
                for row in reader:
                    pid = str(row.get(pid_col) or row.get("ID") or "").strip()
                    if not pid:
                        continue
                    cc_id = str(row.get(cc_col) or row.get("Concepticon_ID") or "").strip()
                    cc_gloss = str(row.get("Concepticon_Gloss") or "").strip()
                    gloss = (
                        cc_gloss
                        or str(row.get(pname_col) or row.get("Name") or pid).strip()
                        or pid
                    )
                    pos = str(row.get("POS") or row.get("Part_Of_Speech") or "").strip() or None
                    cid = cc_id or pid
                    parameters[pid] = (cid, gloss, pos)
                    if cid not in seen_concept_ids:
                        seen_concept_ids.add(cid)
                        if len(top_concepts) < 300:
                            top_concepts.append(
                                DatasetConceptStatDTO(
                                    concept_id=cid,
                                    gloss=gloss,
                                    taxon_coverage=0,
                                    form_count=0,
                                )
                            )
        except OSError:
            pass

    forms_est = (
        forms_extent
        if forms_extent is not None
        else (_estimate_csv_row_count(forms_file, forms_size) if forms_file is not None else 0)
    )

    info = _CLDFHeaderInfo(
        dataset_id=dataset_id,
        metadata_path=metadata_path,
        cldf_dir=cldf_dir,
        forms_path=forms_file,
        forms_size_bytes=forms_size,
        total_forms_estimate=forms_est,
        total_taxa=len(language_names),
        total_concepts=len(seen_concept_ids),
        has_paradigms=_has_paradigms_file_quick(dataset_path),
        language_names=language_names,
        parameters=parameters,
        varieties=tuple(varieties),
        top_shared_concepts=tuple(top_concepts),
        form_col_hints=form_col_hints,
    )
    with _CLDF_HEADER_CACHE_LOCK:
        _CLDF_HEADER_CACHE[cache_key] = info
        _CLDF_HEADER_CACHE.move_to_end(cache_key)
        while len(_CLDF_HEADER_CACHE) > _CLDF_HEADER_CACHE_MAX_ENTRIES:
            _CLDF_HEADER_CACHE.popitem(last=False)
    return info


def _is_large_cldf_header(header: _CLDFHeaderInfo) -> bool:
    return (
        header.forms_size_bytes > LARGE_CLDF_FORMS_BYTES
        or header.total_taxa > LARGE_CLDF_TAXA_THRESHOLD
    )


def _stream_filter_cldf_forms(
    header: _CLDFHeaderInfo,
    selected_taxa: Sequence[str],
    *,
    include_paradigms: bool = False,
) -> tuple[
    list[TaxonSpec],
    list[InputForm],
    list[LexemeParadigm],
    list[str],
    list[str],
]:
    """Fast streaming ``forms.csv`` pass keeping ONLY rows for ``selected_taxa``."""
    warnings: list[str] = []
    errors: list[str] = []
    if header.forms_path is None or not header.forms_path.is_file():
        return [], [], [], warnings, [f"{header.dataset_id!r} has no CLDF forms.csv file."]

    prefix = f"{header.dataset_id}:"
    selected_set: set[str] = set()
    for raw_t in selected_taxa:
        cleaned = str(raw_t).strip()
        if not cleaned:
            continue
        bare = cleaned[len(prefix) :] if cleaned.startswith(prefix) else cleaned
        if bare in header.language_names:
            selected_set.add(bare)
        elif cleaned in header.language_names:
            selected_set.add(cleaned)

    if not selected_set:
        return (
            [],
            [],
            [],
            warnings,
            [f"None of the selected taxa matched languages in {header.dataset_id!r}."],
        )

    forms_out: list[InputForm] = []
    taxa_with_forms: set[str] = set()
    seen_form_ids: set[str] = set()

    try:
        with header.forms_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle)
            header_row = next(reader, None)
            if not header_row:
                return [], [], [], warnings, [f"{header.dataset_id!r} forms.csv is empty."]
            col_idx = {col.strip(): idx for idx, col in enumerate(header_row)}

            def _find_col(prop_url: str, *fallbacks: str) -> int | None:
                hinted = header.form_col_hints.get(prop_url)
                if hinted and hinted in col_idx:
                    return col_idx[hinted]
                for fb in fallbacks:
                    if fb in col_idx:
                        return col_idx[fb]
                return None

            id_idx = _find_col(_CLDF_PROP_ID, "ID")
            lang_idx = _find_col(_CLDF_PROP_LANG_REF, "Language_ID")
            param_idx = _find_col(_CLDF_PROP_PARAM_REF, "Parameter_ID", "Concept_ID")
            seg_idx = _find_col(_CLDF_PROP_SEGMENTS, "Segments")
            pseg_idx = col_idx.get("Phonemic_Segments")
            pos_idx = col_idx.get("POS")
            if pos_idx is None:
                pos_idx = col_idx.get("Part_Of_Speech")

            if lang_idx is None or param_idx is None or id_idx is None:
                return (
                    [],
                    [],
                    [],
                    warnings,
                    [
                        f"{header.dataset_id!r} forms.csv is missing required CLDF columns "
                        "(ID, Language_ID, Parameter_ID)."
                    ],
                )
            if seg_idx is None and pseg_idx is None:
                return (
                    [],
                    [],
                    [],
                    warnings,
                    [
                        f"{header.dataset_id!r} exposes neither CLDF Segments nor "
                        "Phonemic_Segments. Raw Form orthography is not split automatically; "
                        "supply profile-tokenized segments first."
                    ],
                )

            req_max_idx = max(id_idx, lang_idx, param_idx)
            params = header.parameters

            for row_num, row in enumerate(reader, start=2):
                row_len = len(row)
                if row_len <= req_max_idx:
                    continue
                lang_id = row[lang_idx].strip()
                if lang_id not in selected_set:
                    continue

                raw_form_id = row[id_idx].strip()
                param_id = row[param_idx].strip()
                if not raw_form_id or not param_id:
                    continue

                raw_seg_text = ""
                if seg_idx is not None and row_len > seg_idx:
                    raw_seg_text = row[seg_idx].strip()
                if not raw_seg_text and pseg_idx is not None and row_len > pseg_idx:
                    raw_seg_text = row[pseg_idx].strip()
                if not raw_seg_text:
                    continue

                raw_tokens = tuple(
                    unicodedata.normalize("NFC", tok)
                    for tok in raw_seg_text.split()
                    if tok
                )
                if not raw_tokens:
                    continue
                try:
                    segments = tuple(
                        _phoneme_side(tok, raw_form_id=raw_form_id)
                        for tok in raw_tokens
                    )
                except Exception as exc:
                    return [], [], [], warnings, [f"Dataset validation failed: {exc}"]

                param_entry = params.get(param_id)
                concept_id = param_entry[0] if param_entry is not None else param_id
                form_pos: str | None = None
                if pos_idx is not None and row_len > pos_idx:
                    form_pos = row[pos_idx].strip() or None
                if form_pos is None and param_entry is not None:
                    form_pos = param_entry[2]

                fid = raw_form_id
                if fid in seen_form_ids:
                    fid = f"{raw_form_id}_{row_num}"
                seen_form_ids.add(fid)
                taxa_with_forms.add(lang_id)

                forms_out.append(
                    InputForm(
                        form_id=fid,
                        taxon_id=lang_id,
                        concept_id=concept_id,
                        segments=segments,
                        pos=form_pos,
                        origin="attested",
                    )
                )
    except OSError as exc:
        return [], [], [], warnings, [f"Failed to read forms.csv: {exc}"]

    if not forms_out:
        return (
            [],
            [],
            [],
            warnings,
            [
                f"{header.dataset_id!r} has no usable tokenized forms for the selected "
                "varieties. The harness uses Segments (or Phonemic_Segments) and never "
                "splits raw Form orthography automatically."
            ],
        )

    taxa_specs = [
        TaxonSpec(taxon_id=tid, origin="attested")
        for tid in header.language_names
        if tid in taxa_with_forms
    ]

    paradigms_out: list[LexemeParadigm] = []
    if include_paradigms:
        par_file = header.cldf_dir / "paradigms.csv"
        if par_file.is_file():
            p_parsed, p_warn, p_err = load_and_validate_paradigms_csv(
                par_file, allowed_taxa=taxa_with_forms
            )
            warnings.extend(p_warn)
            errors.extend(p_err)
            if not p_err:
                paradigms_out = list(p_parsed)

    return taxa_specs, forms_out, paradigms_out, warnings, errors


# ---------------------------------------------------------------------------
# Lazy Local Dataset Picker (§6.1.1)
# ---------------------------------------------------------------------------


def list_local_datasets(
    *,
    datasets_dir: Path | None = None,
    examples_dir: Path | None = None,
    synthphylo_roots: Sequence[Path] = (),
    upload_staging_dir: Path | None = None,
) -> LocalDatasetsResponse:
    """Lazily index local datasets by directory/filename structure (never parsing CSV rows)."""
    entries: list[LocalDatasetEntryDTO] = []
    seen_paths: set[Path] = set()
    roots_out: list[str] = []

    def _add_entry(
        path: Path,
        *,
        name: str,
        kind: DatasetKind,
        source_root: DatasetSourceRoot,
    ) -> None:
        resolved = path.resolve()
        if resolved in seen_paths:
            return
        seen_paths.add(resolved)
        entries.append(
            LocalDatasetEntryDTO(
                id=f"{source_root}:{name}",
                name=name,
                path=str(resolved),
                kind=kind,
                source_root=source_root,
                has_paradigms=_has_paradigms_file_quick(resolved),
            )
        )

    def _scan_root(root: Path, source_root: DatasetSourceRoot, *, max_depth: int = 2) -> None:
        if not root.exists() or not root.is_dir():
            return
        roots_out.append(str(root.resolve()))
        try:
            children = sorted(root.iterdir(), key=lambda p: p.name.lower())
        except OSError:
            return
        for child in children:
            if child.name.startswith("."):
                continue
            if child.is_dir():
                if _is_synthphylo_solver_dir(child):
                    solver = child / "solver_input" if (child / "solver_input").is_dir() else child
                    _add_entry(
                        solver,
                        name=child.name,
                        kind="synthphylo_solver_input",
                        source_root=source_root,
                    )
                elif _find_cldf_metadata_quick(child) is not None:
                    _add_entry(
                        child,
                        name=child.name,
                        kind="cldf",
                        source_root=source_root,
                    )
                elif max_depth > 1:
                    # Check one level deeper for nested solver_input/ or CLDF repos
                    try:
                        grand_children = sorted(child.iterdir(), key=lambda p: p.name.lower())
                    except OSError:
                        continue
                    for gc in grand_children:
                        if gc.name.startswith(".") or not gc.is_dir():
                            continue
                        if _is_synthphylo_solver_dir(gc):
                            solver = gc / "solver_input" if (gc / "solver_input").is_dir() else gc
                            _add_entry(
                                solver,
                                name=f"{child.name}/{gc.name}",
                                kind="synthphylo_solver_input",
                                source_root=source_root,
                            )
                        elif _find_cldf_metadata_quick(gc) is not None:
                            _add_entry(
                                gc,
                                name=f"{child.name}/{gc.name}",
                                kind="cldf",
                                source_root=source_root,
                            )
            elif child.is_file() and child.suffix.lower() == ".json":
                # Peek lightly at first 512 bytes for wordlist-input-v1 without full JSON parse
                try:
                    head = child.read_bytes()[:512].decode("utf-8", errors="ignore")
                except OSError:
                    continue
                if "wordlist-input-v1" in head:
                    _add_entry(
                        child,
                        name=child.name,
                        kind="wordlist_json",
                        source_root=source_root,
                    )

    if datasets_dir is not None:
        _scan_root(datasets_dir, "datasets_dir", max_depth=2)
    if examples_dir is not None:
        _scan_root(examples_dir, "examples", max_depth=2)
    for sp_root in synthphylo_roots:
        _scan_root(sp_root, "synthphylo", max_depth=2)
    if upload_staging_dir is not None and upload_staging_dir.exists():
        for child in sorted(upload_staging_dir.iterdir(), key=lambda p: p.name):
            if not child.is_dir():
                continue
            wl_json = child / "wordlist_input.json"
            if wl_json.is_file():
                _add_entry(
                    wl_json,
                    name=f"{child.name}/wordlist_input.json",
                    kind="wordlist_json",
                    source_root="uploaded",
                )
            elif _is_synthphylo_solver_dir(child):
                solver = child / "solver_input" if (child / "solver_input").is_dir() else child
                _add_entry(
                    solver,
                    name=child.name,
                    kind="synthphylo_solver_input",
                    source_root="uploaded",
                )
            elif _find_cldf_metadata_quick(child) is not None:
                _add_entry(
                    child,
                    name=child.name,
                    kind="cldf",
                    source_root="uploaded",
                )

    return LocalDatasetsResponse(datasets=entries, roots=roots_out)


# ---------------------------------------------------------------------------
# Standalone paradigms.csv Validation (§6.1.3)
# ---------------------------------------------------------------------------


def _parse_bool_flag(raw: str | None) -> bool:
    if raw is None:
        return False
    return str(raw).strip().lower() in {"1", "true", "yes", "y", "t"}


def load_and_validate_paradigms_csv(
    path: Path,
    *,
    allowed_taxa: set[str] | None = None,
    allowed_concepts: set[str] | None = None,
) -> tuple[tuple[LexemeParadigm, ...], list[str], list[str]]:
    """Parse and strictly validate a standalone ``paradigms.csv`` file.

    Returns ``(paradigms, warnings, errors)``.
    Strictly REJECTS any file carrying ``Etymon_ID`` / ``Cognateset_ID`` / ``Loan`` /
    ``Borrowing`` leakage columns (§6.1.3).
    """
    warnings: list[str] = []
    errors: list[str] = []
    if not path.is_file():
        return (), warnings, [f"Paradigms file does not exist: {path}"]

    try:
        raw_text = path.read_text(encoding="utf-8-sig")
    except OSError as exc:
        return (), warnings, [f"Failed to read paradigms.csv: {exc}"]

    reader = csv.DictReader(io.StringIO(raw_text))
    columns = set(reader.fieldnames or ())
    leaked = sorted(columns & FORBIDDEN_PARADIGM_COLUMNS)
    if leaked:
        errors.append(
            f"paradigms.csv rejected: forbidden leakage column(s) detected: {', '.join(leaked)}. "
            "Remove Etymon_ID / Cognateset_ID / Loan / Borrowing before attaching."
        )
        return (), warnings, errors

    missing = sorted(REQUIRED_PARADIGM_COLUMNS - columns)
    if missing:
        errors.append(
            f"paradigms.csv missing required column(s): {', '.join(missing)}"
        )
        return (), warnings, errors

    grouped: dict[tuple[str, str], list[ParadigmCellForm]] = defaultdict(list)
    citation_by_key: dict[tuple[str, str], str] = {}
    skipped_unmatched = 0
    for row_idx, row in enumerate(reader, start=2):
        cid_raw = (row.get("ID") or "").strip()
        lang_id = (row.get("Language_ID") or "").strip()
        param_id = (row.get("Parameter_ID") or "").strip()
        cell_id = (row.get("Cell_ID") or "").strip()
        is_cit = _parse_bool_flag(row.get("Is_Citation"))
        raw_segs = (row.get("Segments") or "").strip()
        if not (cid_raw and lang_id and param_id and cell_id and raw_segs):
            warnings.append(f"Row {row_idx} in paradigms.csv has empty required fields; skipped.")
            continue
        if allowed_taxa is not None and lang_id not in allowed_taxa:
            skipped_unmatched += 1
            continue
        if allowed_concepts is not None and param_id not in allowed_concepts:
            skipped_unmatched += 1
            continue
        segs = tuple(
            unicodedata.normalize("NFC", tok)
            for tok in raw_segs.split()
            if tok.strip()
        )
        if not segs:
            warnings.append(f"Row {row_idx} in paradigms.csv produced empty segments; skipped.")
            continue
        cell = ParadigmCellForm(
            cell_form_id=cid_raw,
            cell_id=cell_id,
            is_citation=is_cit,
            segments=segs,
        )
        key = (lang_id, param_id)
        grouped[key].append(cell)
        if is_cit and key not in citation_by_key:
            citation_by_key[key] = cid_raw

    if skipped_unmatched > 0:
        warnings.append(
            f"{skipped_unmatched} paradigm row(s) referenced taxa/concepts outside the selected wordlist and were ignored."
        )

    paradigms: list[LexemeParadigm] = []
    for (lang_id, param_id), cells in sorted(grouped.items()):
        paradigms.append(
            LexemeParadigm(
                variety_id=lang_id,
                concept_id=param_id,
                citation_form_id=citation_by_key.get((lang_id, param_id)),
                cells=tuple(cells),
            )
        )
    if not paradigms and not errors:
        warnings.append("paradigms.csv matched 0 (Language_ID, Parameter_ID) pairs in this dataset.")
    return tuple(paradigms), warnings, errors


# ---------------------------------------------------------------------------
# Tokenization (Custom Format Converter v1 — lingpy.ipa2tokens)
# ---------------------------------------------------------------------------


def tokenize_ipa_form(
    raw_value: str,
    *,
    mode: TokenizationMode = "lingpy_ipa",
) -> tuple[str, ...]:
    """Tokenize a lexical form using pre-segmented whitespace or ``lingpy.ipa2tokens``.

    Preserves explicit ``-`` / ``+`` morphological boundary tokens and handles
    multi-character IPA affricates (``tʃ``, ``dʒ``, ``t͡s``), aspiration (``kʰ``),
    length (``aː``), combining diacritics (``n̩``, ``b̤``, ``a̰``, ``t̪``), and Chao tones.
    """
    cleaned = unicodedata.normalize("NFC", str(raw_value).strip())
    if not cleaned:
        return ()
    if mode == "pre_segmented":
        return tuple(
            unicodedata.normalize("NFC", tok)
            for tok in cleaned.split()
            if tok.strip()
        )
    # lingpy_ipa mode: split around explicit '-' / '+' boundaries and whitespace,
    # run lingpy.ipa2tokens on each phonetic chunk.
    tokens: list[str] = []
    for word_part in cleaned.split():
        for chunk in _MORPHEME_SPLIT_RE.split(word_part):
            if not chunk:
                continue
            if chunk in ("-", "+"):
                tokens.append(chunk)
                continue
            ipa_toks = lingpy.ipa2tokens(
                chunk,
                merge_vowels=False,
                semi_diacritics=_LINGPY_AFFRICATE_SEMI_DIACRITICS,
                merge_geminates=False,
            )
            for tok in ipa_toks:
                norm = unicodedata.normalize("NFC", str(tok).strip())
                if norm:
                    tokens.append(norm)
    return tuple(tokens)


# ---------------------------------------------------------------------------
# Dry-Run Inspection, Subsetting & Materialization (§6.1.4)
# ---------------------------------------------------------------------------


def _compute_stats_and_subset(
    taxa_list: Sequence[TaxonSpec],
    all_forms: Sequence[InputForm],
    all_paradigms: Sequence[LexemeParadigm],
    *,
    selected_taxa: Sequence[str] | None = None,
    selected_concepts: Sequence[str] | None = None,
    top_k_concepts: int | None = None,
) -> tuple[
    tuple[TaxonSpec, ...],
    tuple[str, ...],
    tuple[InputForm, ...],
    tuple[LexemeParadigm, ...],
    list[DatasetVarietyStatDTO],
    list[DatasetConceptStatDTO],
    bool,
]:
    forms_by_taxon: dict[str, list[InputForm]] = defaultdict(list)
    for f in all_forms:
        forms_by_taxon[f.taxon_id].append(f)

    varieties = [
        DatasetVarietyStatDTO(
            taxon_id=t.taxon_id,
            name=t.taxon_id,
            form_count=len(forms_by_taxon[t.taxon_id]),
            concept_count=len({f.concept_id for f in forms_by_taxon[t.taxon_id]}),
        )
        for t in taxa_list
    ]

    active_taxa_set = (
        set(selected_taxa) if selected_taxa else {t.taxon_id for t in taxa_list}
    )
    filtered_taxa = tuple(t for t in taxa_list if t.taxon_id in active_taxa_set)
    taxon_forms = [f for f in all_forms if f.taxon_id in active_taxa_set]

    # Rank shared concepts by taxon coverage descending, then form count, then concept_id.
    concept_taxa: dict[str, set[str]] = defaultdict(set)
    concept_forms: Counter[str] = Counter()
    for f in taxon_forms:
        concept_taxa[f.concept_id].add(f.taxon_id)
        concept_forms[f.concept_id] += 1

    ranked_concepts = sorted(
        concept_taxa.keys(),
        key=lambda cid: (-len(concept_taxa[cid]), -concept_forms[cid], cid),
    )
    top_shared = [
        DatasetConceptStatDTO(
            concept_id=cid,
            gloss=cid,
            taxon_coverage=len(concept_taxa[cid]),
            form_count=concept_forms[cid],
        )
        for cid in ranked_concepts[:300]
    ]

    needs_subsetting = len(ranked_concepts) > 300
    if selected_concepts:
        chosen_concepts = tuple(
            dict.fromkeys(cid for cid in selected_concepts if cid in concept_taxa)
        )
    elif top_k_concepts is not None:
        chosen_concepts = tuple(ranked_concepts[: min(int(top_k_concepts), 300)])
    elif len(ranked_concepts) > 300:
        chosen_concepts = tuple(ranked_concepts[:300])
    else:
        chosen_concepts = tuple(sorted(concept_taxa.keys()))

    chosen_concept_set = set(chosen_concepts)
    filtered_forms = tuple(f for f in taxon_forms if f.concept_id in chosen_concept_set)
    filtered_paradigms = tuple(
        p
        for p in all_paradigms
        if p.variety_id in active_taxa_set and p.concept_id in chosen_concept_set
    )
    return (
        filtered_taxa,
        chosen_concepts,
        filtered_forms,
        filtered_paradigms,
        varieties,
        top_shared,
        needs_subsetting,
    )


def _build_preview(
    wl: WordlistInput,
) -> tuple[list[str], list[DatasetPreviewRowDTO]]:
    preview_taxa = list(wl.taxon_ids[:4])
    preview_concepts = list(wl.concept_ids[:5])
    by_concept_taxon: dict[tuple[str, str], list[InputForm]] = defaultdict(list)
    for f in wl.forms:
        if f.taxon_id in preview_taxa and f.concept_id in preview_concepts:
            by_concept_taxon[(f.concept_id, f.taxon_id)].append(f)
    rows: list[DatasetPreviewRowDTO] = []
    for cid in preview_concepts:
        forms_map: dict[str, list[str]] = {}
        segs_map: dict[str, list[list[str]]] = {}
        for tid in preview_taxa:
            matching = by_concept_taxon.get((cid, tid), [])
            forms_map[tid] = [" ".join(f.segments) for f in matching]
            segs_map[tid] = [list(f.segments) for f in matching]
        rows.append(
            DatasetPreviewRowDTO(
                concept_id=cid,
                forms_by_taxon=forms_map,
                segments_by_taxon=segs_map,
            )
        )
    return preview_taxa, rows


def load_wordlist_with_options(
    dataset_path: Path,
    *,
    include_paradigms: bool = False,
    paradigms_path: Path | None = None,
    selected_taxa: Sequence[str] | None = None,
    selected_concepts: Sequence[str] | None = None,
    top_k_concepts: int | None = None,
    partial_priors: Mapping[str, Any] | None = None,
) -> tuple[
    WordlistInput | None,
    DatasetKind,
    bool,
    bool,
    bool,
    list[DatasetVarietyStatDTO],
    list[DatasetConceptStatDTO],
    int,
    int,
    bool,
    list[str],
    list[str],
]:
    """Load, optionally subset, attach paradigms, and validate a dataset via real harness loaders.

    Returns:
      ``(wordlist, kind, is_synthphylo, zero_leakage_ok, has_paradigms_available,
         varieties, top_shared_concepts, total_taxa, total_concepts, needs_subsetting,
         warnings, errors)``
    """
    warnings: list[str] = []
    errors: list[str] = []
    is_synthphylo = False
    zero_leakage_ok = False
    has_paradigms_avail = _has_paradigms_file_quick(dataset_path)
    kind: DatasetKind = "wordlist_json"

    taxa_list: list[TaxonSpec] = []
    all_forms: list[InputForm] = []
    all_paradigms: list[LexemeParadigm] = []
    dataset_id = dataset_path.stem or dataset_path.name
    leaf_phoneme_classes = None
    existing_partial_priors = None
    existing_prompt_priors = None
    fast_cldf_header: _CLDFHeaderInfo | None = None

    try:
        if _is_synthphylo_solver_dir(dataset_path):
            kind = "synthphylo_solver_input"
            is_synthphylo = True
            solver_dir = (
                dataset_path / "solver_input"
                if (dataset_path / "solver_input").is_dir()
                else dataset_path
            )
            report = verify_zero_leakage_bundle(solver_dir, raise_on_error=False)
            zero_leakage_ok = bool(report.ok)
            if not report.ok:
                for v in getattr(report, "errors", ()):
                    errors.append(str(v))
                return (
                    None,
                    kind,
                    is_synthphylo,
                    False,
                    has_paradigms_avail,
                    [],
                    [],
                    0,
                    0,
                    False,
                    warnings,
                    errors,
                )
            wl = load_synthphylo_solver_input(
                solver_dir,
                include_paradigms=include_paradigms,
            )
            dataset_id = wl.dataset_id
            taxa_list = list(wl.taxa)
            all_forms = list(wl.forms)
            all_paradigms = list(wl.paradigms)
            leaf_phoneme_classes = wl.leaf_phoneme_classes
            existing_partial_priors = wl.partial_priors
            existing_prompt_priors = wl.prompt_priors
        elif dataset_path.is_file() and dataset_path.suffix.lower() == ".json":
            kind = "wordlist_json"
            raw_wl = WordlistInput.model_validate_json(
                dataset_path.read_text(encoding="utf-8")
            )
            dataset_id = raw_wl.dataset_id
            taxa_list = list(raw_wl.taxa)
            all_forms = list(raw_wl.forms)
            has_paradigms_avail = has_paradigms_avail or bool(raw_wl.paradigms)
            all_paradigms = list(raw_wl.paradigms) if include_paradigms else []
            leaf_phoneme_classes = raw_wl.leaf_phoneme_classes
            existing_partial_priors = raw_wl.partial_priors
            existing_prompt_priors = raw_wl.prompt_priors
        elif _find_cldf_metadata_quick(dataset_path) is not None:
            kind = "cldf"
            header = _read_cldf_header_fast(dataset_path)
            if (
                header is not None
                and selected_taxa
                and _is_large_cldf_header(header)
            ):
                fast_cldf_header = header
                dataset_id = header.dataset_id
                (
                    taxa_list,
                    all_forms,
                    all_paradigms,
                    stream_warn,
                    stream_err,
                ) = _stream_filter_cldf_forms(
                    header,
                    selected_taxa,
                    include_paradigms=include_paradigms,
                )
                warnings.extend(stream_warn)
                if stream_err:
                    errors.extend(stream_err)
                    return (
                        None,
                        kind,
                        is_synthphylo,
                        False,
                        has_paradigms_avail,
                        list(header.varieties),
                        list(header.top_shared_concepts),
                        header.total_taxa,
                        header.total_concepts,
                        header.total_concepts > 300,
                        warnings,
                        errors,
                    )
            else:
                loaded = load_cldf_dataset(
                    dataset_path,
                    require_cognates=False,
                    include_paradigms=include_paradigms,
                    read_loan_metadata=False,
                    read_tree_table=False,
                )
                dataset_id = loaded.dataset_id
                prefix = f"{loaded.dataset_id}:"
                taxa_list = [
                    TaxonSpec(
                        taxon_id=lex.variety_id[len(prefix) :]
                        if lex.variety_id.startswith(prefix)
                        else lex.variety_id,
                        origin="attested",
                    )
                    for lex in loaded.lexicons
                ]
                for lex in loaded.lexicons:
                    for form in lex.forms:
                        tid = (
                            form.variety_id[len(prefix) :]
                            if form.variety_id.startswith(prefix)
                            else form.variety_id
                        )
                        cid = (
                            form.concept_id[len(prefix) :]
                            if form.concept_id.startswith(prefix)
                            else form.concept_id
                        )
                        fid = (
                            form.form_id[len(prefix) :]
                            if form.form_id.startswith(prefix)
                            else form.form_id
                        )
                        all_forms.append(
                            InputForm(
                                form_id=fid,
                                taxon_id=tid,
                                concept_id=cid,
                                segments=form.segments,
                                pos=form.pos,
                                morphological_boundary_tokens=form.morphological_boundary_tokens,
                                origin="attested",
                            )
                        )
                if include_paradigms and loaded.paradigms:
                    has_paradigms_avail = True
                    for p in loaded.paradigms:
                        vid = (
                            p.variety_id[len(prefix) :]
                            if p.variety_id.startswith(prefix)
                            else p.variety_id
                        )
                        cid = (
                            p.concept_id[len(prefix) :]
                            if p.concept_id.startswith(prefix)
                            else p.concept_id
                        )
                        cit = (
                            p.citation_form_id[len(prefix) :]
                            if (p.citation_form_id and p.citation_form_id.startswith(prefix))
                            else p.citation_form_id
                        )
                        all_paradigms.append(
                            LexemeParadigm(
                                variety_id=vid,
                                concept_id=cid,
                                citation_form_id=cit,
                                cells=tuple(
                                    ParadigmCellForm(
                                        cell_form_id=(
                                            c.cell_form_id[len(prefix) :]
                                            if c.cell_form_id.startswith(prefix)
                                            else c.cell_form_id
                                        ),
                                        cell_id=c.cell_id,
                                        is_citation=c.is_citation,
                                        segments=c.segments,
                                        morphological_boundary_tokens=c.morphological_boundary_tokens,
                                    )
                                    for c in p.cells
                                ),
                            )
                        )
        else:
            errors.append(
                f"Unsupported dataset format at {dataset_path.name}; expected SynthPhylo solver_input/, CLDF metadata, or WordlistInput JSON."
            )
            return (
                None,
                "directory" if dataset_path.is_dir() else "csv_table",
                False,
                False,
                has_paradigms_avail,
                [],
                [],
                0,
                0,
                False,
                warnings,
                errors,
            )
    except Exception as exc:
        errors.append(f"Dataset validation failed: {exc}")
        return (
            None,
            kind,
            is_synthphylo,
            False,
            has_paradigms_avail,
            [],
            [],
            0,
            0,
            False,
            warnings,
            errors,
        )

    total_taxa = (
        fast_cldf_header.total_taxa
        if fast_cldf_header is not None
        else len(taxa_list)
    )
    total_concepts = (
        max(fast_cldf_header.total_concepts, len({f.concept_id for f in all_forms}))
        if fast_cldf_header is not None
        else len({f.concept_id for f in all_forms})
    )

    (
        filtered_taxa,
        chosen_concepts,
        filtered_forms,
        filtered_paradigms,
        varieties,
        top_shared,
        needs_subsetting,
    ) = _compute_stats_and_subset(
        taxa_list,
        all_forms,
        all_paradigms,
        selected_taxa=selected_taxa,
        selected_concepts=selected_concepts,
        top_k_concepts=top_k_concepts,
    )

    if fast_cldf_header is not None:
        # Preserve full searchable variety list from Stage-A header while updating
        # actual form/concept counts for the selected varieties!
        stats_by_id = {v.taxon_id: v for v in varieties}
        varieties = [
            (
                v.model_copy(
                    update={
                        "form_count": stats_by_id[v.taxon_id].form_count,
                        "concept_count": stats_by_id[v.taxon_id].concept_count,
                    }
                )
                if v.taxon_id in stats_by_id
                else v
            )
            for v in fast_cldf_header.varieties
        ]
        # Attach readable concept glosses from parameters.csv when available.
        gloss_by_cid = {
            cid: gloss for cid, gloss, _ in fast_cldf_header.parameters.values()
        }
        top_shared = [
            (
                c.model_copy(update={"gloss": gloss_by_cid[c.concept_id]})
                if c.concept_id in gloss_by_cid
                else c
            )
            for c in top_shared
        ]

    if needs_subsetting and not selected_concepts:
        warnings.append(
            f"Dataset has {total_concepts} concepts (exceeds WordlistInput limit of 300); "
            f"auto-selected Top-{len(chosen_concepts)} shared concepts by taxon coverage."
        )

    # Standalone paradigms.csv override/attachment
    if paradigms_path is not None:
        has_paradigms_avail = True
        p_parsed, p_warnings, p_errors = load_and_validate_paradigms_csv(
            paradigms_path,
            allowed_taxa={t.taxon_id for t in filtered_taxa},
            allowed_concepts=set(chosen_concepts),
        )
        warnings.extend(p_warnings)
        if p_errors:
            errors.extend(p_errors)
            return (
                None,
                kind,
                is_synthphylo,
                zero_leakage_ok,
                has_paradigms_avail,
                varieties,
                top_shared,
                total_taxa,
                total_concepts,
                needs_subsetting,
                warnings,
                errors,
            )
        if include_paradigms:
            filtered_paradigms = p_parsed

    resolved_priors = existing_partial_priors
    if partial_priors is not None:
        try:
            resolved_priors = PartialStructuredPriors.model_validate_json(
                json.dumps(partial_priors)
            )
        except Exception as exc:
            errors.append(f"Invalid partial_priors: {exc}")
            return (
                None,
                kind,
                is_synthphylo,
                zero_leakage_ok,
                has_paradigms_avail,
                varieties,
                top_shared,
                total_taxa,
                total_concepts,
                needs_subsetting,
                warnings,
                errors,
            )

    # Drop leaf_phoneme_classes when subsetting taxa/concepts so unused phonemes don't fail validation.
    effective_classes = (
        leaf_phoneme_classes
        if (selected_taxa is None and selected_concepts is None and top_k_concepts is None and not needs_subsetting)
        else None
    )

    try:
        validated_wl = WordlistInput(
            dataset_id=dataset_id,
            taxa=filtered_taxa,
            concept_ids=chosen_concepts,
            forms=filtered_forms,
            leaf_phoneme_classes=effective_classes,
            include_paradigms=bool(include_paradigms),
            paradigms=(filtered_paradigms if include_paradigms else ()),
            partial_priors=resolved_priors,
            prompt_priors=existing_prompt_priors,
        )
    except Exception as exc:
        errors.append(f"WordlistInput schema validation failed: {exc}")
        return (
            None,
            kind,
            is_synthphylo,
            zero_leakage_ok,
            has_paradigms_avail,
            varieties,
            top_shared,
            total_taxa,
            total_concepts,
            needs_subsetting,
            warnings,
            errors,
        )

    return (
        validated_wl,
        kind,
        is_synthphylo,
        zero_leakage_ok,
        has_paradigms_avail,
        varieties,
        top_shared,
        total_taxa,
        total_concepts,
        needs_subsetting,
        warnings,
        errors,
    )


def inspect_dataset(
    req: DatasetInspectRequest,
    *,
    allowed_roots: Sequence[Path],
) -> DatasetInspectResponse:
    """Validate and summarize an allow-listed dataset path without side effects."""
    resolved_dataset = resolve_allowed_path(req.dataset_path, allowed_roots)
    resolved_paradigms = (
        resolve_allowed_path(req.paradigms_path, allowed_roots)
        if req.paradigms_path
        else None
    )

    # Stage-A ultra-fast header path (< 50ms) for large CLDF families whenever
    # selected_taxa is empty/None: read ONLY languages.csv + parameters.csv
    # without scanning forms.csv at all!
    if (
        not req.selected_taxa
        and not _is_synthphylo_solver_dir(resolved_dataset)
        and _find_cldf_metadata_quick(resolved_dataset) is not None
    ):
        header = _read_cldf_header_fast(resolved_dataset)
        if header is not None and _is_large_cldf_header(header):
            return DatasetInspectResponse(
                valid=False,
                dataset_id=header.dataset_id,
                dataset_path=str(resolved_dataset),
                kind="cldf",
                taxon_count=0,
                concept_count=0,
                form_count=0,
                paradigm_count=0,
                has_paradigms_available=header.has_paradigms
                or (resolved_paradigms is not None),
                include_paradigms=req.include_paradigms,
                is_synthphylo_blind_bundle=False,
                zero_leakage_verified=False,
                hierarchical_recommended=header.total_taxa > req.hierarchical_threshold,
                large_taxa_warning=header.total_taxa > 60,
                needs_concept_subsetting=header.total_concepts > 300,
                needs_taxon_selection=True,
                total_forms_estimate=header.total_forms_estimate,
                info_message=(
                    f"Large family ({header.total_taxa:,} taxa) — "
                    "select 2–40 varieties below to load and validate forms."
                ),
                total_available_taxa=header.total_taxa,
                total_available_concepts=header.total_concepts,
                varieties=list(header.varieties),
                top_shared_concepts=list(header.top_shared_concepts),
                warnings=[],
                errors=[],
            )

    (
        wl,
        kind,
        is_synthphylo,
        zero_leakage_ok,
        has_paradigms_avail,
        varieties,
        top_shared,
        total_taxa,
        total_concepts,
        needs_subsetting,
        warnings,
        errors,
    ) = load_wordlist_with_options(
        resolved_dataset,
        include_paradigms=req.include_paradigms,
        paradigms_path=resolved_paradigms,
        selected_taxa=req.selected_taxa,
        selected_concepts=req.selected_concepts,
        top_k_concepts=req.top_k_concepts,
    )

    if wl is None:
        return DatasetInspectResponse(
            valid=False,
            dataset_id=resolved_dataset.stem or resolved_dataset.name,
            dataset_path=str(resolved_dataset),
            kind=kind,
            has_paradigms_available=has_paradigms_avail,
            include_paradigms=req.include_paradigms,
            is_synthphylo_blind_bundle=is_synthphylo,
            zero_leakage_verified=False,
            needs_concept_subsetting=needs_subsetting,
            total_available_taxa=total_taxa,
            total_available_concepts=total_concepts,
            varieties=varieties,
            top_shared_concepts=top_shared,
            warnings=warnings,
            errors=errors,
        )

    preview_taxa, preview_rows = _build_preview(wl)
    taxon_count = len(wl.taxa)
    if taxon_count > 60:
        warnings.append(
            f"Large dataset ({taxon_count} taxa): consider subsetting to 16–40 varieties for faster hierarchical runs."
        )

    return DatasetInspectResponse(
        valid=True,
        dataset_id=wl.dataset_id,
        dataset_path=str(resolved_dataset),
        kind=kind,
        taxon_count=taxon_count,
        concept_count=len(wl.concept_ids),
        form_count=len(wl.forms),
        paradigm_count=len(wl.paradigms),
        has_paradigms_available=has_paradigms_avail or bool(wl.paradigms),
        include_paradigms=wl.include_paradigms,
        is_synthphylo_blind_bundle=is_synthphylo,
        # Strictly True ONLY for SynthPhylo solver_input/ bundles!
        zero_leakage_verified=bool(is_synthphylo and zero_leakage_ok),
        hierarchical_recommended=taxon_count > req.hierarchical_threshold,
        large_taxa_warning=taxon_count > 60,
        needs_concept_subsetting=needs_subsetting,
        total_available_taxa=total_taxa,
        total_available_concepts=total_concepts,
        varieties=varieties,
        top_shared_concepts=top_shared,
        preview_taxa=preview_taxa,
        preview_rows=preview_rows,
        warnings=warnings,
        errors=errors,
    )


# ---------------------------------------------------------------------------
# Upload Staging (§6.1.2–6.1.3)
# ---------------------------------------------------------------------------


def _safe_relative_upload_name(raw_name: str) -> Path:
    cleaned = raw_name.replace("\\", "/").lstrip("/")
    parts = [p for p in cleaned.split("/") if p and p not in (".", "..")]
    if not parts:
        return Path("uploaded_file")
    return Path(*parts)


def _extract_zip_safely(zip_bytes: bytes, dest_dir: Path) -> list[str]:
    extracted: list[str] = []
    dest_resolved = dest_dir.resolve()
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            rel = _safe_relative_upload_name(info.filename)
            if rel.parts[0] == "__MACOSX":
                continue
            target = (dest_resolved / rel).resolve()
            if dest_resolved not in target.parents:
                raise ValueError(f"Zip-slip traversal blocked for entry {info.filename!r}")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(zf.read(info))
            extracted.append(str(rel))
    return extracted


def stage_uploaded_files(
    files: Sequence[tuple[str, bytes]],
    *,
    upload_staging_dir: Path,
    allowed_roots: Sequence[Path],
    role: str | None = None,
    include_paradigms: bool = False,
) -> DatasetUploadResponse:
    """Stage uploaded files (JSON, CLDF zip/tables, bare CSV, or standalone paradigms.csv)."""
    if not files:
        raise ValueError("No files provided in upload")
    upload_id = f"upl_{uuid.uuid4().hex[:12]}"
    stage_dir = (upload_staging_dir / upload_id).resolve()
    stage_dir.mkdir(parents=True, exist_ok=True)

    saved_rel_paths: list[str] = []
    warnings: list[str] = []
    errors: list[str] = []

    for filename, data in files:
        lower = filename.lower()
        if lower.endswith(".zip"):
            saved_rel_paths.extend(_extract_zip_safely(data, stage_dir))
        else:
            rel = _safe_relative_upload_name(filename)
            target = (stage_dir / rel).resolve()
            if stage_dir not in target.parents:
                raise ValueError(f"Invalid upload filename {filename!r}")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            saved_rel_paths.append(str(rel))

    # Handle explicit standalone paradigms.csv upload
    if role == "paradigms" or (
        len(saved_rel_paths) == 1 and Path(saved_rel_paths[0]).name.lower() == "paradigms.csv"
    ):
        par_file = (stage_dir / saved_rel_paths[0]).resolve()
        _, p_warnings, p_errors = load_and_validate_paradigms_csv(par_file)
        warnings.extend(p_warnings)
        errors.extend(p_errors)
        return DatasetUploadResponse(
            upload_id=upload_id,
            staged_path=str(par_file),
            kind="paradigms_csv",
            files=saved_rel_paths,
            paradigms_path=str(par_file),
            inspect=None,
            warnings=warnings,
            errors=errors,
        )

    # Locate single top-level directory if zip unwrapped into one folder
    effective_root = stage_dir
    top_entries = [p for p in stage_dir.iterdir() if not p.name.startswith(".")]
    if len(top_entries) == 1 and top_entries[0].is_dir():
        effective_root = top_entries[0]

    # Locate optional paradigms.csv alongside uploaded dataset
    detected_paradigms: Path | None = None
    for cand in (
        effective_root / "paradigms.csv",
        effective_root / "cldf" / "paradigms.csv",
        effective_root / "solver_input" / "cldf" / "paradigms.csv",
    ):
        if cand.is_file():
            detected_paradigms = cand.resolve()
            break

    staged_target: Path
    kind: DatasetKind
    if _is_synthphylo_solver_dir(effective_root):
        staged_target = (
            effective_root / "solver_input"
            if (effective_root / "solver_input").is_dir()
            else effective_root
        ).resolve()
        kind = "synthphylo_solver_input"
    elif _find_cldf_metadata_quick(effective_root) is not None:
        staged_target = effective_root.resolve()
        kind = "cldf"
    elif len(saved_rel_paths) == 1 and saved_rel_paths[0].lower().endswith(".json"):
        staged_target = (stage_dir / saved_rel_paths[0]).resolve()
        head = staged_target.read_bytes()[:512].decode("utf-8", errors="ignore")
        kind = "wordlist_json" if "wordlist-input-v1" in head else "csv_table"
    elif len(saved_rel_paths) == 1 and saved_rel_paths[0].lower().endswith((".csv", ".tsv")):
        staged_target = (stage_dir / saved_rel_paths[0]).resolve()
        kind = "csv_table"
    else:
        # Check if user dropped forms.csv directly alongside other bare CSVs
        forms_csv = next(
            (stage_dir / p for p in saved_rel_paths if Path(p).name.lower() == "forms.csv"),
            None,
        )
        if forms_csv is not None:
            staged_target = forms_csv.resolve()
            kind = "csv_table"
        else:
            staged_target = effective_root.resolve()
            kind = "directory"

    inspect_res: DatasetInspectResponse | None = None
    if kind in ("synthphylo_solver_input", "cldf", "wordlist_json"):
        inspect_res = inspect_dataset(
            DatasetInspectRequest(
                dataset_path=str(staged_target),
                include_paradigms=bool(include_paradigms),
            ),
            allowed_roots=(*allowed_roots, upload_staging_dir),
        )
        warnings.extend(inspect_res.warnings)
        errors.extend(inspect_res.errors)

    return DatasetUploadResponse(
        upload_id=upload_id,
        staged_path=str(staged_target),
        kind=kind,
        files=saved_rel_paths,
        paradigms_path=str(detected_paradigms) if detected_paradigms else None,
        inspect=inspect_res,
        warnings=warnings,
        errors=errors,
    )


# ---------------------------------------------------------------------------
# Functional Custom Format Converter v1 (§6.2)
# ---------------------------------------------------------------------------


def _suggest_column_mapping(columns: Sequence[str]) -> CustomColumnMapping:
    lower_map = {c.lower().strip(): c for c in columns}

    def _pick(candidates: Sequence[str]) -> str | None:
        for cand in candidates:
            if cand in lower_map:
                return lower_map[cand]
        for cand in candidates:
            for low, orig in lower_map.items():
                if cand in low:
                    return orig
        return None

    return CustomColumnMapping(
        taxon_col=_pick(
            ("taxon_id", "language_id", "doculect", "language", "variety", "taxon", "lang")
        ),
        concept_col=_pick(
            ("concept_id", "parameter_id", "concept", "gloss", "meaning", "word")
        ),
        form_col=_pick(
            ("segments", "ipa", "tokens", "form", "value", "transcription", "orthography")
        ),
        form_id_col=_pick(("form_id", "id")),
        pos_col=_pick(("pos", "part_of_speech", "category")),
    )


def _parse_tabular_rows(
    raw_text: str,
    *,
    filename: str,
    delimiter: str | None = None,
) -> tuple[list[str], list[dict[str, Any]]]:
    lower = filename.lower()
    if lower.endswith(".json"):
        parsed = json.loads(raw_text)
        if isinstance(parsed, dict) and isinstance(parsed.get("forms"), list):
            rows_raw = parsed["forms"]
        elif isinstance(parsed, list):
            rows_raw = parsed
        else:
            raise ValueError("JSON input for custom converter must be a list of row objects.")
        rows = [dict(r) for r in rows_raw if isinstance(r, Mapping)]
        cols: list[str] = []
        seen: set[str] = set()
        for r in rows[:50]:
            for k in r.keys():
                if k not in seen:
                    seen.add(k)
                    cols.append(str(k))
        return cols, rows

    if delimiter is None:
        if lower.endswith(".tsv"):
            delimiter = "\t"
        else:
            sample = raw_text[:4096]
            try:
                dialect = csv.Sniffer().sniff(sample, delimiters=",\t;|")
                delimiter = dialect.delimiter
            except csv.Error:
                delimiter = "\t" if "\t" in sample.splitlines()[0] else ","

    reader = csv.DictReader(io.StringIO(raw_text), delimiter=delimiter)
    cols = [c for c in (reader.fieldnames or ()) if c is not None]
    rows = [dict(r) for r in reader]
    return cols, rows


def convert_custom_dataset_preview(
    req: CustomConvertPreviewRequest,
    *,
    upload_staging_dir: Path,
    allowed_roots: Sequence[Path],
) -> CustomConvertPreviewResponse:
    """Preview and convert arbitrary CSV/TSV/JSON tables into validated ``WordlistInput``."""
    warnings: list[str] = []
    errors: list[str] = []
    staged_source: Path | None = None
    filename = req.filename

    if req.staged_path:
        staged_source = resolve_allowed_path(
            req.staged_path, (*allowed_roots, upload_staging_dir)
        )
        if not staged_source.is_file():
            return CustomConvertPreviewResponse(
                staged_source_path=str(staged_source),
                valid=False,
                errors=[f"File not found: {staged_source}"],
            )
        raw_text = staged_source.read_text(encoding="utf-8-sig")
        filename = staged_source.name
    elif req.raw_content is not None:
        raw_text = req.raw_content
    else:
        return CustomConvertPreviewResponse(
            valid=False,
            errors=["Provide either staged_path or raw_content for custom conversion."],
        )

    try:
        cols, rows = _parse_tabular_rows(
            raw_text, filename=filename, delimiter=req.delimiter
        )
    except Exception as exc:
        return CustomConvertPreviewResponse(
            staged_source_path=str(staged_source) if staged_source else None,
            valid=False,
            errors=[f"Failed to parse input table: {exc}"],
        )

    suggested = _suggest_column_mapping(cols)
    mapping = req.column_mapping or suggested
    raw_preview = rows[:10]

    if not mapping.taxon_col or not mapping.concept_col or not mapping.form_col:
        return CustomConvertPreviewResponse(
            staged_source_path=str(staged_source) if staged_source else None,
            detected_columns=cols,
            suggested_mapping=suggested,
            raw_preview_rows=raw_preview,
            valid=False,
            errors=[
                "Column mapping requires taxon_col, concept_col, and form_col."
            ],
        )

    missing_cols = [
        c
        for c in (mapping.taxon_col, mapping.concept_col, mapping.form_col)
        if c not in cols
    ]
    if missing_cols:
        return CustomConvertPreviewResponse(
            staged_source_path=str(staged_source) if staged_source else None,
            detected_columns=cols,
            suggested_mapping=suggested,
            raw_preview_rows=raw_preview,
            valid=False,
            errors=[f"Mapped column(s) not found in input: {', '.join(missing_cols)}"],
        )

    forms: list[InputForm] = []
    samples: list[ConvertedFormSampleDTO] = []
    seen_form_ids: set[str] = set()
    taxa_order: list[str] = []
    seen_taxa: set[str] = set()
    skipped_empty = 0

    for idx, row in enumerate(rows, start=1):
        tid = str(row.get(mapping.taxon_col) or "").strip()
        cid = str(row.get(mapping.concept_col) or "").strip()
        raw_val_obj = row.get(mapping.form_col)
        if isinstance(raw_val_obj, list):
            raw_val = " ".join(str(x) for x in raw_val_obj)
            segs = tuple(
                unicodedata.normalize("NFC", str(x).strip())
                for x in raw_val_obj
                if str(x).strip()
            )
        else:
            raw_val = str(raw_val_obj or "").strip()
            segs = tokenize_ipa_form(raw_val, mode=req.tokenization_mode)
        if not tid or not cid or not segs:
            skipped_empty += 1
            continue
        raw_fid = (
            str(row.get(mapping.form_id_col) or "").strip()
            if mapping.form_id_col
            else ""
        )
        fid = raw_fid or f"f_{idx}"
        while fid in seen_form_ids:
            fid = f"{fid}_{idx}"
        seen_form_ids.add(fid)
        pos_val = (
            str(row.get(mapping.pos_col) or "").strip() or None
            if mapping.pos_col
            else None
        )
        if tid not in seen_taxa:
            seen_taxa.add(tid)
            taxa_order.append(tid)
        forms.append(
            InputForm(
                form_id=fid,
                taxon_id=tid,
                concept_id=cid,
                segments=segs,
                pos=pos_val,
                origin="attested",
            )
        )
        if len(samples) < 15:
            samples.append(
                ConvertedFormSampleDTO(
                    form_id=fid,
                    taxon_id=tid,
                    concept_id=cid,
                    raw_value=raw_val,
                    segments=list(segs),
                    pos=pos_val,
                )
            )

    if skipped_empty:
        warnings.append(f"Skipped {skipped_empty} row(s) with empty taxon, concept, or form.")

    taxa_specs = tuple(TaxonSpec(taxon_id=t, origin="attested") for t in taxa_order)
    (
        filtered_taxa,
        chosen_concepts,
        filtered_forms,
        _,
        varieties,
        top_shared,
        needs_subsetting,
    ) = _compute_stats_and_subset(taxa_specs, forms, ())

    if needs_subsetting:
        warnings.append(
            f"Converted table had >300 concepts; auto-selected Top-{len(chosen_concepts)} shared concepts."
        )

    paradigms: tuple[LexemeParadigm, ...] = ()
    if req.paradigms_path:
        par_resolved = resolve_allowed_path(
            req.paradigms_path, (*allowed_roots, upload_staging_dir)
        )
        p_parsed, p_warn, p_err = load_and_validate_paradigms_csv(
            par_resolved,
            allowed_taxa={t.taxon_id for t in filtered_taxa},
            allowed_concepts=set(chosen_concepts),
        )
        warnings.extend(p_warn)
        errors.extend(p_err)
        if req.include_paradigms and not p_err:
            paradigms = p_parsed

    dataset_id = (
        req.dataset_id.strip()
        if isinstance(req.dataset_id, str) and req.dataset_id.strip()
        else (Path(filename).stem or "custom_dataset")
    )

    wl: WordlistInput | None = None
    if not errors:
        try:
            wl = WordlistInput(
                dataset_id=dataset_id,
                taxa=filtered_taxa,
                concept_ids=chosen_concepts,
                forms=filtered_forms,
                include_paradigms=bool(req.include_paradigms),
                paradigms=(paradigms if req.include_paradigms else ()),
            )
        except Exception as exc:
            errors.append(f"Converted WordlistInput validation failed: {exc}")

    converted_path: str | None = None
    inspect_res: DatasetInspectResponse | None = None
    if wl is not None:
        if req.save_converted:
            conv_dir = (upload_staging_dir / f"conv_{uuid.uuid4().hex[:12]}").resolve()
            conv_dir.mkdir(parents=True, exist_ok=True)
            out_file = conv_dir / "wordlist_input.json"
            out_file.write_text(wl.model_dump_json(indent=2) + "\n", encoding="utf-8")
            converted_path = str(out_file)
        preview_taxa, preview_rows = _build_preview(wl)
        inspect_res = DatasetInspectResponse(
            valid=True,
            dataset_id=wl.dataset_id,
            dataset_path=converted_path or (str(staged_source) if staged_source else filename),
            kind="converted_custom",
            taxon_count=len(wl.taxa),
            concept_count=len(wl.concept_ids),
            form_count=len(wl.forms),
            paradigm_count=len(wl.paradigms),
            has_paradigms_available=bool(wl.paradigms or req.paradigms_path),
            include_paradigms=wl.include_paradigms,
            is_synthphylo_blind_bundle=False,
            zero_leakage_verified=False,
            hierarchical_recommended=len(wl.taxa) > req.hierarchical_threshold,
            large_taxa_warning=len(wl.taxa) > 60,
            needs_concept_subsetting=needs_subsetting,
            total_available_taxa=len(taxa_specs),
            total_available_concepts=len({f.concept_id for f in forms}),
            varieties=varieties,
            top_shared_concepts=top_shared,
            preview_taxa=preview_taxa,
            preview_rows=preview_rows,
            warnings=warnings,
            errors=errors,
        )

    return CustomConvertPreviewResponse(
        staged_source_path=str(staged_source) if staged_source else None,
        converted_dataset_path=converted_path,
        detected_columns=cols,
        suggested_mapping=suggested,
        raw_preview_rows=raw_preview,
        converted_sample_forms=samples,
        valid=(wl is not None and not errors),
        inspect=inspect_res,
        warnings=warnings,
        errors=errors,
    )


def materialize_run_input_wordlist(
    *,
    dataset_path: Path,
    run_dir: Path,
    include_paradigms: bool = False,
    paradigms_path: Path | None = None,
    selected_taxa: Sequence[str] | None = None,
    selected_concepts: Sequence[str] | None = None,
    partial_priors: Mapping[str, Any] | None = None,
    initial_prior_text: str | None = None,
) -> Path:
    """Return ``dataset_path`` directly if unmodified, or write a validated run-local ``WordlistInput``."""
    cleaned_prior = (
        initial_prior_text.strip()
        if isinstance(initial_prior_text, str) and initial_prior_text.strip()
        else None
    )
    needs_materialization = bool(
        paradigms_path is not None
        or selected_taxa
        or selected_concepts
        or partial_priors is not None
        or cleaned_prior is not None
    )
    if not needs_materialization:
        # Still dry-run validate so bad datasets fail fast before spawning a subprocess!
        wl, _, _, _, _, _, _, _, _, needs_sub, _, errors = load_wordlist_with_options(
            dataset_path,
            include_paradigms=include_paradigms,
        )
        if errors or wl is None:
            raise ValueError("; ".join(errors) or "Invalid dataset")
        if not needs_sub:
            return dataset_path
        # >300 concepts required auto-subsetting -> materialize subsetted WordlistInput!
        out_path = run_dir / "input_wordlist.json"
        out_path.write_text(wl.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return out_path

    wl, _, _, _, _, _, _, _, _, _, _, errors = load_wordlist_with_options(
        dataset_path,
        include_paradigms=include_paradigms,
        paradigms_path=paradigms_path,
        selected_taxa=selected_taxa,
        selected_concepts=selected_concepts,
        partial_priors=partial_priors,
    )
    if errors or wl is None:
        raise ValueError("; ".join(errors) or "Failed to materialize dataset input")
    if cleaned_prior is not None:
        wl = wl.model_copy(
            update={
                "prompt_priors": InitialPromptPriors(
                    free_text=cleaned_prior,
                    source_label="web_ui",
                )
            }
        )
    out_path = run_dir / "input_wordlist.json"
    out_path.write_text(wl.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return out_path


__all__ = [
    "FORBIDDEN_PARADIGM_COLUMNS",
    "PathNotAllowedError",
    "REQUIRED_PARADIGM_COLUMNS",
    "convert_custom_dataset_preview",
    "inspect_dataset",
    "list_local_datasets",
    "load_and_validate_paradigms_csv",
    "load_wordlist_with_options",
    "materialize_run_input_wordlist",
    "resolve_allowed_path",
    "stage_uploaded_files",
    "tokenize_ipa_form",
]
