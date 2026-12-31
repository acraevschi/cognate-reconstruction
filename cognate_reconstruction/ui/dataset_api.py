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
    _normalize_row_segments,
    _phoneme_side,
    _qualifying_grapheme_stress_languages,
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
_CLDF_PROP_GLOTTOCODE = "http://cldf.clld.org/v1.0/terms.rdf#glottocode"
_CLDF_PROP_LANG_REF = "http://cldf.clld.org/v1.0/terms.rdf#languageReference"
_CLDF_PROP_PARAM_REF = "http://cldf.clld.org/v1.0/terms.rdf#parameterReference"
_CLDF_PROP_SEGMENTS = "http://cldf.clld.org/v1.0/terms.rdf#segments"
_CLDF_PROP_CONCEPTICON = "http://cldf.clld.org/v1.0/terms.rdf#concepticonReference"
_CLDF_TABLE_LANG = "http://cldf.clld.org/v1.0/terms.rdf#LanguageTable"
_CLDF_TABLE_PARAM = "http://cldf.clld.org/v1.0/terms.rdf#ParameterTable"
_CLDF_TABLE_FORM = "http://cldf.clld.org/v1.0/terms.rdf#FormTable"

_PROTO_SEP_RE = re.compile(
    r"(?:^|[-_\s\u2013\u2014/.])proto(?:$|[-_\s\u2013\u2014/.])",
    re.IGNORECASE,
)
_PROTO_CAMEL_RE = re.compile(r"^[Pp]roto[A-Z]")


@dataclass(frozen=True)
class _TaxonMeta:
    name: str
    glottocode: str | None = None
    is_historical: bool = False
    looks_like_proto: bool = False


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
    raw_lang_to_clean: Mapping[str, str]
    clean_lang_to_raw: Mapping[str, str]
    language_meta: Mapping[str, _TaxonMeta]
    parameters: Mapping[str, tuple[str, str, str | None]]  # param_id -> (clean_concept_id, gloss, pos)
    raw_to_clean_concept: Mapping[str, str]
    clean_to_raw_concept: Mapping[str, str]
    clean_to_gloss: Mapping[str, str]
    param_to_clean_concept: Mapping[str, str]
    varieties: tuple[DatasetVarietyStatDTO, ...]
    top_shared_concepts: tuple[DatasetConceptStatDTO, ...]
    form_col_hints: Mapping[str, str]


@dataclass
class _LoadedWordlistBundle:
    wordlist: WordlistInput | None
    kind: DatasetKind
    is_synthphylo: bool
    zero_leakage_ok: bool
    has_paradigms_available: bool
    varieties: list[DatasetVarietyStatDTO]
    top_shared_concepts: list[DatasetConceptStatDTO]
    total_taxa: int
    total_concepts: int
    needs_subsetting: bool
    warnings: list[str]
    errors: list[str]
    auto_excluded_proto_taxa: list[str]
    cldf_id_map: dict[str, Any] | None = None


def _strip_dataset_prefix_str(value: str, dataset_id: str) -> str:
    prefix = f"{dataset_id}:"
    return value[len(prefix) :] if value.startswith(prefix) else value


def _looks_like_proto_name(
    raw_value: str | None,
    *,
    dataset_id: str | None = None,
) -> bool:
    """Return True if a taxon ID or display name matches a proto-language pattern."""
    if not raw_value:
        return False
    cleaned = str(raw_value).strip()
    if not cleaned:
        return False
    candidates: list[str] = [cleaned]
    if dataset_id:
        ds_prefix = f"{dataset_id}:"
        if cleaned.startswith(ds_prefix):
            candidates.append(cleaned[len(ds_prefix) :].strip())
    if ":" in cleaned:
        head, tail = cleaned.split(":", 1)
        if head and not any(ch.isspace() for ch in head):
            candidates.append(tail.strip())
    for cand in candidates:
        stripped = cand.lstrip("*").strip()
        if not stripped:
            continue
        if _PROTO_SEP_RE.search(stripped) or _PROTO_CAMEL_RE.match(stripped):
            return True
    return False


def detect_looks_like_proto(
    *,
    taxon_id: str,
    name: str | None = None,
    is_historical: bool = False,
    dataset_id: str | None = None,
) -> bool:
    """Detect whether a variety is historical or looks like a reconstructed proto-language."""
    if is_historical:
        return True
    return _looks_like_proto_name(taxon_id, dataset_id=dataset_id) or _looks_like_proto_name(
        name, dataset_id=dataset_id
    )


def _is_purely_numeric_id(value: str) -> bool:
    return bool(value) and value.isascii() and value.isdigit()


def _slugify_concept_gloss(gloss: str, *, fallback: str) -> str:
    """Convert a Concepticon gloss or concept Name into a clean uppercase ASCII slug."""
    ascii_text = (
        unicodedata.normalize("NFKD", str(gloss))
        .encode("ascii", "ignore")
        .decode("ascii")
    )
    ascii_text = re.sub(r"['\u2019`]", "", ascii_text)
    slug = re.sub(r"[^A-Za-z0-9]+", "_", ascii_text).strip("_").upper()
    return slug or fallback


def _build_cldf_concept_map(
    raw_entries: Sequence[tuple[str, str, bool]],
) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    """Map purely numeric CLDF concept IDs to unique readable uppercase gloss tokens.

    Each entry is ``(raw_concept_id, gloss, has_concepticon_gloss)``.
    Collisions across distinct raw concept IDs are disambiguated deterministically by
    appending ``_{raw_id}`` (e.g., ``BURN_1042``, ``BURN_1043``).
    Returns ``(raw_to_clean, clean_to_raw, clean_to_gloss)``.
    """
    by_raw: dict[str, tuple[str, bool]] = {}
    for raw_cid, gloss, has_cc in raw_entries:
        rcid = str(raw_cid).strip()
        if not rcid:
            continue
        g = str(gloss).strip() or rcid
        existing = by_raw.get(rcid)
        if existing is None or (has_cc and not existing[1]):
            by_raw[rcid] = (g, bool(has_cc))

    non_numeric_reserved: set[str] = set()
    numeric_bases: dict[str, str] = {}
    numeric_base_counts: Counter[str] = Counter()

    for rcid, (gloss, _) in by_raw.items():
        if _is_purely_numeric_id(rcid):
            base = _slugify_concept_gloss(gloss, fallback=rcid)
            numeric_bases[rcid] = base
            numeric_base_counts[base] += 1
        else:
            non_numeric_reserved.add(rcid)

    raw_to_clean: dict[str, str] = {}
    clean_to_raw: dict[str, str] = {}
    clean_to_gloss: dict[str, str] = {}
    used_clean: set[str] = set(non_numeric_reserved)

    for rcid, (gloss, _) in by_raw.items():
        if not _is_purely_numeric_id(rcid):
            clean_cid = rcid
        else:
            base = numeric_bases[rcid]
            if numeric_base_counts[base] > 1 or base in non_numeric_reserved:
                candidate = f"{base}_{rcid}"
            else:
                candidate = base
            clean_cid = candidate
            suffix_idx = 2
            while clean_cid in used_clean:
                clean_cid = f"{candidate}_{suffix_idx}"
                suffix_idx += 1
            used_clean.add(clean_cid)
        raw_to_clean[rcid] = clean_cid
        clean_to_raw[clean_cid] = rcid
        clean_to_gloss[clean_cid] = gloss

    return raw_to_clean, clean_to_raw, clean_to_gloss


def _normalize_selected_taxa(
    selected_taxa: Sequence[str],
    *,
    dataset_id: str,
    valid_taxa: set[str],
    raw_lang_to_clean: Mapping[str, str] | None = None,
) -> list[str]:
    """Normalize explicit ``selected_taxa``, accepting stripped or ``<dataset>:``-prefixed IDs."""
    prefix = f"{dataset_id}:"
    out: list[str] = []
    seen: set[str] = set()
    for raw_t in selected_taxa:
        cleaned = str(raw_t).strip()
        if not cleaned:
            continue
        resolved = cleaned
        if resolved not in valid_taxa:
            if raw_lang_to_clean and resolved in raw_lang_to_clean:
                resolved = raw_lang_to_clean[resolved]
            elif resolved.startswith(prefix):
                bare = resolved[len(prefix) :]
                if bare in valid_taxa:
                    resolved = bare
                elif raw_lang_to_clean and bare in raw_lang_to_clean:
                    resolved = raw_lang_to_clean[bare]
        if resolved not in seen:
            seen.add(resolved)
            out.append(resolved)
    return out


def _normalize_selected_concepts(
    selected_concepts: Sequence[str],
    *,
    dataset_id: str,
    concept_alias_map: Mapping[str, str],
) -> list[str]:
    """Normalize explicit ``selected_concepts``, accepting clean glosses, raw IDs, or prefixed IDs."""
    prefix = f"{dataset_id}:"
    out: list[str] = []
    seen: set[str] = set()
    for raw_c in selected_concepts:
        cleaned = str(raw_c).strip()
        if not cleaned:
            continue
        resolved = concept_alias_map.get(cleaned)
        if resolved is None and cleaned.startswith(prefix):
            bare = cleaned[len(prefix) :]
            resolved = concept_alias_map.get(bare, bare)
        if resolved is None:
            resolved = cleaned
        if resolved not in seen:
            seen.add(resolved)
            out.append(resolved)
    return out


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
    raw_lang_to_clean: dict[str, str] = {}
    clean_lang_to_raw: dict[str, str] = {}
    language_meta: dict[str, _TaxonMeta] = {}
    varieties: list[DatasetVarietyStatDTO] = []
    if lang_file is not None and lang_file.is_file():
        id_col = lang_col_hints.get(_CLDF_PROP_ID, "ID")
        name_col = lang_col_hints.get(_CLDF_PROP_NAME, "Name")
        glottocode_col = lang_col_hints.get(_CLDF_PROP_GLOTTOCODE, "Glottocode")
        try:
            with lang_file.open("r", encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle)
                for row in reader:
                    raw_sid = str(row.get(id_col) or row.get("ID") or "").strip()
                    if not raw_sid:
                        continue
                    clean_sid = _strip_dataset_prefix_str(raw_sid, dataset_id) or raw_sid
                    if clean_sid in language_names:
                        raw_lang_to_clean.setdefault(raw_sid, clean_sid)
                        continue
                    lname = (
                        str(row.get(name_col) or row.get("Name") or clean_sid).strip()
                        or clean_sid
                    )
                    glottocode = (
                        str(row.get(glottocode_col) or row.get("Glottocode") or "").strip()
                        or None
                    )
                    raw_hist = (
                        row.get("historical")
                        if "historical" in row
                        else row.get("Historical")
                    )
                    is_hist = _parse_bool_flag(raw_hist)
                    is_proto = detect_looks_like_proto(
                        taxon_id=clean_sid,
                        name=lname,
                        is_historical=is_hist,
                        dataset_id=dataset_id,
                    )
                    language_names[clean_sid] = lname
                    raw_lang_to_clean[raw_sid] = clean_sid
                    clean_lang_to_raw[clean_sid] = raw_sid
                    language_meta[clean_sid] = _TaxonMeta(
                        name=lname,
                        glottocode=glottocode,
                        is_historical=is_hist,
                        looks_like_proto=is_proto,
                    )
                    varieties.append(
                        DatasetVarietyStatDTO(
                            taxon_id=clean_sid,
                            name=lname,
                            glottocode=glottocode,
                            form_count=0,
                            concept_count=0,
                            is_historical=is_hist,
                            looks_like_proto=is_proto,
                        )
                    )
        except OSError:
            return None

    raw_param_rows: list[tuple[str, str, str, bool, str | None]] = []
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
                    raw_cid = _strip_dataset_prefix_str(cc_id or pid, dataset_id) or (cc_id or pid)
                    raw_param_rows.append((pid, raw_cid, gloss, bool(cc_gloss), pos))
        except OSError:
            pass

    raw_to_clean_concept, clean_to_raw_concept, clean_to_gloss = _build_cldf_concept_map(
        [(raw_cid, gloss, has_cc) for _, raw_cid, gloss, has_cc, _ in raw_param_rows]
    )

    parameters: dict[str, tuple[str, str, str | None]] = {}
    param_to_clean_concept: dict[str, str] = {}
    top_concepts: list[DatasetConceptStatDTO] = []
    seen_concept_ids: set[str] = set()
    for pid, raw_cid, gloss, _has_cc, pos in raw_param_rows:
        clean_cid = raw_to_clean_concept.get(raw_cid, raw_cid)
        resolved_gloss = clean_to_gloss.get(clean_cid, gloss)
        parameters[pid] = (clean_cid, resolved_gloss, pos)
        param_to_clean_concept[pid] = clean_cid
        if clean_cid not in seen_concept_ids:
            seen_concept_ids.add(clean_cid)
            if len(top_concepts) < 300:
                top_concepts.append(
                    DatasetConceptStatDTO(
                        concept_id=clean_cid,
                        gloss=resolved_gloss,
                        taxon_coverage=0,
                        form_count=0,
                    )
                )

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
        raw_lang_to_clean=raw_lang_to_clean,
        clean_lang_to_raw=clean_lang_to_raw,
        language_meta=language_meta,
        parameters=parameters,
        raw_to_clean_concept=raw_to_clean_concept,
        clean_to_raw_concept=clean_to_raw_concept,
        clean_to_gloss=clean_to_gloss,
        param_to_clean_concept=param_to_clean_concept,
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
    dict[str, str],
    list[str],
    list[str],
]:
    """Fast streaming ``forms.csv`` pass keeping ONLY rows for ``selected_taxa``."""
    warnings: list[str] = []
    errors: list[str] = []
    if header.forms_path is None or not header.forms_path.is_file():
        return [], [], [], {}, warnings, [f"{header.dataset_id!r} has no CLDF forms.csv file."]

    normalized_clean = _normalize_selected_taxa(
        selected_taxa,
        dataset_id=header.dataset_id,
        valid_taxa=set(header.language_names.keys()),
        raw_lang_to_clean=header.raw_lang_to_clean,
    )
    selected_clean_set = {t for t in normalized_clean if t in header.language_names}

    if not selected_clean_set:
        return (
            [],
            [],
            [],
            {},
            warnings,
            [f"None of the selected taxa matched languages in {header.dataset_id!r}."],
        )

    forms_out: list[InputForm] = []
    taxa_with_forms: set[str] = set()
    seen_form_ids: set[str] = set()
    raw_form_id_by_temp_fid: dict[str, str] = {}

    try:
        with header.forms_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle)
            header_row = next(reader, None)
            if not header_row:
                return [], [], [], {}, warnings, [f"{header.dataset_id!r} forms.csv is empty."]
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
            form_col_idx = _find_col("http://cldf.clld.org/v1.0/terms.rdf#form", "Form")
            val_col_idx = _find_col("http://cldf.clld.org/v1.0/terms.rdf#value", "Value")
            pos_idx = col_idx.get("POS")
            if pos_idx is None:
                pos_idx = col_idx.get("Part_Of_Speech")

            if lang_idx is None or param_idx is None or id_idx is None:
                return (
                    [],
                    [],
                    [],
                    {},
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
                    {},
                    warnings,
                    [
                        f"{header.dataset_id!r} exposes neither CLDF Segments nor "
                        "Phonemic_Segments. Raw Form orthography is not split automatically; "
                        "supply profile-tokenized segments first."
                    ],
                )

            req_max_idx = max(id_idx, lang_idx, param_idx)
            params = header.parameters

            staged_rows: list[
                tuple[str, str, str, tuple[str, ...], str, str, str | None, str]
            ] = []
            rows_by_clean_lang: dict[str, list[tuple[str, tuple[str, ...]]]] = defaultdict(list)

            for row_num, row in enumerate(reader, start=2):
                row_len = len(row)
                if row_len <= req_max_idx:
                    continue
                raw_lang_id = row[lang_idx].strip()
                clean_lang_id = header.raw_lang_to_clean.get(
                    raw_lang_id,
                    _strip_dataset_prefix_str(raw_lang_id, header.dataset_id),
                )
                if clean_lang_id not in selected_clean_set:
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

                form_text = (
                    row[form_col_idx].strip()
                    if form_col_idx is not None and row_len > form_col_idx
                    else ""
                )
                value_text = (
                    row[val_col_idx].strip()
                    if val_col_idx is not None and row_len > val_col_idx
                    else ""
                )

                param_entry = params.get(param_id)
                if param_entry is not None:
                    concept_id = param_entry[0]
                else:
                    bare_param = _strip_dataset_prefix_str(param_id, header.dataset_id)
                    concept_id = header.raw_to_clean_concept.get(bare_param, bare_param)
                form_pos: str | None = None
                if pos_idx is not None and row_len > pos_idx:
                    form_pos = row[pos_idx].strip() or None
                if form_pos is None and param_entry is not None:
                    form_pos = param_entry[2]

                fid = _strip_dataset_prefix_str(raw_form_id, header.dataset_id) or raw_form_id
                if fid in seen_form_ids:
                    fid = f"{fid}_{row_num}"
                seen_form_ids.add(fid)
                staged_rows.append(
                    (
                        fid,
                        clean_lang_id,
                        concept_id,
                        raw_tokens,
                        form_text,
                        value_text,
                        form_pos,
                        raw_form_id,
                    )
                )
                rows_by_clean_lang[clean_lang_id].append((raw_form_id, raw_tokens))

            try:
                qualifying_stress_taxa = _qualifying_grapheme_stress_languages(
                    rows_by_clean_lang
                )
            except Exception as exc:
                return [], [], [], {}, warnings, [f"Dataset validation failed: {exc}"]

            for (
                fid,
                clean_lang_id,
                concept_id,
                raw_tokens,
                form_text,
                value_text,
                form_pos,
                raw_form_id,
            ) in staged_rows:
                try:
                    segments, _ = _normalize_row_segments(
                        raw_tokens,
                        raw_form_id=raw_form_id,
                        form_text=form_text,
                        value_text=value_text,
                        normalize_affix_boundaries=True,
                        preserve_grapheme_stress=True,
                        taxon_qualifies_for_stress=(
                            clean_lang_id in qualifying_stress_taxa
                        ),
                        normalize_ejective_apostrophes=True,
                    )
                except Exception as exc:
                    return [], [], [], {}, warnings, [f"Dataset validation failed: {exc}"]

                raw_form_id_by_temp_fid[fid] = raw_form_id
                taxa_with_forms.add(clean_lang_id)

                forms_out.append(
                    InputForm(
                        form_id=fid,
                        taxon_id=clean_lang_id,
                        concept_id=concept_id,
                        segments=segments,
                        pos=form_pos,
                        origin="attested",
                    )
                )
    except OSError as exc:
        return [], [], [], {}, warnings, [f"Failed to read forms.csv: {exc}"]

    if not forms_out:
        return (
            [],
            [],
            [],
            {},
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
            concept_remap: dict[str, str] = {
                **header.raw_to_clean_concept,
                **header.param_to_clean_concept,
            }
            p_parsed, p_warn, p_err = load_and_validate_paradigms_csv(
                par_file,
                allowed_taxa=taxa_with_forms,
                taxon_remap=header.raw_lang_to_clean,
                concept_remap=concept_remap,
                dataset_prefix=f"{header.dataset_id}:",
            )
            warnings.extend(p_warn)
            errors.extend(p_err)
            if not p_err:
                paradigms_out = list(p_parsed)

    return taxa_specs, forms_out, paradigms_out, raw_form_id_by_temp_fid, warnings, errors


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
    taxon_remap: Mapping[str, str] | None = None,
    concept_remap: Mapping[str, str] | None = None,
    dataset_prefix: str | None = None,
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
        if dataset_prefix:
            if cid_raw.startswith(dataset_prefix):
                cid_raw = cid_raw[len(dataset_prefix) :]
            if lang_id.startswith(dataset_prefix):
                lang_id = lang_id[len(dataset_prefix) :]
            if param_id.startswith(dataset_prefix):
                param_id = param_id[len(dataset_prefix) :]
        if taxon_remap is not None:
            lang_id = taxon_remap.get(lang_id, lang_id)
        if concept_remap is not None:
            param_id = concept_remap.get(param_id, param_id)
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
    taxon_meta: Mapping[str, _TaxonMeta] | None = None,
    concept_gloss_map: Mapping[str, str] | None = None,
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

    varieties: list[DatasetVarietyStatDTO] = []
    for t in taxa_list:
        meta = taxon_meta.get(t.taxon_id) if taxon_meta is not None else None
        varieties.append(
            DatasetVarietyStatDTO(
                taxon_id=t.taxon_id,
                name=(meta.name if meta is not None else t.taxon_id),
                glottocode=(meta.glottocode if meta is not None else None),
                form_count=len(forms_by_taxon[t.taxon_id]),
                concept_count=len({f.concept_id for f in forms_by_taxon[t.taxon_id]}),
                is_historical=(meta.is_historical if meta is not None else False),
                looks_like_proto=(meta.looks_like_proto if meta is not None else False),
            )
        )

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
            gloss=(
                concept_gloss_map.get(cid, cid)
                if concept_gloss_map is not None
                else cid
            ),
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


def _canonicalize_cldf_outputs(
    *,
    dataset_id: str,
    filtered_taxa: Sequence[TaxonSpec],
    chosen_concepts: Sequence[str],
    filtered_forms: Sequence[InputForm],
    filtered_paradigms: Sequence[LexemeParadigm],
    resolved_priors: PartialStructuredPriors | None,
    raw_form_id_by_temp_fid: Mapping[str, str],
    all_raw_form_ids: set[str],
    clean_lang_to_raw: Mapping[str, str],
    clean_to_raw_concept: Mapping[str, str],
    concept_alias_map: Mapping[str, str],
) -> tuple[
    tuple[InputForm, ...],
    tuple[LexemeParadigm, ...],
    PartialStructuredPriors | None,
    dict[str, Any],
]:
    """Canonicalize CLDF ``form_id``s to ``F_<taxon_id>_<concept_id>_<k:02d>`` (1-based ``k``)
    and remap all references across paradigms, partial priors, and ``cldf_id_map.json``."""
    prefix = f"{dataset_id}:"
    cell_counter: dict[tuple[str, str], int] = defaultdict(int)
    canonical_forms: list[InputForm] = []
    raw_to_canonical_fid: dict[str, str] = {}
    canonical_to_raw_fid: dict[str, str] = {}
    used_canonical_fids: set[str] = set()

    for form in filtered_forms:
        key = (form.taxon_id, form.concept_id)
        cell_counter[key] += 1
        k = cell_counter[key]
        canonical_fid = f"F_{form.taxon_id}_{form.concept_id}_{k:02d}"
        while canonical_fid in used_canonical_fids:
            k += 1
            canonical_fid = f"F_{form.taxon_id}_{form.concept_id}_{k:02d}"
        cell_counter[key] = k
        used_canonical_fids.add(canonical_fid)

        raw_fid = raw_form_id_by_temp_fid.get(form.form_id, form.form_id)
        stripped_raw_fid = _strip_dataset_prefix_str(raw_fid, dataset_id) or raw_fid
        raw_to_canonical_fid[form.form_id] = canonical_fid
        raw_to_canonical_fid[raw_fid] = canonical_fid
        raw_to_canonical_fid[stripped_raw_fid] = canonical_fid
        raw_to_canonical_fid[f"{prefix}{stripped_raw_fid}"] = canonical_fid
        if not raw_fid.startswith(prefix):
            raw_to_canonical_fid[f"{prefix}{raw_fid}"] = canonical_fid
        canonical_to_raw_fid[canonical_fid] = raw_fid
        canonical_forms.append(form.model_copy(update={"form_id": canonical_fid}))

    remapped_paradigms: list[LexemeParadigm] = []
    for p in filtered_paradigms:
        new_citation = p.citation_form_id
        if new_citation is not None:
            new_citation = raw_to_canonical_fid.get(new_citation, new_citation)
        new_cells = tuple(
            (
                c.model_copy(
                    update={"cell_form_id": raw_to_canonical_fid[c.cell_form_id]}
                )
                if c.cell_form_id in raw_to_canonical_fid
                else c
            )
            for c in p.cells
        )
        remapped_paradigms.append(
            p.model_copy(
                update={
                    "citation_form_id": new_citation,
                    "cells": new_cells,
                }
            )
        )

    def _remap_prior_form_id(fid: str) -> str | None:
        if fid in raw_to_canonical_fid:
            return raw_to_canonical_fid[fid]
        if fid in used_canonical_fids:
            return fid
        if fid in all_raw_form_ids:
            # Valid form from this dataset that was excluded by taxon/concept filtering
            return None
        return fid

    remapped_priors = resolved_priors
    if resolved_priors is not None:
        remapped_loans: set[str] = set()
        for raw_loan_fid in resolved_priors.known_loan_form_ids:
            mapped_fid = _remap_prior_form_id(raw_loan_fid)
            if mapped_fid is not None:
                remapped_loans.add(mapped_fid)

        remapped_clusters_list: dict[str, list[str]] = {}
        for raw_cluster_cid, raw_fids in resolved_priors.cognate_clusters.items():
            clean_cid = concept_alias_map.get(raw_cluster_cid)
            if clean_cid is None and raw_cluster_cid.startswith(prefix):
                bare_cid = raw_cluster_cid[len(prefix) :]
                clean_cid = concept_alias_map.get(bare_cid, bare_cid)
            if clean_cid is None:
                clean_cid = raw_cluster_cid

            kept_fids: list[str] = []
            for fid in raw_fids:
                mapped_fid = _remap_prior_form_id(fid)
                if mapped_fid is not None and mapped_fid not in kept_fids:
                    kept_fids.append(mapped_fid)
            if kept_fids:
                bucket = remapped_clusters_list.setdefault(clean_cid, [])
                for fid in kept_fids:
                    if fid not in bucket:
                        bucket.append(fid)

        remapped_clusters = {
            cid: tuple(fids) for cid, fids in remapped_clusters_list.items() if fids
        }
        remapped_priors = PartialStructuredPriors(
            cognate_clusters=remapped_clusters,
            initial_tree_newick=resolved_priors.initial_tree_newick,
            known_loan_form_ids=frozenset(remapped_loans),
        )

    cldf_id_map: dict[str, Any] = {
        "dataset_id": dataset_id,
        "taxa": {
            t.taxon_id: clean_lang_to_raw.get(t.taxon_id, t.taxon_id)
            for t in filtered_taxa
        },
        "concepts": {
            cid: clean_to_raw_concept.get(cid, cid)
            for cid in chosen_concepts
        },
        "forms": dict(canonical_to_raw_fid),
    }

    return (
        tuple(canonical_forms),
        tuple(remapped_paradigms),
        remapped_priors,
        cldf_id_map,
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


def _load_wordlist_bundle(
    dataset_path: Path,
    *,
    include_paradigms: bool = False,
    paradigms_path: Path | None = None,
    selected_taxa: Sequence[str] | None = None,
    selected_concepts: Sequence[str] | None = None,
    top_k_concepts: int | None = None,
    partial_priors: Mapping[str, Any] | None = None,
    exclude_proto_taxa: bool = True,
) -> _LoadedWordlistBundle:
    """Load, proto-filter, subset, canonicalize (non-SynthPhylo CLDF), and validate a dataset."""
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
    taxon_meta: dict[str, _TaxonMeta] = {}
    raw_lang_to_clean: dict[str, str] = {}
    clean_lang_to_raw: dict[str, str] = {}
    raw_to_clean_concept: dict[str, str] = {}
    clean_to_raw_concept: dict[str, str] = {}
    clean_to_gloss: dict[str, str] = {}
    param_to_clean_concept: dict[str, str] = {}
    raw_form_id_by_temp_fid: dict[str, str] = {}
    all_raw_form_ids: set[str] = set()

    def _error_bundle(
        *,
        varieties_out: list[DatasetVarietyStatDTO] | None = None,
        top_shared_out: list[DatasetConceptStatDTO] | None = None,
        total_taxa_out: int = 0,
        total_concepts_out: int = 0,
        needs_sub_out: bool = False,
        auto_excluded_out: list[str] | None = None,
    ) -> _LoadedWordlistBundle:
        return _LoadedWordlistBundle(
            wordlist=None,
            kind=kind,
            is_synthphylo=is_synthphylo,
            zero_leakage_ok=zero_leakage_ok,
            has_paradigms_available=has_paradigms_avail,
            varieties=list(varieties_out or ()),
            top_shared_concepts=list(top_shared_out or ()),
            total_taxa=total_taxa_out,
            total_concepts=total_concepts_out,
            needs_subsetting=needs_sub_out,
            warnings=warnings,
            errors=errors,
            auto_excluded_proto_taxa=list(auto_excluded_out or ()),
            cldf_id_map=None,
        )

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
                return _error_bundle()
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
            for t in taxa_list:
                taxon_meta[t.taxon_id] = _TaxonMeta(
                    name=t.taxon_id,
                    glottocode=None,
                    is_historical=False,
                    looks_like_proto=False,
                )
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
            for t in taxa_list:
                is_hist = t.origin == "llm_reconstructed"
                taxon_meta[t.taxon_id] = _TaxonMeta(
                    name=t.taxon_id,
                    glottocode=None,
                    is_historical=is_hist,
                    looks_like_proto=detect_looks_like_proto(
                        taxon_id=t.taxon_id,
                        name=t.taxon_id,
                        is_historical=is_hist,
                        dataset_id=dataset_id,
                    ),
                )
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
                raw_lang_to_clean = dict(header.raw_lang_to_clean)
                clean_lang_to_raw = dict(header.clean_lang_to_raw)
                taxon_meta = dict(header.language_meta)
                raw_to_clean_concept = dict(header.raw_to_clean_concept)
                clean_to_raw_concept = dict(header.clean_to_raw_concept)
                clean_to_gloss = dict(header.clean_to_gloss)
                param_to_clean_concept = dict(header.param_to_clean_concept)
                (
                    taxa_list,
                    all_forms,
                    all_paradigms,
                    raw_form_id_by_temp_fid,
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
                    return _error_bundle(
                        varieties_out=list(header.varieties),
                        top_shared_out=list(header.top_shared_concepts),
                        total_taxa_out=header.total_taxa,
                        total_concepts_out=header.total_concepts,
                        needs_sub_out=header.total_concepts > 300,
                    )
                prefix = f"{dataset_id}:"
                for temp_fid, raw_fid in raw_form_id_by_temp_fid.items():
                    all_raw_form_ids.add(temp_fid)
                    all_raw_form_ids.add(raw_fid)
                    all_raw_form_ids.add(f"{prefix}{raw_fid}")
            else:
                loaded = load_cldf_dataset(
                    dataset_path,
                    require_cognates=False,
                    include_paradigms=include_paradigms,
                    read_loan_metadata=False,
                    read_tree_table=False,
                    normalize_affix_boundaries=True,
                    preserve_grapheme_stress=True,
                    normalize_ejective_apostrophes=True,
                )
                dataset_id = loaded.dataset_id
                prefix = f"{dataset_id}:"

                if header is not None:
                    raw_to_clean_concept = dict(header.raw_to_clean_concept)
                    clean_to_raw_concept = dict(header.clean_to_raw_concept)
                    clean_to_gloss = dict(header.clean_to_gloss)
                    param_to_clean_concept = dict(header.param_to_clean_concept)
                else:
                    concept_entries = [
                        (
                            _strip_dataset_prefix_str(c.concept_id, dataset_id),
                            c.gloss or c.concept_id,
                            bool(c.concepticon_id),
                        )
                        for c in loaded.concepts
                    ]
                    (
                        raw_to_clean_concept,
                        clean_to_raw_concept,
                        clean_to_gloss,
                    ) = _build_cldf_concept_map(concept_entries)

                def _resolve_clean_cid(raw_val: str) -> str:
                    bare = _strip_dataset_prefix_str(raw_val, dataset_id) or raw_val
                    return raw_to_clean_concept.get(
                        bare,
                        param_to_clean_concept.get(bare, bare),
                    )

                taxa_list = []
                for lex in loaded.lexicons:
                    clean_tid = _strip_dataset_prefix_str(lex.variety_id, dataset_id) or lex.variety_id
                    raw_tid = lex.source_language_id or clean_tid
                    lname = lex.name or clean_tid
                    glottocode = lex.source_glottocode
                    is_hist = bool(lex.is_historical)
                    is_proto = detect_looks_like_proto(
                        taxon_id=clean_tid,
                        name=lname,
                        is_historical=is_hist,
                        dataset_id=dataset_id,
                    )
                    raw_lang_to_clean[raw_tid] = clean_tid
                    raw_lang_to_clean[lex.variety_id] = clean_tid
                    clean_lang_to_raw[clean_tid] = raw_tid
                    taxon_meta[clean_tid] = _TaxonMeta(
                        name=lname,
                        glottocode=glottocode,
                        is_historical=is_hist,
                        looks_like_proto=is_proto,
                    )
                    taxa_list.append(TaxonSpec(taxon_id=clean_tid, origin="attested"))

                seen_temp_fids: set[str] = set()
                for idx_lex, lex in enumerate(loaded.lexicons):
                    for idx_f, form in enumerate(lex.forms):
                        tid = _strip_dataset_prefix_str(form.variety_id, dataset_id) or form.variety_id
                        cid = _resolve_clean_cid(form.concept_id)
                        raw_fid = (
                            form.provenance.source_form_id
                            if form.provenance is not None and form.provenance.source_form_id
                            else _strip_dataset_prefix_str(form.form_id, dataset_id)
                        )
                        temp_fid = _strip_dataset_prefix_str(form.form_id, dataset_id) or raw_fid
                        if temp_fid in seen_temp_fids:
                            temp_fid = f"{temp_fid}_{idx_lex}_{idx_f}"
                        seen_temp_fids.add(temp_fid)
                        raw_form_id_by_temp_fid[temp_fid] = raw_fid
                        all_raw_form_ids.add(temp_fid)
                        all_raw_form_ids.add(raw_fid)
                        all_raw_form_ids.add(form.form_id)
                        all_raw_form_ids.add(f"{prefix}{raw_fid}")
                        all_forms.append(
                            InputForm(
                                form_id=temp_fid,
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
                        vid = _strip_dataset_prefix_str(p.variety_id, dataset_id) or p.variety_id
                        cid = _resolve_clean_cid(p.concept_id)
                        cit = (
                            _strip_dataset_prefix_str(p.citation_form_id, dataset_id)
                            if p.citation_form_id is not None
                            else None
                        )
                        all_paradigms.append(
                            LexemeParadigm(
                                variety_id=vid,
                                concept_id=cid,
                                citation_form_id=cit,
                                cells=tuple(
                                    ParadigmCellForm(
                                        cell_form_id=_strip_dataset_prefix_str(
                                            c.cell_form_id, dataset_id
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
            kind = "directory" if dataset_path.is_dir() else "csv_table"
            errors.append(
                f"Unsupported dataset format at {dataset_path.name}; expected SynthPhylo solver_input/, CLDF metadata, or WordlistInput JSON."
            )
            return _error_bundle()
    except Exception as exc:
        errors.append(f"Dataset validation failed: {exc}")
        return _error_bundle()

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

    # Resolve selected_taxa & default proto-language auto-exclusion (non-SynthPhylo only!)
    valid_taxa_set = {t.taxon_id for t in taxa_list}
    auto_excluded_proto_taxa: list[str] = []
    effective_selected_taxa: list[str] | None = None
    if selected_taxa:
        effective_selected_taxa = _normalize_selected_taxa(
            selected_taxa,
            dataset_id=dataset_id,
            valid_taxa=valid_taxa_set,
            raw_lang_to_clean=raw_lang_to_clean,
        )
    elif exclude_proto_taxa and not is_synthphylo:
        proto_taxa = [
            t.taxon_id
            for t in taxa_list
            if taxon_meta.get(t.taxon_id) is not None
            and taxon_meta[t.taxon_id].looks_like_proto
        ]
        non_proto_taxa = [
            t.taxon_id
            for t in taxa_list
            if not (
                taxon_meta.get(t.taxon_id) is not None
                and taxon_meta[t.taxon_id].looks_like_proto
            )
        ]
        if proto_taxa and len(non_proto_taxa) >= 2:
            auto_excluded_proto_taxa = list(proto_taxa)
            effective_selected_taxa = non_proto_taxa

    # Build concept alias lookup (raw numeric ID, Parameter_ID, clean gloss -> clean gloss)
    concept_alias_map: dict[str, str] = {}
    for pid, clean_cid in param_to_clean_concept.items():
        concept_alias_map[pid] = clean_cid
        concept_alias_map[f"{dataset_id}:{pid}"] = clean_cid
    for raw_cid, clean_cid in raw_to_clean_concept.items():
        concept_alias_map[raw_cid] = clean_cid
        concept_alias_map[f"{dataset_id}:{raw_cid}"] = clean_cid
        concept_alias_map[clean_cid] = clean_cid

    effective_selected_concepts: list[str] | None = (
        _normalize_selected_concepts(
            selected_concepts,
            dataset_id=dataset_id,
            concept_alias_map=concept_alias_map,
        )
        if selected_concepts
        else None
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
        selected_taxa=effective_selected_taxa,
        selected_concepts=effective_selected_concepts,
        top_k_concepts=top_k_concepts,
        taxon_meta=taxon_meta,
        concept_gloss_map=clean_to_gloss,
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
            taxon_remap=(raw_lang_to_clean if kind == "cldf" and not is_synthphylo else None),
            concept_remap=(concept_alias_map if kind == "cldf" and not is_synthphylo else None),
            dataset_prefix=(f"{dataset_id}:" if kind == "cldf" and not is_synthphylo else None),
        )
        warnings.extend(p_warnings)
        if p_errors:
            errors.extend(p_errors)
            return _error_bundle(
                varieties_out=varieties,
                top_shared_out=top_shared,
                total_taxa_out=total_taxa,
                total_concepts_out=total_concepts,
                needs_sub_out=needs_subsetting,
                auto_excluded_out=auto_excluded_proto_taxa,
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
            return _error_bundle(
                varieties_out=varieties,
                top_shared_out=top_shared,
                total_taxa_out=total_taxa,
                total_concepts_out=total_concepts,
                needs_sub_out=needs_subsetting,
                auto_excluded_out=auto_excluded_proto_taxa,
            )

    # Canonicalize form_ids & build cldf_id_map ONLY for non-SynthPhylo CLDF datasets!
    cldf_id_map: dict[str, Any] | None = None
    if kind == "cldf" and not is_synthphylo:
        (
            filtered_forms,
            filtered_paradigms,
            resolved_priors,
            cldf_id_map,
        ) = _canonicalize_cldf_outputs(
            dataset_id=dataset_id,
            filtered_taxa=filtered_taxa,
            chosen_concepts=chosen_concepts,
            filtered_forms=filtered_forms,
            filtered_paradigms=filtered_paradigms,
            resolved_priors=resolved_priors,
            raw_form_id_by_temp_fid=raw_form_id_by_temp_fid,
            all_raw_form_ids=all_raw_form_ids,
            clean_lang_to_raw=clean_lang_to_raw,
            clean_to_raw_concept=clean_to_raw_concept,
            concept_alias_map=concept_alias_map,
        )

    # Drop leaf_phoneme_classes when subsetting taxa/concepts so unused phonemes don't fail validation.
    effective_classes = (
        leaf_phoneme_classes
        if (
            selected_taxa is None
            and not auto_excluded_proto_taxa
            and selected_concepts is None
            and top_k_concepts is None
            and not needs_subsetting
        )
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
        return _error_bundle(
            varieties_out=varieties,
            top_shared_out=top_shared,
            total_taxa_out=total_taxa,
            total_concepts_out=total_concepts,
            needs_sub_out=needs_subsetting,
            auto_excluded_out=auto_excluded_proto_taxa,
        )

    return _LoadedWordlistBundle(
        wordlist=validated_wl,
        kind=kind,
        is_synthphylo=is_synthphylo,
        zero_leakage_ok=zero_leakage_ok,
        has_paradigms_available=has_paradigms_avail,
        varieties=varieties,
        top_shared_concepts=top_shared,
        total_taxa=total_taxa,
        total_concepts=total_concepts,
        needs_subsetting=needs_subsetting,
        warnings=warnings,
        errors=errors,
        auto_excluded_proto_taxa=auto_excluded_proto_taxa,
        cldf_id_map=cldf_id_map,
    )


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
    """Load, optionally subset, attach paradigms, and validate a dataset via real harness loaders."""
    bundle = _load_wordlist_bundle(
        dataset_path,
        include_paradigms=include_paradigms,
        paradigms_path=paradigms_path,
        selected_taxa=selected_taxa,
        selected_concepts=selected_concepts,
        top_k_concepts=top_k_concepts,
        partial_priors=partial_priors,
    )
    return (
        bundle.wordlist,
        bundle.kind,
        bundle.is_synthphylo,
        bundle.zero_leakage_ok,
        bundle.has_paradigms_available,
        bundle.varieties,
        bundle.top_shared_concepts,
        bundle.total_taxa,
        bundle.total_concepts,
        bundle.needs_subsetting,
        bundle.warnings,
        bundle.errors,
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
                auto_excluded_proto_taxa=[],
                top_shared_concepts=list(header.top_shared_concepts),
                warnings=[],
                errors=[],
            )

    bundle = _load_wordlist_bundle(
        resolved_dataset,
        include_paradigms=req.include_paradigms,
        paradigms_path=resolved_paradigms,
        selected_taxa=req.selected_taxa,
        selected_concepts=req.selected_concepts,
        top_k_concepts=req.top_k_concepts,
    )

    if bundle.wordlist is None:
        return DatasetInspectResponse(
            valid=False,
            dataset_id=resolved_dataset.stem or resolved_dataset.name,
            dataset_path=str(resolved_dataset),
            kind=bundle.kind,
            has_paradigms_available=bundle.has_paradigms_available,
            include_paradigms=req.include_paradigms,
            is_synthphylo_blind_bundle=bundle.is_synthphylo,
            zero_leakage_verified=False,
            needs_concept_subsetting=bundle.needs_subsetting,
            total_available_taxa=bundle.total_taxa,
            total_available_concepts=bundle.total_concepts,
            varieties=bundle.varieties,
            auto_excluded_proto_taxa=bundle.auto_excluded_proto_taxa,
            top_shared_concepts=bundle.top_shared_concepts,
            warnings=bundle.warnings,
            errors=bundle.errors,
        )

    wl = bundle.wordlist
    preview_taxa, preview_rows = _build_preview(wl)
    taxon_count = len(wl.taxa)
    if taxon_count > 60:
        bundle.warnings.append(
            f"Large dataset ({taxon_count} taxa): consider subsetting to 16–40 varieties for faster hierarchical runs."
        )

    return DatasetInspectResponse(
        valid=True,
        dataset_id=wl.dataset_id,
        dataset_path=str(resolved_dataset),
        kind=bundle.kind,
        taxon_count=taxon_count,
        concept_count=len(wl.concept_ids),
        form_count=len(wl.forms),
        paradigm_count=len(wl.paradigms),
        has_paradigms_available=bundle.has_paradigms_available or bool(wl.paradigms),
        include_paradigms=wl.include_paradigms,
        is_synthphylo_blind_bundle=bundle.is_synthphylo,
        # Strictly True ONLY for SynthPhylo solver_input/ bundles!
        zero_leakage_verified=bool(bundle.is_synthphylo and bundle.zero_leakage_ok),
        hierarchical_recommended=taxon_count > req.hierarchical_threshold,
        large_taxa_warning=taxon_count > 60,
        needs_concept_subsetting=bundle.needs_subsetting,
        total_available_taxa=bundle.total_taxa,
        total_available_concepts=bundle.total_concepts,
        varieties=bundle.varieties,
        auto_excluded_proto_taxa=bundle.auto_excluded_proto_taxa,
        top_shared_concepts=bundle.top_shared_concepts,
        preview_taxa=preview_taxa,
        preview_rows=preview_rows,
        warnings=bundle.warnings,
        errors=bundle.errors,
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
    custom_taxon_meta = {
        t.taxon_id: _TaxonMeta(
            name=t.taxon_id,
            glottocode=None,
            is_historical=False,
            looks_like_proto=detect_looks_like_proto(taxon_id=t.taxon_id, name=t.taxon_id),
        )
        for t in taxa_specs
    }
    (
        filtered_taxa,
        chosen_concepts,
        filtered_forms,
        _,
        varieties,
        top_shared,
        needs_subsetting,
    ) = _compute_stats_and_subset(
        taxa_specs,
        forms,
        (),
        taxon_meta=custom_taxon_meta,
    )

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
    """Return ``dataset_path`` directly if unmodified, or write a validated run-local ``WordlistInput``.

    For non-SynthPhylo CLDF datasets, always materializes a clean ``input_wordlist.json``
    (stripped ``<dataset>:`` prefixes, readable uppercase concept glosses, canonical
    ``F_<taxon>_<concept>_<k:02d>`` form IDs, and default proto-language exclusion when
    ``selected_taxa`` is omitted) alongside ``cldf_id_map.json`` for full traceability.
    SynthPhylo blind ``solver_input/`` bundles remain 100% untouched.
    """
    cleaned_prior = (
        initial_prior_text.strip()
        if isinstance(initial_prior_text, str) and initial_prior_text.strip()
        else None
    )
    bundle = _load_wordlist_bundle(
        dataset_path,
        include_paradigms=include_paradigms,
        paradigms_path=paradigms_path,
        selected_taxa=selected_taxa,
        selected_concepts=selected_concepts,
        partial_priors=partial_priors,
    )
    if bundle.errors or bundle.wordlist is None:
        raise ValueError("; ".join(bundle.errors) or "Failed to materialize dataset input")

    wl = bundle.wordlist
    is_non_synthphylo_cldf = bundle.kind == "cldf" and not bundle.is_synthphylo
    needs_materialization = bool(
        is_non_synthphylo_cldf
        or bundle.needs_subsetting
        or bool(bundle.auto_excluded_proto_taxa)
        or paradigms_path is not None
        or selected_taxa
        or selected_concepts
        or partial_priors is not None
        or cleaned_prior is not None
    )
    if not needs_materialization:
        return dataset_path

    if cleaned_prior is not None:
        wl = wl.model_copy(
            update={
                "prompt_priors": InitialPromptPriors(
                    free_text=cleaned_prior,
                    source_label="web_ui",
                )
            }
        )

    run_dir.mkdir(parents=True, exist_ok=True)
    out_path = run_dir / "input_wordlist.json"
    out_path.write_text(wl.model_dump_json(indent=2) + "\n", encoding="utf-8")

    if is_non_synthphylo_cldf and bundle.cldf_id_map is not None:
        id_map_path = run_dir / "cldf_id_map.json"
        id_map_path.write_text(
            json.dumps(bundle.cldf_id_map, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    return out_path


LoadedWordlistBundle = _LoadedWordlistBundle


def load_wordlist_bundle(
    dataset_path: Path,
    *,
    include_paradigms: bool = False,
    paradigms_path: Path | None = None,
    selected_taxa: Sequence[str] | None = None,
    selected_concepts: Sequence[str] | None = None,
    top_k_concepts: int | None = None,
    partial_priors: Mapping[str, Any] | None = None,
    exclude_proto_taxa: bool = True,
) -> LoadedWordlistBundle:
    """Load, optionally proto-filter/subset, canonicalize (non-SynthPhylo CLDF), and validate a dataset."""
    return _load_wordlist_bundle(
        dataset_path,
        include_paradigms=include_paradigms,
        paradigms_path=paradigms_path,
        selected_taxa=selected_taxa,
        selected_concepts=selected_concepts,
        top_k_concepts=top_k_concepts,
        partial_priors=partial_priors,
        exclude_proto_taxa=exclude_proto_taxa,
    )


__all__ = [
    "FORBIDDEN_PARADIGM_COLUMNS",
    "LoadedWordlistBundle",
    "PathNotAllowedError",
    "REQUIRED_PARADIGM_COLUMNS",
    "convert_custom_dataset_preview",
    "detect_looks_like_proto",
    "inspect_dataset",
    "list_local_datasets",
    "load_and_validate_paradigms_csv",
    "load_wordlist_bundle",
    "load_wordlist_with_options",
    "materialize_run_input_wordlist",
    "resolve_allowed_path",
    "stage_uploaded_files",
    "tokenize_ipa_form",
]
