"""Native SynthPhylo v1 bundle ingestion into workbench-native schemas.

Reads on-disk SynthPhylo bundle files directly via ``pycldf`` and ``pydantic``
without any runtime dependency on ``conlang_cognate_generation``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Literal
import unicodedata

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pycldf import Dataset

from cognate_reconstruction.ingestion.cldf import (
    CLDFIngestionError,
    CLDFLoadResult,
    _as_bool,
    _safe_str,
    _table_has_column,
    load_cldf_dataset,
)
from cognate_reconstruction.ingestion.service import ingest_payload
from cognate_reconstruction.ingestion.tree_normalization import normalize_tree, to_newick
from cognate_reconstruction.schemas.common import (
    MORPHOLOGICAL_BOUNDARY_TOKENS,
    NonEmptyStr,
    WorkbenchModel,
)
from cognate_reconstruction.schemas.historical import (
    GoldEvidenceKind,
    HistoricalFormBinding,
    HistoricalFormRole,
    TargetValidity,
)
from cognate_reconstruction.schemas.ingestion import IngestedDataset, WorkbenchPayload
from cognate_reconstruction.schemas.lexicon import (
    CognateMembership,
    CognateMembershipInterpretation,
    CognateMembershipProvenance,
    CognateMembershipScope,
    FormProvenance,
    LanguageLexicon,
    LexicalForm,
)
from cognate_reconstruction.schemas.phoneme_classes import (
    PhonemeClassFileSpec,
    load_phoneme_classes_file,
)
from cognate_reconstruction.tree import TreeNode, assign_node_ids, parse_newick

SYNTHPHYLO_MANIFEST_SCHEMA_VERSION = "synthphylo-manifest-v1"
SYNTHPHYLO_TRUTH_SCHEMA_VERSION = "synthphylo-truth-v1"
SYNTHPHYLO_ORACLE_SCHEMA_VERSION = "identifiability-oracle-v1"

DEFAULT_SYNTHPHYLO_REGIME = "blind_observed__subtree_only"
DEFAULT_SYNTHPHYLO_VIEW = "raw_tokens"
DEFAULT_K_MAX_ALTERNATIVES = 4

_CLDF_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")


class _SynthPhyloSidecarModel(BaseModel):
    """Immutable sidecar reader tolerating additive future SynthPhylo fields."""

    model_config = ConfigDict(
        frozen=True,
        extra="ignore",
        validate_default=True,
    )


class SynthPhyloManifest(_SynthPhyloSidecarModel):
    """Validated reader for SynthPhylo ``generation_manifest.json`` (v1)."""

    schema_version: Literal["synthphylo-manifest-v1"]
    generator_name: NonEmptyStr = "conlang-cognate-generation"
    generator_version: NonEmptyStr
    git_sha: str | None = None
    family_id: NonEmptyStr
    dataset_id: NonEmptyStr
    created_utc: NonEmptyStr
    seed: int = Field(ge=0)
    preset: NonEmptyStr
    code_license: NonEmptyStr | None = None
    priors_license: NonEmptyStr | None = None
    prior_table_sha256: dict[str, str] = Field(default_factory=dict)
    held_out_datasets: tuple[NonEmptyStr, ...] = ()
    cldf_files: tuple[NonEmptyStr, ...] = Field(min_length=1)
    has_paradigms_table: bool = False
    has_phoneme_classes: bool = False
    has_workbench_payload: bool = False
    truth_dir: NonEmptyStr | None = "truth"
    oracle_file: NonEmptyStr | None = "identifiability_oracle.json"
    num_leaves: int = Field(ge=2)
    num_concepts: int = Field(ge=1)
    num_forms: int = Field(ge=1)
    blind_mode: bool = True
    config_snapshot: dict[str, Any] | None = None
    dataset_sha256: NonEmptyStr | None = None
    bundle_sha256: NonEmptyStr | None = None

    @model_validator(mode="after")
    def _validate_family_dataset_match(self) -> SynthPhyloManifest:
        if self.dataset_id != self.family_id:
            raise ValueError(
                f"SynthPhyloManifest dataset_id ({self.dataset_id!r}) must equal "
                f"family_id ({self.family_id!r})"
            )
        return self


class SynthPhyloMorphemeSlice(_SynthPhyloSidecarModel):
    """1-based inclusive morpheme slice covering non-boundary proto tokens."""

    morph_id: NonEmptyStr
    etymon_id: NonEmptyStr
    role: NonEmptyStr = "root"
    start_index: int = Field(ge=1)
    end_index: int = Field(ge=1)
    tokens: tuple[NonEmptyStr, ...] = Field(min_length=1)

    @field_validator("tokens", mode="after")
    @classmethod
    def _nfc_tokens(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(unicodedata.normalize("NFC", token) for token in value)

    @model_validator(mode="after")
    def _validate_span(self) -> SynthPhyloMorphemeSlice:
        if self.end_index < self.start_index:
            raise ValueError(
                f"morpheme slice end_index ({self.end_index}) < "
                f"start_index ({self.start_index})"
            )
        expected_len = self.end_index - self.start_index + 1
        if len(self.tokens) != expected_len:
            raise ValueError(
                f"morpheme slice tokens length ({len(self.tokens)}) != "
                f"span length ({expected_len})"
            )
        return self


class SynthPhyloViewValidity(_SynthPhyloSidecarModel):
    """Per-(regime, view) target validity classification and tie alternatives."""

    regime: NonEmptyStr
    view: NonEmptyStr
    validity: TargetValidity
    note: NonEmptyStr | None = None
    tie_alternatives: tuple[tuple[NonEmptyStr, ...], ...] = ()

    @field_validator("tie_alternatives", mode="after")
    @classmethod
    def _nfc_alternatives(
        cls,
        value: tuple[tuple[str, ...], ...],
    ) -> tuple[tuple[str, ...], ...]:
        return tuple(
            tuple(unicodedata.normalize("NFC", token) for token in alt)
            for alt in value
        )


class SynthPhyloProtoForm(_SynthPhyloSidecarModel):
    """Ground-truth proto-form at an internal tree node."""

    form_id: NonEmptyStr
    node_id: NonEmptyStr
    concept_id: NonEmptyStr
    cell_id: NonEmptyStr = "citation"
    tokens: tuple[NonEmptyStr, ...] = Field(min_length=1)
    morpheme_slices: tuple[SynthPhyloMorphemeSlice, ...] = Field(min_length=1)
    etymon_id: NonEmptyStr
    gold_evidence_kind: GoldEvidenceKind = GoldEvidenceKind.SYNTHETIC
    validity_by_view: tuple[SynthPhyloViewValidity, ...] = ()

    @field_validator("tokens", mode="after")
    @classmethod
    def _nfc_tokens(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(unicodedata.normalize("NFC", token) for token in value)

    @model_validator(mode="after")
    def _validate_slices_and_views(self) -> SynthPhyloProtoForm:
        n_tokens = len(self.tokens)
        covered: set[int] = set()
        seen_morph_ids: set[str] = set()
        prev_end = 0
        for sl in self.morpheme_slices:
            if sl.morph_id in seen_morph_ids:
                raise ValueError(
                    f"duplicate morph_id {sl.morph_id!r} in proto form {self.form_id!r}"
                )
            seen_morph_ids.add(sl.morph_id)
            if sl.start_index <= prev_end:
                raise ValueError(
                    f"morpheme_slices in proto form {self.form_id!r} must be "
                    "strictly ordered and disjoint"
                )
            if sl.end_index > n_tokens:
                raise ValueError(
                    f"morpheme slice {sl.start_index}:{sl.end_index} exceeds "
                    f"token length {n_tokens} in proto form {self.form_id!r}"
                )
            slice_tokens = self.tokens[sl.start_index - 1 : sl.end_index]
            if slice_tokens != sl.tokens:
                raise ValueError(
                    f"morpheme slice tokens {sl.tokens!r} do not match form "
                    f"tokens {slice_tokens!r} in proto form {self.form_id!r}"
                )
            for idx in range(sl.start_index, sl.end_index + 1):
                if self.tokens[idx - 1] in MORPHOLOGICAL_BOUNDARY_TOKENS:
                    raise ValueError(
                        f"morpheme slice cannot include boundary token "
                        f"{self.tokens[idx - 1]!r} at index {idx}"
                    )
                covered.add(idx)
            prev_end = sl.end_index

        expected_non_boundary = {
            idx
            for idx, tok in enumerate(self.tokens, start=1)
            if tok not in MORPHOLOGICAL_BOUNDARY_TOKENS
        }
        if covered != expected_non_boundary:
            missing = sorted(expected_non_boundary - covered)
            raise ValueError(
                f"morpheme_slices in proto form {self.form_id!r} must cover every "
                f"non-boundary token; uncovered 1-based indices: {missing}"
            )

        seen_views: set[tuple[str, str]] = set()
        for rec in self.validity_by_view:
            key = (rec.regime, rec.view)
            if key in seen_views:
                raise ValueError(
                    f"duplicate validity_by_view entry for regime={rec.regime!r}, "
                    f"view={rec.view!r} in proto form {self.form_id!r}"
                )
            seen_views.add(key)
        return self


class SynthPhyloProtoLexicons(_SynthPhyloSidecarModel):
    """Validated reader for ``truth/proto_lexicons.json`` (``synthphylo-truth-v1``)."""

    schema_version: Literal["synthphylo-truth-v1"]
    family_id: NonEmptyStr
    dataset_id: NonEmptyStr
    root_node_id: NonEmptyStr
    newick: NonEmptyStr
    proto_forms: tuple[SynthPhyloProtoForm, ...] = ()
    blind_cognateset_map: dict[str, str] = Field(default_factory=dict)
    blind_form_id_map: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_family_dataset_match(self) -> SynthPhyloProtoLexicons:
        if self.dataset_id != self.family_id:
            raise ValueError(
                f"SynthPhyloProtoLexicons dataset_id ({self.dataset_id!r}) must "
                f"equal family_id ({self.family_id!r})"
            )
        return self


class SynthPhyloOracleViewSummary(_SynthPhyloSidecarModel):
    """Aggregated oracle metrics for one ``(regime, view, subset)`` slice."""

    regime: NonEmptyStr
    view: NonEmptyStr
    subset: NonEmptyStr
    num_evaluated: int = Field(ge=0)
    level_0_etymon_identifiable_rate: float = Field(ge=0.0, le=1.0)
    level_i_exact_identifiable_rate: float = Field(ge=0.0, le=1.0)
    level_i_up_to_relabel_rate: float = Field(ge=0.0, le=1.0)
    level_i_consistent_tie_upper_bound: float = Field(ge=0.0, le=1.0)
    level_i_bayes_tie_expectation: float = Field(ge=0.0, le=1.0)
    level_ii_sankoff_exact_rate: float = Field(ge=0.0, le=1.0)
    level_ii_sankoff_mean_ned: float = Field(ge=0.0, le=1.0)
    level_ii_loo_ctmc_exact_rate: float = Field(ge=0.0, le=1.0)
    level_ii_loo_ctmc_mean_ned: float = Field(ge=0.0, le=1.0)
    level_ii_hoenigswald_mean: float | None = None
    level_ii_directional_naturalness_mean: float | None = None
    level_ii_bcubed_f1: float | None = None
    paradigm_gain_exact_rate: float | None = None
    failure_mode_counts: dict[str, int] = Field(default_factory=dict)
    binomial_tie_calibration_pvalue: float | None = None


class SynthPhyloOracleNodeConceptSummary(_SynthPhyloSidecarModel):
    """Per-(node, concept) Level 0/I/II identifiability ceiling summary."""

    node_id: NonEmptyStr
    raw_node_id: NonEmptyStr
    concept_id: NonEmptyStr
    raw_concept_id: NonEmptyStr
    regime: NonEmptyStr
    view: NonEmptyStr
    etymon_identifiable: bool
    num_competing_etymons: int = Field(ge=0)
    etymon_tie_probability: float = Field(ge=0.0, le=1.0)
    parallel_semantic_shift_homoplasy: bool = False
    fully_cognate_across_children: bool
    cognate_leaf_fraction: float = Field(ge=0.0, le=1.0)
    recommended_validity: TargetValidity | None = None
    exact_fiber_size: int | None = Field(default=None, ge=1)
    consistent_tie_upper_bound: float | None = Field(default=None, ge=0.0, le=1.0)
    bayes_tie_expectation: float | None = Field(default=None, ge=0.0, le=1.0)
    sankoff_parsimony_exact: bool | None = None
    sankoff_ned: float | None = Field(default=None, ge=0.0, le=1.0)
    loo_ctmc_posterior_exact: bool | None = None
    loo_ctmc_ned: float | None = Field(default=None, ge=0.0, le=1.0)
    loo_ctmc_posterior_of_truth: float | None = Field(default=None, ge=0.0, le=1.0)
    bcubed_f1: float | None = Field(default=None, ge=0.0, le=1.0)
    failure_modes: tuple[NonEmptyStr, ...] = ()
    validity_note: NonEmptyStr | None = None


class SynthPhyloOracleSummary(_SynthPhyloSidecarModel):
    """Structured reader for ``identifiability_oracle.json`` (``identifiability-oracle-v1``)."""

    schema_version: Literal["identifiability-oracle-v1"]
    family_id: NonEmptyStr
    dataset_id: NonEmptyStr
    regime: NonEmptyStr
    view: NonEmptyStr
    k_max_alternatives: int = Field(ge=1)
    level_i_scope_note: NonEmptyStr | None = None
    summaries: tuple[SynthPhyloOracleViewSummary, ...] = ()
    records: tuple[SynthPhyloOracleNodeConceptSummary, ...] = ()

    @model_validator(mode="after")
    def _validate_family_dataset_match(self) -> SynthPhyloOracleSummary:
        if self.dataset_id != self.family_id:
            raise ValueError(
                f"SynthPhyloOracleSummary dataset_id ({self.dataset_id!r}) must "
                f"equal family_id ({self.family_id!r})"
            )
        return self

    def record_for(
        self,
        node_id: str,
        concept_id: str,
    ) -> SynthPhyloOracleNodeConceptSummary | None:
        """Look up one ``(node_id, concept_id)`` ceiling using scoped or raw IDs."""
        for record in self.records:
            node_matches = node_id in (record.node_id, record.raw_node_id)
            concept_matches = concept_id in (record.concept_id, record.raw_concept_id)
            if node_matches and concept_matches:
                return record
        return None

    def summary_for(
        self,
        *,
        regime: str | None = None,
        view: str | None = None,
        subset: str = "all_concepts",
    ) -> SynthPhyloOracleViewSummary | None:
        """Return the aggregated oracle summary matching ``(regime, view, subset)``."""
        target_regime = regime or self.regime
        target_view = view or self.view
        for summary in self.summaries:
            if (
                summary.regime == target_regime
                and summary.view == target_view
                and summary.subset == subset
            ):
                return summary
        return None


class SynthPhyloLoadResult(WorkbenchModel):
    """Complete ingested SynthPhylo bundle plus validated sidecars."""

    bundle_root: NonEmptyStr
    family_id: NonEmptyStr
    cldf_dataset: CLDFLoadResult
    payload: WorkbenchPayload
    ingested: IngestedDataset
    manifest: SynthPhyloManifest | None = None
    phoneme_classes: PhonemeClassFileSpec | None = None
    phoneme_classes_path: NonEmptyStr | None = None
    oracle_summary: SynthPhyloOracleSummary | None = None
    flagged_loan_form_ids: tuple[NonEmptyStr, ...] = ()
    excluded_loan_form_ids: tuple[NonEmptyStr, ...] = ()
    validated_target_form_count: int = Field(default=0, ge=0)
    underdetermined_target_form_count: int = Field(default=0, ge=0)
    provisional_proxy_target_form_count: int = Field(default=0, ge=0)


def compute_cldf_directory_sha256(cldf_dir: str | Path) -> str:
    """Compute SynthPhylo's deterministic SHA-256 digest over regular files in ``cldf_dir``."""
    root = Path(cldf_dir).expanduser().resolve()
    if not root.is_dir():
        raise CLDFIngestionError(f"CLDF directory does not exist: {root}")
    entries: list[str] = []
    for path in sorted((p for p in root.iterdir() if p.is_file()), key=lambda p: p.name):
        file_digest = hashlib.sha256(path.read_bytes()).hexdigest()
        entries.append(f"{path.name}:{file_digest}")
    if not entries:
        raise CLDFIngestionError(f"CLDF directory contains no files: {root}")
    payload = ("\n".join(entries) + "\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _sanitize_cldf_id(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", raw).strip("_")
    if not cleaned or not _CLDF_ID_RE.fullmatch(cleaned):
        raise CLDFIngestionError(f"Cannot form valid CLDF ID from {raw!r}")
    return cleaned


def _resolve_bundle_paths(bundle_path: str | Path) -> tuple[Path, Path, Path, Path]:
    """Resolve ``(bundle_root, cldf_dir, cldf_metadata_path, manifest_path)``."""
    requested = Path(bundle_path).expanduser().resolve()
    if not requested.exists():
        raise CLDFIngestionError(f"SynthPhylo bundle path does not exist: {requested}")

    if requested.is_file():
        if requested.name == "generation_manifest.json":
            bundle_root = requested.parent
            cldf_dir = bundle_root / "cldf"
            candidates = (
                sorted(cldf_dir.glob("*-metadata.json"))
                if cldf_dir.is_dir()
                else sorted(bundle_root.glob("*-metadata.json"))
            )
            if not candidates:
                raise CLDFIngestionError(
                    f"No CLDF metadata JSON found for manifest {requested}"
                )
            cldf_metadata_path = candidates[0]
            cldf_dir = cldf_metadata_path.parent
            return bundle_root, cldf_dir, cldf_metadata_path, requested

        if requested.name.endswith("-metadata.json"):
            cldf_metadata_path = requested
            cldf_dir = requested.parent
            bundle_root = (
                cldf_dir.parent if cldf_dir.name == "cldf" else cldf_dir
            )
            manifest_path = bundle_root / "generation_manifest.json"
            return bundle_root, cldf_dir, cldf_metadata_path, manifest_path

        raise CLDFIngestionError(
            f"Unsupported SynthPhylo bundle file {requested}; pass a bundle "
            "directory, generation_manifest.json, or cldf/*-metadata.json"
        )

    bundle_root = requested
    cldf_dir = bundle_root / "cldf"
    candidates = (
        sorted(cldf_dir.glob("*-metadata.json"))
        if cldf_dir.is_dir()
        else sorted(bundle_root.glob("*-metadata.json"))
    )
    if not candidates:
        raise CLDFIngestionError(
            f"{bundle_root} contains no CLDF metadata JSON under cldf/ or the root"
        )
    cldf_metadata_path = candidates[0]
    cldf_dir = cldf_metadata_path.parent
    manifest_path = bundle_root / "generation_manifest.json"
    return bundle_root, cldf_dir, cldf_metadata_path, manifest_path


def _scope_tree_labels(root: TreeNode, family_id: str) -> TreeNode:
    """Deterministically prefix every unprefixed leaf and internal label with ``f'{family_id}:'``."""
    prefix = f"{family_id}:"

    def _visit(node: TreeNode) -> TreeNode:
        label = node.label
        if label is not None and label.strip() and not label.startswith(prefix):
            label = f"{prefix}{label}"
        children = [_visit(child) for child in node.children]
        scoped = TreeNode(
            label=label,
            branch_length=node.branch_length,
            children=children,
        )
        for child in children:
            child.parent = scoped
        return scoped

    return _visit(root)


def _read_trees_csv_newick(
    cldf_dataset: Dataset,
    *,
    target_id: str = "T01",
    allow_fallback: bool = True,
) -> str | None:
    """Read a Newick tree row from ``cldf/trees.csv`` (matching ``target_id`` or first non-empty row)."""
    table = None
    for candidate in ("trees.csv", "TreeTable"):
        try:
            table = cldf_dataset[candidate]
            break
        except KeyError:
            continue
    if table is None:
        return None
    fallback_newick: str | None = None
    for row in table:
        raw_newick = _safe_str(row.get("Newick")).strip()
        if not raw_newick:
            continue
        row_id = _safe_str(row.get("ID")).strip()
        if row_id == target_id:
            return raw_newick
        if allow_fallback and fallback_newick is None:
            fallback_newick = raw_newick
    return fallback_newick if allow_fallback else None


def _resolve_provided_newick(
    *,
    bundle_root: Path,
    family_id: str,
    pycldf_dataset: Dataset,
    is_blind: bool = True,
) -> str:
    """Resolve and dataset-scope the bundle's Newick tree.

    In non-blind mode, prefers ``cldf/trees.csv`` row ``T02`` (effective
    clock-scaled branch lengths) before falling back to
    ``tree_dataset_scoped.nwk``, ``tree.nwk``, or ``cldf/trees.csv`` ``T01``.
    """
    if not is_blind:
        t02_newick = _read_trees_csv_newick(
            pycldf_dataset,
            target_id="T02",
            allow_fallback=False,
        )
        if t02_newick is not None:
            try:
                parsed_t02 = parse_newick(t02_newick)
            except Exception as error:
                raise CLDFIngestionError(
                    f"invalid Newick in cldf/trees.csv (T02): {error}"
                ) from error
            scoped_t02 = _scope_tree_labels(parsed_t02, family_id)
            return to_newick(scoped_t02)

    scoped_path = bundle_root / "tree_dataset_scoped.nwk"
    if scoped_path.is_file():
        text = scoped_path.read_text(encoding="utf-8").strip()
        if text:
            try:
                parse_newick(text)
            except Exception as error:
                raise CLDFIngestionError(
                    f"invalid Newick in {scoped_path}: {error}"
                ) from error
            return text

    raw_newick: str | None = None
    source_desc = ""
    bare_path = bundle_root / "tree.nwk"
    if bare_path.is_file():
        candidate = bare_path.read_text(encoding="utf-8").strip()
        if candidate:
            raw_newick = candidate
            source_desc = str(bare_path)

    if raw_newick is None:
        raw_newick = _read_trees_csv_newick(
            pycldf_dataset,
            target_id="T01",
            allow_fallback=True,
        )
        source_desc = "cldf/trees.csv"

    if raw_newick is None:
        raise CLDFIngestionError(
            f"No Newick tree found for SynthPhylo bundle {bundle_root} "
            "(checked tree_dataset_scoped.nwk, tree.nwk, and cldf/trees.csv)"
        )

    try:
        parsed = parse_newick(raw_newick)
    except Exception as error:
        raise CLDFIngestionError(
            f"invalid Newick in {source_desc}: {error}"
        ) from error
    scoped = _scope_tree_labels(parsed, family_id)
    return to_newick(scoped)


def _read_flagged_loan_form_ids(
    pycldf_dataset: Dataset,
    *,
    family_id: str,
    loaded_form_ids: set[str],
) -> tuple[str, ...]:
    """Read ``FormTable.Loan`` booleans from CLDF and return scoped form IDs."""
    if not _table_has_column(pycldf_dataset, "FormTable", "Loan"):
        return ()
    flagged: list[str] = []
    for row in pycldf_dataset["FormTable"]:
        raw_form_id = _safe_str(row.get("ID")).strip()
        if not raw_form_id:
            continue
        if _as_bool(row.get("Loan")):
            scoped_id = f"{family_id}:{raw_form_id}"
            if scoped_id in loaded_form_ids:
                flagged.append(scoped_id)
    return tuple(dict.fromkeys(flagged))


def _parse_oracle_summary(
    oracle_path: Path,
    *,
    expected_family_id: str,
    regime: str,
    view: str,
) -> SynthPhyloOracleSummary:
    """Parse ``identifiability_oracle.json`` into a structured ``SynthPhyloOracleSummary``."""
    try:
        raw = json.loads(oracle_path.read_text(encoding="utf-8"))
    except Exception as error:
        raise CLDFIngestionError(
            f"could not read SynthPhylo oracle JSON {oracle_path}: {error}"
        ) from error
    if not isinstance(raw, dict):
        raise CLDFIngestionError(
            f"SynthPhylo oracle JSON {oracle_path} must be a JSON object"
        )
    schema_version = raw.get("schema_version")
    if schema_version != SYNTHPHYLO_ORACLE_SCHEMA_VERSION:
        raise CLDFIngestionError(
            f"unsupported SynthPhylo oracle schema_version {schema_version!r} in "
            f"{oracle_path}; expected {SYNTHPHYLO_ORACLE_SCHEMA_VERSION!r}"
        )
    oracle_family_id = raw.get("family_id")
    if oracle_family_id != expected_family_id:
        raise CLDFIngestionError(
            f"oracle family_id ({oracle_family_id!r}) does not match bundle "
            f"family_id ({expected_family_id!r})"
        )

    projected_records: list[SynthPhyloOracleNodeConceptSummary] = []
    for entry in raw.get("records", ()):
        if not isinstance(entry, dict):
            raise CLDFIngestionError(
                f"malformed oracle record in {oracle_path}: expected object"
            )
        raw_node_id = str(entry["node_id"])
        raw_concept_id = str(entry["concept_id"])
        level_0 = entry.get("level_0") or {}
        l1_match = next(
            (
                item
                for item in entry.get("level_i_by_view", ())
                if isinstance(item, dict)
                and item.get("regime") == regime
                and item.get("view") == view
            ),
            None,
        )
        l2_match = next(
            (
                item
                for item in entry.get("level_ii_by_view", ())
                if isinstance(item, dict)
                and item.get("regime") == regime
                and item.get("view") == view
            ),
            None,
        )
        try:
            projected_records.append(
                SynthPhyloOracleNodeConceptSummary(
                    node_id=f"{expected_family_id}:{raw_node_id}",
                    raw_node_id=raw_node_id,
                    concept_id=f"{expected_family_id}:{raw_concept_id}",
                    raw_concept_id=raw_concept_id,
                    regime=regime,
                    view=view,
                    etymon_identifiable=bool(level_0["etymon_identifiable"]),
                    num_competing_etymons=int(level_0["num_competing_etymons"]),
                    etymon_tie_probability=float(level_0["etymon_tie_probability"]),
                    parallel_semantic_shift_homoplasy=bool(
                        level_0.get("parallel_semantic_shift_homoplasy", False)
                    ),
                    fully_cognate_across_children=bool(
                        level_0["fully_cognate_across_children"]
                    ),
                    cognate_leaf_fraction=float(level_0["cognate_leaf_fraction"]),
                    recommended_validity=(
                        TargetValidity(l1_match["recommended_validity"])
                        if l1_match is not None
                        and l1_match.get("recommended_validity") is not None
                        else None
                    ),
                    exact_fiber_size=(
                        int(l1_match["exact_fiber_size"])
                        if l1_match is not None
                        and l1_match.get("exact_fiber_size") is not None
                        else None
                    ),
                    consistent_tie_upper_bound=(
                        float(l1_match["consistent_tie_upper_bound"])
                        if l1_match is not None
                        and l1_match.get("consistent_tie_upper_bound") is not None
                        else None
                    ),
                    bayes_tie_expectation=(
                        float(l1_match["bayes_tie_expectation"])
                        if l1_match is not None
                        and l1_match.get("bayes_tie_expectation") is not None
                        else None
                    ),
                    sankoff_parsimony_exact=(
                        bool(l2_match["sankoff_exact_match"])
                        if l2_match is not None
                        and l2_match.get("sankoff_exact_match") is not None
                        else None
                    ),
                    sankoff_ned=(
                        float(l2_match["sankoff_ned"])
                        if l2_match is not None
                        and l2_match.get("sankoff_ned") is not None
                        else None
                    ),
                    loo_ctmc_posterior_exact=(
                        bool(l2_match["loo_ctmc_exact_match"])
                        if l2_match is not None
                        and l2_match.get("loo_ctmc_exact_match") is not None
                        else None
                    ),
                    loo_ctmc_ned=(
                        float(l2_match["loo_ctmc_ned"])
                        if l2_match is not None
                        and l2_match.get("loo_ctmc_ned") is not None
                        else None
                    ),
                    loo_ctmc_posterior_of_truth=(
                        float(l2_match["loo_ctmc_posterior_of_truth"])
                        if l2_match is not None
                        and l2_match.get("loo_ctmc_posterior_of_truth") is not None
                        else None
                    ),
                    bcubed_f1=(
                        float(l2_match["bcubed_f1"])
                        if l2_match is not None
                        and l2_match.get("bcubed_f1") is not None
                        else None
                    ),
                    failure_modes=tuple(
                        str(mode)
                        for mode in (l1_match.get("dominant_failure_modes", ()) if l1_match else ())
                    ),
                    validity_note=(
                        l1_match.get("validity_note") if l1_match is not None else None
                    ),
                )
            )
        except Exception as error:
            raise CLDFIngestionError(
                f"invalid oracle record for ({raw_node_id!r}, {raw_concept_id!r}) "
                f"in {oracle_path}: {error}"
            ) from error

    try:
        summaries = tuple(
            SynthPhyloOracleViewSummary.model_validate(item)
            for item in raw.get("summaries", ())
        )
        return SynthPhyloOracleSummary(
            schema_version=raw["schema_version"],
            family_id=raw["family_id"],
            dataset_id=raw["dataset_id"],
            regime=regime,
            view=view,
            k_max_alternatives=int(
                raw.get("k_max_alternatives", DEFAULT_K_MAX_ALTERNATIVES)
            ),
            level_i_scope_note=raw.get("level_i_scope_note"),
            summaries=summaries,
            records=tuple(projected_records),
        )
    except Exception as error:
        raise CLDFIngestionError(
            f"invalid SynthPhylo oracle file {oracle_path}: {error}"
        ) from error


def _non_boundary_runs(tokens: Sequence[str]) -> list[list[int]]:
    runs: list[list[int]] = []
    current: list[int] = []
    for idx, tok in enumerate(tokens):
        if tok in MORPHOLOGICAL_BOUNDARY_TOKENS:
            if current:
                runs.append(current)
                current = []
        else:
            current.append(idx)
    if current:
        runs.append(current)
    return runs


def _partition_indices_proportionally(
    all_non_boundary: Sequence[int],
    weights: Sequence[int],
) -> list[list[int]]:
    """Deterministically partition non-boundary indices across slices (Hamilton method)."""
    n_slices = len(weights)
    total_tokens = len(all_non_boundary)
    if n_slices == 0 or total_tokens < n_slices:
        raise CLDFIngestionError(
            f"cannot partition {total_tokens} non-boundary tokens across {n_slices} slices"
        )
    if n_slices == 1:
        return [list(all_non_boundary)]
    total_weight = sum(max(1, int(w)) for w in weights)
    remaining = total_tokens - n_slices
    exact = [remaining * max(1, int(w)) / total_weight for w in weights]
    floors = [int(math.floor(x)) for x in exact]
    leftover = remaining - sum(floors)
    order = sorted(range(n_slices), key=lambda i: (-(exact[i] - floors[i]), i))
    bonus = set(order[:leftover])
    counts = [1 + floors[i] + (1 if i in bonus else 0) for i in range(n_slices)]
    chunks: list[list[int]] = []
    cursor = 0
    for count in counts:
        chunks.append(list(all_non_boundary[cursor : cursor + count]))
        cursor += count
    return chunks


def _indices_to_contiguous_1based_slices(segment_indices: Sequence[int]) -> tuple[str, ...]:
    if not segment_indices:
        raise CLDFIngestionError("segment_indices must be non-empty")
    sorted_indices = sorted(segment_indices)
    runs: list[str] = []
    run_start = sorted_indices[0]
    run_prev = sorted_indices[0]
    for idx in sorted_indices[1:]:
        if idx == run_prev + 1:
            run_prev = idx
        else:
            runs.append(f"{run_start + 1}:{run_prev + 1}")
            run_start = idx
            run_prev = idx
    runs.append(f"{run_start + 1}:{run_prev + 1}")
    return tuple(runs)


def _invert_blind_cognateset_map(
    blind_cognateset_map: Mapping[str, str],
) -> dict[str, str] | None:
    """Invert ``truth/proto_lexicons.json`` ``blind_id -> raw_id`` into ``sanitized_raw_id -> blind_id``."""
    if not blind_cognateset_map:
        return None
    raw_to_blind: dict[str, str] = {}
    for blind_id, raw_id in blind_cognateset_map.items():
        sanitized_raw = _sanitize_cldf_id(raw_id)
        existing = raw_to_blind.get(sanitized_raw)
        if existing is not None and existing != blind_id:
            raise CLDFIngestionError(
                f"ambiguous blind_cognateset_map inversion for raw etymon "
                f"{sanitized_raw!r}: maps to both {existing!r} and {blind_id!r}"
            )
        raw_to_blind[sanitized_raw] = blind_id
    return raw_to_blind


def _map_proto_etymon_id(
    raw_etymon_id: str,
    raw_to_blind_cog: Mapping[str, str] | None,
) -> str:
    sanitized = _sanitize_cldf_id(raw_etymon_id)
    if raw_to_blind_cog is None:
        return sanitized
    mapped = raw_to_blind_cog.get(sanitized)
    if mapped is None:
        raise CLDFIngestionError(
            f"proto etymon {raw_etymon_id!r} (sanitized {sanitized!r}) is missing "
            "from truth/proto_lexicons.json blind_cognateset_map"
        )
    return mapped


def _make_proto_membership(
    *,
    family_id: str,
    membership_id: str,
    source_membership_id: str,
    raw_cognateset_id: str,
    segment_indices: Sequence[int],
    source_row: int,
    doubt: bool | None,
) -> CognateMembership:
    indices = tuple(sorted(segment_indices))
    slice_runs = _indices_to_contiguous_1based_slices(indices)
    return CognateMembership(
        membership_id=membership_id,
        cognate_set_id=f"{family_id}:{raw_cognateset_id}",
        scope=CognateMembershipScope.SEGMENT_SLICE,
        interpretation=CognateMembershipInterpretation.PARTIAL_COGNATE,
        segment_indices=indices,
        slice_unit="segment",
        provenance=CognateMembershipProvenance(
            dataset_id=family_id,
            source_table="CognateTable",
            source_row=source_row,
            source_membership_id=source_membership_id,
            source_cognateset_id=raw_cognateset_id,
            source_segment_slice=slice_runs,
            source_slice_unit="segment",
            alignment=(),
            sources=(),
            cognate_detection_method=None,
            alignment_method=None,
            alignment_source=None,
            doubt=doubt,
            comment=None,
            source_reference="truth/proto_lexicons.json",
            compatibility_rule_ids=(),
        ),
    )


def _build_proto_lexical_form(
    *,
    family_id: str,
    node_id: str,
    proto_form: SynthPhyloProtoForm,
    form_id_suffix: str,
    tokens: tuple[str, ...],
    is_primary_truth: bool,
    source_row: int,
    raw_to_blind_cog: Mapping[str, str] | None,
) -> LexicalForm:
    normalized_tokens = tuple(unicodedata.normalize("NFC", tok) for tok in tokens)
    scoped_node_id = f"{family_id}:{node_id}"
    raw_form_id = f"{proto_form.form_id}{form_id_suffix}"
    scoped_form_id = f"{family_id}:{raw_form_id}"
    scoped_concept_id = f"{family_id}:{proto_form.concept_id}"

    memberships: list[CognateMembership] = []
    if is_primary_truth:
        for slice_idx, sl in enumerate(proto_form.morpheme_slices, start=1):
            src_mid = f"PROTO_{raw_form_id}_{slice_idx:02d}"
            memberships.append(
                _make_proto_membership(
                    family_id=family_id,
                    membership_id=f"{family_id}:proto-membership:{src_mid}",
                    source_membership_id=src_mid,
                    raw_cognateset_id=_map_proto_etymon_id(
                        sl.etymon_id, raw_to_blind_cog
                    ),
                    segment_indices=range(sl.start_index - 1, sl.end_index),
                    source_row=source_row,
                    doubt=False,
                )
            )
    else:
        non_boundary_indices = {
            idx
            for idx, tok in enumerate(normalized_tokens)
            if tok not in MORPHOLOGICAL_BOUNDARY_TOKENS
        }
        if not non_boundary_indices:
            raise CLDFIngestionError(
                f"tie alternative for proto form {proto_form.form_id!r} contains "
                "no non-boundary tokens"
            )
        slice_covered = {
            idx
            for sl in proto_form.morpheme_slices
            for idx in range(sl.start_index - 1, sl.end_index)
        }
        # Preserve multi-morpheme slices cleanly even on fused compounds when
        # the tie alternative has the same token length and identical non-boundary
        # coverage as the primary proto form.
        if (
            len(normalized_tokens) == len(proto_form.tokens)
            and slice_covered == non_boundary_indices
        ):
            for slice_idx, sl in enumerate(proto_form.morpheme_slices, start=1):
                src_mid = f"PROTO_{raw_form_id}_{slice_idx:02d}"
                memberships.append(
                    _make_proto_membership(
                        family_id=family_id,
                        membership_id=f"{family_id}:proto-membership:{src_mid}",
                        source_membership_id=src_mid,
                        raw_cognateset_id=_map_proto_etymon_id(
                            sl.etymon_id, raw_to_blind_cog
                        ),
                        segment_indices=range(sl.start_index - 1, sl.end_index),
                        source_row=source_row,
                        doubt=False,
                    )
                )
        else:
            runs = _non_boundary_runs(normalized_tokens)
            all_non_boundary = [idx for run in runs for idx in run]
            if len(runs) == len(proto_form.morpheme_slices):
                for slice_idx, (run, sl) in enumerate(
                    zip(runs, proto_form.morpheme_slices, strict=True), start=1
                ):
                    src_mid = f"PROTO_{raw_form_id}_{slice_idx:02d}"
                    memberships.append(
                        _make_proto_membership(
                            family_id=family_id,
                            membership_id=f"{family_id}:proto-membership:{src_mid}",
                            source_membership_id=src_mid,
                            raw_cognateset_id=_map_proto_etymon_id(
                                sl.etymon_id, raw_to_blind_cog
                            ),
                            segment_indices=run,
                            source_row=source_row,
                            doubt=False,
                        )
                    )
            elif len(all_non_boundary) >= len(proto_form.morpheme_slices):
                weights = [len(sl.tokens) for sl in proto_form.morpheme_slices]
                chunks = _partition_indices_proportionally(all_non_boundary, weights)
                for slice_idx, (chunk, sl) in enumerate(
                    zip(chunks, proto_form.morpheme_slices, strict=True), start=1
                ):
                    src_mid = f"PROTO_{raw_form_id}_{slice_idx:02d}"
                    memberships.append(
                        _make_proto_membership(
                            family_id=family_id,
                            membership_id=f"{family_id}:proto-membership:{src_mid}",
                            source_membership_id=src_mid,
                            raw_cognateset_id=_map_proto_etymon_id(
                                sl.etymon_id, raw_to_blind_cog
                            ),
                            segment_indices=chunk,
                            source_row=source_row,
                            doubt=False,
                        )
                    )
            else:
                src_mid = f"PROTO_{raw_form_id}_01"
                memberships.append(
                    _make_proto_membership(
                        family_id=family_id,
                        membership_id=f"{family_id}:proto-membership:{src_mid}",
                        source_membership_id=src_mid,
                        raw_cognateset_id=_map_proto_etymon_id(
                            proto_form.etymon_id, raw_to_blind_cog
                        ),
                        segment_indices=all_non_boundary,
                        source_row=source_row,
                        doubt=False,
                    )
                )

    return LexicalForm(
        form_id=scoped_form_id,
        variety_id=scoped_node_id,
        concept_id=scoped_concept_id,
        segments=normalized_tokens,
        cognate_set_id=None,
        cognate_memberships=tuple(memberships),
        analysis=None,
        morphological_boundary_tokens=MORPHOLOGICAL_BOUNDARY_TOKENS,
        provenance=FormProvenance(
            dataset_id=family_id,
            source_form_id=raw_form_id,
            source_language_id=node_id,
            source_glottocode=None,
            tree_glottocode=None,
            source_row=source_row,
            segment_source="Segments",
            source_segments=(),
            source_reference="truth/proto_lexicons.json",
            compatibility_rule_ids=(),
        ),
    )


def _select_view_validity(
    proto_form: SynthPhyloProtoForm,
    *,
    regime: str,
    view: str,
) -> SynthPhyloViewValidity | None:
    for rec in proto_form.validity_by_view:
        if rec.regime == regime and rec.view == view:
            return rec
    if proto_form.validity_by_view:
        available = sorted(
            {(rec.regime, rec.view) for rec in proto_form.validity_by_view}
        )
        raise CLDFIngestionError(
            f"proto form {proto_form.form_id!r} has no validity_by_view entry for "
            f"(regime={regime!r}, view={view!r}); available (regime, view) pairs: "
            f"{available}"
        )
    return None


def _validity_source_variety_id(
    family_id: str,
    raw_node_id: str,
    validity: TargetValidity,
) -> str:
    if validity is TargetValidity.VALIDATED:
        return f"synthetic:{family_id}:{raw_node_id}"
    if validity is TargetValidity.UNDERDETERMINED:
        return f"synthetic:{family_id}:{raw_node_id}:underdetermined"
    return f"synthetic:{family_id}:{raw_node_id}:provisional_proxy"


def _validity_note(
    *,
    validity: TargetValidity,
    regime: str,
    view: str,
    k_max: int,
    extra_notes: Sequence[str],
) -> str:
    base = (
        f"SynthPhylo synthetic gold target classified under regime={regime!r}, "
        f"view={view!r} (validity={validity.value!r})."
    )
    if validity is TargetValidity.UNDERDETERMINED:
        base += (
            f" Lists up to K_max={k_max} tie alternatives as distinct form_ids sharing concept_id; "
            "note that downstream any-alternative scoring ignores cross-word consistency, so exact "
            "accuracy on this binding is bounded by consistent_tie_upper_bound rather than "
            "bayes_tie_expectation."
        )
    unique_extra = list(dict.fromkeys(n.strip() for n in extra_notes if n and n.strip()))
    if unique_extra:
        base += " Notes: " + "; ".join(unique_extra[:5])
    return base


def _preorder_internal_node_ids(root: TreeNode) -> tuple[str, ...]:
    node_ids = assign_node_ids(root)
    ordered: list[str] = []

    def _visit(node: TreeNode) -> None:
        if node.is_leaf:
            return
        ordered.append(node_ids[id(node)])
        for child in node.children:
            _visit(child)

    _visit(root)
    return tuple(ordered)


def _build_historical_bindings(
    *,
    family_id: str,
    proto_lexicons: SynthPhyloProtoLexicons,
    normalized_root: TreeNode,
    regime: str,
    view: str,
    k_max: int,
) -> tuple[tuple[HistoricalFormBinding, ...], int, int, int]:
    """Build ``HistoricalFormBinding``s grouped by ``(node_id, TargetValidity)``."""
    if not proto_lexicons.proto_forms:
        return (), 0, 0, 0

    scoped_internal_order = _preorder_internal_node_ids(normalized_root)
    prefix = f"{family_id}:"
    internal_raw_order: list[str] = []
    internal_raw_set: set[str] = set()
    for scoped_nid in scoped_internal_order:
        raw_nid = (
            scoped_nid[len(prefix) :]
            if scoped_nid.startswith(prefix)
            else scoped_nid
        )
        internal_raw_order.append(raw_nid)
        internal_raw_set.add(raw_nid)

    raw_to_blind_cog = _invert_blind_cognateset_map(
        proto_lexicons.blind_cognateset_map
    )

    grouped: dict[
        tuple[str, TargetValidity],
        list[tuple[SynthPhyloProtoForm, SynthPhyloViewValidity | None]],
    ] = {}
    for proto_form in sorted(
        proto_lexicons.proto_forms,
        key=lambda pf: (pf.node_id, pf.concept_id, pf.form_id),
    ):
        if proto_form.node_id not in internal_raw_set:
            raise CLDFIngestionError(
                f"proto form {proto_form.form_id!r} references node_id="
                f"{proto_form.node_id!r}, which is not an internal node in the "
                f"normalized tree ({internal_raw_order})"
            )
        rec = _select_view_validity(proto_form, regime=regime, view=view)
        validity = rec.validity if rec is not None else TargetValidity.VALIDATED
        grouped.setdefault((proto_form.node_id, validity), []).append(
            (proto_form, rec)
        )

    validity_order = (
        TargetValidity.VALIDATED,
        TargetValidity.PROVISIONAL_PROXY,
        TargetValidity.UNDERDETERMINED,
    )
    bindings: list[HistoricalFormBinding] = []
    validated_count = 0
    underdetermined_count = 0
    provisional_proxy_count = 0
    proto_row_num = 1

    for raw_node_id in internal_raw_order:
        for validity in validity_order:
            items = grouped.get((raw_node_id, validity))
            if not items:
                continue

            binding_forms: list[LexicalForm] = []
            extra_notes: list[str] = []

            for proto_form, rec in items:
                if rec is not None and rec.note is not None:
                    extra_notes.append(rec.note)

                if validity is TargetValidity.UNDERDETERMINED:
                    candidate_seqs: list[tuple[str, ...]] = [proto_form.tokens]
                    seen_seqs: set[tuple[str, ...]] = {proto_form.tokens}
                    if rec is not None:
                        for alt in rec.tie_alternatives:
                            alt_tuple = tuple(alt)
                            if (
                                alt_tuple not in seen_seqs
                                and len(candidate_seqs) < k_max
                            ):
                                seen_seqs.add(alt_tuple)
                                candidate_seqs.append(alt_tuple)

                    for alt_idx, seq in enumerate(candidate_seqs):
                        suffix = "" if alt_idx == 0 else f"__alt{alt_idx}"
                        binding_forms.append(
                            _build_proto_lexical_form(
                                family_id=family_id,
                                node_id=raw_node_id,
                                proto_form=proto_form,
                                form_id_suffix=suffix,
                                tokens=seq,
                                is_primary_truth=(alt_idx == 0),
                                source_row=proto_row_num,
                                raw_to_blind_cog=raw_to_blind_cog,
                            )
                        )
                        proto_row_num += 1
                        underdetermined_count += 1
                else:
                    binding_forms.append(
                        _build_proto_lexical_form(
                            family_id=family_id,
                            node_id=raw_node_id,
                            proto_form=proto_form,
                            form_id_suffix="",
                            tokens=proto_form.tokens,
                            is_primary_truth=True,
                            source_row=proto_row_num,
                            raw_to_blind_cog=raw_to_blind_cog,
                        )
                    )
                    proto_row_num += 1
                    if validity is TargetValidity.VALIDATED:
                        validated_count += 1
                    else:
                        provisional_proxy_count += 1

            bindings.append(
                HistoricalFormBinding(
                    node_id=f"{family_id}:{raw_node_id}",
                    role=HistoricalFormRole.TARGET,
                    source_variety_id=_validity_source_variety_id(
                        family_id, raw_node_id, validity
                    ),
                    source_declared_historical=True,
                    forms=tuple(binding_forms),
                    lineage_relations=(),
                    source_reference="truth/proto_lexicons.json",
                    gold_evidence_kind=GoldEvidenceKind.SYNTHETIC,
                    target_validity=validity,
                    target_validity_note=_validity_note(
                        validity=validity,
                        regime=regime,
                        view=view,
                        k_max=k_max,
                        extra_notes=extra_notes,
                    ),
                )
            )

    return (
        tuple(bindings),
        validated_count,
        underdetermined_count,
        provisional_proxy_count,
    )


def _bundle_relative_source_reference(
    cldf_metadata_path: Path,
    bundle_root: Path,
) -> str:
    """Return bundle-relative POSIX path for CLDF metadata, or its filename if standalone."""
    try:
        return cldf_metadata_path.relative_to(bundle_root).as_posix()
    except ValueError:
        return cldf_metadata_path.name


def _normalize_leaf_lexicon(
    lexicon: LanguageLexicon,
    *,
    family_id: str,
    source_reference: str,
) -> LanguageLexicon:
    """Normalize leaf lexicon family and bundle-relative provenance source references."""
    normalized_forms = tuple(
        form.model_copy(
            update={
                "cognate_memberships": tuple(
                    membership.model_copy(
                        update={
                            "provenance": (
                                membership.provenance.model_copy(
                                    update={"source_reference": source_reference}
                                )
                                if membership.provenance is not None
                                else None
                            )
                        }
                    )
                    for membership in form.cognate_memberships
                ),
                "provenance": (
                    form.provenance.model_copy(
                        update={"source_reference": source_reference}
                    )
                    if form.provenance is not None
                    else None
                ),
            }
        )
        for form in lexicon.forms
    )
    return lexicon.model_copy(
        update={
            "family": lexicon.family or family_id,
            "forms": normalized_forms,
        }
    )


def _manifest_oracle_k_max(manifest: SynthPhyloManifest | None) -> int | None:
    """Extract ``config_snapshot.oracle.k_max_alternatives`` if present and valid."""
    if manifest is None or not isinstance(manifest.config_snapshot, Mapping):
        return None
    oracle_cfg = manifest.config_snapshot.get("oracle")
    if not isinstance(oracle_cfg, Mapping):
        return None
    raw_k = oracle_cfg.get("k_max_alternatives")
    if isinstance(raw_k, bool) or not isinstance(raw_k, int) or raw_k < 1:
        return None
    return raw_k


def load_synthphylo_bundle(
    bundle_path: str | Path,
    *,
    include_targets: bool = True,
    regime: str = DEFAULT_SYNTHPHYLO_REGIME,
    view: str = DEFAULT_SYNTHPHYLO_VIEW,
    k_max_alternatives: int | None = None,
    verify_dataset_sha256: bool = True,
    exclude_flagged_loans: bool = False,
    tree_source: Literal["provided", "induced"] = "provided",
    tree_method: Literal["neighbor", "upgma"] = "neighbor",
) -> SynthPhyloLoadResult:
    """Ingest a SynthPhylo v1 bundle directly into workbench schemas.

    Accepts ``<bundle_root>``, ``<bundle_root>/generation_manifest.json``, or
    ``<bundle_root>/cldf/Wordlist-metadata.json``.
    """
    if tree_source not in ("provided", "induced"):
        raise CLDFIngestionError(
            f"unsupported tree_source {tree_source!r}; expected 'provided' or 'induced'"
        )
    if tree_method not in ("neighbor", "upgma"):
        raise CLDFIngestionError(
            f"unsupported tree_method {tree_method!r}; expected 'neighbor' or 'upgma'"
        )
    if tree_source == "induced" and include_targets:
        raise CLDFIngestionError(
            "tree_source='induced' requires include_targets=False because "
            "WorkbenchPayload forbids historical_form_bindings without a "
            "supplied Newick tree"
        )
    if k_max_alternatives is not None:
        if (
            isinstance(k_max_alternatives, bool)
            or not isinstance(k_max_alternatives, int)
            or k_max_alternatives < 1
        ):
            raise CLDFIngestionError(
                "k_max_alternatives must be a positive integer when supplied"
            )

    bundle_root, cldf_dir, cldf_metadata_path, manifest_path = (
        _resolve_bundle_paths(bundle_path)
    )

    manifest: SynthPhyloManifest | None = None
    if manifest_path.is_file():
        try:
            manifest = SynthPhyloManifest.model_validate_json(
                manifest_path.read_text(encoding="utf-8")
            )
        except Exception as error:
            raise CLDFIngestionError(
                f"invalid SynthPhylo generation_manifest.json at {manifest_path}: {error}"
            ) from error
        if verify_dataset_sha256 and manifest.dataset_sha256 is not None:
            actual_sha = compute_cldf_directory_sha256(cldf_dir)
            if actual_sha != manifest.dataset_sha256:
                raise CLDFIngestionError(
                    f"CLDF directory SHA-256 mismatch for {manifest.family_id!r}: "
                    f"manifest expects {manifest.dataset_sha256}, "
                    f"actual is {actual_sha}"
                )

    try:
        pycldf_dataset = Dataset.from_metadata(cldf_metadata_path)
    except Exception as error:
        raise CLDFIngestionError(
            f"could not read CLDF metadata {cldf_metadata_path}: {error}"
        ) from error

    proto_lexicons: SynthPhyloProtoLexicons | None = None
    if include_targets:
        truth_rel = manifest.truth_dir if manifest is not None else "truth"
        if truth_rel is not None:
            proto_path = bundle_root / truth_rel / "proto_lexicons.json"
            if proto_path.is_file():
                try:
                    proto_lexicons = SynthPhyloProtoLexicons.model_validate_json(
                        proto_path.read_text(encoding="utf-8")
                    )
                except Exception as error:
                    raise CLDFIngestionError(
                        f"invalid truth/proto_lexicons.json at {proto_path}: {error}"
                    ) from error

    dc_identifier = _safe_str(pycldf_dataset.properties.get("dc:identifier")).strip()
    if manifest is not None:
        family_id = manifest.family_id
    elif proto_lexicons is not None:
        family_id = proto_lexicons.family_id
    elif dc_identifier:
        family_id = dc_identifier
    else:
        family_id = bundle_root.name

    if proto_lexicons is not None and proto_lexicons.family_id != family_id:
        raise CLDFIngestionError(
            f"proto_lexicons family_id ({proto_lexicons.family_id!r}) "
            f"does not match bundle family_id ({family_id!r})"
        )

    is_blind = (
        bool(manifest.blind_mode)
        if manifest is not None
        else bool(proto_lexicons is None or proto_lexicons.blind_cognateset_map)
    )

    cldf_dataset = load_cldf_dataset(cldf_metadata_path, dataset_id=family_id)

    loaded_form_ids = {
        form.form_id
        for lexicon in cldf_dataset.lexicons
        for form in lexicon.forms
    }
    flagged_loan_form_ids = _read_flagged_loan_form_ids(
        pycldf_dataset,
        family_id=family_id,
        loaded_form_ids=loaded_form_ids,
    )

    leaf_source_reference = _bundle_relative_source_reference(
        cldf_metadata_path, bundle_root
    )
    # Normalize leaf LanguageLexicon.family and bundle-relative provenance source_reference.
    lexicons: tuple[LanguageLexicon, ...] = tuple(
        _normalize_leaf_lexicon(
            lexicon,
            family_id=family_id,
            source_reference=leaf_source_reference,
        )
        for lexicon in cldf_dataset.lexicons
    )
    concepts = cldf_dataset.concepts

    excluded_loan_form_ids: tuple[str, ...] = ()
    if exclude_flagged_loans and flagged_loan_form_ids:
        flagged_set = set(flagged_loan_form_ids)
        filtered_lexicons: list[LanguageLexicon] = []
        for lexicon in lexicons:
            remaining = tuple(
                form for form in lexicon.forms if form.form_id not in flagged_set
            )
            if not remaining:
                raise CLDFIngestionError(
                    f"excluding flagged loans removed all forms from variety "
                    f"{lexicon.variety_id!r}"
                )
            filtered_lexicons.append(
                lexicon.model_copy(update={"forms": remaining})
            )
        if len(filtered_lexicons) < 2:
            raise CLDFIngestionError(
                "excluding flagged loans left fewer than 2 varieties"
            )
        lexicons = tuple(filtered_lexicons)
        used_concepts = {
            form.concept_id for lexicon in lexicons for form in lexicon.forms
        }
        concepts = tuple(
            concept for concept in concepts if concept.concept_id in used_concepts
        )
        excluded_loan_form_ids = flagged_loan_form_ids

    for lexicon in lexicons:
        for form in lexicon.forms:
            if (
                form.beam_rank is not None
                or form.beam_log_score is not None
                or form.prior_probability is not None
            ):
                raise CLDFIngestionError(
                    f"observed leaf form {form.form_id!r} must have "
                    "beam_rank=None, beam_log_score=None, and prior_probability=None"
                )

    resolved_newick: str | None
    normalized_root: TreeNode | None = None
    if tree_source == "provided":
        resolved_newick = _resolve_provided_newick(
            bundle_root=bundle_root,
            family_id=family_id,
            pycldf_dataset=pycldf_dataset,
            is_blind=is_blind,
        )
        expected_leaves = {lexicon.variety_id for lexicon in lexicons}
        try:
            parsed_root = parse_newick(resolved_newick)
            normalized_root = normalize_tree(parsed_root, expected_leaves)
        except Exception as error:
            raise CLDFIngestionError(
                f"bundle Newick tree failed normalization against CLDF leaves: {error}"
            ) from error
    else:
        resolved_newick = None

    phoneme_classes: PhonemeClassFileSpec | None = None
    phoneme_classes_path: str | None = None
    candidate_pc_path = bundle_root / "phoneme_classes.json"
    if candidate_pc_path.is_file():
        try:
            phoneme_classes = load_phoneme_classes_file(candidate_pc_path)
        except Exception as error:
            raise CLDFIngestionError(
                f"invalid phoneme_classes.json at {candidate_pc_path}: {error}"
            ) from error
        phoneme_classes_path = str(candidate_pc_path)

    oracle_summary: SynthPhyloOracleSummary | None = None
    oracle_rel = (
        manifest.oracle_file
        if manifest is not None
        else "identifiability_oracle.json"
    )
    if oracle_rel is not None:
        candidate_oracle_path = bundle_root / oracle_rel
        if candidate_oracle_path.is_file():
            oracle_summary = _parse_oracle_summary(
                candidate_oracle_path,
                expected_family_id=family_id,
                regime=regime,
                view=view,
            )

    manifest_k_max = _manifest_oracle_k_max(manifest)
    effective_k_max = (
        k_max_alternatives
        if k_max_alternatives is not None
        else (
            oracle_summary.k_max_alternatives
            if oracle_summary is not None
            else (
                manifest_k_max
                if manifest_k_max is not None
                else DEFAULT_K_MAX_ALTERNATIVES
            )
        )
    )

    historical_bindings: tuple[HistoricalFormBinding, ...] = ()
    validated_count = 0
    underdetermined_count = 0
    provisional_proxy_count = 0

    if include_targets and proto_lexicons is not None:
        assert normalized_root is not None
        (
            historical_bindings,
            validated_count,
            underdetermined_count,
            provisional_proxy_count,
        ) = _build_historical_bindings(
            family_id=family_id,
            proto_lexicons=proto_lexicons,
            normalized_root=normalized_root,
            regime=regime,
            view=view,
            k_max=effective_k_max,
        )

    payload = WorkbenchPayload(
        lexicons=lexicons,
        concepts=concepts,
        newick=resolved_newick,
        historical_form_bindings=historical_bindings,
        tree_method=tree_method,
        random_seed=manifest.seed if manifest is not None else 0,
    )
    try:
        ingested = ingest_payload(payload)
    except Exception as error:
        raise CLDFIngestionError(
            f"SynthPhylo payload failed workbench ingestion validation: {error}"
        ) from error

    return SynthPhyloLoadResult(
        bundle_root=str(bundle_root),
        family_id=family_id,
        cldf_dataset=cldf_dataset,
        payload=payload,
        ingested=ingested,
        manifest=manifest,
        phoneme_classes=phoneme_classes,
        phoneme_classes_path=phoneme_classes_path,
        oracle_summary=oracle_summary,
        flagged_loan_form_ids=flagged_loan_form_ids,
        excluded_loan_form_ids=excluded_loan_form_ids,
        validated_target_form_count=validated_count,
        underdetermined_target_form_count=underdetermined_count,
        provisional_proxy_target_form_count=provisional_proxy_count,
    )


def _membership_signature(
    memberships: Sequence[CognateMembership],
) -> tuple[tuple[Any, ...], ...]:
    return tuple(
        (
            m.membership_id,
            m.cognate_set_id,
            m.scope,
            m.interpretation,
            m.segment_indices,
            m.slice_unit,
            m.provenance.source_cognateset_id,
            m.provenance.source_segment_slice,
            m.provenance.source_slice_unit,
            m.provenance.doubt,
            m.provenance.source_reference,
        )
        for m in memberships
    )


def _form_signature(form: LexicalForm) -> tuple[Any, ...]:
    return (
        form.form_id,
        form.variety_id,
        form.concept_id,
        form.segments,
        form.cognate_set_id,
        tuple(sorted(form.morphological_boundary_tokens)),
        form.analysis,
        form.beam_rank,
        form.beam_log_score,
        form.prior_probability,
        form.provenance.source_reference if form.provenance is not None else None,
        _membership_signature(form.cognate_memberships),
    )


def verify_workbench_payload_parity(
    bundle_path: str | Path,
    *,
    regime: str = DEFAULT_SYNTHPHYLO_REGIME,
    view: str = DEFAULT_SYNTHPHYLO_VIEW,
) -> None:
    """Verify native SynthPhylo ingestion matches ``workbench/<family_id>.payload.json``.

    Compares ``lexicons`` (including ``family`` and ``provenance.source_reference``),
    ``concepts``, ``random_seed``, normalized ``newick``, and
    ``historical_form_bindings`` and raises ``CLDFIngestionError`` on any mismatch.
    """
    loaded = load_synthphylo_bundle(bundle_path, regime=regime, view=view)
    expected_path = (
        Path(loaded.bundle_root) / "workbench" / f"{loaded.family_id}.payload.json"
    )
    if not expected_path.is_file():
        raise CLDFIngestionError(
            f"SynthPhylo workbench payload file not found: {expected_path}"
        )
    try:
        expected = WorkbenchPayload.model_validate_json(
            expected_path.read_text(encoding="utf-8")
        )
        expected_ingested = ingest_payload(expected)
    except Exception as error:
        raise CLDFIngestionError(
            f"failed to validate workbench payload {expected_path}: {error}"
        ) from error

    if loaded.ingested.tree.newick != expected_ingested.tree.newick:
        raise CLDFIngestionError(
            "normalized Newick mismatch against workbench payload:\n"
            f"  loaded:   {loaded.ingested.tree.newick}\n"
            f"  expected: {expected_ingested.tree.newick}"
        )

    if loaded.payload.random_seed != expected.random_seed:
        raise CLDFIngestionError(
            f"random_seed mismatch against {expected_path}: "
            f"loaded={loaded.payload.random_seed!r} vs "
            f"expected={expected.random_seed!r}"
        )

    if loaded.payload.concepts != expected.concepts:
        raise CLDFIngestionError(
            f"concepts mismatch against {expected_path}: "
            f"loaded {len(loaded.payload.concepts)} vs expected {len(expected.concepts)}"
        )

    loaded_lex = {lex.variety_id: lex for lex in loaded.payload.lexicons}
    expected_lex = {lex.variety_id: lex for lex in expected.lexicons}
    if set(loaded_lex) != set(expected_lex):
        raise CLDFIngestionError(
            f"lexicon variety_id mismatch: loaded={sorted(loaded_lex)} vs "
            f"expected={sorted(expected_lex)}"
        )
    for variety_id in sorted(loaded_lex):
        lhs = loaded_lex[variety_id]
        rhs = expected_lex[variety_id]
        if (
            lhs.name != rhs.name
            or lhs.dataset_id != rhs.dataset_id
            or lhs.source_language_id != rhs.source_language_id
            or lhs.family != rhs.family
            or lhs.is_historical != rhs.is_historical
        ):
            raise CLDFIngestionError(
                f"lexicon metadata mismatch for variety {variety_id!r}"
            )
        lhs_forms = {f.form_id: _form_signature(f) for f in lhs.forms}
        rhs_forms = {f.form_id: _form_signature(f) for f in rhs.forms}
        if lhs_forms != rhs_forms:
            lhs_only = sorted(set(lhs_forms) - set(rhs_forms))
            rhs_only = sorted(set(rhs_forms) - set(lhs_forms))
            differing = sorted(
                fid
                for fid in set(lhs_forms) & set(rhs_forms)
                if lhs_forms[fid] != rhs_forms[fid]
            )
            raise CLDFIngestionError(
                f"lexicon form mismatch for variety {variety_id!r}: "
                f"loaded_only={lhs_only}, expected_only={rhs_only}, differing={differing}"
            )

    loaded_bindings = {
        (b.node_id, b.source_variety_id): b
        for b in loaded.payload.historical_form_bindings
    }
    expected_bindings = {
        (b.node_id, b.source_variety_id): b
        for b in expected.historical_form_bindings
    }
    if set(loaded_bindings) != set(expected_bindings):
        raise CLDFIngestionError(
            f"historical_form_bindings key mismatch: "
            f"loaded={sorted(loaded_bindings)} vs expected={sorted(expected_bindings)}"
        )
    for key in sorted(loaded_bindings):
        lb = loaded_bindings[key]
        eb = expected_bindings[key]
        if (
            lb.role != eb.role
            or lb.source_declared_historical != eb.source_declared_historical
            or lb.gold_evidence_kind != eb.gold_evidence_kind
            or lb.target_validity != eb.target_validity
            or lb.lineage_relations != eb.lineage_relations
            or lb.source_reference != eb.source_reference
        ):
            raise CLDFIngestionError(
                f"historical_form_binding metadata mismatch for {key!r}"
            )
        lb_forms = tuple(_form_signature(f) for f in lb.forms)
        eb_forms = tuple(_form_signature(f) for f in eb.forms)
        if lb_forms != eb_forms:
            raise CLDFIngestionError(
                f"historical_form_binding forms mismatch for {key!r}"
            )


__all__ = [
    "DEFAULT_K_MAX_ALTERNATIVES",
    "DEFAULT_SYNTHPHYLO_REGIME",
    "DEFAULT_SYNTHPHYLO_VIEW",
    "SYNTHPHYLO_MANIFEST_SCHEMA_VERSION",
    "SYNTHPHYLO_ORACLE_SCHEMA_VERSION",
    "SYNTHPHYLO_TRUTH_SCHEMA_VERSION",
    "SynthPhyloLoadResult",
    "SynthPhyloManifest",
    "SynthPhyloMorphemeSlice",
    "SynthPhyloOracleNodeConceptSummary",
    "SynthPhyloOracleSummary",
    "SynthPhyloOracleViewSummary",
    "SynthPhyloProtoForm",
    "SynthPhyloProtoLexicons",
    "SynthPhyloViewValidity",
    "compute_cldf_directory_sha256",
    "load_synthphylo_bundle",
    "verify_workbench_payload_parity",
]
