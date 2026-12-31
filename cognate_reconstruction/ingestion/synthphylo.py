"""Native SynthPhylo v1 bundle ingestion into workbench-native schemas.

Reads on-disk SynthPhylo bundle files directly via ``pycldf`` and ``pydantic``
without any runtime dependency on ``conlang_cognate_generation``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import csv
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Literal
import unicodedata

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, field_validator, model_validator
from pycldf import Dataset

from cognate_reconstruction.ingestion.cldf import (
    CLDFIngestionError,
    CLDFLoadResult,
    _as_bool,
    _safe_str,
    _table_has_column,
    load_cldf_dataset,
    load_cldf_wordlist_input,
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
    PhonemeClassDefinition,
    PhonemeClassFileSpec,
    PhonemeEntrySpec,
    load_phoneme_classes_file,
)
from cognate_reconstruction.schemas.wordlist_input import WordlistInput
from cognate_reconstruction.tree import TreeNode, assign_node_ids, parse_newick

SYNTHPHYLO_MANIFEST_SCHEMA_VERSION = "synthphylo-manifest-v1"
SYNTHPHYLO_BLIND_INPUT_SCHEMA_VERSION = "synthphylo-blind-input-v1"
SYNTHPHYLO_TRUTH_SCHEMA_VERSION = "synthphylo-truth-v1"
SYNTHPHYLO_TRUTH_SCHEMA_VERSION_V1_1 = "synthphylo-truth-v1.1"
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
    blind_dataset_id: NonEmptyStr | None = None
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
    stressed_syllable_index: int | None = Field(default=None, ge=0)
    stressed_vowel_index: int | None = Field(default=None, ge=0)
    stressed_syllable_indices: tuple[int, ...] = ()
    stressed_vowel_indices: tuple[int, ...] = ()

    @field_validator("stressed_syllable_indices", "stressed_vowel_indices", mode="after")
    @classmethod
    def _validate_stressed_indices(cls, value: tuple[int, ...]) -> tuple[int, ...]:
        for idx in value:
            if isinstance(idx, bool) or idx < 0:
                raise ValueError(
                    f"stressed index must be a non-negative integer, got {idx!r}"
                )
        return tuple(sorted(dict.fromkeys(value)))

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
    """Validated reader for ``truth/proto_lexicons.json`` (``synthphylo-truth-v1`` / ``v1.1``)."""

    schema_version: Literal["synthphylo-truth-v1", "synthphylo-truth-v1.1"]
    family_id: NonEmptyStr
    dataset_id: NonEmptyStr
    root_node_id: NonEmptyStr
    newick: NonEmptyStr
    proto_forms: tuple[SynthPhyloProtoForm, ...] = ()
    node_inventories: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    node_marginal_inventories: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    node_tone_realizations: dict[str, dict[str, str]] = Field(default_factory=dict)
    node_tone_regimes: dict[str, str] = Field(default_factory=dict)
    node_tone_domains: dict[str, str] = Field(default_factory=dict)
    node_tone_constraint_configs: dict[str, dict[str, Any]] = Field(default_factory=dict)
    node_stress_systems: dict[str, str] = Field(default_factory=dict)
    leaf_stress_transcribed: dict[str, bool] = Field(default_factory=dict)
    node_syllable_grammars: dict[str, dict[str, Any]] = Field(default_factory=dict)
    blind_leaf_id_map: dict[str, str] = Field(default_factory=dict)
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


class SynthPhyloParadigmComparison(_SynthPhyloSidecarModel):
    """Oracle citation-only vs. paradigm-assisted proto-form recoverability comparison."""

    citation_only_fiber_size: int = Field(ge=1)
    with_paradigms_fiber_size: int = Field(ge=1)
    citation_only_loo_ctmc_posterior: float = Field(ge=0.0, le=1.0)
    with_paradigms_loo_ctmc_posterior: float = Field(ge=0.0, le=1.0)
    paradigm_resolves_ambiguity: bool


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
    sankoff_predicted_tokens: tuple[NonEmptyStr, ...] = ()
    loo_ctmc_posterior_exact: bool | None = None
    loo_ctmc_ned: float | None = Field(default=None, ge=0.0, le=1.0)
    loo_ctmc_posterior_of_truth: float | None = Field(default=None, ge=0.0, le=1.0)
    loo_ctmc_map_tokens: tuple[NonEmptyStr, ...] = ()
    bcubed_f1: float | None = Field(default=None, ge=0.0, le=1.0)
    failure_modes: tuple[NonEmptyStr, ...] = ()
    validity_note: NonEmptyStr | None = None
    paradigm_comparison: SynthPhyloParadigmComparison | None = None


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
    all_regime_view_records: tuple[SynthPhyloOracleNodeConceptSummary, ...] = ()
    _record_index_cache: tuple[
        tuple[SynthPhyloOracleNodeConceptSummary, ...],
        tuple[SynthPhyloOracleNodeConceptSummary, ...],
        dict[tuple[str, str], SynthPhyloOracleNodeConceptSummary],
        dict[tuple[str, str, str, str], SynthPhyloOracleNodeConceptSummary],
        dict[tuple[str, str, str, str], SynthPhyloOracleNodeConceptSummary],
    ] | None = PrivateAttr(default=None)

    @model_validator(mode="after")
    def _validate_family_dataset_match(self) -> SynthPhyloOracleSummary:
        if self.dataset_id != self.family_id:
            raise ValueError(
                f"SynthPhyloOracleSummary dataset_id ({self.dataset_id!r}) must "
                f"equal family_id ({self.family_id!r})"
            )
        return self

    def _get_record_indices(
        self,
    ) -> tuple[
        dict[tuple[str, str], SynthPhyloOracleNodeConceptSummary],
        dict[tuple[str, str, str, str], SynthPhyloOracleNodeConceptSummary],
        dict[tuple[str, str, str, str], SynthPhyloOracleNodeConceptSummary],
    ]:
        cache = self._record_index_cache
        if (
            cache is not None
            and cache[0] is self.records
            and cache[1] is self.all_regime_view_records
        ):
            return cache[2], cache[3], cache[4]

        primary_index: dict[tuple[str, str], SynthPhyloOracleNodeConceptSummary] = {}
        primary_rv_index: dict[
            tuple[str, str, str, str], SynthPhyloOracleNodeConceptSummary
        ] = {}
        for record in self.records:
            for nid in (record.node_id, record.raw_node_id):
                for cid in (record.concept_id, record.raw_concept_id):
                    primary_index.setdefault((nid, cid), record)
                    primary_rv_index.setdefault(
                        (nid, cid, record.regime, record.view), record
                    )

        all_rv_index: dict[
            tuple[str, str, str, str], SynthPhyloOracleNodeConceptSummary
        ] = {}
        for record in self.all_regime_view_records:
            for nid in (record.node_id, record.raw_node_id):
                for cid in (record.concept_id, record.raw_concept_id):
                    all_rv_index.setdefault(
                        (nid, cid, record.regime, record.view), record
                    )

        self._record_index_cache = (
            self.records,
            self.all_regime_view_records,
            primary_index,
            primary_rv_index,
            all_rv_index,
        )
        return primary_index, primary_rv_index, all_rv_index

    def record_for(
        self,
        node_id: str,
        concept_id: str,
        *,
        regime: str | None = None,
        view: str | None = None,
    ) -> SynthPhyloOracleNodeConceptSummary | None:
        """Look up one ``(node_id, concept_id)`` ceiling using scoped or raw IDs."""
        primary_index, primary_rv_index, all_rv_index = self._get_record_indices()
        if regime is None and view is None:
            return primary_index.get((node_id, concept_id))

        target_regime = regime or self.regime
        target_view = view or self.view
        if target_regime == self.regime and target_view == self.view:
            primary_hit = primary_index.get((node_id, concept_id))
            if (
                primary_hit is not None
                and primary_hit.regime == target_regime
                and primary_hit.view == target_view
            ):
                return primary_hit
            rv_hit = primary_rv_index.get(
                (node_id, concept_id, target_regime, target_view)
            )
            if rv_hit is not None:
                return rv_hit
            return all_rv_index.get((node_id, concept_id, target_regime, target_view))

        all_hit = all_rv_index.get((node_id, concept_id, target_regime, target_view))
        if all_hit is not None:
            return all_hit
        return primary_rv_index.get((node_id, concept_id, target_regime, target_view))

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
    for path in sorted(
        (p for p in root.iterdir() if p.is_file() and p.name != ".DS_Store"),
        key=lambda p: p.name,
    ):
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


def _build_oracle_node_concept_summary(
    *,
    entry: Mapping[str, Any],
    expected_family_id: str,
    raw_node_id: str,
    raw_concept_id: str,
    level_0: Mapping[str, Any],
    regime: str,
    view: str,
    l1_match: Mapping[str, Any] | None,
    l2_match: Mapping[str, Any] | None,
) -> SynthPhyloOracleNodeConceptSummary:
    return SynthPhyloOracleNodeConceptSummary(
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
        sankoff_predicted_tokens=tuple(
            unicodedata.normalize("NFC", str(t))
            for t in (
                l2_match.get("sankoff_predicted_tokens", ())
                if l2_match is not None
                else ()
            )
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
        loo_ctmc_map_tokens=tuple(
            unicodedata.normalize("NFC", str(t))
            for t in (
                l2_match.get("loo_ctmc_map_tokens", ())
                if l2_match is not None
                else ()
            )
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
        paradigm_comparison=(
            SynthPhyloParadigmComparison.model_validate(
                entry["paradigm_comparison"]
            )
            if isinstance(entry.get("paradigm_comparison"), Mapping)
            else None
        ),
    )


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
    all_regime_view_records: list[SynthPhyloOracleNodeConceptSummary] = []
    primary_rv = (regime, view)
    for entry in raw.get("records", ()):
        if not isinstance(entry, dict):
            raise CLDFIngestionError(
                f"malformed oracle record in {oracle_path}: expected object"
            )
        raw_node_id = str(entry["node_id"])
        raw_concept_id = str(entry["concept_id"])
        level_0 = entry.get("level_0") or {}
        l1_by_rv: dict[tuple[str, str], Mapping[str, Any]] = {}
        for item in entry.get("level_i_by_view", ()):
            if (
                isinstance(item, Mapping)
                and item.get("regime") is not None
                and item.get("view") is not None
            ):
                l1_by_rv.setdefault((str(item["regime"]), str(item["view"])), item)
        l2_by_rv: dict[tuple[str, str], Mapping[str, Any]] = {}
        for item in entry.get("level_ii_by_view", ()):
            if (
                isinstance(item, Mapping)
                and item.get("regime") is not None
                and item.get("view") is not None
            ):
                l2_by_rv.setdefault((str(item["regime"]), str(item["view"])), item)

        l1_match = l1_by_rv.get(primary_rv)
        l2_match = l2_by_rv.get(primary_rv)
        try:
            primary_rec = _build_oracle_node_concept_summary(
                entry=entry,
                expected_family_id=expected_family_id,
                raw_node_id=raw_node_id,
                raw_concept_id=raw_concept_id,
                level_0=level_0,
                regime=regime,
                view=view,
                l1_match=l1_match,
                l2_match=l2_match,
            )
            projected_records.append(primary_rec)
            for rv_key, rv_l1 in l1_by_rv.items():
                if rv_key == primary_rv:
                    all_regime_view_records.append(primary_rec)
                else:
                    all_regime_view_records.append(
                        _build_oracle_node_concept_summary(
                            entry=entry,
                            expected_family_id=expected_family_id,
                            raw_node_id=raw_node_id,
                            raw_concept_id=raw_concept_id,
                            level_0=level_0,
                            regime=rv_key[0],
                            view=rv_key[1],
                            l1_match=rv_l1,
                            l2_match=l2_by_rv.get(rv_key),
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
            all_regime_view_records=tuple(all_regime_view_records),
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


# ---------------------------------------------------------------------------
# Physically Segregated Blind-Input & Held-Out Evaluator Truth Entrypoints
# ---------------------------------------------------------------------------

_ALLOWED_SOLVER_CLDF_FILES: frozenset[str] = frozenset(
    {
        "Wordlist-metadata.json",
        "languages.csv",
        "parameters.csv",
        "forms.csv",
        "paradigms.csv",
    }
)
_FORBIDDEN_SOLVER_PATH_KEYWORDS: tuple[str, ...] = (
    "oracle",
    "truth",
    "workbench",
    "generation_manifest",
    "full_phoneme_classes",
)
_FORBIDDEN_SOLVER_EXTENSIONS: frozenset[str] = frozenset(
    {".nwk", ".newick", ".tre", ".tree"}
)
_FORBIDDEN_SOLVER_TEXT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("outgroup label (OUT#)", re.compile(r"(?<![A-Za-z0-9])OUT\d+(?![A-Za-z0-9])")),
    ("internal node label (N#)", re.compile(r"(?<![A-Za-z0-9])N\d+(?![A-Za-z0-9])")),
    ("superroot label", re.compile(r"(?<![A-Za-z0-9])N_SUPERROOT(?![A-Za-z0-9])")),
    ("etymon prefix (ETY_)", re.compile(r"ETY_")),
    ("cognateset prefix (COG_)", re.compile(r"COG_")),
    ("latent pool prefix (POOL_)", re.compile(r"POOL_")),
    ("loan provenance tag (_loan)", re.compile(r"_loan", re.IGNORECASE)),
    ("coinage provenance tag (_coin)", re.compile(r"_coin", re.IGNORECASE)),
    ("lumping provenance tag (_lump)", re.compile(r"_lump", re.IGNORECASE)),
)
_SPECIFIC_PRESET_TOKENS: tuple[str, ...] = (
    "icelandic_isolate",
    "tonal_sinosphere",
    "fusional_paradigmatic",
    "high_contact_sprachbund",
    "golden_fixture",
)
_ALL_PRESET_TOKENS: tuple[str, ...] = (
    "open",
    "standard",
    *_SPECIFIC_PRESET_TOKENS,
)
_BLIND_LEAF_ID_RE = re.compile(r"^L\d+$")
_BLIND_CONCEPT_ID_RE = re.compile(r"^CONCEPT_\d+$")


class BlindSolverManifest(WorkbenchModel):
    """Strict reader for ``solver_input/blind_manifest.json`` (``synthphylo-blind-input-v1``)."""

    schema_version: Literal["synthphylo-blind-input-v1"]
    dataset_id: NonEmptyStr
    taxon_count: int = Field(ge=2)
    concept_count: int = Field(ge=1)
    form_count: int = Field(ge=1)
    include_paradigms: bool = False
    has_leaf_phoneme_classes: bool = False
    cldf_sha256: NonEmptyStr


class ZeroLeakageAuditReport(WorkbenchModel):
    """Static zero-leakage verification result over ``solver_input/``."""

    bundle_root: NonEmptyStr
    solver_input_dir: NonEmptyStr
    ok: bool
    errors: tuple[NonEmptyStr, ...] = ()
    checked_files: tuple[NonEmptyStr, ...] = ()
    taxon_count: int = Field(default=0, ge=0)
    concept_count: int = Field(default=0, ge=0)
    form_count: int = Field(default=0, ge=0)
    has_leaf_phoneme_classes: bool = False
    include_paradigms: bool = False


class SynthPhyloBranchRule(_SynthPhyloSidecarModel):
    """Validated reader for ``truth/branch_rules.json`` ``ChronologicalRuleTruth`` (v1 & v1.1)."""

    rule_id: NonEmptyStr
    branch_id: NonEmptyStr
    step_order: int = Field(ge=0)
    time_from_root_ky: float = Field(ge=0.0)
    rule_family: NonEmptyStr
    operation: Literal[
        "substitute",
        "delete",
        "epenthesis",
        "coalesce",
        "split",
        "metathesis",
        "compensatory_lengthening",
        "vowel_harmony",
        "tonogenesis_coda",
        "registrogenesis_onset",
    ] = "substitute"
    target_predicate: dict[str, Literal["+", "-", "0"]] = Field(default_factory=dict)
    feature_delta: dict[str, Literal["+", "-", "0"]] = Field(default_factory=dict)
    left_context_predicate: dict[str, Literal["+", "-", "0"]] = Field(default_factory=dict)
    right_context_predicate: dict[str, Literal["+", "-", "0"]] = Field(default_factory=dict)
    syllable_position: NonEmptyStr = "any"
    target_symbols: tuple[NonEmptyStr, ...] = ()
    explicit_mapping: dict[str, str] = Field(default_factory=dict)
    second_target_predicate: dict[str, Literal["+", "-", "0"]] = Field(default_factory=dict)
    second_target_symbols: tuple[NonEmptyStr, ...] = ()
    insert_symbol: NonEmptyStr | None = None
    insert_side: Literal["before", "after"] = "after"
    split_outputs: tuple[NonEmptyStr, NonEmptyStr] | None = None
    harmony_feature: Literal["back", "round", "tense"] | None = None
    harmony_direction: Literal["progressive", "regressive"] = "progressive"
    aspirate_devoiced: bool = False
    allow_nearest_fallback: bool = True
    respect_compound_boundary: bool = True
    min_domain_slots_after: int = Field(default=1, ge=1)
    min_domain_syllables_before: int = Field(default=1, ge=1)
    max_domain_slots_before: int | None = Field(default=None, ge=1)
    description: str | None = None
    dsl_projection: NonEmptyStr
    referenced_class_ids: tuple[NonEmptyStr, ...] = ()
    affected_form_count: int = Field(default=0, ge=0)
    caused_merger: bool = False
    caused_split: bool = False
    caused_tonogenesis: bool = False
    areal_source_branch_id: NonEmptyStr | None = None
    areal_source_rule_id: NonEmptyStr | None = None
    linkage_group_id: NonEmptyStr | None = None
    linkage_origin_branch_id: NonEmptyStr | None = None


class SynthPhyloBranchRulesFile(_SynthPhyloSidecarModel):
    """Validated reader for ``truth/branch_rules.json`` (v1 & v1.1)."""

    schema_version: Literal["synthphylo-truth-v1", "synthphylo-truth-v1.1"]
    family_id: NonEmptyStr
    rules: tuple[SynthPhyloBranchRule, ...] = ()


class SynthPhyloRuleExtensionRecord(_SynthPhyloSidecarModel):
    """Exact empirical firing extension for one true branch rule (all forms + optional citation scope)."""

    branch_id: NonEmptyStr
    rule_id: NonEmptyStr
    step_order: int = Field(ge=0)
    operation: NonEmptyStr
    affected_concept_ids: tuple[NonEmptyStr, ...] = ()
    extension_triples: tuple[tuple[NonEmptyStr, NonEmptyStr, NonEmptyStr], ...] = ()
    citation_affected_concept_ids: tuple[NonEmptyStr, ...] | None = None
    citation_extension_triples: tuple[tuple[str, str, str], ...] | None = None
    citation_tone_extension_triples: tuple[tuple[str, str, str], ...] | None = None

    @field_validator("extension_triples", mode="after")
    @classmethod
    def _nfc_extension_triples(
        cls,
        value: tuple[tuple[str, str, str], ...],
    ) -> tuple[tuple[str, str, str], ...]:
        return tuple(
            (
                unicodedata.normalize("NFC", cid),
                unicodedata.normalize("NFC", bef),
                unicodedata.normalize("NFC", aft),
            )
            for cid, bef, aft in value
        )

    @field_validator(
        "citation_extension_triples",
        "citation_tone_extension_triples",
        mode="after",
    )
    @classmethod
    def _nfc_citation_extension_triples(
        cls,
        value: tuple[tuple[str, str, str], ...] | None,
    ) -> tuple[tuple[str, str, str], ...] | None:
        if value is None:
            return None
        return tuple(
            (
                unicodedata.normalize("NFC", cid),
                unicodedata.normalize("NFC", bef),
                unicodedata.normalize("NFC", aft),
            )
            for cid, bef, aft in value
        )


class SynthPhyloRuleExtensions(_SynthPhyloSidecarModel):
    """Validated reader for ``truth/rule_extensions.json`` (v1 & v1.1)."""

    schema_version: Literal["synthphylo-truth-v1", "synthphylo-truth-v1.1"]
    family_id: NonEmptyStr
    dataset_id: NonEmptyStr | None = None
    rule_extensions: tuple[SynthPhyloRuleExtensionRecord, ...] = ()

    @model_validator(mode="after")
    def _validate_family_dataset_match(self) -> SynthPhyloRuleExtensions:
        if self.dataset_id is not None and self.dataset_id != self.family_id:
            raise ValueError(
                f"SynthPhyloRuleExtensions dataset_id ({self.dataset_id!r}) must "
                f"equal family_id ({self.family_id!r})"
            )
        return self


class SynthPhyloSimulationEvent(_SynthPhyloSidecarModel):
    """Validated reader for one chronological event record in ``truth/events.json``."""

    event_id: NonEmptyStr
    branch_id: NonEmptyStr
    step_order: int = Field(ge=0)
    time_from_root_ky: float = Field(ge=0.0)
    event_kind: NonEmptyStr
    rule_id: NonEmptyStr | None = None
    donor_node_id: NonEmptyStr | None = None
    affected_concept_ids: tuple[NonEmptyStr, ...] = ()
    affected_form_ids: tuple[NonEmptyStr, ...] = ()
    details: dict[str, str | int | float | bool | None] = Field(default_factory=dict)


class SynthPhyloEventsFile(_SynthPhyloSidecarModel):
    """Validated reader for ``truth/events.json`` (v1 & v1.1)."""

    schema_version: Literal["synthphylo-truth-v1", "synthphylo-truth-v1.1"]
    family_id: NonEmptyStr
    events: tuple[SynthPhyloSimulationEvent, ...] = ()


class SynthPhyloDerivationEdge(_SynthPhyloSidecarModel):
    """Validated reader for one edge in ``truth/derivation_traces.json``."""

    edge_id: NonEmptyStr
    branch_id: NonEmptyStr
    event_id: NonEmptyStr
    tag: NonEmptyStr
    source_form_id: NonEmptyStr
    target_form_id: NonEmptyStr
    source_slot_ids: tuple[NonEmptyStr, ...] = ()
    target_slot_ids: tuple[NonEmptyStr, ...] = ()
    source_tone_ids: tuple[NonEmptyStr, ...] = ()
    target_tone_ids: tuple[NonEmptyStr, ...] = ()
    note: NonEmptyStr | None = None


class SynthPhyloDerivationTracesFile(_SynthPhyloSidecarModel):
    """Validated reader for ``truth/derivation_traces.json`` (v1 & v1.1)."""

    schema_version: Literal["synthphylo-truth-v1", "synthphylo-truth-v1.1"]
    family_id: NonEmptyStr
    edges: tuple[SynthPhyloDerivationEdge, ...] = ()


class SynthPhyloParadigmTruthRecord(_SynthPhyloSidecarModel):
    """Validated reader for one paradigm record in ``truth/paradigms.json``."""

    paradigm_id: NonEmptyStr
    variety_id: NonEmptyStr
    concept_id: NonEmptyStr
    pos: NonEmptyStr
    class_id: NonEmptyStr = "default"
    stem_etymon_id: NonEmptyStr
    citation_cell_id: NonEmptyStr
    cells: tuple[dict[str, Any], ...] = ()


class SynthPhyloParadigmsFile(_SynthPhyloSidecarModel):
    """Validated reader for ``truth/paradigms.json`` (v1 & v1.1)."""

    schema_version: Literal["synthphylo-truth-v1", "synthphylo-truth-v1.1"]
    family_id: NonEmptyStr
    morphology_profile: NonEmptyStr
    paradigms: tuple[SynthPhyloParadigmTruthRecord, ...] = ()


class SynthPhyloCognateTruthRow(_SynthPhyloSidecarModel):
    """One morpheme-slice truth row from ``truth/cldf_truth/cognates.csv``."""

    row_id: NonEmptyStr
    form_id: NonEmptyStr
    raw_form_id: NonEmptyStr
    cognateset_id: NonEmptyStr
    raw_etymon_id: NonEmptyStr
    segment_slice: NonEmptyStr
    doubt: bool = False


class SynthPhyloFormLoanTruthRow(_SynthPhyloSidecarModel):
    """One leaf form ground-truth row from ``truth/cldf_truth/forms_loans.csv``."""

    form_id: NonEmptyStr
    raw_form_id: NonEmptyStr
    language_id: NonEmptyStr
    raw_language_id: NonEmptyStr
    parameter_id: NonEmptyStr
    is_loan: bool = False
    loan_event_id: NonEmptyStr | None = None
    segments: tuple[NonEmptyStr, ...] = ()


class SynthPhyloParadigmEtymonTruthRow(_SynthPhyloSidecarModel):
    """One paradigm etymon mapping row from ``truth/cldf_truth/paradigms_etymons.csv``."""

    row_id: NonEmptyStr
    language_id: NonEmptyStr
    raw_language_id: NonEmptyStr
    parameter_id: NonEmptyStr
    cell_id: NonEmptyStr
    raw_cell_id: NonEmptyStr
    is_citation: bool = False
    etymon_id: NonEmptyStr
    raw_etymon_id: NonEmptyStr


class SynthPhyloCldfTruth(_SynthPhyloSidecarModel):
    """Parsed tables from ``truth/cldf_truth/``."""

    trees: dict[str, str] = Field(default_factory=dict)
    cognates: tuple[SynthPhyloCognateTruthRow, ...] = ()
    forms_loans: tuple[SynthPhyloFormLoanTruthRow, ...] = ()
    paradigms_etymons: tuple[SynthPhyloParadigmEtymonTruthRow, ...] = ()


class SynthPhyloTruthBundle(_SynthPhyloSidecarModel):
    """Evaluator-only ground-truth container loaded exclusively from ``truth/``."""

    bundle_root: NonEmptyStr
    truth_dir: NonEmptyStr
    family_id: NonEmptyStr
    blind_dataset_id: NonEmptyStr | None = None
    tree_newick: NonEmptyStr
    manifest: SynthPhyloManifest | None = None
    proto_lexicons: SynthPhyloProtoLexicons
    branch_rules: SynthPhyloBranchRulesFile
    rule_extensions: SynthPhyloRuleExtensions | None = None
    events: SynthPhyloEventsFile
    derivation_traces: SynthPhyloDerivationTracesFile
    paradigms: SynthPhyloParadigmsFile | None = None
    full_phoneme_classes: PhonemeClassFileSpec | None = None
    oracle_summary: SynthPhyloOracleSummary | None = None
    cldf_truth: SynthPhyloCldfTruth = Field(default_factory=SynthPhyloCldfTruth)

    @property
    def blind_leaf_id_map(self) -> dict[str, str]:
        return dict(self.proto_lexicons.blind_leaf_id_map)

    @property
    def raw_to_blind_leaf_id_map(self) -> dict[str, str]:
        return {raw: blind for blind, raw in self.proto_lexicons.blind_leaf_id_map.items()}

    @property
    def blind_form_id_map(self) -> dict[str, str]:
        return dict(self.proto_lexicons.blind_form_id_map)

    @property
    def raw_to_blind_form_id_map(self) -> dict[str, str]:
        return {raw: blind for blind, raw in self.proto_lexicons.blind_form_id_map.items()}

    def strip_family_prefix(
        self,
        identifier: str,
        *,
        extra_prefixes: Sequence[str | None] = (),
    ) -> str:
        for raw_prefix in (self.family_id, self.blind_dataset_id, *extra_prefixes):
            if not raw_prefix:
                continue
            prefix = f"{raw_prefix}:"
            if identifier.startswith(prefix):
                return identifier[len(prefix) :]
        return identifier

    def remap_blind_leaf_id(self, solver_leaf_id: str) -> str:
        """Map an opaque solver leaf ID (e.g. ``L01`` or ``FAM:L01``) to the true simulator leaf ID."""
        cleaned = self.strip_family_prefix(solver_leaf_id)
        return self.proto_lexicons.blind_leaf_id_map.get(cleaned, cleaned)

    def remap_blind_form_id(self, solver_form_id: str) -> str:
        """Map an opaque solver form ID to the true simulator raw form ID."""
        cleaned = self.strip_family_prefix(solver_form_id)
        return self.proto_lexicons.blind_form_id_map.get(cleaned, cleaned)


def _resolve_solver_input_dir(bundle_path: str | Path) -> tuple[Path, Path]:
    requested = Path(bundle_path).expanduser().resolve()
    if (requested / "solver_input").is_dir():
        return requested, requested / "solver_input"
    if requested.name == "solver_input" and requested.is_dir():
        return requested.parent, requested
    raise CLDFIngestionError(
        f"Zero-leakage SynthPhylo bundle missing solver_input/ directory at {requested}"
    )


def verify_zero_leakage_bundle(
    bundle_path: str | Path,
    *,
    raise_on_error: bool = True,
) -> ZeroLeakageAuditReport:
    """Statically audit ``<bundle_root>/solver_input/`` against all 5 leakage vectors."""
    requested = Path(bundle_path).expanduser().resolve()
    try:
        root_dir, solver_dir = _resolve_solver_input_dir(requested)
    except CLDFIngestionError as exc:
        if raise_on_error:
            raise
        return ZeroLeakageAuditReport(
            bundle_root=str(requested),
            solver_input_dir=str(requested / "solver_input"),
            ok=False,
            errors=(str(exc),),
        )

    errors: list[str] = []
    checked_files: list[str] = []

    all_files = sorted(
        p for p in solver_dir.rglob("*") if p.is_file() and p.name != ".DS_Store"
    )
    for file_path in all_files:
        rel = file_path.relative_to(solver_dir).as_posix()
        checked_files.append(rel)
        rel_lower = rel.lower()
        if file_path.suffix.lower() in _FORBIDDEN_SOLVER_EXTENSIONS:
            errors.append(f"Forbidden tree file under solver_input/: {rel}")
        for kw in _FORBIDDEN_SOLVER_PATH_KEYWORDS:
            if kw in rel_lower:
                errors.append(
                    f"Forbidden truth/oracle/workbench artifact under solver_input/: {rel}"
                )
        if rel.startswith("cldf/"):
            if file_path.name not in _ALLOWED_SOLVER_CLDF_FILES:
                errors.append(f"Unexpected file under solver_input/cldf/: {rel}")
        elif rel not in {"blind_manifest.json", "leaf_phoneme_classes.json"}:
            errors.append(f"Unexpected file under solver_input/: {rel}")

    manifest_path = solver_dir / "blind_manifest.json"
    manifest: BlindSolverManifest | None = None
    if not manifest_path.is_file():
        errors.append("Missing solver_input/blind_manifest.json")
    else:
        try:
            manifest = BlindSolverManifest.model_validate_json(
                manifest_path.read_text(encoding="utf-8")
            )
        except Exception as exc:
            errors.append(f"Invalid solver_input/blind_manifest.json: {exc}")

    cldf_dir = solver_dir / "cldf"
    meta_path = cldf_dir / "Wordlist-metadata.json"
    observed_tokens: set[str] = set()
    taxon_ids: set[str] = set()
    concept_ids: set[str] = set()
    form_count = 0

    if not meta_path.is_file():
        errors.append("Missing solver_input/cldf/Wordlist-metadata.json")
    else:
        try:
            meta_obj = json.loads(meta_path.read_text(encoding="utf-8"))
            title = str(meta_obj.get("dc:title") or "").lower()
            for preset_tok in _ALL_PRESET_TOKENS:
                if re.search(rf"\b{re.escape(preset_tok)}\b", title):
                    errors.append(
                        f"Wordlist-metadata.json dc:title leaks preset name {preset_tok!r}: {title!r}"
                    )
            table_urls = {
                str(tbl.get("url") or "")
                for tbl in meta_obj.get("tables", ())
                if isinstance(tbl, dict)
            }
            for forbidden_tbl in (
                "trees.csv",
                "cognates.csv",
                "forms_loans.csv",
                "paradigms_etymons.csv",
            ):
                if forbidden_tbl in table_urls:
                    errors.append(
                        f"Wordlist-metadata.json references forbidden table {forbidden_tbl!r}"
                    )
        except Exception as exc:
            errors.append(f"Invalid Wordlist-metadata.json JSON: {exc}")

        try:
            actual_sha = compute_cldf_directory_sha256(cldf_dir)
            if manifest is not None and actual_sha != manifest.cldf_sha256:
                errors.append(
                    f"solver_input/cldf SHA-256 mismatch: manifest={manifest.cldf_sha256}, actual={actual_sha}"
                )
        except Exception as exc:
            errors.append(f"Could not hash solver_input/cldf: {exc}")

        try:
            ds = Dataset.from_metadata(meta_path)
            if not ds.validate():
                errors.append("solver_input/cldf failed pycldf Dataset.validate()")

            def _physical_csv_header(csv_name: str) -> set[str]:
                csv_path = cldf_dir / csv_name
                if not csv_path.is_file():
                    return set()
                with csv_path.open("r", encoding="utf-8", newline="") as handle:
                    header = next(csv.reader(handle), [])
                return {h.strip() for h in header if h and h.strip()}

            lang_cols = {c.name for c in ds["LanguageTable"].tableSchema.columns}
            raw_lang_cols = _physical_csv_header("languages.csv")
            bad_lang_cols = sorted(
                (lang_cols | raw_lang_cols)
                & {"Latitude", "Longitude", "ISO639P3code", "Glottocode", "Macroarea"}
            )
            if bad_lang_cols:
                errors.append(
                    f"solver_input/cldf/languages.csv contains forbidden columns: {bad_lang_cols}"
                )
            extra_lang_cols = sorted(raw_lang_cols - lang_cols)
            if extra_lang_cols:
                errors.append(
                    f"solver_input/cldf/languages.csv contains undeclared raw CSV columns: {extra_lang_cols}"
                )
            for row in ds["LanguageTable"]:
                lid = _safe_str(row.get("ID")).strip()
                taxon_ids.add(lid)
                if not _BLIND_LEAF_ID_RE.fullmatch(lid):
                    errors.append(f"Non-opaque LanguageTable ID in solver_input: {lid!r}")

            param_cols = {c.name for c in ds["ParameterTable"].tableSchema.columns}
            raw_param_cols = _physical_csv_header("parameters.csv")
            bad_param_cols = sorted(
                (param_cols | raw_param_cols) & {"Concepticon_ID", "Concepticon_Gloss"}
            )
            if bad_param_cols:
                errors.append(
                    f"solver_input/cldf/parameters.csv contains forbidden columns: {bad_param_cols}"
                )
            extra_param_cols = sorted(raw_param_cols - param_cols)
            if extra_param_cols:
                errors.append(
                    f"solver_input/cldf/parameters.csv contains undeclared raw CSV columns: {extra_param_cols}"
                )
            for row in ds["ParameterTable"]:
                pid = _safe_str(row.get("ID")).strip()
                pname = _safe_str(row.get("Name")).strip()
                concept_ids.add(pid)
                if not _BLIND_CONCEPT_ID_RE.fullmatch(pid):
                    errors.append(f"Non-opaque ParameterTable ID in solver_input: {pid!r}")
                if pname != pid:
                    errors.append(
                        f"ParameterTable Name leaks gloss for {pid!r}: got Name={pname!r}"
                    )

            form_cols = {c.name for c in ds["FormTable"].tableSchema.columns}
            raw_form_cols = _physical_csv_header("forms.csv")
            bad_form_cols = sorted(
                (form_cols | raw_form_cols)
                & {
                    "Cognateset_ID",
                    "Loan",
                    "Borrowing",
                    "Partial_Cognacy",
                    "Cognacy",
                    "Etymon_ID",
                }
            )
            if bad_form_cols:
                errors.append(
                    f"solver_input/cldf/forms.csv contains forbidden columns: {bad_form_cols}"
                )
            extra_form_cols = sorted(raw_form_cols - form_cols)
            if extra_form_cols:
                errors.append(
                    f"solver_input/cldf/forms.csv contains undeclared raw CSV columns: {extra_form_cols}"
                )
            for row in ds["FormTable"]:
                form_count += 1
                segs = row.get("Segments") or ()
                if isinstance(segs, str):
                    segs = segs.split()
                for tok in segs:
                    norm_tok = unicodedata.normalize("NFC", str(tok))
                    observed_tokens.add(norm_tok)
                    stripped_tok = norm_tok.lstrip("ˈˌ")
                    if stripped_tok:
                        observed_tokens.add(stripped_tok)

            par_csv_exists = (cldf_dir / "paradigms.csv").is_file()
            try:
                par_table = ds["paradigms.csv"]
            except KeyError:
                par_table = None
            if manifest is not None and not manifest.include_paradigms and (par_csv_exists or par_table is not None):
                errors.append(
                    "blind_manifest.json sets include_paradigms=False but paradigms.csv exists under solver_input/cldf/"
                )
            if par_table is not None:
                par_cols = {c.name for c in par_table.tableSchema.columns}
                raw_par_cols = _physical_csv_header("paradigms.csv")
                bad_par_cols = sorted(
                    (par_cols | raw_par_cols)
                    & {"Etymon_ID", "Cognateset_ID", "Loan", "Borrowing"}
                )
                if bad_par_cols:
                    errors.append(
                        f"solver_input/cldf/paradigms.csv contains forbidden columns: {bad_par_cols}"
                    )
                extra_par_cols = sorted(raw_par_cols - par_cols)
                if extra_par_cols:
                    errors.append(
                        f"solver_input/cldf/paradigms.csv contains undeclared raw CSV columns: {extra_par_cols}"
                    )
                for row in par_table:
                    segs = row.get("Segments") or ()
                    if isinstance(segs, str):
                        segs = segs.split()
                    for tok in segs:
                        norm_tok = unicodedata.normalize("NFC", str(tok))
                        observed_tokens.add(norm_tok)
                        stripped_tok = norm_tok.lstrip("ˈˌ")
                        if stripped_tok:
                            observed_tokens.add(stripped_tok)
            elif par_csv_exists:
                raw_par_cols = _physical_csv_header("paradigms.csv")
                bad_par_cols = sorted(
                    raw_par_cols & {"Etymon_ID", "Cognateset_ID", "Loan", "Borrowing"}
                )
                if bad_par_cols:
                    errors.append(
                        f"solver_input/cldf/paradigms.csv contains forbidden columns: {bad_par_cols}"
                    )
                errors.append(
                    "solver_input/cldf/paradigms.csv exists on disk without Wordlist-metadata.json declaration"
                )
            elif manifest is not None and manifest.include_paradigms:
                errors.append(
                    "blind_manifest.json sets include_paradigms=True but paradigms.csv is missing"
                )
        except Exception as exc:
            errors.append(f"Could not inspect solver_input/cldf via pycldf: {exc}")

    for file_path in all_files:
        rel = file_path.relative_to(solver_dir).as_posix()
        try:
            text = file_path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            errors.append(f"Non-UTF8 binary file under solver_input/: {rel}")
            continue
        for label, pattern in _FORBIDDEN_SOLVER_TEXT_PATTERNS:
            match = pattern.search(text)
            if match is not None:
                errors.append(
                    f"Leaked {label} ({match.group(0)!r}) in solver_input/{rel}"
                )
        text_low = text.lower()
        for preset_tok in _SPECIFIC_PRESET_TOKENS:
            if preset_tok in text_low:
                errors.append(
                    f"Leaked preset name {preset_tok!r} in solver_input/{rel}"
                )

    leaf_pc_path = solver_dir / "leaf_phoneme_classes.json"
    has_leaf_pc = leaf_pc_path.is_file()
    if has_leaf_pc:
        try:
            pc_spec = load_phoneme_classes_file(leaf_pc_path)
            class_members = {
                unicodedata.normalize("NFC", seg)
                for cls in pc_spec.resolved_classes()
                for seg in cls.members
            }
            phoneme_members = {
                unicodedata.normalize("NFC", entry.token)
                for entry in pc_spec.phonemes
            }
            leaked_segs = sorted((class_members | phoneme_members) - observed_tokens)
            if leaked_segs:
                errors.append(
                    f"leaf_phoneme_classes.json leaks non-leaf/unattested phonemes: {leaked_segs}"
                )
            scope_ids = sorted(
                {
                    nid
                    for item in (*pc_spec.classes, *pc_spec.phonemes)
                    for nid in item.scope_node_ids
                }
            )
            if scope_ids:
                errors.append(
                    f"leaf_phoneme_classes.json contains non-empty scope_node_ids: {scope_ids}"
                )
        except Exception as exc:
            errors.append(f"Invalid solver_input/leaf_phoneme_classes.json: {exc}")
    elif manifest is not None and manifest.has_leaf_phoneme_classes:
        errors.append(
            "blind_manifest.json sets has_leaf_phoneme_classes=True but leaf_phoneme_classes.json is missing"
        )

    report = ZeroLeakageAuditReport(
        bundle_root=str(root_dir),
        solver_input_dir=str(solver_dir),
        ok=(len(errors) == 0),
        errors=tuple(errors),
        checked_files=tuple(checked_files),
        taxon_count=len(taxon_ids),
        concept_count=len(concept_ids),
        form_count=form_count,
        has_leaf_phoneme_classes=has_leaf_pc,
        include_paradigms=bool(manifest.include_paradigms) if manifest is not None else False,
    )
    if raise_on_error and not report.ok:
        raise CLDFIngestionError(
            f"Zero-leakage audit failed for {solver_dir}: " + "; ".join(report.errors)
        )
    return report


def _restrict_phoneme_classes_to_tokens(
    spec: PhonemeClassFileSpec,
    allowed_tokens: set[str],
) -> PhonemeClassFileSpec:
    """Project a validated leaf phoneme-class file to the active solver-visible tokens."""
    filtered_classes: list[PhonemeClassDefinition] = []
    for cls in spec.classes:
        kept = tuple(
            tok for tok in cls.members if unicodedata.normalize("NFC", tok) in allowed_tokens
        )
        if kept:
            filtered_classes.append(
                PhonemeClassDefinition(
                    class_id=cls.class_id,
                    features=cls.features,
                    members=kept,
                    scope_node_ids=cls.scope_node_ids,
                    description=cls.description,
                )
            )
    filtered_phonemes = tuple(
        PhonemeEntrySpec(
            token=entry.token,
            classes=entry.classes,
            features=entry.features,
            scope_node_ids=entry.scope_node_ids,
        )
        for entry in spec.phonemes
        if unicodedata.normalize("NFC", entry.token) in allowed_tokens
    )
    return PhonemeClassFileSpec(
        schema_version=spec.schema_version,
        family_id=spec.family_id,
        classes=tuple(filtered_classes),
        phonemes=filtered_phonemes,
    )


def load_synthphylo_solver_input(
    bundle_path: str | Path,
    *,
    include_paradigms: bool = False,
) -> WordlistInput:
    """Solver-only entrypoint reading EXCLUSIVELY ``<bundle_root>/solver_input/``.

    Runs :func:`verify_zero_leakage_bundle` before ingestion and emits a strictly
    attested, zero-prior ``WordlistInput`` (``partial_priors=None``, ``prompt_priors=None``).
    Never reads or touches ``<bundle_root>/truth/``.
    """
    _, solver_dir = _resolve_solver_input_dir(bundle_path)
    verify_zero_leakage_bundle(solver_dir, raise_on_error=True)

    manifest = BlindSolverManifest.model_validate_json(
        (solver_dir / "blind_manifest.json").read_text(encoding="utf-8")
    )
    if include_paradigms and not manifest.include_paradigms:
        raise CLDFIngestionError(
            f"Bundle {manifest.dataset_id!r} was exported with include_paradigms=False; "
            "cannot load solver input with include_paradigms=True"
        )

    cldf_meta = solver_dir / "cldf" / "Wordlist-metadata.json"
    base_input = load_cldf_wordlist_input(
        cldf_meta,
        dataset_id=manifest.dataset_id,
        include_paradigms=include_paradigms,
        strip_dataset_prefix=True,
        leaf_phoneme_classes=None,
        partial_priors=None,
        prompt_priors=None,
    )

    leaf_pc_path = solver_dir / "leaf_phoneme_classes.json"
    leaf_pc: PhonemeClassFileSpec | None = None
    if leaf_pc_path.is_file():
        loaded_pc = load_phoneme_classes_file(leaf_pc_path)
        if not include_paradigms and manifest.include_paradigms:
            # Paired paradigm ablation on one identical bundle: project out paradigm-only tokens.
            visible: set[str] = set()
            for form in base_input.forms:
                for tok in form.segments:
                    tok_nfc = unicodedata.normalize("NFC", tok)
                    visible.add(tok_nfc)
                    stripped_tok = tok_nfc.lstrip("ˈˌ")
                    if stripped_tok:
                        visible.add(stripped_tok)
            leaf_pc = _restrict_phoneme_classes_to_tokens(loaded_pc, visible)
        else:
            leaf_pc = loaded_pc

    return WordlistInput(
        dataset_id=base_input.dataset_id,
        taxa=base_input.taxa,
        concept_ids=base_input.concept_ids,
        forms=base_input.forms,
        leaf_phoneme_classes=leaf_pc,
        include_paradigms=include_paradigms,
        paradigms=base_input.paradigms if include_paradigms else (),
        partial_priors=None,
        prompt_priors=None,
    )


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def _load_cldf_truth_tables(
    truth_dir: Path,
    bundle_root: Path,
    proto_lexicons: SynthPhyloProtoLexicons,
) -> SynthPhyloCldfTruth:
    cldf_truth_dir = truth_dir / "cldf_truth"
    if cldf_truth_dir.is_dir():
        trees: dict[str, str] = {}
        for row in _read_csv_rows(cldf_truth_dir / "trees.csv"):
            nwk = _safe_str(row.get("Newick")).strip()
            tid = _safe_str(row.get("ID")).strip()
            if nwk and tid:
                trees[tid] = nwk

        cognates: list[SynthPhyloCognateTruthRow] = []
        for row in _read_csv_rows(cldf_truth_dir / "cognates.csv"):
            cid = _safe_str(row.get("ID")).strip()
            fid = _safe_str(row.get("Form_ID")).strip()
            raw_fid = _safe_str(row.get("Raw_Form_ID")).strip() or fid
            cogset = _safe_str(row.get("Cognateset_ID")).strip()
            raw_etymon = _safe_str(row.get("Raw_Etymon_ID")).strip() or cogset
            seg_slice = _safe_str(row.get("Segment_Slice")).strip()
            if cid and fid and cogset and seg_slice:
                cognates.append(
                    SynthPhyloCognateTruthRow(
                        row_id=cid,
                        form_id=fid,
                        raw_form_id=raw_fid,
                        cognateset_id=cogset,
                        raw_etymon_id=raw_etymon,
                        segment_slice=seg_slice,
                        doubt=_as_bool(row.get("Doubt")),
                    )
                )

        forms_loans: list[SynthPhyloFormLoanTruthRow] = []
        for row in _read_csv_rows(cldf_truth_dir / "forms_loans.csv"):
            fid = _safe_str(row.get("Form_ID")).strip()
            raw_fid = _safe_str(row.get("Raw_Form_ID")).strip() or fid
            lid = _safe_str(row.get("Language_ID")).strip()
            raw_lid = _safe_str(row.get("Raw_Language_ID")).strip() or lid
            pid = _safe_str(row.get("Parameter_ID")).strip()
            segs_raw = _safe_str(row.get("Segments")).strip()
            segs = tuple(
                unicodedata.normalize("NFC", tok)
                for tok in segs_raw.split()
                if tok
            )
            if fid and lid and pid:
                forms_loans.append(
                    SynthPhyloFormLoanTruthRow(
                        form_id=fid,
                        raw_form_id=raw_fid,
                        language_id=lid,
                        raw_language_id=raw_lid,
                        parameter_id=pid,
                        is_loan=_as_bool(row.get("Loan")),
                        loan_event_id=_safe_str(row.get("Loan_Event_ID")).strip() or None,
                        segments=segs,
                    )
                )

        paradigms_etymons: list[SynthPhyloParadigmEtymonTruthRow] = []
        for row in _read_csv_rows(cldf_truth_dir / "paradigms_etymons.csv"):
            rid = _safe_str(row.get("ID")).strip()
            lid = _safe_str(row.get("Language_ID")).strip()
            raw_lid = _safe_str(row.get("Raw_Language_ID")).strip() or lid
            pid = _safe_str(row.get("Parameter_ID")).strip()
            cell_id = _safe_str(row.get("Cell_ID")).strip()
            raw_cell_id = _safe_str(row.get("Raw_Cell_ID")).strip() or cell_id
            etymon = _safe_str(row.get("Etymon_ID")).strip()
            raw_etymon = _safe_str(row.get("Raw_Etymon_ID")).strip() or etymon
            if rid and lid and pid and cell_id and etymon:
                paradigms_etymons.append(
                    SynthPhyloParadigmEtymonTruthRow(
                        row_id=rid,
                        language_id=lid,
                        raw_language_id=raw_lid,
                        parameter_id=pid,
                        cell_id=cell_id,
                        raw_cell_id=raw_cell_id,
                        is_citation=_as_bool(row.get("Is_Citation")),
                        etymon_id=etymon,
                        raw_etymon_id=raw_etymon,
                    )
                )

        return SynthPhyloCldfTruth(
            trees=trees,
            cognates=tuple(cognates),
            forms_loans=tuple(forms_loans),
            paradigms_etymons=tuple(paradigms_etymons),
        )

    # Legacy v1 bundle fallback: populate from <bundle_root>/cldf/
    legacy_cldf_dir = bundle_root / "cldf"
    if not legacy_cldf_dir.is_dir():
        return SynthPhyloCldfTruth()

    trees = {}
    for row in _read_csv_rows(legacy_cldf_dir / "trees.csv"):
        nwk = _safe_str(row.get("Newick")).strip()
        tid = _safe_str(row.get("ID")).strip()
        if nwk and tid:
            trees[tid] = nwk

    cognates = []
    for row in _read_csv_rows(legacy_cldf_dir / "cognates.csv"):
        cid = _safe_str(row.get("ID")).strip()
        fid = _safe_str(row.get("Form_ID")).strip()
        cogset = _safe_str(row.get("Cognateset_ID")).strip()
        seg_slice = _safe_str(row.get("Segment_Slice")).strip()
        if cid and fid and cogset and seg_slice:
            cognates.append(
                SynthPhyloCognateTruthRow(
                    row_id=cid,
                    form_id=fid,
                    raw_form_id=proto_lexicons.blind_form_id_map.get(fid, fid),
                    cognateset_id=cogset,
                    raw_etymon_id=proto_lexicons.blind_cognateset_map.get(cogset, cogset),
                    segment_slice=seg_slice,
                    doubt=_as_bool(row.get("Doubt")),
                )
            )

    forms_loans = []
    for row in _read_csv_rows(legacy_cldf_dir / "forms.csv"):
        fid = _safe_str(row.get("ID")).strip()
        lid = _safe_str(row.get("Language_ID")).strip()
        pid = _safe_str(row.get("Parameter_ID")).strip()
        segs = tuple(
            unicodedata.normalize("NFC", tok)
            for tok in _safe_str(row.get("Segments")).split()
            if tok
        )
        if fid and lid and pid:
            forms_loans.append(
                SynthPhyloFormLoanTruthRow(
                    form_id=fid,
                    raw_form_id=proto_lexicons.blind_form_id_map.get(fid, fid),
                    language_id=lid,
                    raw_language_id=proto_lexicons.blind_leaf_id_map.get(lid, lid),
                    parameter_id=pid,
                    is_loan=_as_bool(row.get("Loan")),
                    loan_event_id=None,
                    segments=segs,
                )
            )

    return SynthPhyloCldfTruth(
        trees=trees,
        cognates=tuple(cognates),
        forms_loans=tuple(forms_loans),
        paradigms_etymons=(),
    )


def load_synthphylo_truth_bundle(
    bundle_path: str | Path,
    *,
    regime: str = DEFAULT_SYNTHPHYLO_REGIME,
    view: str = DEFAULT_SYNTHPHYLO_VIEW,
) -> SynthPhyloTruthBundle:
    """Evaluator-only loader reading ``<bundle_root>/truth/`` (supports blind v1.1 & legacy v1)."""
    requested = Path(bundle_path).expanduser().resolve()
    if requested.name == "truth" and requested.is_dir():
        truth_dir = requested
        bundle_root = requested.parent
    elif (requested / "truth").is_dir():
        bundle_root = requested
        truth_dir = requested / "truth"
    else:
        raise CLDFIngestionError(
            f"SynthPhylo truth directory not found under {requested}"
        )

    proto_path = truth_dir / "proto_lexicons.json"
    rules_path = truth_dir / "branch_rules.json"
    events_path = truth_dir / "events.json"
    traces_path = truth_dir / "derivation_traces.json"
    paradigms_path = truth_dir / "paradigms.json"

    for req_path in (proto_path, rules_path, events_path, traces_path):
        if not req_path.is_file():
            raise CLDFIngestionError(f"Missing required SynthPhylo truth file: {req_path}")

    try:
        proto_lexicons = SynthPhyloProtoLexicons.model_validate_json(
            proto_path.read_text(encoding="utf-8")
        )
        branch_rules = SynthPhyloBranchRulesFile.model_validate_json(
            rules_path.read_text(encoding="utf-8")
        )
        events = SynthPhyloEventsFile.model_validate_json(
            events_path.read_text(encoding="utf-8")
        )
        derivation_traces = SynthPhyloDerivationTracesFile.model_validate_json(
            traces_path.read_text(encoding="utf-8")
        )
    except Exception as exc:
        raise CLDFIngestionError(
            f"Failed parsing SynthPhylo truth JSON under {truth_dir}: {exc}"
        ) from exc

    family_id = proto_lexicons.family_id
    for label, art_fid in (
        ("branch_rules.json", branch_rules.family_id),
        ("events.json", events.family_id),
        ("derivation_traces.json", derivation_traces.family_id),
    ):
        if art_fid != family_id:
            raise CLDFIngestionError(
                f"truth/{label} family_id ({art_fid!r}) != proto_lexicons.family_id ({family_id!r})"
            )

    paradigms: SynthPhyloParadigmsFile | None = None
    if paradigms_path.is_file():
        try:
            paradigms = SynthPhyloParadigmsFile.model_validate_json(
                paradigms_path.read_text(encoding="utf-8")
            )
        except Exception as exc:
            raise CLDFIngestionError(
                f"Invalid truth/paradigms.json at {paradigms_path}: {exc}"
            ) from exc

    rule_extensions: SynthPhyloRuleExtensions | None = None
    rule_ext_path = truth_dir / "rule_extensions.json"
    if rule_ext_path.is_file():
        try:
            rule_extensions = SynthPhyloRuleExtensions.model_validate_json(
                rule_ext_path.read_text(encoding="utf-8")
            )
        except Exception as exc:
            raise CLDFIngestionError(
                f"Invalid truth/rule_extensions.json at {rule_ext_path}: {exc}"
            ) from exc
        if rule_extensions.family_id != family_id:
            raise CLDFIngestionError(
                f"truth/rule_extensions.json family_id ({rule_extensions.family_id!r}) != "
                f"proto_lexicons.family_id ({family_id!r})"
            )

    manifest: SynthPhyloManifest | None = None
    for cand_manifest in (
        truth_dir / "generation_manifest.json",
        bundle_root / "generation_manifest.json",
    ):
        if cand_manifest.is_file():
            try:
                manifest = SynthPhyloManifest.model_validate_json(
                    cand_manifest.read_text(encoding="utf-8")
                )
            except Exception as exc:
                raise CLDFIngestionError(
                    f"Invalid generation_manifest.json at {cand_manifest}: {exc}"
                ) from exc
            break

    tree_newick = proto_lexicons.newick
    for cand_tree in (truth_dir / "tree.nwk", bundle_root / "tree.nwk"):
        if cand_tree.is_file():
            text = cand_tree.read_text(encoding="utf-8").strip()
            if text:
                tree_newick = text
                break

    full_pc: PhonemeClassFileSpec | None = None
    for cand_pc in (
        truth_dir / "full_phoneme_classes.json",
        bundle_root / "phoneme_classes.json",
    ):
        if cand_pc.is_file():
            try:
                full_pc = load_phoneme_classes_file(cand_pc)
            except Exception as exc:
                raise CLDFIngestionError(
                    f"Invalid phoneme classes at {cand_pc}: {exc}"
                ) from exc
            break

    oracle_summary: SynthPhyloOracleSummary | None = None
    for cand_oracle in (
        truth_dir / "identifiability_oracle.json",
        bundle_root / "identifiability_oracle.json",
    ):
        if cand_oracle.is_file():
            oracle_summary = _parse_oracle_summary(
                cand_oracle,
                expected_family_id=family_id,
                regime=regime,
                view=view,
            )
            break

    cldf_truth = _load_cldf_truth_tables(truth_dir, bundle_root, proto_lexicons)

    blind_dataset_id: str | None = (
        manifest.blind_dataset_id if manifest is not None else None
    )
    if blind_dataset_id is None:
        blind_manifest_path = bundle_root / "solver_input" / "blind_manifest.json"
        if blind_manifest_path.is_file():
            try:
                bm_obj = json.loads(blind_manifest_path.read_text(encoding="utf-8"))
                raw_bm_did = bm_obj.get("dataset_id")
                if isinstance(raw_bm_did, str) and raw_bm_did.strip():
                    blind_dataset_id = raw_bm_did.strip()
            except Exception:
                pass

    return SynthPhyloTruthBundle(
        bundle_root=str(bundle_root),
        truth_dir=str(truth_dir),
        family_id=family_id,
        blind_dataset_id=blind_dataset_id,
        tree_newick=tree_newick,
        manifest=manifest,
        proto_lexicons=proto_lexicons,
        branch_rules=branch_rules,
        rule_extensions=rule_extensions,
        events=events,
        derivation_traces=derivation_traces,
        paradigms=paradigms,
        full_phoneme_classes=full_pc,
        oracle_summary=oracle_summary,
        cldf_truth=cldf_truth,
    )


__all__ = [
    "DEFAULT_K_MAX_ALTERNATIVES",
    "DEFAULT_SYNTHPHYLO_REGIME",
    "DEFAULT_SYNTHPHYLO_VIEW",
    "SYNTHPHYLO_BLIND_INPUT_SCHEMA_VERSION",
    "SYNTHPHYLO_MANIFEST_SCHEMA_VERSION",
    "SYNTHPHYLO_ORACLE_SCHEMA_VERSION",
    "SYNTHPHYLO_TRUTH_SCHEMA_VERSION",
    "SYNTHPHYLO_TRUTH_SCHEMA_VERSION_V1_1",
    "BlindSolverManifest",
    "SynthPhyloBranchRule",
    "SynthPhyloBranchRulesFile",
    "SynthPhyloCldfTruth",
    "SynthPhyloCognateTruthRow",
    "SynthPhyloDerivationEdge",
    "SynthPhyloDerivationTracesFile",
    "SynthPhyloEventsFile",
    "SynthPhyloFormLoanTruthRow",
    "SynthPhyloLoadResult",
    "SynthPhyloManifest",
    "SynthPhyloMorphemeSlice",
    "SynthPhyloOracleNodeConceptSummary",
    "SynthPhyloOracleSummary",
    "SynthPhyloOracleViewSummary",
    "SynthPhyloParadigmComparison",
    "SynthPhyloParadigmEtymonTruthRow",
    "SynthPhyloParadigmTruthRecord",
    "SynthPhyloParadigmsFile",
    "SynthPhyloProtoForm",
    "SynthPhyloProtoLexicons",
    "SynthPhyloRuleExtensionRecord",
    "SynthPhyloRuleExtensions",
    "SynthPhyloSimulationEvent",
    "SynthPhyloTruthBundle",
    "SynthPhyloViewValidity",
    "ZeroLeakageAuditReport",
    "compute_cldf_directory_sha256",
    "load_synthphylo_bundle",
    "load_synthphylo_solver_input",
    "load_synthphylo_truth_bundle",
    "verify_workbench_payload_parity",
    "verify_zero_leakage_bundle",
]
