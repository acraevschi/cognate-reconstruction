"""Mutable, node-local state used only by deterministic tool adapters."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

from cognate_reconstruction.agent.error_codes import ToolInputError
from cognate_reconstruction.agent.holdout import (
    DEFAULT_HELD_OUT_SHARE,
    ConceptSplit,
    split_concepts,
)
from cognate_reconstruction.alignment.protocol import AlignmentProvider
from cognate_reconstruction.alignment.short_ids import (
    format_aln_overlay_id,
    format_hypothesis_id,
    format_seg_overlay_id,
)
from cognate_reconstruction.rules.engine import RuleEngine
from cognate_reconstruction.schemas.phoneme_classes import (
    PHONEME_CLASS_MODES,
    PhonemeClassDefinition,
    PhonemeClassFileSpec,
    PhonemeClassRegistry,
)
from cognate_reconstruction.schemas.rules import AnchorPolicy
from cognate_reconstruction.schemas.lexicon import LanguageLexicon, LexicalForm
from cognate_reconstruction.schemas.lexicon import ConceptMetadata
from cognate_reconstruction.schemas.traversal import NodeEvidence, build_topology_tree
from cognate_reconstruction.tree import TreeNode, assign_node_ids

from cognate_reconstruction.schemas.inventory import AlignmentOverride
from cognate_reconstruction.schemas.beam import NodeBeamState
from cognate_reconstruction.traversal.beam import BeamPolicy

from .schemas import (
    CommittedHypothesis,
    PriorNodeInventory,
    PriorNodeReconstruction,
    TestProtoAssemblyResult,
    TestRuleCascadeResult,
    TestSoundLawResult,
)

ALLOWED_REPORT_EXTENSIONS: frozenset[str] = frozenset(
    {"assembly_provenance", "context_association"}
)
_COMPACT_SEG_KEY_RE = re.compile(r"^m([1-9]\d*)$")
_COMPACT_ALN_KEY_RE = re.compile(r"^a([1-9]\d*)$")
_COMPACT_HYP_KEY_RE = re.compile(r"^h([1-9]\d*)$")
_LEGACY_ALIGNMENT_OVERRIDE_FIELD_ORDER: tuple[str, ...] = (
    "analysis_ids",
    "unit_id",
    "concept_id",
    "rows",
    "joins_set_id",
    "rationale",
)


@dataclass
class AgentContext:
    node_id: str
    child_lexicons: tuple[LanguageLexicon, ...]
    aligner: AlignmentProvider
    anchors: tuple[LexicalForm, ...] = ()
    anchor_policy: AnchorPolicy = AnchorPolicy.ADVISORY
    anchor_match_factor: float = 100.0
    evidence: tuple[NodeEvidence, ...] = ()
    concepts: tuple[ConceptMetadata, ...] = ()
    tree: object | None = None
    # Read-only hypotheses committed at nodes already completed in this run.
    # They are prior claims, never evidence, and never influence scoring.
    prior_reconstructions: tuple[PriorNodeReconstruction, ...] = ()
    prior_inventories: tuple[PriorNodeInventory, ...] = ()
    rule_engine: RuleEngine = field(default_factory=RuleEngine)
    overlays: dict[str, dict[str, LexicalForm]] = field(default_factory=dict)
    # Alignment overlays are the same shape as segmentation overlays one level
    # up: immutable, ID'd, session-local, never crossing a node boundary and
    # never entering a checkpoint. Nothing a model does to an alignment persists.
    alignment_overlays: dict[str, dict[str, AlignmentOverride]] = field(
        default_factory=dict
    )
    validations: dict[str, TestSoundLawResult] = field(default_factory=dict)
    cascade_validations: dict[str, TestRuleCascadeResult] = field(default_factory=dict)
    assembly_validations: dict[str, TestProtoAssemblyResult] = field(
        default_factory=dict
    )
    # Session-only immutable serialized hypotheses; never checkpointed or seeded.
    inventory_hypotheses: dict = field(default_factory=dict)
    unit_alignment_cache: dict = field(default_factory=dict)
    # Compact monotonic ID allocators and legacy SHA-256 alias maps for replay.
    _overlay_counter: int = 0
    _overlay_key_to_id: dict[str, str] = field(default_factory=dict)
    _legacy_overlay_aliases: dict[str, str] = field(default_factory=dict)
    _alignment_overlay_counter: int = 0
    _alignment_overlay_key_to_id: dict[str, str] = field(default_factory=dict)
    _legacy_alignment_overlay_aliases: dict[str, str] = field(default_factory=dict)
    _hypothesis_counter: int = 0
    _hypothesis_key_to_id: dict[str, str] = field(default_factory=dict)
    child_beams: tuple[NodeBeamState, ...] = ()
    tied_confidence_threshold: float | None = None
    survey_child_beam_top_k: int | None = None
    beam_policy: BeamPolicy = field(default_factory=BeamPolicy)
    report_extensions: frozenset[str] = field(default_factory=frozenset)
    phoneme_class_mode: str = "off"
    file_phoneme_classes: PhonemeClassFileSpec | None = None
    latest_model_phoneme_classes: tuple[PhonemeClassDefinition, ...] = ()
    commit: CommittedHypothesis | None = None
    held_out_share: float = DEFAULT_HELD_OUT_SHARE
    # Derived, never supplied: the split is a function of the node ID and the
    # children's concepts, which is what makes it survive a resume unchanged.
    concept_split: ConceptSplit = field(init=False)

    def __post_init__(self) -> None:
        if isinstance(self.tree, TreeNode):
            self.tree = build_topology_tree(self.tree, assign_node_ids(self.tree))
        ids = [lexicon.variety_id for lexicon in self.child_lexicons]
        if len(ids) < 2 or len(ids) != len(set(ids)):
            raise ValueError("an agent context needs at least two distinct children")
        if (
            isinstance(self.anchor_match_factor, bool)
            or not isinstance(self.anchor_match_factor, (int, float))
            or not math.isfinite(self.anchor_match_factor)
            or self.anchor_match_factor < 1.0
        ):
            raise ValueError("anchor_match_factor must be finite and at least 1")
        self.anchor_match_factor = float(self.anchor_match_factor)
        if self.tied_confidence_threshold is not None and (
            isinstance(self.tied_confidence_threshold, bool)
            or not math.isfinite(self.tied_confidence_threshold)
            or not (0.0 <= self.tied_confidence_threshold <= 1.0)
        ):
            raise ValueError("tied_confidence_threshold must be in [0, 1]")
        if self.survey_child_beam_top_k is not None and (
            isinstance(self.survey_child_beam_top_k, bool)
            or not isinstance(self.survey_child_beam_top_k, int)
            or self.survey_child_beam_top_k < 1
        ):
            raise ValueError("survey_child_beam_top_k must be a positive integer or None")
        if not isinstance(self.beam_policy, BeamPolicy):
            raise ValueError("beam_policy must be a BeamPolicy instance")
        normalized_threshold = (
            None
            if self.tied_confidence_threshold == 0.0
            else (
                float(self.tied_confidence_threshold)
                if self.tied_confidence_threshold is not None
                else None
            )
        )
        if self.tied_confidence_threshold is not None:
            if (
                self.beam_policy.tied_confidence_threshold is not None
                and self.beam_policy.tied_confidence_threshold != normalized_threshold
            ):
                raise ValueError(
                    "tied_confidence_threshold disagrees with beam_policy.tied_confidence_threshold"
                )
            if self.beam_policy.tied_confidence_threshold is None and normalized_threshold is not None:
                self.beam_policy = replace(
                    self.beam_policy,
                    tied_confidence_threshold=normalized_threshold,
                )
        elif self.beam_policy.tied_confidence_threshold is not None:
            self.tied_confidence_threshold = self.beam_policy.tied_confidence_threshold
        if self.survey_child_beam_top_k is not None:
            if (
                self.beam_policy.survey_child_beam_top_k is not None
                and self.beam_policy.survey_child_beam_top_k != self.survey_child_beam_top_k
            ):
                raise ValueError(
                    "survey_child_beam_top_k disagrees with beam_policy.survey_child_beam_top_k"
                )
            if self.beam_policy.survey_child_beam_top_k is None:
                self.beam_policy = replace(
                    self.beam_policy,
                    survey_child_beam_top_k=self.survey_child_beam_top_k,
                )
        elif self.beam_policy.survey_child_beam_top_k is not None:
            self.survey_child_beam_top_k = self.beam_policy.survey_child_beam_top_k
        if isinstance(self.report_extensions, (str, bytes)):
            raise ValueError(
                "report_extensions must be a collection of extension names, not a bare string"
            )
        self.report_extensions = frozenset(self.report_extensions)
        unknown_extensions = sorted(self.report_extensions - ALLOWED_REPORT_EXTENSIONS)
        if unknown_extensions:
            raise ValueError(
                f"unknown report extensions: {unknown_extensions}; "
                f"allowed: {sorted(ALLOWED_REPORT_EXTENSIONS)}"
            )
        if self.phoneme_class_mode not in PHONEME_CLASS_MODES:
            raise ValueError(
                f"phoneme_class_mode must be one of {PHONEME_CLASS_MODES}; "
                f"got {self.phoneme_class_mode!r}"
            )
        if self.phoneme_class_mode == "file" and self.file_phoneme_classes is None:
            raise ValueError(
                "file_phoneme_classes is required when phoneme_class_mode='file'"
            )
        self.concept_split = split_concepts(
            self.node_id,
            (form.concept_id for form in self.all_forms),
            held_out_share=self.held_out_share,
        )
        # Keep monotonic compact counters above any pre-seeded overlay/hypothesis keys.
        for key in self.overlays:
            match = _COMPACT_SEG_KEY_RE.match(str(key))
            if match:
                self._overlay_counter = max(self._overlay_counter, int(match.group(1)))
        for key in self.alignment_overlays:
            match = _COMPACT_ALN_KEY_RE.match(str(key))
            if match:
                self._alignment_overlay_counter = max(
                    self._alignment_overlay_counter, int(match.group(1))
                )
        for key in self.inventory_hypotheses:
            match = _COMPACT_HYP_KEY_RE.match(str(key))
            if match:
                self._hypothesis_counter = max(
                    self._hypothesis_counter, int(match.group(1))
                )

    @property
    def child_ids(self) -> tuple[str, ...]:
        return tuple(lexicon.variety_id for lexicon in self.child_lexicons)

    @property
    def all_forms(self) -> tuple[LexicalForm, ...]:
        return tuple(form for lexicon in self.child_lexicons for form in lexicon.forms)

    @property
    def available_lexicons(self) -> tuple[LanguageLexicon, ...]:
        """Every node this session can see, for counting attestation.

        Falls back to the active children when no evidence set was supplied. A
        traversal always supplies one — it holds every observed leaf and every
        node already reconstructed — but a context built directly still has
        children, and reporting "attested in 0 of 0 nodes" for a segment the
        children plainly show would be a worse answer than a narrow one.
        """
        if self.evidence:
            return tuple(item.lexicon for item in self.evidence)
        return self.child_lexicons

    @property
    def active_anchors(self) -> tuple[LexicalForm, ...]:
        """Anchors available to deterministic tools under the selected policy."""
        if self.anchor_policy is AnchorPolicy.IGNORE:
            return ()
        return self.anchors

    def active_phoneme_class_registry(
        self,
        extra_classes: Sequence[PhonemeClassDefinition] = (),
    ) -> PhonemeClassRegistry:
        """Build the node-active phoneme-class registry for the current mode."""
        if self.phoneme_class_mode == "off":
            return PhonemeClassRegistry(
                (),
                node_id=self.node_id,
                child_ids=self.child_ids,
            )
        if self.phoneme_class_mode == "file":
            resolved = (
                self.file_phoneme_classes.resolved_classes()
                if self.file_phoneme_classes is not None
                else ()
            )
            return PhonemeClassRegistry(
                resolved,
                node_id=self.node_id,
                child_ids=self.child_ids,
            )
        merged_by_id: dict[str, PhonemeClassDefinition] = {
            defn.class_id: defn for defn in self.latest_model_phoneme_classes
        }
        for defn in extra_classes:
            merged_by_id[defn.class_id] = defn
        return PhonemeClassRegistry(
            tuple(merged_by_id.values()),
            node_id=self.node_id,
            child_ids=self.child_ids,
        )

    def parser_phoneme_classes(
        self,
        extra_classes: Sequence[PhonemeClassDefinition] = (),
    ) -> dict[str, tuple[str, ...]] | None:
        """Return `{class_id: members}` for parser calls, or `None` when mode is `off`."""
        if self.phoneme_class_mode == "off":
            return None
        return self.active_phoneme_class_registry(extra_classes).as_parser_map()

    def attested_glyphs(self, overlay_id: str | None = None) -> frozenset[str]:
        """All distinct segment/grapheme tokens attested in active child lexicons."""
        glyphs: set[str] = set()
        for child_id in self.child_ids:
            lexicon = self.lexicon(child_id, overlay_id)
            for form in lexicon.forms:
                for token in form.segments:
                    if token:
                        glyphs.add(token)
        return frozenset(glyphs)

    def evidence_lexicon(
        self,
        node_id: str,
        overlay_id: str | None = None,
    ) -> LanguageLexicon:
        if node_id in self.child_ids:
            return self.lexicon(node_id, overlay_id)
        try:
            return next(item.lexicon for item in self.evidence if item.node_id == node_id)
        except StopIteration as error:
            raise ToolInputError(
                f"unknown or unavailable evidence node {node_id!r}",
                code="unknown-node",
            ) from error

    def resolve_overlay_id(self, overlay_id: str | None) -> str | None:
        """Resolve a compact ``m<n>`` or legacy ``seg-<12hex>`` segmentation overlay ID."""
        if overlay_id is None:
            return None
        if overlay_id in self.overlays:
            return overlay_id
        return self._legacy_overlay_aliases.get(overlay_id, overlay_id)

    def resolve_alignment_overlay_id(self, overlay_id: str | None) -> str | None:
        """Resolve a compact ``a<n>`` or legacy ``aln-<12hex>`` alignment overlay ID."""
        if overlay_id is None:
            return None
        if overlay_id in self.alignment_overlays:
            return overlay_id
        return self._legacy_alignment_overlay_aliases.get(overlay_id, overlay_id)

    def register_overlay_alias(self, alias: str, overlay_id: str) -> None:
        """Bind a historical segmentation overlay ID (e.g. ``seg-<12hex>``) to ``overlay_id``."""
        if alias and overlay_id and alias != overlay_id:
            self._legacy_overlay_aliases[alias] = overlay_id

    def register_alignment_overlay_alias(self, alias: str, overlay_id: str) -> None:
        """Bind a historical alignment overlay ID (e.g. ``aln-<12hex>``) to ``overlay_id``."""
        if alias and overlay_id and alias != overlay_id:
            self._legacy_alignment_overlay_aliases[alias] = overlay_id

    def allocate_hypothesis_id(self, handle_key: str) -> str:
        """Return a deterministic compact ``h<n>`` handle deduplicated by ``handle_key``."""
        existing = self._hypothesis_key_to_id.get(handle_key)
        if existing is not None:
            return existing
        self._hypothesis_counter += 1
        handle = format_hypothesis_id(self._hypothesis_counter)
        self._hypothesis_key_to_id[handle_key] = handle
        return handle

    def forms_for_overlay(self, overlay_id: str | None) -> dict[str, LexicalForm]:
        forms = {form.form_id: form for form in self.all_forms}
        if overlay_id is None:
            return forms
        resolved = self.resolve_overlay_id(overlay_id)
        try:
            forms.update(self.overlays[resolved])
        except KeyError as error:
            raise ToolInputError(
                f"unknown segmentation overlay {overlay_id!r}",
                code="unknown-overlay",
            ) from error
        return forms

    def lexicon(self, child_id: str, overlay_id: str | None = None) -> LanguageLexicon:
        try:
            original = next(
                lexicon for lexicon in self.child_lexicons if lexicon.variety_id == child_id
            )
        except StopIteration as error:
            raise ToolInputError(
                f"unknown child {child_id!r}",
                code="unknown-node",
            ) from error
        forms = self.forms_for_overlay(overlay_id)
        return original.model_copy(
            update={"forms": tuple(forms[form.form_id] for form in original.forms)}
        )

    def store_overlay(
        self,
        forms: tuple[LexicalForm, ...],
        *,
        base_overlay_id: str | None,
    ) -> str:
        resolved_base = self.resolve_overlay_id(base_overlay_id)
        base = dict(self.overlays.get(resolved_base, {})) if resolved_base else {}
        base.update({form.form_id: form for form in forms})
        material = "\n".join(
            f"{form_id}\t{form.model_dump_json()}"
            for form_id, form in sorted(base.items())
        )
        material_digest = hashlib.sha256(material.encode()).hexdigest()
        existing = self._overlay_key_to_id.get(material_digest)
        if existing is not None:
            self.overlays[existing] = base
            return existing
        self._overlay_counter += 1
        overlay_id = format_seg_overlay_id(self._overlay_counter)
        legacy_id = f"seg-{material_digest[:12]}"
        self.overlays[overlay_id] = base
        self._overlay_key_to_id[material_digest] = overlay_id
        self._legacy_overlay_aliases[legacy_id] = overlay_id
        return overlay_id

    def alignment_overrides(
        self,
        overlay_id: str | None,
    ) -> tuple[AlignmentOverride, ...]:
        """Every override an alignment overlay carries, in concept order."""
        if overlay_id is None:
            return ()
        resolved = self.resolve_alignment_overlay_id(overlay_id)
        try:
            overrides = self.alignment_overlays[resolved]
        except KeyError as error:
            raise ToolInputError(
                f"unknown alignment overlay {overlay_id!r}",
                code="unknown-overlay",
            ) from error
        return tuple(overrides[concept_id] for concept_id in sorted(overrides))

    def store_alignment_overlay(
        self,
        overrides: tuple[AlignmentOverride, ...],
        *,
        base_overlay_id: str | None,
    ) -> str:
        """Record one immutable alignment overlay and return its compact ``a<n>`` ID.

        Cumulative over a base, exactly as `store_overlay` is: a session that
        repairs three concepts in three calls ends with one overlay carrying all
        three, so a commit cites one ID rather than reconciling several.
        """
        resolved_base = self.resolve_alignment_overlay_id(base_overlay_id)
        if resolved_base is not None and resolved_base not in self.alignment_overlays:
            raise ToolInputError(
                f"unknown alignment overlay {base_overlay_id!r}",
                code="unknown-overlay",
            )
        base = (
            dict(self.alignment_overlays[resolved_base])
            if resolved_base is not None
            else {}
        )
        base.update({(override.concept_id, override.unit_id or ""): override for override in overrides})
        ordered_items = sorted(base.items())
        canonical_material = "\n".join(
            json.dumps(
                override.model_dump(mode="json"),
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
            )
            for _, override in ordered_items
        )
        material_digest = hashlib.sha256(canonical_material.encode()).hexdigest()
        existing = self._alignment_overlay_key_to_id.get(material_digest)
        if existing is not None:
            self.alignment_overlays[existing] = base
            return existing
        self._alignment_overlay_counter += 1
        overlay_id = format_aln_overlay_id(self._alignment_overlay_counter)
        # Register both pre-rationale-first and current field-order legacy SHA-256 aliases
        # so historical banked trajectories replay seamlessly across schema field reorderings.
        legacy_pre_reorder_lines: list[str] = []
        for _, override in ordered_items:
            dumped = override.model_dump(mode="json")
            ordered_dict = {
                k: dumped[k]
                for k in _LEGACY_ALIGNMENT_OVERRIDE_FIELD_ORDER
                if k in dumped
            }
            for k, v in dumped.items():
                if k not in ordered_dict:
                    ordered_dict[k] = v
            legacy_pre_reorder_lines.append(
                json.dumps(ordered_dict, separators=(",", ":"), ensure_ascii=False)
            )
        legacy_pre_id = (
            f"aln-{hashlib.sha256(chr(10).join(legacy_pre_reorder_lines).encode()).hexdigest()[:12]}"
        )
        current_material = "\n".join(
            override.model_dump_json() for _, override in ordered_items
        )
        legacy_cur_id = f"aln-{hashlib.sha256(current_material.encode()).hexdigest()[:12]}"
        self.alignment_overlays[overlay_id] = base
        self._alignment_overlay_key_to_id[material_digest] = overlay_id
        self._legacy_alignment_overlay_aliases[legacy_pre_id] = overlay_id
        self._legacy_alignment_overlay_aliases[legacy_cur_id] = overlay_id
        return overlay_id

    def discard_alignment_overlay(self, overlay_id: str) -> None:
        """Roll back a freshly stored alignment overlay after validation refusal."""
        self.alignment_overlays.pop(overlay_id, None)
        for key, val in list(self._alignment_overlay_key_to_id.items()):
            if val == overlay_id:
                del self._alignment_overlay_key_to_id[key]
        for alias, val in list(self._legacy_alignment_overlay_aliases.items()):
            if val == overlay_id:
                del self._legacy_alignment_overlay_aliases[alias]
        if (
            self._alignment_overlay_counter > 0
            and overlay_id == format_aln_overlay_id(self._alignment_overlay_counter)
        ):
            self._alignment_overlay_counter -= 1
