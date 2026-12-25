"""Neutral composable lexical input schemas with 3-way epistemic provenance.

Decouples solver-visible inputs from held-out evaluation truth across:
- zero-prior blind benchmarks (all taxa/forms ``origin="attested"``),
- human-steered fieldwork workflows (``PartialStructuredPriors`` / ``InitialPromptPriors``), and
- hierarchical Stage-3 macro-family composition (mixing ``origin="llm_reconstructed"``
  promoted clades with ``origin="attested"`` isolates).
"""

from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Literal
import unicodedata

from pydantic import Field, field_serializer, field_validator, model_validator

from cognate_reconstruction.schemas.common import (
    MORPHOLOGICAL_BOUNDARY_TOKENS,
    NonEmptyStr,
    WorkbenchModel,
    sorted_token_set,
)
from cognate_reconstruction.schemas.lexicon import (
    FormProvenance,
    LanguageLexicon,
    LexicalForm,
)
from cognate_reconstruction.schemas.phoneme_classes import PhonemeClassFileSpec

WORDLIST_INPUT_SCHEMA_VERSION: Literal["wordlist-input-v1"] = "wordlist-input-v1"

TaxonOrigin = Literal["attested", "llm_reconstructed", "human_steered"]


class TaxonSpec(WorkbenchModel):
    """Input taxon descriptor with explicit 3-way epistemic provenance."""

    taxon_id: NonEmptyStr
    origin: TaxonOrigin = "attested"
    subsession_id: NonEmptyStr | None = None
    member_leaf_ids: tuple[NonEmptyStr, ...] = ()
    subsession_checkpoint_ref: NonEmptyStr | None = None
    promoted_inventory: tuple[NonEmptyStr, ...] = ()

    @field_validator("promoted_inventory", mode="after")
    @classmethod
    def _normalize_promoted_inventory_nfc(
        cls, value: tuple[str, ...]
    ) -> tuple[str, ...]:
        return tuple(unicodedata.normalize("NFC", token) for token in value)

    @model_validator(mode="after")
    def _validate_taxon_provenance(self) -> TaxonSpec:
        if self.origin == "llm_reconstructed":
            if self.subsession_id is None:
                raise ValueError(
                    "subsession_id is required when origin == 'llm_reconstructed'"
                )
            if len(self.member_leaf_ids) < 2:
                raise ValueError(
                    "llm_reconstructed clade must aggregate >= 2 member_leaf_ids"
                )
        else:
            if self.subsession_id is not None:
                raise ValueError(
                    "subsession_id is only allowed when origin == 'llm_reconstructed'"
                )
        if self.origin == "attested":
            if (
                self.member_leaf_ids
                or self.subsession_checkpoint_ref is not None
                or self.promoted_inventory
            ):
                raise ValueError(
                    "attested taxa must not carry sub-session metadata or promoted_inventory"
                )
        return self


class InputForm(WorkbenchModel):
    """Solver-visible surface or promoted proto-form (zero Cognateset_ID, zero Loan truth, zero Etymon_ID)."""

    form_id: NonEmptyStr
    taxon_id: NonEmptyStr
    concept_id: NonEmptyStr
    segments: tuple[NonEmptyStr, ...] = Field(min_length=1)
    pos: NonEmptyStr | None = None
    morphological_boundary_tokens: frozenset[str] = MORPHOLOGICAL_BOUNDARY_TOKENS
    origin: TaxonOrigin = "attested"
    candidate_rank: int | None = Field(default=None, ge=1)
    confidence: float | None = Field(default=None, gt=0.0, le=1.0)
    ambiguous_slots: dict[int, tuple[NonEmptyStr, ...]] = Field(default_factory=dict)
    witness_role: Literal["primary_proto", "relic_archaism"] | None = None
    witness_support_count: int | None = Field(default=None, ge=1)

    @field_validator("segments", mode="after")
    @classmethod
    def _normalize_segments_nfc(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        from cognate_reconstruction.phonology.features import (
            reattach_standalone_stress_tokens,
        )

        return reattach_standalone_stress_tokens(value)

    @field_validator("ambiguous_slots", mode="after")
    @classmethod
    def _normalize_ambiguous_slots_nfc(
        cls, value: dict[int, tuple[str, ...]]
    ) -> dict[int, tuple[str, ...]]:
        from cognate_reconstruction.phonology.features import (
            reattach_standalone_stress_tokens,
        )

        return {
            int(slot_idx): tuple(
                reattach_standalone_stress_tokens((opt,))[0] for opt in options
            )
            for slot_idx, options in value.items()
        }

    @field_serializer("morphological_boundary_tokens", when_used="json")
    def serialize_boundary_tokens(self, value: frozenset[str]) -> list[str]:
        return sorted_token_set(value)

    @model_validator(mode="after")
    def _validate_form_provenance(self) -> InputForm:
        if not self.morphological_boundary_tokens:
            raise ValueError("morphological_boundary_tokens must not be empty")
        if self.morphological_boundary_tokens - MORPHOLOGICAL_BOUNDARY_TOKENS:
            raise ValueError("only '+' and '-' are supported as morphological boundaries")
        if self.confidence is not None and not math.isfinite(self.confidence):
            raise ValueError("confidence must be finite")

        if self.origin == "attested":
            if any(
                val is not None and val != {}
                for val in (
                    self.candidate_rank,
                    self.confidence,
                    self.ambiguous_slots,
                    self.witness_role,
                    self.witness_support_count,
                )
            ):
                raise ValueError(
                    "attested InputForm must leave all hypothesis metadata fields None/empty"
                )
        elif self.origin == "llm_reconstructed":
            if (
                self.candidate_rank is None
                or self.confidence is None
                or self.witness_role is None
                or self.witness_support_count is None
            ):
                raise ValueError(
                    "llm_reconstructed InputForm requires candidate_rank, confidence, "
                    "witness_role, and witness_support_count"
                )
        for slot_idx, options in self.ambiguous_slots.items():
            if not (0 <= slot_idx < len(self.segments)):
                raise ValueError(
                    f"ambiguous_slots index {slot_idx} out of bounds for len={len(self.segments)}"
                )
            if len(options) < 2 or len(set(options)) < 2:
                raise ValueError(
                    f"ambiguous_slots[{slot_idx}] must specify >= 2 distinct merger options"
                )
        return self

    @property
    def phonetic_segments(self) -> tuple[str, ...]:
        """Return segments with structural morphological boundaries removed."""
        return tuple(
            s for s in self.segments if s not in self.morphological_boundary_tokens
        )

    def to_lexical_form(self, *, dataset_id: str | None = None) -> LexicalForm:
        """Convert to a cognate-free ``LexicalForm`` preserving segments, boundaries, and optional POS."""
        return LexicalForm(
            form_id=self.form_id,
            variety_id=self.taxon_id,
            concept_id=self.concept_id,
            segments=self.segments,
            pos=self.pos,
            cognate_set_id=None,
            cognate_memberships=(),
            analysis=None,
            morphological_boundary_tokens=self.morphological_boundary_tokens,
            provenance=FormProvenance(
                dataset_id=dataset_id,
                source_form_id=self.form_id,
                source_language_id=self.taxon_id,
                segment_source="Segments",
            ),
            beam_rank=self.candidate_rank if self.origin == "llm_reconstructed" else None,
            prior_probability=self.confidence if self.origin == "llm_reconstructed" else None,
        )


class ParadigmCellForm(WorkbenchModel):
    """Single inflected cell supplied ONLY when include_paradigms=True (zero Etymon_ID)."""

    cell_form_id: NonEmptyStr
    cell_id: NonEmptyStr
    is_citation: bool = False
    segments: tuple[NonEmptyStr, ...] = Field(min_length=1)
    morphological_boundary_tokens: frozenset[str] = MORPHOLOGICAL_BOUNDARY_TOKENS

    @field_validator("segments", mode="after")
    @classmethod
    def _normalize_segments_nfc(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        from cognate_reconstruction.phonology.features import (
            reattach_standalone_stress_tokens,
        )

        return reattach_standalone_stress_tokens(value)

    @field_serializer("morphological_boundary_tokens", when_used="json")
    def serialize_boundary_tokens(self, value: frozenset[str]) -> list[str]:
        return sorted_token_set(value)

    @model_validator(mode="after")
    def _validate_boundaries(self) -> ParadigmCellForm:
        if not self.morphological_boundary_tokens:
            raise ValueError("morphological_boundary_tokens must not be empty")
        if self.morphological_boundary_tokens - MORPHOLOGICAL_BOUNDARY_TOKENS:
            raise ValueError("only '+' and '-' are supported as morphological boundaries")
        return self


class LexemeParadigm(WorkbenchModel):
    """Inflectional paradigm for one ``(variety_id, concept_id)`` pair (zero Etymon_ID)."""

    variety_id: NonEmptyStr
    concept_id: NonEmptyStr
    citation_form_id: NonEmptyStr | None = None
    cells: tuple[ParadigmCellForm, ...] = Field(min_length=1)


class PartialStructuredPriors(WorkbenchModel):
    """Optional structured starting hints for human-steered linguist workflows (origin='human_steered')."""

    cognate_clusters: dict[NonEmptyStr, tuple[NonEmptyStr, ...]] = Field(
        default_factory=dict
    )
    initial_tree_newick: NonEmptyStr | None = None
    known_loan_form_ids: frozenset[NonEmptyStr] = frozenset()

    @field_serializer("known_loan_form_ids", when_used="json")
    def serialize_known_loans(self, value: frozenset[str]) -> list[str]:
        return sorted_token_set(value)


class InitialPromptPriors(WorkbenchModel):
    """Unstructured natural-language priors injected into Turn 1 for immediate LLM tool action."""

    free_text: NonEmptyStr
    source_label: NonEmptyStr = "user_cli"


class WordlistInput(WorkbenchModel):
    """Sole solver-visible lexical input contract (extra='forbid' enforces zero leakage)."""

    schema_version: Literal["wordlist-input-v1"] = WORDLIST_INPUT_SCHEMA_VERSION
    dataset_id: NonEmptyStr
    taxa: tuple[TaxonSpec, ...] = Field(min_length=2)
    concept_ids: tuple[NonEmptyStr, ...] = Field(min_length=10, max_length=300)
    forms: tuple[InputForm, ...] = Field(min_length=2)
    leaf_phoneme_classes: PhonemeClassFileSpec | None = None
    include_paradigms: bool = False
    paradigms: tuple[LexemeParadigm, ...] = ()
    partial_priors: PartialStructuredPriors | None = None
    prompt_priors: InitialPromptPriors | None = None

    @property
    def taxon_ids(self) -> tuple[str, ...]:
        return tuple(t.taxon_id for t in self.taxa)

    @property
    def taxa_by_id(self) -> dict[str, TaxonSpec]:
        return {t.taxon_id: t for t in self.taxa}

    @property
    def language_ids(self) -> tuple[str, ...]:
        """Backward-friendly alias returning all input taxon_ids."""
        return self.taxon_ids

    @model_validator(mode="after")
    def _validate_wordlist_contract(self) -> WordlistInput:
        if not self.include_paradigms and self.paradigms:
            raise ValueError("paradigms must be empty when include_paradigms=False")
        taxa_map = self.taxa_by_id
        if len(taxa_map) != len(self.taxa):
            raise ValueError("Duplicate taxon_id in WordlistInput.taxa")
        concepts = set(self.concept_ids)
        if len(concepts) != len(self.concept_ids):
            raise ValueError("Duplicate concept_id in WordlistInput.concept_ids")
        seen_ids: set[str] = set()
        visible_tokens: set[str] = set()
        for t in self.taxa:
            visible_tokens.update(t.promoted_inventory)
        for form in self.forms:
            if form.form_id in seen_ids:
                raise ValueError(f"Duplicate form_id: {form.form_id}")
            seen_ids.add(form.form_id)
            taxon = taxa_map.get(form.taxon_id)
            if taxon is None or form.concept_id not in concepts:
                raise ValueError(
                    f"Form {form.form_id} references unknown taxon/concept"
                )
            if taxon.origin == "attested" and form.origin == "llm_reconstructed":
                raise ValueError(
                    f"Attested taxon {taxon.taxon_id} cannot contain llm_reconstructed form {form.form_id}"
                )
            if taxon.origin == "llm_reconstructed" and form.origin == "attested":
                raise ValueError(
                    f"Promoted clade {taxon.taxon_id} forms must carry origin='llm_reconstructed' "
                    "(use witness_role='relic_archaism' for single-daughter relics)"
                )
            for tok in form.segments:
                tok_nfc = unicodedata.normalize("NFC", tok)
                visible_tokens.add(tok_nfc)
                stripped_tok = tok_nfc.lstrip("ˈˌ")
                if stripped_tok:
                    visible_tokens.add(stripped_tok)
            for opts in form.ambiguous_slots.values():
                for tok in opts:
                    tok_nfc = unicodedata.normalize("NFC", tok)
                    visible_tokens.add(tok_nfc)
                    stripped_tok = tok_nfc.lstrip("ˈˌ")
                    if stripped_tok:
                        visible_tokens.add(stripped_tok)
        for p in self.paradigms:
            if p.variety_id not in taxa_map or p.concept_id not in concepts:
                raise ValueError(
                    f"Paradigm ({p.variety_id}, {p.concept_id}) references unknown taxon/concept"
                )
            for cell in p.cells:
                for tok in cell.segments:
                    tok_nfc = unicodedata.normalize("NFC", tok)
                    visible_tokens.add(tok_nfc)
                    stripped_tok = tok_nfc.lstrip("ˈˌ")
                    if stripped_tok:
                        visible_tokens.add(stripped_tok)
        if self.leaf_phoneme_classes is not None:
            class_members = {
                unicodedata.normalize("NFC", seg)
                for cls in self.leaf_phoneme_classes.resolved_classes()
                for seg in cls.members
            }
            phoneme_members = {
                unicodedata.normalize("NFC", entry.token)
                for entry in self.leaf_phoneme_classes.phonemes
            }
            leaked = (class_members | phoneme_members) - visible_tokens
            if leaked:
                raise ValueError(
                    f"Leaked non-input phonemes in leaf_phoneme_classes: {sorted(leaked)}"
                )
            scope_ids = {
                nid
                for item in (
                    *self.leaf_phoneme_classes.classes,
                    *self.leaf_phoneme_classes.phonemes,
                )
                for nid in item.scope_node_ids
            }
            if scope_ids - set(taxa_map):
                raise ValueError(
                    f"Leaked internal scope_node_ids: {sorted(scope_ids - set(taxa_map))}"
                )
        return self

    def to_lexicons(self) -> tuple[LanguageLexicon, ...]:
        """Bridge ``WordlistInput`` into cognate-free ``LanguageLexicon`` objects."""
        return wordlist_input_to_lexicons(self)


def lexical_form_to_input_form(
    form: LexicalForm,
    *,
    taxon_id: str | None = None,
    form_id: str | None = None,
    concept_id: str | None = None,
    origin: TaxonOrigin = "attested",
) -> InputForm:
    """Convert a ``LexicalForm`` into a neutral ``InputForm`` (stripping cognacy metadata)."""
    return InputForm(
        form_id=form_id or form.form_id,
        taxon_id=taxon_id or form.variety_id,
        concept_id=concept_id or form.concept_id,
        segments=form.segments,
        pos=form.pos,
        morphological_boundary_tokens=form.morphological_boundary_tokens,
        origin=origin,
    )


def wordlist_input_to_lexicons(
    wordlist: WordlistInput,
) -> tuple[LanguageLexicon, ...]:
    """Convert a ``WordlistInput`` into per-taxon ``LanguageLexicon`` records."""
    forms_by_taxon: dict[str, list[LexicalForm]] = {
        t.taxon_id: [] for t in wordlist.taxa
    }
    for form in wordlist.forms:
        forms_by_taxon[form.taxon_id].append(
            form.to_lexical_form(dataset_id=wordlist.dataset_id)
        )
    return tuple(
        LanguageLexicon(
            variety_id=taxon.taxon_id,
            name=taxon.taxon_id,
            forms=tuple(forms_by_taxon[taxon.taxon_id]),
            dataset_id=wordlist.dataset_id,
            source_language_id=taxon.taxon_id,
            family=wordlist.dataset_id,
            is_historical=(taxon.origin == "llm_reconstructed"),
        )
        for taxon in wordlist.taxa
    )


def lexicons_to_wordlist_input(
    dataset_id: str,
    lexicons: Sequence[LanguageLexicon],
    *,
    concept_ids: Sequence[str] | None = None,
    origin: TaxonOrigin = "attested",
    leaf_phoneme_classes: PhonemeClassFileSpec | None = None,
    include_paradigms: bool = False,
    paradigms: Sequence[LexemeParadigm] = (),
    partial_priors: PartialStructuredPriors | None = None,
    prompt_priors: InitialPromptPriors | None = None,
) -> WordlistInput:
    """Construct a neutral ``WordlistInput`` from ``LanguageLexicon`` objects."""
    taxa = tuple(
        TaxonSpec(taxon_id=lex.variety_id, origin=origin) for lex in lexicons
    )
    forms = tuple(
        lexical_form_to_input_form(form, origin=origin)
        for lex in lexicons
        for form in lex.forms
    )
    resolved_concepts = (
        tuple(dict.fromkeys(concept_ids))
        if concept_ids is not None
        else tuple(sorted({f.concept_id for f in forms}))
    )
    return WordlistInput(
        dataset_id=dataset_id,
        taxa=taxa,
        concept_ids=resolved_concepts,
        forms=forms,
        leaf_phoneme_classes=leaf_phoneme_classes,
        include_paradigms=include_paradigms,
        paradigms=tuple(paradigms) if include_paradigms else (),
        partial_priors=partial_priors,
        prompt_priors=prompt_priors,
    )


__all__ = [
    "WORDLIST_INPUT_SCHEMA_VERSION",
    "InitialPromptPriors",
    "InputForm",
    "LexemeParadigm",
    "ParadigmCellForm",
    "PartialStructuredPriors",
    "TaxonOrigin",
    "TaxonSpec",
    "WordlistInput",
    "lexical_form_to_input_form",
    "lexicons_to_wordlist_input",
    "wordlist_input_to_lexicons",
]
