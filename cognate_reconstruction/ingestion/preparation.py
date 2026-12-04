"""Assemble one runnable payload from a loaded CLDF dataset.

Extracted from `cli.prepare-lexibank` when `build-benchmark` needed the same
work. Two commands selecting varieties, filtering concepts, removing bound
historical sources, and validating the tree in two places is two chances to
remove the source variety from one of them and not the other — which is the
single defect that would turn a benchmark into a lookup.
"""

from __future__ import annotations

from collections.abc import Sequence

from cognate_reconstruction.ingestion.historical import (
    materialize_historical_bindings,
)
from cognate_reconstruction.ingestion.service import (
    assert_targets_are_hidden,
    ingest_payload,
)
from cognate_reconstruction.schemas.historical import (
    HistoricalBindingFile,
    HistoricalFormBinding,
)
from cognate_reconstruction.schemas.ingestion import WorkbenchPayload
from cognate_reconstruction.schemas.lexicon import LanguageLexicon


def prepare_payload(
    dataset,
    *,
    variety_ids: Sequence[str] | None = None,
    concept_ids: Sequence[str] | None = None,
    binding_requests: HistoricalBindingFile | None = None,
    newick: str | None = None,
    tree_method: str = "neighbor",
) -> WorkbenchPayload:
    """Select varieties and concepts, bind historical forms, normalize the tree.

    `dataset` is a `CLDFLoadResult`. Bound historical source varieties are
    removed from `lexicons` unconditionally: a `target` variety left in the
    evidence would let the model read the answer, and an `anchor` variety left
    in as a leaf would be reconstructed as its own ancestor.
    """
    historical_bindings: tuple[HistoricalFormBinding, ...] = (
        materialize_historical_bindings(binding_requests, dataset.lexicons)
        if binding_requests is not None
        else ()
    )
    bound_source_ids = {
        binding.source_variety_id for binding in historical_bindings
    }
    lexicons: tuple[LanguageLexicon, ...] = dataset.lexicons
    if variety_ids:
        selected = set(variety_ids)
        available = {lexicon.variety_id for lexicon in lexicons}
        if unknown := sorted(selected - available):
            raise ValueError(
                f"unknown dataset-scoped variety IDs: {unknown}. Use "
                "`list-lexibank-varieties --dataset ...` and include the "
                f"{dataset.dataset_id!r} dataset prefix"
            )
        lexicons = tuple(
            lexicon for lexicon in lexicons if lexicon.variety_id in selected
        )
    lexicons = tuple(
        lexicon
        for lexicon in lexicons
        if lexicon.variety_id not in bound_source_ids
    )
    concepts = dataset.concepts
    if concept_ids:
        selected_concepts = set(concept_ids)
        available_concepts = {
            form.concept_id
            for lexicon in dataset.lexicons
            for form in lexicon.forms
        }
        if unknown := sorted(selected_concepts - available_concepts):
            raise ValueError(
                f"unknown concept IDs: {unknown}. Concept IDs are the exact "
                "Concepticon IDs or dataset-scoped fallback IDs shown in the "
                "prepared evidence"
            )
        lexicons = tuple(
            lexicon.model_copy(
                update={
                    "forms": tuple(
                        form
                        for form in lexicon.forms
                        if form.concept_id in selected_concepts
                    )
                }
            )
            for lexicon in lexicons
        )
        empty_varieties = sorted(
            lexicon.variety_id for lexicon in lexicons if not lexicon.forms
        )
        if empty_varieties:
            raise ValueError(
                "selected concepts leave no tokenized cognate evidence for "
                f"varieties: {empty_varieties}"
            )
        concepts = tuple(
            concept
            for concept in concepts
            if concept.concept_id in selected_concepts
        )
        filtered_bindings = []
        for binding in historical_bindings:
            forms = tuple(
                form
                for form in binding.forms
                if form.concept_id in selected_concepts
            )
            if not forms:
                raise ValueError(
                    f"selected concepts leave historical {binding.role.value} "
                    f"binding {binding.source_variety_id!r} without forms"
                )
            filtered_bindings.append(
                binding.model_copy(update={"forms": forms})
            )
        historical_bindings = tuple(filtered_bindings)
    if len(lexicons) < 2:
        raise ValueError(
            "preparation requires at least two selected varieties with "
            "tokenized cognate forms"
        )
    if historical_bindings and newick is None:
        raise ValueError(
            "historical target/anchor roles require a supplied Newick with "
            "exact internal node IDs; lineage metadata never induces "
            "traversal order"
        )
    payload = WorkbenchPayload(
        lexicons=lexicons,
        concepts=concepts,
        newick=newick,
        historical_form_bindings=historical_bindings,
        tree_method=tree_method,
    )
    if newick is not None:
        ingested = ingest_payload(payload)
        payload = payload.model_copy(update={"newick": ingested.tree.newick})
    assert_targets_are_hidden(payload)
    return payload


__all__ = ["assert_targets_are_hidden", "prepare_payload"]
