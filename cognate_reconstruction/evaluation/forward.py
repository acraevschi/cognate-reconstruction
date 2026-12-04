"""Offline forward-prediction feasibility and withheld-data evaluation (R06).

Evaluates explicit parent-to-child branch hypotheses on development and
etymon-held-out concept splits under three ancestor input regimes:

1. ``inferred_ancestor`` — parent forms reconstructed from non-target sisters
   alone (primary claim-bearing regime).
2. ``direct_sister_baseline`` — copy an observed sister's forms as the pseudo-parent
   and fit a lateral sister-to-target cascade (non-tree baseline).
3. ``given_ancestor_control`` — supply generator/oracle parent forms (privileged
   diagnostic control, never a deployable baseline).

Also provides etymon-cluster split construction with cognate-unit leakage
checks, payload target-daughter masking, post-run zero-leakage verification,
corpus-wide aligned B-Cubed contrast-equivalence scoring, forward cascade
invertibility checks, development residual autopsies, hypothesis diffing, and
auxiliary rule-order permutation diagnostics.
"""

from __future__ import annotations

import itertools
import json
import math
import re
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Literal

from pydantic import Field, model_validator

from cognate_reconstruction.evaluation.metrics import (
    GAP,
    align,
    bcubed,
    compare_to_nearest,
    edit_distance,
    normalized_edit_distance,
)
from cognate_reconstruction.rules.contrast import (
    ContrastReduction,
    rule_contrast_reduction,
)
from cognate_reconstruction.rules.engine import RuleEngine
from cognate_reconstruction.rules.parser import parse_rule
from cognate_reconstruction.schemas.common import (
    MORPHOLOGICAL_BOUNDARY_TOKENS,
    NonEmptyStr,
    WorkbenchModel,
)
from cognate_reconstruction.schemas.ingestion import WorkbenchPayload
from cognate_reconstruction.schemas.lexicon import LanguageLexicon, LexicalForm
from cognate_reconstruction.schemas.rules import (
    ApplicationStatus,
    ParsedSoundRule,
)
from cognate_reconstruction.schemas.synthetic import SyntheticAnswerKey
from cognate_reconstruction.synthesis.generator import (
    _invert,
    _verified_inverse,
)

FORWARD_EVALUATOR_VERSION = "r06-forward-v1"
ETYMON_SPLIT_VERSION = "r06-etymon-split-v1"
RULE_SUPPORT_VERSION = "p5-rule-support-v1"


class AncestorSourceKind(StrEnum):
    """Provenance classification of an ancestor input form for a concept."""

    INFERRED_UNATTESTED = "inferred_unattested"
    INFERRED_DAUGHTER_ATTESTED = "inferred_daughter_attested"
    DIRECT_SISTER_COPY = "direct_sister_copy"
    GIVEN_GENERATOR_ORACLE = "given_generator_oracle"
    HISTORICAL_ATTESTATION = "historical_attestation"


@dataclass(frozen=True)
class EtymonClusterSplit:
    """Partition of concepts by etymon / cognate-unit cluster."""

    split_version: str
    development_etymon_ids: tuple[str, ...]
    held_out_etymon_ids: tuple[str, ...]
    development_concept_ids: tuple[str, ...]
    held_out_concept_ids: tuple[str, ...]
    concept_to_etymon_id: dict[str, str]
    shared_cognate_units_across_split: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "split_version": self.split_version,
            "development_etymon_ids": list(self.development_etymon_ids),
            "held_out_etymon_ids": list(self.held_out_etymon_ids),
            "development_concept_ids": list(self.development_concept_ids),
            "held_out_concept_ids": list(self.held_out_concept_ids),
            "development_etymon_count": len(self.development_etymon_ids),
            "held_out_etymon_count": len(self.held_out_etymon_ids),
            "development_concept_count": len(self.development_concept_ids),
            "held_out_concept_count": len(self.held_out_concept_ids),
            "concept_to_etymon_id": dict(self.concept_to_etymon_id),
            "shared_cognate_units_across_split": list(
                self.shared_cognate_units_across_split
            ),
        }


def build_etymon_cluster_split(
    concept_etymon_map: Mapping[str, str],
    held_out_etymon_ids: Sequence[str],
    *,
    payload: WorkbenchPayload | None = None,
    allowed_shared_affix_units: Sequence[str] = (),
) -> EtymonClusterSplit:
    """Build a leakage-checked development / held-out split grouped by etymon ID.

    Every concept sharing an etymon ID is placed on the same side of the split.
    When ``payload`` is provided, all whole-form and partial-cognate membership
    IDs across ``payload.lexicons`` (excluding ``allowed_shared_affix_units``)
    are verified to be disjoint between development and held-out concepts.
    """
    if not concept_etymon_map:
        raise ValueError("concept_etymon_map must not be empty")
    all_etymons = set(concept_etymon_map.values())
    held_out_ordered = tuple(dict.fromkeys(held_out_etymon_ids))
    if not held_out_ordered:
        raise ValueError("held_out_etymon_ids must not be empty")
    held_out_set = set(held_out_ordered)
    unknown = sorted(held_out_set - all_etymons)
    if unknown:
        raise ValueError(
            f"held_out_etymon_ids contains unknown etymon IDs: {unknown}"
        )
    dev_ordered = tuple(
        dict.fromkeys(
            etymon_id
            for etymon_id in concept_etymon_map.values()
            if etymon_id not in held_out_set
        )
    )
    if not dev_ordered:
        raise ValueError(
            "held_out_etymon_ids must leave at least one development etymon"
        )

    dev_concepts = tuple(
        cid
        for cid, etymon_id in concept_etymon_map.items()
        if etymon_id not in held_out_set
    )
    held_out_concepts = tuple(
        cid
        for cid, etymon_id in concept_etymon_map.items()
        if etymon_id in held_out_set
    )

    shared_units: tuple[str, ...] = ()
    if payload is not None:
        allowed_affixes = set(allowed_shared_affix_units)
        dev_concept_set = set(dev_concepts)
        held_out_concept_set = set(held_out_concepts)
        dev_units: set[str] = set()
        test_units: set[str] = set()
        for lexicon in payload.lexicons:
            for form in lexicon.forms:
                units: set[str] = set()
                if form.cognate_set_id is not None:
                    units.add(form.cognate_set_id)
                for membership in form.cognate_memberships:
                    units.add(membership.cognate_set_id)
                if form.analysis is not None:
                    for piece in form.analysis.pieces:
                        if piece.kind == "boundary":
                            continue
                        if piece.unit_id in allowed_affixes:
                            continue
                        if piece.cognate_set_id is not None:
                            units.add(piece.cognate_set_id)
                        elif piece.unit_id and piece.unit_id.startswith("cog:"):
                            units.add(piece.unit_id.removeprefix("cog:"))
                units -= allowed_affixes
                if form.concept_id in dev_concept_set:
                    dev_units.update(units)
                elif form.concept_id in held_out_concept_set:
                    test_units.update(units)
        shared_units = tuple(sorted(dev_units & test_units))
        if shared_units:
            raise ValueError(
                "Etymon split leaks shared cognate units across dev and test: "
                f"{shared_units}"
            )

    return EtymonClusterSplit(
        split_version=ETYMON_SPLIT_VERSION,
        development_etymon_ids=dev_ordered,
        held_out_etymon_ids=held_out_ordered,
        development_concept_ids=dev_concepts,
        held_out_concept_ids=held_out_concepts,
        concept_to_etymon_id=dict(concept_etymon_map),
        shared_cognate_units_across_split=shared_units,
    )


def mask_target_daughter_in_payload(
    payload: WorkbenchPayload,
    *,
    target_daughter_id: str,
    masked_concept_ids: Sequence[str],
    drop_historical_bindings: bool = True,
) -> WorkbenchPayload:
    """Return a copy of ``payload`` with ``masked_concept_ids`` removed from ``target_daughter_id``."""
    masked_set = set(masked_concept_ids)
    found = False
    new_lexicons: list[LanguageLexicon] = []
    for lexicon in payload.lexicons:
        if lexicon.variety_id == target_daughter_id:
            found = True
            kept_forms = tuple(
                form
                for form in lexicon.forms
                if form.concept_id not in masked_set
            )
            new_lexicons.append(
                lexicon.model_copy(update={"forms": kept_forms})
            )
        else:
            new_lexicons.append(lexicon)
    if not found:
        raise ValueError(
            f"Target daughter {target_daughter_id!r} not found in payload lexicons"
        )
    updates: dict[str, Any] = {"lexicons": tuple(new_lexicons)}
    if drop_historical_bindings:
        updates["historical_form_bindings"] = ()
    return payload.model_copy(update=updates)


def verify_no_target_leakage(
    masked_payload: WorkbenchPayload,
    *,
    target_daughter_id: str,
    withheld_forms: Mapping[str, Sequence[str]],
    answer_key: SyntheticAnswerKey | None = None,
    tool_exchanges: Sequence[Mapping[str, Any]] = (),
    withheld_form_ids: Sequence[str] = (),
) -> dict[str, Any]:
    """Verify that withheld target-daughter forms and answer-key rules never leaked."""
    bindings_empty = len(masked_payload.historical_form_bindings) == 0

    target_lexicon = next(
        (
            lex
            for lex in masked_payload.lexicons
            if lex.variety_id == target_daughter_id
        ),
        None,
    )
    present_target_concepts = (
        {form.concept_id for form in target_lexicon.forms}
        if target_lexicon is not None
        else set()
    )
    masked_daughter_test_forms_present = sorted(
        cid for cid in withheld_forms if cid in present_target_concepts
    )

    payload_json = json.dumps(masked_payload.model_dump(mode="json"), ensure_ascii=False)
    exchanges_json = json.dumps(list(tool_exchanges), ensure_ascii=False)
    combined_blob = payload_json + "\n" + exchanges_json

    leaked_form_ids: list[str] = []
    seen_leaks: set[str] = set()

    def _record_leak(fid: str) -> None:
        if fid not in seen_leaks:
            seen_leaks.add(fid)
            leaked_form_ids.append(fid)

    for explicit_fid in withheld_form_ids:
        if explicit_fid and explicit_fid in combined_blob:
            _record_leak(str(explicit_fid))

    short_daughter = (
        target_daughter_id.split(":", 1)[1]
        if ":" in target_daughter_id
        else None
    )
    for cid in withheld_forms:
        exact_form_id = f"{target_daughter_id}:{cid}"
        if exact_form_id in combined_blob:
            _record_leak(exact_form_id)
        # Match real CLDF form IDs such as `dataset:Variety-concept-1` or `dataset:Variety_concept_1`
        cldf_pat = re.compile(
            rf"(?<![A-Za-z0-9_]){re.escape(target_daughter_id)}[:\-_]{re.escape(cid)}(?:[\-_][A-Za-z0-9]+)*(?![A-Za-z0-9_])"
        )
        for m in cldf_pat.finditer(combined_blob):
            _record_leak(m.group(0))
        if short_daughter:
            short_pat = re.compile(
                rf"(?<![A-Za-z0-9_:])(?:[A-Za-z0-9_]+:)?{re.escape(short_daughter)}[\-_]{re.escape(cid)}(?:[\-_][A-Za-z0-9]+)+(?![A-Za-z0-9_])"
            )
            for m in short_pat.finditer(combined_blob):
                _record_leak(m.group(0))

    withheld_cid_set = set(withheld_forms.keys())

    def _scan_exchange_obj(obj: Any) -> None:
        if isinstance(obj, Mapping):
            vid = obj.get("variety_id") or obj.get("node_id")
            cid_val = obj.get("concept_id")
            segs = obj.get("segments")
            fid = obj.get("form_id")
            is_missing_stub = isinstance(fid, str) and fid.startswith("missing:")
            has_form_data = (
                isinstance(segs, (list, tuple)) and len(segs) > 0
            ) or (isinstance(fid, str) and bool(fid) and not is_missing_stub)
            if (
                vid == target_daughter_id
                and isinstance(cid_val, str)
                and cid_val in withheld_cid_set
                and has_form_data
                and not is_missing_stub
            ):
                _record_leak(
                    str(fid)
                    if isinstance(fid, str) and fid
                    else f"{target_daughter_id}:{cid_val}"
                )
            for val in obj.values():
                if isinstance(val, (Mapping, list, tuple)):
                    _scan_exchange_obj(val)
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                if isinstance(item, (Mapping, list, tuple)):
                    _scan_exchange_obj(item)

    _scan_exchange_obj(tool_exchanges)

    answer_key_rules_in_payload = False
    if answer_key is not None:
        for branch in answer_key.branches:
            for rule_text in (*branch.rules, *branch.inverse_rules):
                if rule_text and rule_text in payload_json:
                    answer_key_rules_in_payload = True
                    break

    ok = (
        bindings_empty
        and not masked_daughter_test_forms_present
        and not leaked_form_ids
        and not answer_key_rules_in_payload
    )
    return {
        "ok": ok,
        "target_daughter_id": target_daughter_id,
        "withheld_concept_count": len(withheld_forms),
        "bindings_empty": bindings_empty,
        "masked_daughter_test_forms_present": masked_daughter_test_forms_present,
        "leaked_form_ids": leaked_form_ids,
        "answer_key_rules_in_payload": answer_key_rules_in_payload,
    }


class ForwardLexicalException(WorkbenchModel):
    """Explicitly budgeted irregular/exceptional lexical override on a forward branch."""

    concept_id: NonEmptyStr
    override_segments: tuple[NonEmptyStr, ...] = Field(min_length=1)
    note: NonEmptyStr


class ForwardBranchHypothesis(WorkbenchModel):
    """Explicit parent-to-child sound-change cascade hypothesis for a target daughter."""

    hypothesis_id: NonEmptyStr
    parent_node_id: NonEmptyStr
    child_node_id: NonEmptyStr
    direction: Literal["parent_to_child"] = "parent_to_child"
    ancestor_regime: Literal[
        "inferred_ancestor",
        "direct_sister_baseline",
        "given_ancestor_control",
    ] = "inferred_ancestor"
    privileged_operator_control: bool = False
    deployable_baseline: bool = True
    rule_sources: tuple[NonEmptyStr, ...] = ()
    lexical_exceptions: tuple[ForwardLexicalException, ...] = ()
    max_lexical_exceptions: int = Field(default=1, ge=0)
    notes: NonEmptyStr | None = None

    @model_validator(mode="after")
    def validate_hypothesis(self) -> ForwardBranchHypothesis:
        if self.parent_node_id == self.child_node_id:
            raise ValueError("parent_node_id and child_node_id must be distinct")
        for index, source in enumerate(self.rule_sources):
            try:
                parse_rule(source)
            except Exception as exc:
                raise ValueError(
                    f"Invalid forward rule at index {index} ({source!r}): {exc}"
                ) from exc
        exception_concepts = [exc.concept_id for exc in self.lexical_exceptions]
        if len(exception_concepts) != len(set(exception_concepts)):
            raise ValueError(
                "lexical_exceptions must have unique concept_id entries"
            )
        if (
            self.ancestor_regime == "given_ancestor_control"
            or self.privileged_operator_control
        ):
            if not self.privileged_operator_control or self.deployable_baseline:
                raise ValueError(
                    "given_ancestor_control requires privileged_operator_control=True "
                    "and deployable_baseline=False"
                )
        return self

    def parsed_rules(self) -> tuple[ParsedSoundRule, ...]:
        """Parse ``rule_sources`` into ``ParsedSoundRule`` objects in cascade order."""
        return tuple(parse_rule(source) for source in self.rule_sources)


@dataclass(frozen=True)
class ForwardRuleStageTrace:
    """Step-by-step application trace of one forward rule on one concept form."""

    step_index: int
    rule_id: str
    rule_source: str
    status: str
    input_segments: tuple[str, ...]
    output_segments: tuple[str, ...]
    locations: tuple[tuple[int, int], ...]
    explanation: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "step_index": self.step_index,
            "rule_id": self.rule_id,
            "rule_source": self.rule_source,
            "status": self.status,
            "input_segments": list(self.input_segments),
            "output_segments": list(self.output_segments),
            "locations": [list(loc) for loc in self.locations],
            "explanation": self.explanation,
        }


@dataclass(frozen=True)
class ForwardComplexityReport:
    """Rule complexity and lexical exception accounting for a forward hypothesis."""

    rule_count: int
    total_target_tokens: int
    total_replacement_tokens: int
    total_context_tokens: int
    boundary_constraint_count: int
    lexical_exception_count: int
    max_lexical_exceptions: int
    exception_bound_exceeded: bool
    single_etymon_dev_rule_ids: tuple[str, ...]
    zero_application_dev_rule_ids: tuple[str, ...]
    description_token_complexity: int
    assumptions_note: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "rule_count": self.rule_count,
            "total_target_tokens": self.total_target_tokens,
            "total_replacement_tokens": self.total_replacement_tokens,
            "total_context_tokens": self.total_context_tokens,
            "boundary_constraint_count": self.boundary_constraint_count,
            "lexical_exception_count": self.lexical_exception_count,
            "max_lexical_exceptions": self.max_lexical_exceptions,
            "exception_bound_exceeded": self.exception_bound_exceeded,
            "single_etymon_dev_rule_ids": list(self.single_etymon_dev_rule_ids),
            "zero_application_dev_rule_ids": list(
                self.zero_application_dev_rule_ids
            ),
            "description_token_complexity": self.description_token_complexity,
            "assumptions_note": self.assumptions_note,
        }


def classify_ancestor_source(
    ancestor_segments: Sequence[str],
    sister_forms_for_concept: Mapping[str, Sequence[str]],
    *,
    regime: str,
    source_sister_id: str | None = None,
) -> AncestorSourceKind:
    """Classify whether an ancestor form is unattested, daughter-attested, sister-copied, or oracle."""
    del source_sister_id
    if regime in ("given_ancestor_oracle", "given_ancestor_control"):
        return AncestorSourceKind.GIVEN_GENERATOR_ORACLE
    if regime == "historical_attestation":
        return AncestorSourceKind.HISTORICAL_ATTESTATION
    if regime == "direct_sister_baseline":
        return AncestorSourceKind.DIRECT_SISTER_COPY
    anc_tuple = tuple(ancestor_segments)
    for sister_segs in sister_forms_for_concept.values():
        if tuple(sister_segs) == anc_tuple:
            return AncestorSourceKind.INFERRED_DAUGHTER_ATTESTED
    return AncestorSourceKind.INFERRED_UNATTESTED


def check_forward_cascade_invertibility(
    rule_sources: Sequence[str],
    parent_forms: Mapping[str, Sequence[str]],
    child_forms: Mapping[str, Sequence[str]],
    *,
    parent_node_id: str = "r",
    child_node_id: str = "a",
) -> dict[str, Any]:
    """Check whether a forward parent-to-child cascade can be inverted child-to-parent.

    Identifies rules with no syntactic arrow-swap in the DSL (such as deletion
    rules ``x > Ø``), records contrast reductions (deletions and contextual or
    unconditional mergers) along the forward trajectory, tests whether the
    reversed arrow-swapped cascade recovers ``parent_forms`` from ``child_forms``
    via ``_verified_inverse``, and measures the recovery rate of naive arrow-swap
    inversion.
    """
    engine = RuleEngine()
    parsed_rules = tuple(parse_rule(src) for src in rule_sources)

    syntactically_non_invertible_rules: list[str] = []
    inverted_by_rule: list[str] = []
    for src in rule_sources:
        inv = _invert(src)
        if inv is None:
            syntactically_non_invertible_rules.append(src)
        else:
            inverted_by_rule.append(inv)

    common_concepts = tuple(
        cid for cid in parent_forms if cid in child_forms
    )
    non_empty_concepts = tuple(
        cid
        for cid in common_concepts
        if tuple(parent_forms[cid]) and tuple(child_forms[cid])
    )
    empty_form_concept_ids = tuple(
        cid for cid in common_concepts if cid not in set(non_empty_concepts)
    )
    empty_mismatch = any(
        bool(tuple(parent_forms[cid])) != bool(tuple(child_forms[cid]))
        for cid in empty_form_concept_ids
    )
    parent_lexical_forms = tuple(
        LexicalForm(
            form_id=f"{parent_node_id}:{cid}",
            variety_id=parent_node_id,
            concept_id=cid,
            segments=tuple(parent_forms[cid]),
        )
        for cid in non_empty_concepts
    )
    child_lexical_forms = tuple(
        LexicalForm(
            form_id=f"{child_node_id}:{cid}",
            variety_id=child_node_id,
            concept_id=cid,
            segments=tuple(child_forms[cid]),
        )
        for cid in non_empty_concepts
    )

    current_forms = parent_lexical_forms
    reductions: list[dict[str, Any]] = []
    for rule in parsed_rules:
        if not current_forms:
            continue
        reduction: ContrastReduction | None = rule_contrast_reduction(
            rule,
            current_forms,
            child_id=child_node_id,
            engine=engine,
        )
        if reduction is not None:
            reductions.append(
                {
                    "rule_id": reduction.rule_id,
                    "source": reduction.source,
                    "deletes": reduction.deletes,
                    "merges": reduction.merges,
                    "discarded_segments": list(reduction.discarded_segments),
                    "merged_into": list(reduction.merged_into),
                }
            )
        current_forms, _ = engine.apply_rules((rule,), current_forms)

    if empty_mismatch:
        verified_inverse: tuple[str, ...] = ()
        invertible = False
    elif not rule_sources:
        verified_inverse = ()
        invertible = all(
            tuple(parent_forms[cid]) == tuple(child_forms[cid])
            for cid in common_concepts
        )
    elif syntactically_non_invertible_rules:
        verified_inverse = ()
        invertible = False
    elif not non_empty_concepts:
        verified_inverse = tuple(reversed(inverted_by_rule))
        invertible = True
    else:
        candidate = tuple(reversed(inverted_by_rule))
        verified_inverse, invertible = _verified_inverse(
            engine,
            parent_lexical_forms,
            child_lexical_forms,
            candidate,
        )

    def _recovery_rate(candidate_rules: Sequence[str]) -> float:
        if not non_empty_concepts:
            return 0.0
        parsed_cand = tuple(parse_rule(r) for r in candidate_rules)
        recovered_forms, _ = engine.apply_rules(parsed_cand, child_lexical_forms)
        matches = sum(
            1
            for form in recovered_forms
            if form.segments == tuple(parent_forms[form.concept_id])
        )
        return matches / len(common_concepts)

    naive_reverse_rate = _recovery_rate(tuple(reversed(inverted_by_rule)))
    naive_forward_rate = _recovery_rate(tuple(inverted_by_rule))

    return {
        "invertible": invertible,
        "syntactically_non_invertible_rules": syntactically_non_invertible_rules,
        "contrast_reductions": reductions,
        "verified_inverse_rules": list(verified_inverse),
        "naive_arrow_swap_recovery_rate": naive_reverse_rate,
        "naive_reverse_recovery_rate": naive_reverse_rate,
        "naive_forward_recovery_rate": naive_forward_rate,
        "empty_form_concept_ids": list(empty_form_concept_ids),
    }


def _strip_boundaries(segments: Sequence[str]) -> tuple[str, ...]:
    stripped = tuple(
        tok for tok in segments if tok not in MORPHOLOGICAL_BOUNDARY_TOKENS
    )
    return stripped if stripped else tuple(segments)


def _clean_phonetic_segments(segments: Sequence[str] | None) -> tuple[str, ...]:
    """Return non-empty, non-boundary segments, or `()` for empty/boundary-only inputs."""
    if not segments:
        return ()
    return tuple(
        tok
        for tok in segments
        if isinstance(tok, str)
        and tok.strip()
        and tok not in MORPHOLOGICAL_BOUNDARY_TOKENS
    )


def _update_form_segments(
    form: LexicalForm,
    new_segments: Sequence[str],
) -> LexicalForm:
    """Return a validated ``LexicalForm`` with updated segments, clearing stale analysis on change."""
    updated_segments = tuple(new_segments)
    if updated_segments == form.segments:
        return form
    if not updated_segments:
        raise ValueError(
            f"Rule application produced empty segments for form {form.form_id!r}"
        )
    data = form.model_dump(mode="python")
    data["segments"] = updated_segments
    # Clear segment-index-bound analysis/memberships when segment sequence changes
    data["analysis"] = None
    data["cognate_memberships"] = ()
    return LexicalForm.model_validate(data)


def _is_dev_split_name(split_name: str) -> bool:
    """Return True only when ``split_name`` explicitly names a development split."""
    tokens = [
        tok for tok in re.split(r"[^a-z0-9]+", split_name.strip().lower()) if tok
    ]
    if not tokens:
        return False
    if any(tok in {"held", "test", "eval", "holdout"} for tok in tokens):
        return False
    return tokens[0] in {"dev", "development"}


def _display_correspondence_symbol(sym: str) -> str:
    """Render internal ``metrics.GAP`` sentinel cleanly in JSON correspondence maps."""
    return "Ø" if sym == GAP else sym


_RELABEL_LOG_ODDS_LAMBDA = 0.5
_RELABEL_MARGINAL_EPS = 0.5
_RELABEL_BASE_ALIGN_BONUS = 0.5
_RELABEL_LOG_ODDS_MIN = -2.0
_RELABEL_LOG_ODDS_MAX = 3.0
_RELABEL_GAP_PENALTY = -0.8
_RELABEL_TIE_EPS = 1e-12


def _align_positional_initial(
    left: Sequence[str],
    right: Sequence[str],
) -> tuple[tuple[str | None, ...], tuple[str | None, ...]]:
    """Position-proportional global alignment independent of symbol string identity."""
    m, n = len(left), len(right)
    if m == 0:
        return (None,) * n, tuple(right)
    if n == 0:
        return tuple(left), (None,) * m

    gap_pen = -0.25
    dp = [[0.0] * (n + 1) for _ in range(m + 1)]
    back = [[0] * (n + 1) for _ in range(m + 1)]  # 0=diag, 1=up(del), 2=left(ins)
    for i in range(1, m + 1):
        dp[i][0] = i * gap_pen
        back[i][0] = 1
    for j in range(1, n + 1):
        dp[0][j] = j * gap_pen
        back[0][j] = 2

    denom_m = max(1, m - 1)
    denom_n = max(1, n - 1)
    for i in range(1, m + 1):
        pos_i = (i - 1) / denom_m
        for j in range(1, n + 1):
            pos_j = (j - 1) / denom_n
            sub = dp[i - 1][j - 1] + (1.0 - abs(pos_i - pos_j))
            up = dp[i - 1][j] + gap_pen
            ins = dp[i][j - 1] + gap_pen
            best = sub
            choice = 0
            if up > best + _RELABEL_TIE_EPS:
                best = up
                choice = 1
            if ins > best + _RELABEL_TIE_EPS:
                best = ins
                choice = 2
            dp[i][j] = best
            back[i][j] = choice

    aligned_left: list[str | None] = []
    aligned_right: list[str | None] = []
    i, j = m, n
    while i > 0 or j > 0:
        step = back[i][j]
        if step == 0 and i > 0 and j > 0:
            aligned_left.append(left[i - 1])
            aligned_right.append(right[j - 1])
            i -= 1
            j -= 1
        elif step == 1 and i > 0:
            aligned_left.append(left[i - 1])
            aligned_right.append(None)
            i -= 1
        else:
            aligned_left.append(None)
            aligned_right.append(right[j - 1])
            j -= 1
    return tuple(reversed(aligned_left)), tuple(reversed(aligned_right))


def _build_correspondence_log_odds(
    aligned_pairs: Sequence[tuple[str | None, str | None]],
    all_left: frozenset[str],
    all_right: frozenset[str],
) -> dict[tuple[str, str], float]:
    """Compute smoothed symmetric conditional log-odds (PMI) per `(left_sym, right_sym)`."""
    pair_counts: dict[tuple[str, str], int] = {}
    left_counts: dict[str, int] = {}
    right_counts: dict[str, int] = {}
    total = 0
    for a, b in aligned_pairs:
        if a is None or b is None:
            continue
        pair_counts[(a, b)] = pair_counts.get((a, b), 0) + 1
        left_counts[a] = left_counts.get(a, 0) + 1
        right_counts[b] = right_counts.get(b, 0) + 1
        total += 1

    v_l = max(1, len(all_left))
    v_r = max(1, len(all_right))
    lam = _RELABEL_LOG_ODDS_LAMBDA
    eps = _RELABEL_MARGINAL_EPS

    p_left = {
        sym: (left_counts.get(sym, 0) + eps) / (total + eps * v_l)
        for sym in all_left
    }
    p_right = {
        sym: (right_counts.get(sym, 0) + eps) / (total + eps * v_r)
        for sym in all_right
    }

    scores: dict[tuple[str, str], float] = {}
    for a in all_left:
        ca = left_counts.get(a, 0)
        pa = p_left[a]
        for b in all_right:
            cb = right_counts.get(b, 0)
            pb = p_right[b]
            cab = pair_counts.get((a, b), 0)
            # Symmetric Bayesian conditional log-odds against independence:
            # unseen (ca == 0 and cb == 0) yields exact 0.0; strong co-occurrence > 0;
            # contradicted pairs < 0. Completely invariant to symbol relabelling.
            p_b_given_a = (cab + lam * pb) / (ca + lam)
            p_a_given_b = (cab + lam * pa) / (cb + lam)
            log_odds = 0.5 * (
                math.log(p_b_given_a / pb) + math.log(p_a_given_b / pa)
            )
            clamped = max(
                _RELABEL_LOG_ODDS_MIN, min(_RELABEL_LOG_ODDS_MAX, log_odds)
            )
            scores[(a, b)] = _RELABEL_BASE_ALIGN_BONUS + clamped
    return scores


def _align_correspondence_weighted(
    left: Sequence[str],
    right: Sequence[str],
    score_matrix: Mapping[tuple[str, str], float],
    *,
    default_pair_score: float = _RELABEL_BASE_ALIGN_BONUS,
    gap_penalty: float = _RELABEL_GAP_PENALTY,
) -> tuple[tuple[str | None, ...], tuple[str | None, ...]]:
    """Needleman-Wunsch global alignment maximizing learned corpus correspondence log-odds."""
    m, n = len(left), len(right)
    if m == 0:
        return (None,) * n, tuple(right)
    if n == 0:
        return tuple(left), (None,) * m

    dp = [[0.0] * (n + 1) for _ in range(m + 1)]
    back = [[0] * (n + 1) for _ in range(m + 1)]  # 0=diag, 1=up(del), 2=left(ins)
    for i in range(1, m + 1):
        dp[i][0] = i * gap_penalty
        back[i][0] = 1
    for j in range(1, n + 1):
        dp[0][j] = j * gap_penalty
        back[0][j] = 2

    for i in range(1, m + 1):
        sym_l = left[i - 1]
        for j in range(1, n + 1):
            sym_r = right[j - 1]
            sub = dp[i - 1][j - 1] + score_matrix.get(
                (sym_l, sym_r), default_pair_score
            )
            up = dp[i - 1][j] + gap_penalty
            ins = dp[i][j - 1] + gap_penalty
            best = sub
            choice = 0
            if up > best + _RELABEL_TIE_EPS:
                best = up
                choice = 1
            if ins > best + _RELABEL_TIE_EPS:
                best = ins
                choice = 2
            dp[i][j] = best
            back[i][j] = choice

    aligned_left: list[str | None] = []
    aligned_right: list[str | None] = []
    i, j = m, n
    while i > 0 or j > 0:
        step = back[i][j]
        if step == 0 and i > 0 and j > 0:
            aligned_left.append(left[i - 1])
            aligned_right.append(right[j - 1])
            i -= 1
            j -= 1
        elif step == 1 and i > 0:
            aligned_left.append(left[i - 1])
            aligned_right.append(None)
            i -= 1
        else:
            aligned_left.append(None)
            aligned_right.append(right[j - 1])
            j -= 1
    return tuple(reversed(aligned_left)), tuple(reversed(aligned_right))


def _compute_corpus_bcubed_stats(
    corpus_columns: Sequence[tuple[str, str]],
    *,
    missing_prediction_count: int,
    has_gap_mismatch: bool,
) -> tuple[float, float, float, bool]:
    """Compute corpus-wide B-Cubed precision, recall, F1, and bijectivity."""
    if not corpus_columns:
        return 0.0, 0.0, 0.0, False

    left_classes: dict[str, int] = {}
    right_classes: dict[str, int] = {}
    pair_counts: dict[tuple[str, str], int] = {}
    left_to_rights: dict[str, set[str]] = {}
    right_to_lefts: dict[str, set[str]] = {}

    for a, b in corpus_columns:
        left_classes[a] = left_classes.get(a, 0) + 1
        right_classes[b] = right_classes.get(b, 0) + 1
        pair_counts[(a, b)] = pair_counts.get((a, b), 0) + 1
        left_to_rights.setdefault(a, set()).add(b)
        right_to_lefts.setdefault(b, set()).add(a)

    corpus_precision = statistics.fmean(
        pair_counts[(a, b)] / left_classes[a] for a, b in corpus_columns
    )
    corpus_recall = statistics.fmean(
        pair_counts[(a, b)] / right_classes[b] for a, b in corpus_columns
    )
    denom = corpus_precision + corpus_recall
    corpus_f1 = (
        (2 * corpus_precision * corpus_recall / denom) if denom else 0.0
    )

    is_bijective = (
        missing_prediction_count == 0
        and not has_gap_mismatch
        and all(len(targets) == 1 for targets in left_to_rights.values())
        and all(len(sources) == 1 for sources in right_to_lefts.values())
    )
    return corpus_precision, corpus_recall, corpus_f1, is_bijective


def _align_corpus_relabel_invariant(
    word_pairs: Sequence[tuple[tuple[str, ...], tuple[str, ...]]],
    *,
    max_iterations: int = 3,
) -> tuple[list[tuple[str, str]], bool, dict[str, dict[str, int]]]:
    """2-pass (up to 3 EM iterations) correspondence-weighted corpus alignment.

    Pass 1 estimates symbol correspondence probabilities without relying on
    string identity: equal-length pairs are paired position-by-position first,
    falling back to position-proportional alignment when no equal-length pairs
    exist. Subsequent EM passes re-align every word pair via Needleman-Wunsch
    under the learned correspondence log-odds matrix until fixed point or
    ``max_iterations``.
    """
    non_empty_pairs = [(inf, ref) for inf, ref in word_pairs if inf and ref]
    all_left = frozenset(sym for inf, _ in non_empty_pairs for sym in inf)
    all_right = frozenset(sym for _, ref in non_empty_pairs for sym in ref)

    # Pass 1 seed (strictly independent of string identity)
    eq_pairs = [(inf, ref) for inf, ref in non_empty_pairs if len(inf) == len(ref)]
    est_pairs: list[tuple[str | None, str | None]] = []
    if eq_pairs:
        for inf, ref in eq_pairs:
            est_pairs.extend(zip(inf, ref, strict=True))
    elif non_empty_pairs:
        for inf, ref in non_empty_pairs:
            al, ar = _align_positional_initial(inf, ref)
            est_pairs.extend(zip(al, ar, strict=True))

    aligned_words: list[tuple[tuple[str | None, ...], tuple[str | None, ...]]] = []
    if non_empty_pairs:
        prev_alignments: list[tuple[tuple[str | None, ...], tuple[str | None, ...]]] | None = None
        for _iteration in range(max(1, max_iterations)):
            score_matrix = _build_correspondence_log_odds(
                est_pairs, all_left, all_right
            )
            current_alignments: list[
                tuple[tuple[str | None, ...], tuple[str | None, ...]]
            ] = []
            next_est_pairs: list[tuple[str | None, str | None]] = []
            for inf_segs, ref_segs in word_pairs:
                if not inf_segs:
                    al = (None,) * len(ref_segs)
                    ar: tuple[str | None, ...] = tuple(ref_segs)
                elif not ref_segs:
                    al = tuple(inf_segs)
                    ar = (None,) * len(inf_segs)
                else:
                    al, ar = _align_correspondence_weighted(
                        inf_segs, ref_segs, score_matrix
                    )
                    next_est_pairs.extend(zip(al, ar, strict=True))
                current_alignments.append((al, ar))
            aligned_words = current_alignments
            if prev_alignments is not None and current_alignments == prev_alignments:
                break
            prev_alignments = current_alignments
            est_pairs = next_est_pairs
    else:
        for inf_segs, ref_segs in word_pairs:
            if not inf_segs:
                aligned_words.append(((None,) * len(ref_segs), tuple(ref_segs)))
            else:
                aligned_words.append((tuple(inf_segs), (None,) * len(inf_segs)))

    relabel_columns: list[tuple[str, str]] = []
    has_gap_mismatch = False
    correspondence_counts: dict[str, dict[str, int]] = {}
    for al, ar in aligned_words:
        for a, b in zip(al, ar, strict=True):
            if (a is None) != (b is None):
                has_gap_mismatch = True
            left_sym = GAP if a is None else a
            right_sym = GAP if b is None else b
            relabel_columns.append((left_sym, right_sym))
            left_disp = _display_correspondence_symbol(left_sym)
            right_disp = _display_correspondence_symbol(right_sym)
            correspondence_counts.setdefault(left_disp, {})[right_disp] = (
                correspondence_counts.get(left_disp, {}).get(right_disp, 0) + 1
            )
    return relabel_columns, has_gap_mismatch, correspondence_counts


def compute_corpus_contrast_equivalence(
    inferred_forms: Mapping[str, Sequence[str] | None],
    reference_forms: Mapping[str, Sequence[str] | None],
    concept_ids: Sequence[str],
) -> dict[str, Any]:
    """Compare inferred vs. reference forms by both symbol identity and corpus-wide contrast structure.

    Because unanchored proto-reconstruction from daughter reflexes alone is
    identifiable only up to arbitrary proto-symbol relabelling unless anchored by
    typology or external attestations, this function reports:
    - ``raw_exact_rate`` and ``mean_ned`` (which penalise unanchored symbol choice),
    - legacy string-identity Levenshtein ``corpus_bcubed_precision``,
      ``corpus_bcubed_recall``, ``corpus_bcubed_f1``, and
      ``is_bijective_relabelling`` (preserved intact for comparability with
      historical ``B04``–``B09`` results), and
    - additive 2-pass correspondence-weighted (PMI / log-odds DP)
      ``relabel_invariant_corpus_bcubed_precision``,
      ``relabel_invariant_corpus_bcubed_recall``,
      ``relabel_invariant_corpus_bcubed_f1``,
      ``relabel_invariant_is_bijective``, and
      ``relabel_invariant_correspondence_map`` which remain invariant under
      arbitrary bijective symbol relabelling even in the presence of indels.
    """
    evaluated_concepts: list[str] = []
    missing_prediction_count = 0
    exact_count = 0
    ned_values: list[float] = []
    edit_distances: list[int] = []
    word_bcubed_f1s: list[float] = []
    corpus_columns: list[tuple[str, str]] = []
    word_pairs: list[tuple[tuple[str, ...], tuple[str, ...]]] = []
    has_gap_mismatch = False
    correspondence_counts: dict[str, dict[str, int]] = {}

    for cid in concept_ids:
        ref_raw = reference_forms.get(cid)
        if ref_raw is None:
            continue
        inf_raw = inferred_forms.get(cid)
        ref_segs = _strip_boundaries(ref_raw)
        if inf_raw is None:
            missing_prediction_count += 1
            has_gap_mismatch = True
            inf_segs: tuple[str, ...] = ()
        else:
            inf_segs = _strip_boundaries(inf_raw)
        evaluated_concepts.append(cid)
        word_pairs.append((inf_segs, ref_segs))

        if inf_raw is not None and inf_segs == ref_segs:
            exact_count += 1
        edit_distances.append(edit_distance(inf_segs, ref_segs))
        ned_values.append(normalized_edit_distance(inf_segs, ref_segs))
        word_bcubed_f1s.append(bcubed(inf_segs, ref_segs).f1)

        aligned_left, aligned_right = align(inf_segs, ref_segs)
        for a, b in zip(aligned_left, aligned_right, strict=True):
            if (a is None) != (b is None):
                has_gap_mismatch = True
            left_sym = GAP if a is None else a
            right_sym = GAP if b is None else b
            corpus_columns.append((left_sym, right_sym))
            left_disp = _display_correspondence_symbol(left_sym)
            right_disp = _display_correspondence_symbol(right_sym)
            correspondence_counts.setdefault(left_disp, {})[right_disp] = (
                correspondence_counts.get(left_disp, {}).get(right_disp, 0) + 1
            )

    if not corpus_columns:
        count = len(evaluated_concepts)
        raw_rate = exact_count / count if count else 0.0
        return {
            "evaluated_concept_count": count,
            "missing_prediction_count": missing_prediction_count,
            "raw_exact_count": exact_count,
            "raw_exact_rate": raw_rate,
            "exact_count": exact_count,
            "exact_rate": raw_rate,
            "mean_edit_distance": (
                statistics.fmean(edit_distances) if edit_distances else None
            ),
            "mean_ned": statistics.fmean(ned_values) if ned_values else None,
            "mean_word_bcubed_f1": (
                statistics.fmean(word_bcubed_f1s) if word_bcubed_f1s else None
            ),
            "corpus_bcubed_precision": 0.0,
            "corpus_bcubed_recall": 0.0,
            "corpus_bcubed_f1": 0.0,
            "is_bijective_relabelling": False,
            "symbol_correspondence_map": {},
            "relabel_invariant_corpus_bcubed_precision": 0.0,
            "relabel_invariant_corpus_bcubed_recall": 0.0,
            "relabel_invariant_corpus_bcubed_f1": 0.0,
            "relabel_invariant_is_bijective": False,
            "relabel_invariant_correspondence_map": {},
        }

    (
        corpus_precision,
        corpus_recall,
        corpus_f1,
        is_bijective,
    ) = _compute_corpus_bcubed_stats(
        corpus_columns,
        missing_prediction_count=missing_prediction_count,
        has_gap_mismatch=has_gap_mismatch,
    )

    (
        relabel_columns,
        relabel_has_gap_mismatch,
        relabel_correspondence_map,
    ) = _align_corpus_relabel_invariant(word_pairs)
    (
        relabel_precision,
        relabel_recall,
        relabel_f1,
        relabel_is_bijective,
    ) = _compute_corpus_bcubed_stats(
        relabel_columns,
        missing_prediction_count=missing_prediction_count,
        has_gap_mismatch=relabel_has_gap_mismatch
        or missing_prediction_count > 0,
    )

    count = len(evaluated_concepts)
    raw_rate = exact_count / count if count else 0.0
    return {
        "evaluated_concept_count": count,
        "missing_prediction_count": missing_prediction_count,
        "raw_exact_count": exact_count,
        "raw_exact_rate": raw_rate,
        "exact_count": exact_count,
        "exact_rate": raw_rate,
        "mean_edit_distance": statistics.fmean(edit_distances),
        "mean_ned": statistics.fmean(ned_values),
        "mean_word_bcubed_f1": statistics.fmean(word_bcubed_f1s),
        "corpus_bcubed_precision": corpus_precision,
        "corpus_bcubed_recall": corpus_recall,
        "corpus_bcubed_f1": corpus_f1,
        "is_bijective_relabelling": is_bijective,
        "symbol_correspondence_map": correspondence_counts,
        "relabel_invariant_corpus_bcubed_precision": relabel_precision,
        "relabel_invariant_corpus_bcubed_recall": relabel_recall,
        "relabel_invariant_corpus_bcubed_f1": relabel_f1,
        "relabel_invariant_is_bijective": relabel_is_bijective,
        "relabel_invariant_correspondence_map": relabel_correspondence_map,
    }


def compute_beam_best_corpus_contrast_equivalence(
    beam_candidates_by_concept: Mapping[
        str, Sequence[Sequence[str] | None] | None
    ],
    reference_forms: Mapping[str, Sequence[str] | None],
    concept_ids: Sequence[str],
) -> dict[str, Any]:
    """Compute beam-level corpus contrast equivalence alongside top-1.

    For each concept with a reference form, selects the best candidate in the
    beam by lowest normalized edit distance, then lowest edit distance, then
    highest word-level B-Cubed F1, with deterministic tie-breaking by earlier
    beam rank (and candidate token tuple). Returns the full
    ``compute_corpus_contrast_equivalence`` report (including both legacy and
    2-pass relabelling-invariant metrics) augmented with beam-selection
    diagnostics.
    """
    selected_forms: dict[str, tuple[str, ...] | None] = {}
    selected_ranks: dict[str, int | None] = {}
    non_top1_selected_count = 0

    for cid in concept_ids:
        ref_raw = reference_forms.get(cid)
        if ref_raw is None:
            continue
        ref_segs = _strip_boundaries(ref_raw)
        raw_cands = beam_candidates_by_concept.get(cid)
        indexed_cands: list[tuple[int, tuple[str, ...]]] = []
        if raw_cands is not None:
            for rank, cand in enumerate(raw_cands):
                if cand is None:
                    continue
                indexed_cands.append((rank, _strip_boundaries(cand)))
        if not indexed_cands:
            selected_forms[cid] = None
            selected_ranks[cid] = None
            continue

        best_rank, best_segs = min(
            indexed_cands,
            key=lambda item: (
                normalized_edit_distance(item[1], ref_segs),
                edit_distance(item[1], ref_segs),
                -bcubed(item[1], ref_segs).f1,
                item[0],
                item[1],
            ),
        )
        selected_forms[cid] = best_segs
        selected_ranks[cid] = best_rank
        if best_rank > 0:
            non_top1_selected_count += 1

    result = compute_corpus_contrast_equivalence(
        selected_forms, reference_forms, concept_ids
    )
    result["selection_mode"] = "beam_best"
    result["selected_candidate_ranks"] = selected_ranks
    result["non_top1_selected_count"] = non_top1_selected_count
    return result


def _compute_complexity_report(
    hypothesis: ForwardBranchHypothesis,
    *,
    dev_ancestor_forms: Mapping[str, Sequence[str] | None],
    dev_concept_to_etymon_id: Mapping[str, str],
) -> ForwardComplexityReport:
    rules = hypothesis.parsed_rules()
    engine = RuleEngine()

    total_target_tokens = sum(len(r.target.tokens) for r in rules)
    total_replacement_tokens = sum(len(r.replacement.tokens) for r in rules)
    total_context_tokens = sum(
        (
            sum(len(slot) for slot in r.environment.left.slots)
            if r.environment.left
            else 0
        )
        + (
            sum(len(slot) for slot in r.environment.right.slots)
            if r.environment.right
            else 0
        )
        for r in rules
    )
    boundary_constraint_count = sum(
        int(r.environment.word_initial) + int(r.environment.word_final)
        for r in rules
    )
    lexical_exception_tokens = sum(
        len(exc.override_segments) for exc in hypothesis.lexical_exceptions
    )
    description_token_complexity = (
        total_target_tokens
        + total_replacement_tokens
        + total_context_tokens
        + boundary_constraint_count
        + lexical_exception_tokens
    )

    current_forms = tuple(
        LexicalForm(
            form_id=f"{hypothesis.parent_node_id}:{cid}",
            variety_id=hypothesis.parent_node_id,
            concept_id=cid,
            segments=cleaned,
        )
        for cid, segs in dev_ancestor_forms.items()
        if (cleaned := _clean_phonetic_segments(segs))
    )

    single_etymon_rule_ids: list[str] = []
    zero_application_rule_ids: list[str] = []
    for rule in rules:
        if not current_forms:
            zero_application_rule_ids.append(rule.rule_id)
            single_etymon_rule_ids.append(rule.rule_id)
            continue
        report = engine.apply_rule(rule, current_forms)
        applied_etymons: set[str] = set()
        for form, result in zip(current_forms, report.results, strict=True):
            if (
                result.status is ApplicationStatus.APPLIED
                and result.locations
            ):
                applied_etymons.add(
                    dev_concept_to_etymon_id.get(
                        form.concept_id, form.concept_id
                    )
                )
        if len(applied_etymons) == 0:
            zero_application_rule_ids.append(rule.rule_id)
        if len(applied_etymons) <= 1:
            single_etymon_rule_ids.append(rule.rule_id)
        current_forms = tuple(
            _update_form_segments(form, result.output_segments)
            for form, result in zip(current_forms, report.results, strict=True)
        )

    exc_count = len(hypothesis.lexical_exceptions)
    return ForwardComplexityReport(
        rule_count=len(rules),
        total_target_tokens=total_target_tokens,
        total_replacement_tokens=total_replacement_tokens,
        total_context_tokens=total_context_tokens,
        boundary_constraint_count=boundary_constraint_count,
        lexical_exception_count=exc_count,
        max_lexical_exceptions=hypothesis.max_lexical_exceptions,
        exception_bound_exceeded=exc_count > hypothesis.max_lexical_exceptions,
        single_etymon_dev_rule_ids=tuple(single_etymon_rule_ids),
        zero_application_dev_rule_ids=tuple(zero_application_rule_ids),
        description_token_complexity=description_token_complexity,
        assumptions_note=(
            "description_token_complexity sums target tokens, replacement tokens, "
            "left/right environment tokens, word-boundary markers (#), and "
            "lexical-exception override tokens. single_etymon_dev_rule_ids flags "
            "rules whose APPLIED locations occur in <= 1 development etymon."
        ),
    )


def _etymon_support_key(
    concept_id: str,
    concept_to_etymon_id: Mapping[str, str | None] | None,
) -> tuple[str, str]:
    raw = concept_to_etymon_id.get(concept_id) if concept_to_etymon_id is not None else None
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return ("concept", concept_id)
    return ("etymon", str(raw))


def compute_forward_rule_support(
    hypothesis: ForwardBranchHypothesis,
    *,
    dev_ancestor_forms: Mapping[str, Sequence[str] | None] | None,
    dev_target_daughter_forms: Mapping[str, Sequence[str]] | None = None,
    dev_concept_to_etymon_id: Mapping[str, str | None] | None = None,
    eval_per_concept_results: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute display-only per-rule etymon support and leave-one-etymon-out summaries.

    For each rule ``r_idx`` in cascade order, counts:
    - ``dev_scope_etymon_count`` (``n``): distinct dev etyma (or ``("concept", cid)``
      when etymon ID is ``None``) where ``r_idx`` fires at its cascade position on
      the intermediate form reaching ``r_idx``.
    - ``dev_exact_hit_etymon_count`` (``x``): subset of those ``n`` dev etyma whose
      full-cascade prediction matches ``dev_target_daughter_forms``.
    - Display-only support indicators (never gates):
      ``passes_majority_min3`` (``n >= 3 and 2 * x > n``) and
      ``passes_ge2hit`` (``x >= 2 and 2 * x > n``).
    - Leave-one-etymon-out (``loo``) counts checking, for each exact dev etymon ``e``,
      whether all rules firing on ``e`` pass ``majority_min3`` / ``ge2hit`` on ``dev \\ {e}``.
    - ``eval_zero_dev_support_rule_ids``: rules firing on the evaluated split despite
      ``dev_scope_etymon_count == 0``.
    """
    rules = hypothesis.parsed_rules()
    engine = RuleEngine()

    dev_scope_available = dev_ancestor_forms is not None
    dev_cleaned_anc: dict[str, tuple[str, ...]] = {}
    if dev_ancestor_forms is not None:
        for cid, segs in dev_ancestor_forms.items():
            cleaned = _clean_phonetic_segments(segs)
            if cleaned:
                dev_cleaned_anc[cid] = cleaned
    dev_concepts = list(dev_cleaned_anc.keys())
    dev_targets_available = bool(dev_concepts) and (
        dev_target_daughter_forms is not None
        and all(
            cid in dev_target_daughter_forms
            and bool(_clean_phonetic_segments(dev_target_daughter_forms[cid]))
            for cid in dev_concepts
        )
    )

    current_forms = tuple(
        LexicalForm(
            form_id=f"{hypothesis.parent_node_id}:{cid}",
            variety_id=hypothesis.parent_node_id,
            concept_id=cid,
            segments=dev_cleaned_anc[cid],
        )
        for cid in dev_concepts
    )

    etymon_concepts: dict[tuple[str, str], list[str]] = {}
    etymon_fired_rules: dict[tuple[str, str], set[int]] = {}
    for cid in dev_concepts:
        ekey = _etymon_support_key(cid, dev_concept_to_etymon_id)
        etymon_concepts.setdefault(ekey, []).append(cid)
        etymon_fired_rules.setdefault(ekey, set())

    fired_etyma_by_rule: list[set[tuple[str, str]]] = [set() for _ in rules]
    for r_idx, rule in enumerate(rules):
        if not current_forms:
            continue
        report = engine.apply_rule(rule, current_forms)
        next_forms: list[LexicalForm] = []
        for form, res in zip(current_forms, report.results, strict=True):
            if res.status is ApplicationStatus.APPLIED and res.locations:
                ekey = _etymon_support_key(form.concept_id, dev_concept_to_etymon_id)
                fired_etyma_by_rule[r_idx].add(ekey)
                etymon_fired_rules[ekey].add(r_idx)
            next_forms.append(_update_form_segments(form, res.output_segments))
        current_forms = tuple(next_forms)

    regular_pred_by_cid = {form.concept_id: form.segments for form in current_forms}
    etymon_exact: dict[tuple[str, str], bool] = {}
    if dev_targets_available and dev_target_daughter_forms is not None:
        for ekey, cids in etymon_concepts.items():
            etymon_exact[ekey] = all(
                regular_pred_by_cid[cid]
                == _clean_phonetic_segments(dev_target_daughter_forms[cid])
                for cid in cids
            )

    eval_fired_counts = [0] * len(rules)
    if eval_per_concept_results is not None:
        for rec in eval_per_concept_results:
            for trace in rec.get("rule_traces") or ():
                if (
                    trace.get("status") == ApplicationStatus.APPLIED.value
                    and trace.get("locations")
                ):
                    step_idx = int(trace["step_index"])
                    if 0 <= step_idx < len(rules):
                        eval_fired_counts[step_idx] += 1

    rule_rows: list[dict[str, Any]] = []
    n_by_rule: list[int] = []
    x_by_rule: list[int | None] = []
    eval_zero_dev_support_rule_ids: list[str] = []

    for r_idx, rule in enumerate(rules):
        scoped_etyma = fired_etyma_by_rule[r_idx]
        n = len(scoped_etyma)
        n_by_rule.append(n)
        if dev_targets_available:
            x = sum(1 for ekey in scoped_etyma if etymon_exact[ekey])
            x_by_rule.append(x)
            hit_rate: float | None = (x / n) if n > 0 else None
            passes_maj3 = bool(n >= 3 and 2 * x > n)
            passes_ge2 = bool(x >= 2 and 2 * x > n)
        else:
            x = None
            x_by_rule.append(None)
            hit_rate = None
            passes_maj3 = False
            passes_ge2 = False

        if dev_scope_available and eval_fired_counts[r_idx] > 0 and n == 0:
            if rule.rule_id not in eval_zero_dev_support_rule_ids:
                eval_zero_dev_support_rule_ids.append(rule.rule_id)

        rule_rows.append(
            {
                "step_index": r_idx,
                "rule_id": rule.rule_id,
                "rule_source": rule.source,
                "dev_scope_etymon_count": n if dev_scope_available else None,
                "dev_exact_hit_etymon_count": x,
                "dev_exact_hit_rate": hit_rate,
                "passes_majority_min3": passes_maj3,
                "passes_ge2hit": passes_ge2,
                "eval_fired_concept_count": eval_fired_counts[r_idx],
            }
        )

    dev_etymon_count = len(etymon_concepts)
    if dev_targets_available:
        dev_exact_etymon_count: int | None = sum(
            1 for ok in etymon_exact.values() if ok
        )
        loo_maj3 = 0
        loo_ge2 = 0
        for ekey, is_exact in etymon_exact.items():
            if not is_exact:
                continue
            fired = etymon_fired_rules[ekey]
            ok_maj3 = True
            ok_ge2 = True
            for r_idx in fired:
                n_loo = n_by_rule[r_idx] - 1
                x_raw = x_by_rule[r_idx]
                assert x_raw is not None
                x_loo = x_raw - 1
                if not (n_loo >= 3 and 2 * x_loo > n_loo):
                    ok_maj3 = False
                if not (x_loo >= 2 and 2 * x_loo > n_loo):
                    ok_ge2 = False
            if ok_maj3:
                loo_maj3 += 1
            if ok_ge2:
                loo_ge2 += 1
        loo_summary: dict[str, Any] = {
            "dev_etymon_count": dev_etymon_count,
            "dev_exact_etymon_count": dev_exact_etymon_count,
            "loo_supported_exact_etymon_count_majority_min3": loo_maj3,
            "loo_supported_exact_etymon_count_ge2hit": loo_ge2,
            "loo_supported_exact_etymon_rate_majority_min3": (
                loo_maj3 / dev_etymon_count if dev_etymon_count else 0.0
            ),
            "loo_supported_exact_etymon_rate_ge2hit": (
                loo_ge2 / dev_etymon_count if dev_etymon_count else 0.0
            ),
        }
    else:
        dev_exact_etymon_count = None
        loo_summary = {
            "dev_etymon_count": dev_etymon_count if dev_scope_available else 0,
            "dev_exact_etymon_count": None,
            "loo_supported_exact_etymon_count_majority_min3": None,
            "loo_supported_exact_etymon_count_ge2hit": None,
            "loo_supported_exact_etymon_rate_majority_min3": None,
            "loo_supported_exact_etymon_rate_ge2hit": None,
        }

    return {
        "support_version": RULE_SUPPORT_VERSION,
        "display_only": True,
        "dev_scope_available": dev_scope_available,
        "dev_targets_available": dev_targets_available,
        "dev_etymon_count": dev_etymon_count if dev_scope_available else 0,
        "dev_exact_etymon_count": dev_exact_etymon_count,
        "rules": rule_rows,
        "loo": loo_summary,
        "eval_zero_dev_support_rule_ids": eval_zero_dev_support_rule_ids,
    }


def build_residual_autopsy(
    per_concept_results: Sequence[Mapping[str, Any]],
    *,
    evidence_channel: str,
) -> dict[str, Any]:
    """Group segment-level alignment residuals by mismatch pattern and local predicted context."""
    clusters: dict[str, dict[str, Any]] = {}
    mismatched_concept_ids: list[str] = []

    for item in per_concept_results:
        pred_raw = item.get("predicted_segments")
        obs_raw = item.get("target_segments")
        if pred_raw is None or obs_raw is None or item.get("exact", False):
            continue
        cid = str(item["concept_id"])
        etymon_id = str(item.get("etymon_id", cid))
        mismatched_concept_ids.append(cid)

        pred = tuple(pred_raw)
        obs = tuple(obs_raw)
        aligned_pred, aligned_obs = align(pred, obs)
        width = len(aligned_pred)

        for idx in range(width):
            p_tok = aligned_pred[idx]
            o_tok = aligned_obs[idx]
            if p_tok == o_tok:
                continue
            pred_sym = p_tok if p_tok is not None else "Ø"
            obs_sym = o_tok if o_tok is not None else "Ø"

            left_ctx = "#"
            for left_i in range(idx - 1, -1, -1):
                if aligned_pred[left_i] is not None:
                    left_ctx = str(aligned_pred[left_i])
                    break
            right_ctx = "#"
            for right_i in range(idx + 1, width):
                if aligned_pred[right_i] is not None:
                    right_ctx = str(aligned_pred[right_i])
                    break

            pattern = f"{pred_sym} != {obs_sym} / {left_ctx}_{right_ctx}"
            entry = clusters.setdefault(
                pattern,
                {
                    "pattern": pattern,
                    "predicted_token": pred_sym,
                    "observed_token": obs_sym,
                    "left_context": left_ctx,
                    "right_context": right_ctx,
                    "count": 0,
                    "concept_ids": [],
                    "etymon_ids": [],
                    "examples": [],
                },
            )
            entry["count"] += 1
            if cid not in entry["concept_ids"]:
                entry["concept_ids"].append(cid)
            if etymon_id not in entry["etymon_ids"]:
                entry["etymon_ids"].append(etymon_id)
            entry["examples"].append(
                {
                    "concept_id": cid,
                    "etymon_id": etymon_id,
                    "predicted": " ".join(pred),
                    "observed": " ".join(obs),
                }
            )

    sorted_clusters = sorted(
        clusters.values(),
        key=lambda c: (-int(c["count"]), str(c["pattern"])),
    )
    return {
        "evidence_channel": evidence_channel,
        "mismatched_concept_count": len(mismatched_concept_ids),
        "mismatched_concept_ids": mismatched_concept_ids,
        "recurring_mismatch_clusters": sorted_clusters,
    }


def _aggregate_subset_metrics(
    subset_cids: Sequence[str],
    results_by_cid: Mapping[str, dict[str, Any]],
) -> dict[str, Any]:
    planned_count = len(subset_cids)
    items = [results_by_cid[cid] for cid in subset_cids if cid in results_by_cid]
    available = [item for item in items if not item["missing_output"]]
    available_count = len(available)
    missing_count = planned_count - available_count
    coverage = (available_count / planned_count) if planned_count else 0.0
    exact_count = sum(1 for item in available if item["exact"])
    exact_rate = (exact_count / planned_count) if planned_count else 0.0
    conditional_available_exact_rate = (
        (exact_count / available_count) if available_count else 0.0
    )

    if available:
        mean_ed: float | None = statistics.fmean(
            float(item["edit_distance"]) for item in available
        )
        mean_ned: float | None = statistics.fmean(
            float(item["normalized_edit_distance"]) for item in available
        )
        mean_bcubed_f1: float | None = statistics.fmean(
            float(item["bcubed_f1"]) for item in available
        )
    else:
        mean_ed = None
        mean_ned = None
        mean_bcubed_f1 = None

    unconditional_ned = (
        statistics.fmean(
            float(item["normalized_edit_distance"])
            if not item["missing_output"]
            else 1.0
            for item in items
        )
        if items
        else None
    )

    return {
        "planned_count": planned_count,
        "available_count": available_count,
        "missing_count": missing_count,
        "coverage": coverage,
        "exact_count": exact_count,
        "exact_rate": exact_rate,
        "conditional_available_exact_rate": conditional_available_exact_rate,
        "mean_edit_distance": mean_ed,
        "mean_ned": mean_ned,
        "unconditional_mean_ned": unconditional_ned,
        "mean_bcubed_f1": mean_bcubed_f1,
    }


def evaluate_forward_split(
    hypothesis: ForwardBranchHypothesis,
    *,
    split_name: str,
    concept_ids: Sequence[str],
    concept_to_etymon_id: Mapping[str, str],
    ancestor_forms: Mapping[str, Sequence[str] | None],
    target_daughter_forms: Mapping[str, Sequence[str]],
    underdetermined_concept_ids: Sequence[str] = (),
    sister_forms_by_concept: Mapping[str, Mapping[str, Sequence[str]]] | None = None,
    reference_ancestor_forms: Mapping[str, Sequence[str] | None] | None = None,
    dev_ancestor_forms_for_complexity: Mapping[str, Sequence[str] | None] | None = None,
    dev_concept_to_etymon_id: Mapping[str, str] | None = None,
    dev_target_daughter_forms: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, Any]:
    """Execute a forward branch hypothesis on ``concept_ids`` and grade against ``target_daughter_forms``."""
    engine = RuleEngine()
    parsed_rules = hypothesis.parsed_rules()
    exceptions_by_cid = {
        exc.concept_id: exc for exc in hypothesis.lexical_exceptions
    }
    underdetermined_set = set(underdetermined_concept_ids)
    sister_lookup = sister_forms_by_concept or {}

    per_concept_results: list[dict[str, Any]] = []
    results_by_cid: dict[str, dict[str, Any]] = {}
    ancestor_source_counts: dict[str, int] = {}
    unattested_inferred_input_count = 0
    unattested_predicted_reflex_count = 0

    for cid in concept_ids:
        if cid not in target_daughter_forms:
            raise KeyError(
                f"Concept {cid!r} is missing from target_daughter_forms"
            )
        target_segs = _strip_boundaries(target_daughter_forms[cid])
        etymon_id = concept_to_etymon_id.get(cid, cid)
        is_underdetermined = cid in underdetermined_set
        sisters_for_cid = {
            sis_id: _strip_boundaries(segs)
            for sis_id, segs in sister_lookup.get(cid, {}).items()
        }

        raw_anc = ancestor_forms.get(cid)
        anc_segs = _clean_phonetic_segments(raw_anc)
        if not anc_segs:
            record: dict[str, Any] = {
                "concept_id": cid,
                "etymon_id": etymon_id,
                "underdetermined": is_underdetermined,
                "missing_output": True,
                "ancestor_segments": None,
                "ancestor_source_kind": None,
                "regular_cascade_segments": None,
                "predicted_segments": None,
                "target_segments": list(target_segs),
                "lexical_exception_applied": False,
                "would_empty_form_triggered": False,
                "predicted_unattested_in_sisters": False,
                "exact": False,
                "edit_distance": None,
                "normalized_edit_distance": None,
                "bcubed_precision": None,
                "bcubed_recall": None,
                "bcubed_f1": None,
                "rule_traces": [],
            }
            per_concept_results.append(record)
            results_by_cid[cid] = record
            continue

        source_kind = classify_ancestor_source(
            anc_segs,
            sisters_for_cid,
            regime=hypothesis.ancestor_regime,
        )
        ancestor_source_counts[source_kind.value] = (
            ancestor_source_counts.get(source_kind.value, 0) + 1
        )
        if source_kind is AncestorSourceKind.INFERRED_UNATTESTED:
            unattested_inferred_input_count += 1

        current_form = LexicalForm(
            form_id=f"{hypothesis.parent_node_id}:{cid}",
            variety_id=hypothesis.parent_node_id,
            concept_id=cid,
            segments=anc_segs,
        )
        traces: list[dict[str, Any]] = []
        would_empty_triggered = False

        for step_idx, rule in enumerate(parsed_rules):
            report = engine.apply_rule(rule, (current_form,))
            res = report.results[0]
            if res.status is ApplicationStatus.WOULD_EMPTY_FORM:
                would_empty_triggered = True
            stage_trace = ForwardRuleStageTrace(
                step_index=step_idx,
                rule_id=rule.rule_id,
                rule_source=rule.source,
                status=res.status.value,
                input_segments=res.input_segments,
                output_segments=res.output_segments,
                locations=tuple(
                    (loc.start_token, loc.end_token) for loc in res.locations
                ),
                explanation=res.explanation,
            )
            traces.append(stage_trace.as_dict())
            current_form = _update_form_segments(current_form, res.output_segments)

        regular_segments = current_form.segments
        if cid in exceptions_by_cid:
            lexical_exception_applied = True
            predicted_segs = _strip_boundaries(
                exceptions_by_cid[cid].override_segments
            )
        else:
            lexical_exception_applied = False
            predicted_segs = regular_segments

        graded = compare_to_nearest(predicted_segs, (target_segs,))
        sister_segment_tuples = {
            tuple(segs) for segs in sisters_for_cid.values()
        }
        predicted_unattested = bool(sister_segment_tuples) and (
            predicted_segs not in sister_segment_tuples
        )
        if predicted_unattested:
            unattested_predicted_reflex_count += 1

        record = {
            "concept_id": cid,
            "etymon_id": etymon_id,
            "underdetermined": is_underdetermined,
            "missing_output": False,
            "ancestor_segments": list(anc_segs),
            "ancestor_source_kind": source_kind.value,
            "regular_cascade_segments": list(regular_segments),
            "predicted_segments": list(predicted_segs),
            "target_segments": list(target_segs),
            "lexical_exception_applied": lexical_exception_applied,
            "would_empty_form_triggered": would_empty_triggered,
            "predicted_unattested_in_sisters": predicted_unattested,
            "exact": graded.exact,
            "edit_distance": graded.edit_distance,
            "normalized_edit_distance": graded.normalized_edit_distance,
            "bcubed_precision": graded.bcubed_precision,
            "bcubed_recall": graded.bcubed_recall,
            "bcubed_f1": graded.bcubed_f1,
            "rule_traces": traces,
        }
        per_concept_results.append(record)
        results_by_cid[cid] = record

    validated_cids = tuple(
        cid for cid in concept_ids if cid not in underdetermined_set
    )
    underdetermined_cids = tuple(
        cid for cid in concept_ids if cid in underdetermined_set
    )

    all_planned_metrics = _aggregate_subset_metrics(concept_ids, results_by_cid)
    validated_metrics = _aggregate_subset_metrics(
        validated_cids, results_by_cid
    )
    underdetermined_metrics = _aggregate_subset_metrics(
        underdetermined_cids, results_by_cid
    )

    ancestor_evaluation: dict[str, Any] | None = None
    if reference_ancestor_forms is not None:
        ancestor_evaluation = compute_corpus_contrast_equivalence(
            ancestor_forms,
            reference_ancestor_forms,
            validated_cids,
        )

    complexity_report = _compute_complexity_report(
        hypothesis,
        dev_ancestor_forms=(
            dev_ancestor_forms_for_complexity
            if dev_ancestor_forms_for_complexity is not None
            else ancestor_forms
        ),
        dev_concept_to_etymon_id=(
            dev_concept_to_etymon_id
            if dev_concept_to_etymon_id is not None
            else concept_to_etymon_id
        ),
    )

    is_dev_split = _is_dev_split_name(split_name)
    if is_dev_split:
        support_dev_anc: Mapping[str, Sequence[str] | None] | None = (
            dev_ancestor_forms_for_complexity
            if dev_ancestor_forms_for_complexity is not None
            else {cid: ancestor_forms.get(cid) for cid in concept_ids}
        )
        support_dev_targets: Mapping[str, Sequence[str]] | None = (
            dev_target_daughter_forms
            if dev_target_daughter_forms is not None
            else target_daughter_forms
        )
        support_dev_etym: Mapping[str, str | None] | None = (
            dev_concept_to_etymon_id
            if dev_concept_to_etymon_id is not None
            else concept_to_etymon_id
        )
    else:
        # Held-out split: never fall back to evaluated split targets/ancestors.
        support_dev_anc = dev_ancestor_forms_for_complexity
        support_dev_targets = dev_target_daughter_forms
        eval_concept_set = set(concept_ids)
        eval_etymon_keys = {
            _etymon_support_key(cid, concept_to_etymon_id) for cid in concept_ids
        }
        dev_cids_present: set[str] = set()
        if support_dev_anc is not None:
            dev_cids_present.update(support_dev_anc.keys())
        if support_dev_targets is not None:
            dev_cids_present.update(support_dev_targets.keys())
        overlapping_concepts = sorted(eval_concept_set & dev_cids_present)
        if overlapping_concepts:
            raise ValueError(
                f"Held-out split {split_name!r} overlaps dev concept_ids: "
                f"{overlapping_concepts}"
            )
        raw_dev_etym = (
            dev_concept_to_etymon_id
            if dev_concept_to_etymon_id is not None
            else concept_to_etymon_id
        )
        support_dev_etym = (
            {cid: raw_dev_etym.get(cid) for cid in dev_cids_present}
            if (raw_dev_etym is not None and dev_cids_present)
            else None
        )
        dev_etymon_keys = {
            _etymon_support_key(cid, support_dev_etym) for cid in dev_cids_present
        }
        overlapping_etyma = sorted(eval_etymon_keys & dev_etymon_keys)
        if overlapping_etyma:
            raise ValueError(
                f"Held-out split {split_name!r} overlaps dev etymon IDs: "
                f"{[ek[1] for ek in overlapping_etyma]}"
            )

    rule_support = compute_forward_rule_support(
        hypothesis,
        dev_ancestor_forms=support_dev_anc,
        dev_target_daughter_forms=support_dev_targets,
        dev_concept_to_etymon_id=support_dev_etym,
        eval_per_concept_results=per_concept_results,
    )

    evidence_channel = (
        "development_fitting"
        if is_dev_split
        else "offline_held_out_scorer_only"
    )
    residual_autopsy = build_residual_autopsy(
        per_concept_results,
        evidence_channel=evidence_channel,
    )

    return {
        "evaluator_version": FORWARD_EVALUATOR_VERSION,
        "split_name": split_name,
        "hypothesis_id": hypothesis.hypothesis_id,
        "parent_node_id": hypothesis.parent_node_id,
        "child_node_id": hypothesis.child_node_id,
        "direction": hypothesis.direction,
        "ancestor_regime": hypothesis.ancestor_regime,
        "privileged_operator_control": hypothesis.privileged_operator_control,
        "deployable_baseline": hypothesis.deployable_baseline,
        "rule_sources": list(hypothesis.rule_sources),
        "lexical_exceptions": [
            exc.model_dump(mode="json") for exc in hypothesis.lexical_exceptions
        ],
        "all_planned": all_planned_metrics,
        "validated_only": validated_metrics,
        "underdetermined_only": underdetermined_metrics,
        "ancestor_source_kind_counts": ancestor_source_counts,
        "unattested_inferred_input_count": unattested_inferred_input_count,
        "unattested_predicted_reflex_count": unattested_predicted_reflex_count,
        "ancestor_evaluation": ancestor_evaluation,
        "complexity_report": complexity_report.as_dict(),
        "rule_support": rule_support,
        "residual_autopsy": residual_autopsy,
        "per_concept": per_concept_results,
    }


def compare_forward_hypotheses(
    before_eval: Mapping[str, Any],
    after_eval: Mapping[str, Any],
) -> dict[str, Any]:
    """Compare two ``evaluate_forward_split`` results on the same split."""
    before_by_cid = {
        str(item["concept_id"]): item
        for item in before_eval.get("per_concept", ())
    }
    after_by_cid = {
        str(item["concept_id"]): item
        for item in after_eval.get("per_concept", ())
    }
    common_cids = [cid for cid in before_by_cid if cid in after_by_cid]

    repaired: list[str] = []
    newly_broken: list[str] = []
    unchanged_exact: list[str] = []
    unchanged_wrong: list[str] = []
    underdetermined_repaired: list[str] = []
    underdetermined_newly_broken: list[str] = []
    per_concept_changes: list[dict[str, Any]] = []

    for cid in common_cids:
        b_item = before_by_cid[cid]
        a_item = after_by_cid[cid]
        is_underdetermined = bool(b_item.get("underdetermined", False)) or bool(
            a_item.get("underdetermined", False)
        )
        b_exact = bool(b_item.get("exact", False))
        a_exact = bool(a_item.get("exact", False))
        if not b_exact and a_exact:
            outcome = "repaired"
            if is_underdetermined:
                underdetermined_repaired.append(cid)
            else:
                repaired.append(cid)
        elif b_exact and not a_exact:
            outcome = "newly_broken"
            if is_underdetermined:
                underdetermined_newly_broken.append(cid)
            else:
                newly_broken.append(cid)
        elif b_exact and a_exact:
            outcome = "unchanged_exact"
            if not is_underdetermined:
                unchanged_exact.append(cid)
        else:
            outcome = "unchanged_wrong"
            if not is_underdetermined:
                unchanged_wrong.append(cid)

        if b_item.get("predicted_segments") != a_item.get("predicted_segments"):
            per_concept_changes.append(
                {
                    "concept_id": cid,
                    "underdetermined": is_underdetermined,
                    "outcome": outcome,
                    "before_predicted": b_item.get("predicted_segments"),
                    "after_predicted": a_item.get("predicted_segments"),
                    "target_segments": a_item.get("target_segments"),
                }
            )

    b_val = before_eval.get("validated_only", {})
    a_val = after_eval.get("validated_only", {})
    b_ned = b_val.get("mean_ned")
    a_ned = a_val.get("mean_ned")
    delta_ned = (
        (float(a_ned) - float(b_ned))
        if (a_ned is not None and b_ned is not None)
        else None
    )

    comparison: dict[str, Any] = {
        "before_hypothesis_id": before_eval.get("hypothesis_id"),
        "after_hypothesis_id": after_eval.get("hypothesis_id"),
        "split_name": after_eval.get("split_name"),
        "repaired_concept_ids": repaired,
        "newly_broken_concept_ids": newly_broken,
        "unchanged_exact_concept_ids": unchanged_exact,
        "unchanged_wrong_concept_ids": unchanged_wrong,
        "underdetermined_repaired_concept_ids": underdetermined_repaired,
        "underdetermined_newly_broken_concept_ids": underdetermined_newly_broken,
        "delta_validated_exact_count": int(a_val.get("exact_count", 0))
        - int(b_val.get("exact_count", 0)),
        "delta_validated_exact_rate": float(a_val.get("exact_rate", 0.0))
        - float(b_val.get("exact_rate", 0.0)),
        "delta_validated_mean_ned": delta_ned,
        "per_concept_changes": per_concept_changes,
    }
    before_support = before_eval.get("rule_support")
    after_support = after_eval.get("rule_support")
    if isinstance(before_support, Mapping) or isinstance(after_support, Mapping):
        comparison["before_rule_support_loo"] = (
            before_support.get("loo") if isinstance(before_support, Mapping) else None
        )
        comparison["after_rule_support_loo"] = (
            after_support.get("loo") if isinstance(after_support, Mapping) else None
        )
    return comparison


def evaluate_rule_order_permutations(
    rule_sources: Sequence[str],
    *,
    ancestor_forms: Mapping[str, Sequence[str]],
    target_daughter_forms: Mapping[str, Sequence[str]],
    concept_ids: Sequence[str],
) -> dict[str, Any]:
    """Evaluate all ``k!`` permutations of a fixed forward rule set (auxiliary ordering check)."""
    engine = RuleEngine()
    parsed_by_source = {src: parse_rule(src) for src in rule_sources}

    base_forms = tuple(
        LexicalForm(
            form_id=f"anc:{cid}",
            variety_id="anc",
            concept_id=cid,
            segments=_strip_boundaries(ancestor_forms[cid]),
        )
        for cid in concept_ids
    )
    target_by_cid = {
        cid: _strip_boundaries(target_daughter_forms[cid])
        for cid in concept_ids
    }

    ranking: list[dict[str, Any]] = []
    for perm in itertools.permutations(rule_sources):
        rules = tuple(parsed_by_source[src] for src in perm)
        out_forms, _ = engine.apply_rules(rules, base_forms)
        exact_count = 0
        neds: list[float] = []
        mismatched: list[str] = []
        for form in out_forms:
            target = target_by_cid[form.concept_id]
            if form.segments == target:
                exact_count += 1
            else:
                mismatched.append(form.concept_id)
            neds.append(normalized_edit_distance(form.segments, target))
        total = len(concept_ids)
        ranking.append(
            {
                "order": list(perm),
                "exact_count": exact_count,
                "exact_rate": (exact_count / total) if total else 0.0,
                "mean_ned": statistics.fmean(neds) if neds else 0.0,
                "mismatched_concept_ids": mismatched,
            }
        )

    ranking.sort(
        key=lambda entry: (
            -int(entry["exact_count"]),
            float(entry["mean_ned"]),
            entry["order"],
        )
    )
    best_exact = ranking[0]["exact_count"] if ranking else 0
    winning_orders = [
        entry["order"]
        for entry in ranking
        if entry["exact_count"] == best_exact
    ]
    exact_match_permutation_count = sum(
        1
        for entry in ranking
        if entry["exact_count"] == len(concept_ids) and len(concept_ids) > 0
    )

    return {
        "task_kind": "auxiliary_rule_ordering",
        "rule_count": len(rule_sources),
        "permutation_count": len(ranking),
        "exact_match_permutation_count": exact_match_permutation_count,
        "unique_winning_order": len(winning_orders) == 1,
        "winning_orders": winning_orders,
        "permutation_ranking": ranking,
    }


__all__ = [
    "AncestorSourceKind",
    "ETYMON_SPLIT_VERSION",
    "EtymonClusterSplit",
    "FORWARD_EVALUATOR_VERSION",
    "ForwardBranchHypothesis",
    "ForwardComplexityReport",
    "ForwardLexicalException",
    "ForwardRuleStageTrace",
    "RULE_SUPPORT_VERSION",
    "build_etymon_cluster_split",
    "build_residual_autopsy",
    "check_forward_cascade_invertibility",
    "classify_ancestor_source",
    "compare_forward_hypotheses",
    "compute_corpus_contrast_equivalence",
    "compute_forward_rule_support",
    "evaluate_forward_split",
    "evaluate_rule_order_permutations",
    "mask_target_daughter_in_payload",
    "verify_no_target_leakage",
]
