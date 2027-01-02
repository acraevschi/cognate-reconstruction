"""Rationale-first branch chronology & downward verification tools for ``FamilyWorkspace``.

Implements §5.2 and §8.5 contracts:
- ``edit_branch_rules`` (Class A2 mutator; ``rationale: MinLen12Str`` strictly key #1)
- ``verify_branch_derivation`` (Class C read-only; strictly omits ``rationale``; default ``failures_only=True``)
- ``verify_family_derivation`` (Class C read-only; strictly omits ``rationale``; default ``failures_only=True``)
- ``test_sound_law`` (workspace node/branch read-only preview via 10-op ``ForwardRuleEngine``; no ``rationale``)
- ``test_rule_cascade`` (workspace node/branch read-only preview via 10-op ``ForwardRuleEngine``; no ``rationale``)
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from pydantic import ConfigDict, Field, model_validator

from cognate_reconstruction.agent.error_codes import ToolInputError
from cognate_reconstruction.agent.tools.registry import ToolRegistry, ToolSpec
from cognate_reconstruction.agent.tools.topology_tools import OrderedSoundRuleSpec
from cognate_reconstruction.alignment.short_ids import validate_branch_rule_id
from cognate_reconstruction.forward.synthesizer import (
    resolve_node_forms,
    segments_match_target,
    taxon_has_explicit_stress,
)
from cognate_reconstruction.forward.verifier import (
    _best_target_match,
    _rule_references_stress,
    verify_branch_derivation as run_verify_branch_derivation,
    verify_family_derivation as run_verify_family_derivation,
)
from cognate_reconstruction.phonology.features import (
    BUILTIN_BIPA_NATURAL_CLASSES,
    STRESS_MARKS,
    apply_stress_mark,
    is_consonant_segment,
    segment_matches_features,
    strip_stress_marks,
)
from cognate_reconstruction.rules.forward_engine import (
    ForwardRuleEngine,
    is_chao_tone_token,
    is_stress_shift_rule,
    is_syllable_grammar_rule,
)
from cognate_reconstruction.schemas.common import (
    MinLen12Str,
    NonEmptyStr,
    WorkbenchModel,
    order_json_schema_properties,
)
from cognate_reconstruction.schemas.forward import (
    FamilyBranchRollup,
    ForwardRuleOperation,
    ParsedForwardRule,
    ProsodicTier,
    VerifyBranchDerivationResult,
    VerifyFamilyDerivationResult,
)
from cognate_reconstruction.schemas.workspace import (
    BoardDelta,
    OrderedSoundRule,
    VerifyBranchDerivationArgs,
    VerifyFamilyDerivationArgs,
)
from cognate_reconstruction.workspace.state import FamilyWorkspace


class EditBranchRulesArgs(WorkbenchModel):
    """Mutate the ordered sound-change list on branch ``(parent_id -> child_id)`` (rationale strictly key #1)."""

    model_config = ConfigDict(
        json_schema_extra=order_json_schema_properties(
            (
                "rationale",
                "parent_id",
                "child_id",
                "action",
                "insert_index",
                "target_rule_id",
                "new_rule_order",
                "rules",
            )
        )
    )

    rationale: MinLen12Str = Field(
        description=(
            "Why this branch rule addition, edit, removal, or relative-chronology reorder "
            "is warranted by the derivation evidence."
        ),
    )
    parent_id: NonEmptyStr = Field(
        description="Parent internal node_id of the directed branch.",
    )
    child_id: NonEmptyStr = Field(
        description="Direct child node_id of parent_id.",
    )
    action: Literal["append", "insert_at", "replace", "remove", "reorder", "batch_set"] = Field(
        description="Branch rule list mutation operation.",
    )
    insert_index: int | None = Field(
        default=None,
        ge=0,
        description="0-based index for action='insert_at'.",
    )
    target_rule_id: NonEmptyStr | None = Field(
        default=None,
        description="Existing rule_id targeted by action='replace' or action='remove'.",
    )
    new_rule_order: tuple[NonEmptyStr, ...] = Field(
        default=(),
        description="Exact permutation of existing rule IDs on this branch for action='reorder'.",
    )
    rules: tuple[OrderedSoundRuleSpec, ...] = Field(
        default=(),
        description="Rule specifications for action='append', 'insert_at', 'replace', or 'batch_set'.",
    )

    @model_validator(mode="after")
    def _validate_action_fields(self) -> EditBranchRulesArgs:
        if self.action == "append" and not self.rules:
            raise ValueError("action='append' requires at least one entry in rules")
        if self.action == "insert_at":
            if self.insert_index is None:
                raise ValueError("action='insert_at' requires insert_index")
            if not self.rules:
                raise ValueError("action='insert_at' requires at least one entry in rules")
        if self.action == "replace":
            if self.target_rule_id is None:
                raise ValueError("action='replace' requires target_rule_id")
            if len(self.rules) != 1:
                raise ValueError("action='replace' requires exactly one replacement rule in rules")
        if self.action == "remove" and self.target_rule_id is None:
            raise ValueError("action='remove' requires target_rule_id")
        if self.action == "reorder":
            if not self.new_rule_order:
                raise ValueError("action='reorder' requires new_rule_order")
            if len(set(self.new_rule_order)) != len(self.new_rule_order):
                raise ValueError("new_rule_order must not contain duplicate rule IDs")
        return self


class EditBranchRulesResult(WorkbenchModel):
    """Compact cache-safe result returned by ``edit_branch_rules``."""

    rev: int = Field(ge=0)
    status: Literal["committed"] = "committed"
    edge_key: NonEmptyStr
    action: Literal["append", "insert_at", "replace", "remove", "reorder", "batch_set"]
    rule_ids: tuple[NonEmptyStr, ...] = ()
    before_exact_match_rate: float | None = None
    after_exact_match_rate: float | None = None
    exact_match_delta: float | None = None
    before_evaluated_concept_count: int | None = Field(default=None, ge=0)
    after_evaluated_concept_count: int | None = Field(default=None, ge=0)
    readmitted_concept_ids: tuple[NonEmptyStr, ...] = ()
    before_mean_feature_ned: float | None = None
    after_mean_feature_ned: float | None = None
    newly_broken_concepts: tuple[str, ...] = ()
    refreshed_backfill_nodes: tuple[NonEmptyStr, ...] = ()
    reconciled_borrowing_refs: tuple[str, ...] = ()
    advisories: tuple[str, ...] = ()
    summary: NonEmptyStr
    board_delta: BoardDelta


class WorkspaceTestSoundLawArgs(WorkbenchModel):
    """Read-only workspace preview testing one 10-op forward rule on a node/branch (no rationale)."""

    node_id: NonEmptyStr = Field(
        description="Source node_id (leaf or internal node with drafted proto-lexicon) whose forms receive the rule.",
    )
    dsl: NonEmptyStr = Field(
        description="Forward sound-change DSL (supports all 10 operations).",
    )
    operation: ForwardRuleOperation | None = Field(
        default=None,
        description="Optional explicit ForwardRuleOperation (inferred from DSL when omitted).",
    )
    tier: ProsodicTier = Field(
        default=ProsodicTier.SEGMENTAL,
        description="Prosodic/segmental tier scope.",
    )
    child_id: NonEmptyStr | None = Field(
        default=None,
        description=(
            "Optional target child node_id to evaluate stress-adjusted before/after "
            "branch exact-match delta, helped_concepts, and hurt_concepts against."
        ),
    )
    after_existing_branch_rules: bool = Field(
        default=True,
        description=(
            "When child_id is supplied and node_id->child_id has existing branch rules, "
            "apply existing branch rules first before testing this candidate rule."
        ),
    )
    concept_ids: tuple[NonEmptyStr, ...] = Field(
        default=(),
        description="Optional concept_id filter.",
    )
    max_samples: int = Field(default=15, ge=1, le=50)

    @model_validator(mode="before")
    @classmethod
    def _strip_optional_editorial_keys(cls, data: Any) -> Any:
        if isinstance(data, Mapping):
            cleaned = dict(data)
            cleaned.pop("rationale", None)
            cleaned.pop("notes", None)
            if isinstance(cleaned.get("concept_ids"), list):
                cleaned["concept_ids"] = tuple(cleaned["concept_ids"])
            return cleaned
        return data


class SoundLawSampleDiff(WorkbenchModel):
    concept_id: NonEmptyStr
    input_segments: tuple[str, ...]
    output_segments: tuple[str, ...]
    status: NonEmptyStr


class WorkspaceTestSoundLawResult(WorkbenchModel):
    """Compact read-only preview result for workspace ``test_sound_law``."""

    rev: int = Field(ge=0)
    node_id: NonEmptyStr
    child_id: NonEmptyStr | None = None
    operation: ForwardRuleOperation
    dsl: NonEmptyStr
    total_forms: int = Field(ge=0)
    applied_count: int = Field(ge=0)
    would_empty_count: int = Field(default=0, ge=0)
    branch_exact_match_delta: int | None = None
    branch_segmental_exact_match_delta: int | None = None
    before_exact_match_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    after_exact_match_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    evaluated_concept_count: int | None = Field(default=None, ge=0)
    evaluation_scope_note: str | None = None
    helped_concepts: tuple[NonEmptyStr, ...] = ()
    hurt_concepts: tuple[NonEmptyStr, ...] = ()
    changed_samples: tuple[SoundLawSampleDiff, ...] = ()
    advisories: tuple[str, ...] = ()


class WorkspaceCascadeRulePreviewSpec(WorkbenchModel):
    """Rule entry for read-only workspace ``test_rule_cascade`` preview.

    Declares optional ``rationale`` and ``notes`` on the nested rule schema so
    rule dicts copied from ``edit_branch_rules`` pass strict client-side MCP
    JSON-Schema validation; both fields are ignored in the read-only preview.
    """

    rule_id: NonEmptyStr | None = None
    operation: ForwardRuleOperation | None = None
    dsl: NonEmptyStr
    tier: ProsodicTier = ProsodicTier.SEGMENTAL
    rationale: str | None = Field(
        default=None,
        description="Optional editorial rationale (ignored in read-only preview).",
    )
    notes: str | None = Field(
        default=None,
        description="Optional editorial notes (ignored in read-only preview).",
    )

    @model_validator(mode="before")
    @classmethod
    def _strip_optional_editorial_keys(cls, data: Any) -> Any:
        if isinstance(data, Mapping):
            cleaned = dict(data)
            cleaned.pop("rationale", None)
            cleaned.pop("notes", None)
            return cleaned
        return data


class WorkspaceTestRuleCascadeArgs(WorkbenchModel):
    """Read-only workspace preview testing an ordered 10-op rule cascade on a node (no rationale)."""

    node_id: NonEmptyStr = Field(
        description="Source node_id whose active forms receive the ordered cascade.",
    )
    rules: tuple[WorkspaceCascadeRulePreviewSpec, ...] = Field(
        min_length=1,
        description="Ordered forward sound-change rules to preview.",
    )
    child_id: NonEmptyStr | None = Field(
        default=None,
        description=(
            "Optional target child node_id to evaluate stress-adjusted before/after "
            "branch exact-match delta, helped_concepts, and hurt_concepts against."
        ),
    )
    after_existing_branch_rules: bool = Field(
        default=True,
        description=(
            "When child_id is supplied and node_id->child_id has existing branch rules, "
            "apply existing branch rules first before testing this candidate cascade."
        ),
    )
    concept_ids: tuple[NonEmptyStr, ...] = ()
    max_samples: int = Field(default=15, ge=1, le=50)

    @model_validator(mode="before")
    @classmethod
    def _strip_optional_editorial_keys(cls, data: Any) -> Any:
        if isinstance(data, Mapping):
            cleaned = dict(data)
            cleaned.pop("rationale", None)
            cleaned.pop("notes", None)
            if isinstance(cleaned.get("rules"), list):
                cleaned["rules"] = tuple(cleaned["rules"])
            if isinstance(cleaned.get("concept_ids"), list):
                cleaned["concept_ids"] = tuple(cleaned["concept_ids"])
            return cleaned
        return data


class WorkspaceTestRuleCascadeResult(WorkbenchModel):
    """Compact read-only preview result for workspace ``test_rule_cascade``."""

    rev: int = Field(ge=0)
    node_id: NonEmptyStr
    child_id: NonEmptyStr | None = None
    rule_ids: tuple[NonEmptyStr, ...]
    total_forms: int = Field(ge=0)
    changed_form_count: int = Field(ge=0)
    would_empty_count: int = Field(default=0, ge=0)
    applications_by_rule: dict[str, int] = Field(default_factory=dict)
    branch_exact_match_delta: int | None = None
    branch_segmental_exact_match_delta: int | None = None
    before_exact_match_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    after_exact_match_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    evaluated_concept_count: int | None = Field(default=None, ge=0)
    evaluation_scope_note: str | None = None
    helped_concepts: tuple[NonEmptyStr, ...] = ()
    hurt_concepts: tuple[NonEmptyStr, ...] = ()
    changed_samples: tuple[SoundLawSampleDiff, ...] = ()
    advisories: tuple[str, ...] = ()


def _resolve_workspace(context: Any) -> FamilyWorkspace:
    if isinstance(context, FamilyWorkspace):
        return context
    workspace = getattr(context, "workspace", None)
    if isinstance(workspace, FamilyWorkspace):
        return workspace
    raise TypeError(
        "Chronology tool requires a FamilyWorkspace or session context exposing .workspace"
    )


def _workspace_phoneme_classes(
    workspace: FamilyWorkspace,
) -> dict[str, tuple[str, ...]] | None:
    if workspace.wordlist_input.leaf_phoneme_classes is None:
        return None
    return {
        cls_spec.class_id: cls_spec.members
        for cls_spec in workspace.wordlist_input.leaf_phoneme_classes.resolved_classes()
    }


def _workspace_candidate_inventory(workspace: FamilyWorkspace) -> list[str]:
    """Build full workspace candidate inventory (attested + proto tokens) matching verifier."""
    snap = workspace.current_snapshot
    return sorted(
        {tok for f in workspace.wordlist_input.forms for tok in f.segments}
        | {
            tok
            for lp in snap.node_proto_lexicons.values()
            for segs in lp.proto_forms_by_concept.values()
            for tok in segs
        }
    )


def _preview_candidate_inventory(
    workspace: FamilyWorkspace,
    parent_forms_by_c: Mapping[str, Sequence[Any]],
    *,
    node_id: str,
    child_id: str | None,
    concept_ids: Sequence[str] = (),
) -> list[str]:
    """Match ``verify_branch_derivation`` inventory when ``child_id`` is set, else full workspace inventory."""
    if child_id is not None:
        child_forms_by_c, _ = resolve_node_forms(
            workspace,
            child_id,
            concept_ids=concept_ids,
            exclude_borrowed=True,
            apply_morpheme_patterns=True,
            apply_semantic_shifts=True,
            observer_node_id=node_id,
        )
        branch_inv = sorted(
            {
                tok
                for cid in (set(parent_forms_by_c) & set(child_forms_by_c))
                for tok in (
                    *(t for f in parent_forms_by_c[cid] for t in f.segments),
                    *(t for cf in child_forms_by_c[cid] for t in cf.segments),
                )
            }
        )
        if branch_inv:
            return branch_inv
    return _workspace_candidate_inventory(workspace)


_EXPLICIT_VOWEL_TIER_RE = re.compile(r"\[\s*tier\s*=\s*vowel\s*\]", re.IGNORECASE)
_EXPLICIT_VH_PREFIX_RE = re.compile(r"^\s*VOWEL_HARMONY\s*:", re.IGNORECASE)
_CONSONANT_PROBE_SEGMENTS: tuple[str, ...] = (
    "p",
    "t",
    "k",
    "b",
    "d",
    "g",
    "f",
    "s",
    "ʃ",
    "x",
    "m",
    "n",
    "ŋ",
    "l",
    "r",
    "w",
    "j",
    "h",
    "ʔ",
)


def _environment_has_consonant_matcher(
    parsed: ParsedForwardRule,
    phoneme_classes: Mapping[str, Sequence[str]] | None = None,
) -> bool:
    """Return True iff ``parsed``'s left/right conditioning environment references any consonant token/class."""
    for matcher in (*parsed.left_context, *parsed.right_context):
        if matcher.kind == "any_consonant":
            return True
        if matcher.kind in {"literal", "disjunction"}:
            if any(is_consonant_segment(tok) for tok in matcher.literals):
                return True
        elif matcher.kind == "class" and matcher.class_id:
            cid = matcher.class_id
            if phoneme_classes and cid in phoneme_classes:
                if any(is_consonant_segment(tok) for tok in phoneme_classes[cid]):
                    return True
            elif cid == "TONE":
                continue
            elif cid in BUILTIN_BIPA_NATURAL_CLASSES:
                if "+syllabic" not in BUILTIN_BIPA_NATURAL_CLASSES[cid]:
                    return True
            elif "VOWEL" not in cid.upper():
                return True
        elif matcher.kind == "feature_predicate" and matcher.feature_predicates:
            if any(
                segment_matches_features(seg, matcher.feature_predicates)
                for seg in _CONSONANT_PROBE_SEGMENTS
            ):
                return True
    return False


def _vowel_harmony_consonant_advisory(
    *,
    dsl: str,
    requested_operation: ForwardRuleOperation | str | None,
    requested_tier: ProsodicTier | str | None,
    parsed: ParsedForwardRule,
    phoneme_classes: Mapping[str, Sequence[str]] | None = None,
    rule_label: str = "rule",
) -> str | None:
    """Return a clear advisory when caller explicitly requested vowel_harmony/vowel tier with consonant env."""
    op_str = (
        requested_operation.value
        if isinstance(requested_operation, ForwardRuleOperation)
        else (str(requested_operation).lower() if requested_operation is not None else "")
    )
    tier_str = (
        requested_tier.value
        if isinstance(requested_tier, ProsodicTier)
        else (str(requested_tier).lower() if requested_tier is not None else "")
    )
    explicit_vh_or_vowel = (
        op_str == "vowel_harmony"
        or tier_str == "vowel"
        or bool(_EXPLICIT_VH_PREFIX_RE.search(dsl))
        or bool(_EXPLICIT_VOWEL_TIER_RE.search(dsl))
    )
    if not explicit_vh_or_vowel:
        return None
    if not _environment_has_consonant_matcher(parsed, phoneme_classes):
        return None
    return (
        f"vowel_tier_consonant_context ({rule_label}): rule {dsl!r} explicitly requested "
        f"operation={op_str or 'auto'!r} / tier={tier_str or 'auto'!r} with consonant token(s)/class(es) "
        "in its conditioning environment; consonant-conditioned vowel shifts execute on the "
        "'segmental' tier rather than the consonant-skipping 'vowel' harmony tier."
    )


def _normalize_dsl_for_reconcile(dsl: str) -> str:
    return " ".join(dsl.strip().split())


def _lineage_rules_for_node(
    nodes: Mapping[str, Any],
    branch_rules: Mapping[str, Sequence[OrderedSoundRule]],
    node_id: str,
) -> list[OrderedSoundRule]:
    """Return ordered rules along ``Root -> ... -> node_id``."""
    rev_path: list[str] = []
    cur: str | None = node_id
    seen: set[str] = set()
    while cur is not None and cur not in seen:
        seen.add(cur)
        rev_path.append(cur)
        node = nodes.get(cur)
        if node is None:
            break
        cur = node.parent_id
    rev_path.reverse()
    out: list[OrderedSoundRule] = []
    for idx in range(len(rev_path) - 1):
        out.extend(branch_rules.get(f"{rev_path[idx]}->{rev_path[idx + 1]}", ()))
    return out


def _reconcile_borrowings_for_branch_edit(
    *,
    cur_snap: Any,
    new_nodes: Mapping[str, Any],
    new_branch_rules: Mapping[str, Sequence[OrderedSoundRule]],
    edge_key: str,
    action: str,
    old_edge_rules: Sequence[OrderedSoundRule],
    new_edge_rules: Sequence[OrderedSoundRule],
    target_rule_id: str | None,
) -> tuple[dict[str, Any] | None, list[str], list[str]]:
    """Reconcile ``snap.borrowings`` ``after_rule``/``before_rule`` refs after ``replace``/``remove``/``reorder``/``batch_set``."""
    if action not in {"replace", "remove", "reorder", "batch_set"} or not cur_snap.borrowings:
        return None, [], []

    old_edge_ids = [r.rule_id for r in old_edge_rules]
    old_edge_by_id = {r.rule_id: r for r in old_edge_rules}
    new_edge_by_id = {r.rule_id: r for r in new_edge_rules}
    removed_ids = set(old_edge_by_id) - set(new_edge_by_id)
    reused_ids = set(old_edge_by_id) & set(new_edge_by_id)

    updated_borrowings = dict(cur_snap.borrowings)
    borrowings_changed = False
    reconciled_refs: list[str] = []
    advisories: list[str] = []
    next_rev = cur_snap.rev + 1

    new_edge_by_dsl: dict[str, str] = {}
    for r in new_edge_rules:
        nd = _normalize_dsl_for_reconcile(r.dsl)
        new_edge_by_dsl.setdefault(nd, r.rule_id)

    for fid, b_ann in sorted(cur_snap.borrowings.items()):
        if b_ann.after_rule is None and b_ann.before_rule is None:
            continue
        new_after = b_ann.after_rule
        new_before = b_ann.before_rule
        changes_for_ann: list[str] = []

        old_rec_rules = _lineage_rules_for_node(cur_snap.nodes, cur_snap.branch_rules, b_ann.taxon_id)
        old_rec_ids = [r.rule_id for r in old_rec_rules]
        new_rec_rules = _lineage_rules_for_node(new_nodes, new_branch_rules, b_ann.taxon_id)
        new_rec_ids = [r.rule_id for r in new_rec_rules]
        new_rec_id_set = set(new_rec_ids)
        new_rec_idx = {rid: idx for idx, rid in enumerate(new_rec_ids)}

        old_donor_rules = (
            _lineage_rules_for_node(cur_snap.nodes, cur_snap.branch_rules, b_ann.donor)
            if b_ann.donor in cur_snap.nodes
            else []
        )
        old_donor_ids = [r.rule_id for r in old_donor_rules]
        new_donor_rules = (
            _lineage_rules_for_node(new_nodes, new_branch_rules, b_ann.donor)
            if b_ann.donor in new_nodes
            else []
        )
        new_donor_id_set = {r.rule_id for r in new_donor_rules}

        if action == "replace" and target_rule_id is not None:
            old_slot = old_edge_ids.index(target_rule_id)
            rep_rule = new_edge_rules[old_slot]
            if new_after == target_rule_id:
                new_after = rep_rule.rule_id
                if new_after != b_ann.after_rule:
                    changes_for_ann.append(f"after_rule:{target_rule_id}->{new_after}")
            if new_before == target_rule_id:
                new_before = rep_rule.rule_id
                if new_before != b_ann.before_rule:
                    changes_for_ann.append(f"before_rule:{target_rule_id}->{new_before}")
            if target_rule_id == rep_rule.rule_id and (
                b_ann.after_rule == target_rule_id or b_ann.before_rule == target_rule_id
            ):
                if _normalize_dsl_for_reconcile(
                    old_edge_by_id[target_rule_id].dsl
                ) != _normalize_dsl_for_reconcile(rep_rule.dsl):
                    advisories.append(
                        f"ref_rule_dsl_changed: borrowing {b_ann.borrowing_id} ({fid}) references "
                        f"replaced rule {target_rule_id!r} on {edge_key} whose DSL changed "
                        f"({old_edge_by_id[target_rule_id].dsl!r} -> {rep_rule.dsl!r})."
                    )

        elif action == "remove" and target_rule_id is not None:
            old_slot = old_edge_ids.index(target_rule_id)
            prev_on_edge = old_edge_ids[old_slot - 1] if old_slot > 0 else None
            next_on_edge = (
                old_edge_ids[old_slot + 1] if old_slot + 1 < len(old_edge_ids) else None
            )
            if new_after == target_rule_id:
                if prev_on_edge is not None:
                    widened_after: str | None = prev_on_edge
                elif target_rule_id in old_rec_ids:
                    r_idx = old_rec_ids.index(target_rule_id)
                    widened_after = old_rec_ids[r_idx - 1] if r_idx > 0 else None
                elif target_rule_id in old_donor_ids:
                    d_idx = old_donor_ids.index(target_rule_id)
                    widened_after = old_donor_ids[d_idx - 1] if d_idx > 0 else None
                else:
                    widened_after = None
                new_after = widened_after
                changes_for_ann.append(f"after_rule:{target_rule_id}->{new_after}")
            if new_before == target_rule_id:
                if next_on_edge is not None:
                    widened_before: str | None = next_on_edge
                elif target_rule_id in old_rec_ids:
                    r_idx = old_rec_ids.index(target_rule_id)
                    widened_before = (
                        old_rec_ids[r_idx + 1] if r_idx + 1 < len(old_rec_ids) else None
                    )
                else:
                    widened_before = None
                new_before = widened_before
                changes_for_ann.append(f"before_rule:{target_rule_id}->{new_before}")

        elif action == "batch_set":
            for field_name, ref_id in (
                ("after_rule", b_ann.after_rule),
                ("before_rule", b_ann.before_rule),
            ):
                if ref_id is not None and ref_id in reused_ids:
                    old_dsl = old_edge_by_id[ref_id].dsl
                    new_dsl = new_edge_by_id[ref_id].dsl
                    if _normalize_dsl_for_reconcile(old_dsl) != _normalize_dsl_for_reconcile(
                        new_dsl
                    ):
                        advisories.append(
                            f"ref_rule_dsl_changed: borrowing {b_ann.borrowing_id} ({fid}) "
                            f"{field_name}={ref_id!r} was reused on {edge_key} with changed DSL "
                            f"({old_dsl!r} -> {new_dsl!r}); verify loan stratum."
                        )

            def _resolve_batch_removed(
                ref_id: str,
                *,
                direction: Literal["backward", "forward"],
                allow_donor: bool,
            ) -> str | None:
                old_norm = _normalize_dsl_for_reconcile(old_edge_by_id[ref_id].dsl)
                if old_norm in new_edge_by_dsl:
                    cand = new_edge_by_dsl[old_norm]
                    if cand in new_rec_id_set or (allow_donor and cand in new_donor_id_set):
                        return cand
                for r in new_rec_rules:
                    if _normalize_dsl_for_reconcile(r.dsl) == old_norm:
                        return r.rule_id
                if allow_donor:
                    for r in new_donor_rules:
                        if _normalize_dsl_for_reconcile(r.dsl) == old_norm:
                            return r.rule_id

                search_ids = (
                    old_rec_ids
                    if ref_id in old_rec_ids
                    else (old_donor_ids if allow_donor and ref_id in old_donor_ids else old_edge_ids)
                )
                valid_target_set = (
                    new_rec_id_set
                    if ref_id in old_rec_ids
                    else (new_donor_id_set if allow_donor and ref_id in old_donor_ids else set(new_edge_by_id))
                )
                if ref_id in search_ids:
                    pos = search_ids.index(ref_id)
                    indices = (
                        range(pos - 1, -1, -1)
                        if direction == "backward"
                        else range(pos + 1, len(search_ids))
                    )
                    for idx in indices:
                        cand_old = search_ids[idx]
                        if cand_old in valid_target_set:
                            return cand_old
                        if cand_old in old_edge_by_id:
                            cand_norm = _normalize_dsl_for_reconcile(old_edge_by_id[cand_old].dsl)
                            if cand_norm in new_edge_by_dsl and new_edge_by_dsl[cand_norm] in valid_target_set:
                                return new_edge_by_dsl[cand_norm]
                return None

            if new_after is not None and new_after in removed_ids:
                old_a = new_after
                new_after = _resolve_batch_removed(
                    old_a, direction="backward", allow_donor=True
                )
                changes_for_ann.append(f"after_rule:{old_a}->{new_after}")
            if new_before is not None and new_before in removed_ids:
                old_b = new_before
                new_before = _resolve_batch_removed(
                    old_b, direction="forward", allow_donor=False
                )
                changes_for_ann.append(f"before_rule:{old_b}->{new_before}")

        if (
            new_after is not None
            and new_before is not None
            and new_after in new_rec_idx
            and new_before in new_rec_idx
            and new_rec_idx[new_after] >= new_rec_idx[new_before]
        ):
            orig_after_inv = new_after
            orig_before_inv = new_before
            if new_after != b_ann.after_rule:
                new_after = None
                changes_for_ann.append(
                    f"after_rule:{orig_after_inv}->None(stratum_inverted)"
                )
            else:
                new_before = None
                changes_for_ann.append(
                    f"before_rule:{orig_before_inv}->None(stratum_inverted)"
                )
            advisories.append(
                f"borrowing_stratum_inverted: {action} on {edge_key} inverted borrowing "
                f"{b_ann.borrowing_id} ({fid}) stratum bounds "
                f"(after_rule={orig_after_inv!r} >= before_rule={orig_before_inv!r}); "
                "cleared inverted bound and recommend re-verifying via check_loan_stratum."
            )

        if new_after != b_ann.after_rule or new_before != b_ann.before_rule:
            updated_borrowings[fid] = b_ann.model_copy(
                update={
                    "after_rule": new_after,
                    "before_rule": new_before,
                    "updated_at_rev": next_rev,
                }
            )
            borrowings_changed = True
            desc = ", ".join(changes_for_ann) or f"after={new_after}, before={new_before}"
            reconciled_refs.append(f"{b_ann.borrowing_id}({fid}): {desc}")

    return (updated_borrowings if borrowings_changed else None), reconciled_refs, advisories


def _uses_seg_stress_adj(
    workspace: FamilyWorkspace,
    parent_id: str,
    res: VerifyBranchDerivationResult | FamilyBranchRollup,
) -> bool:
    """Return True iff ``res`` qualifies for stress-adjusted segmental fit on ``parent_id``."""
    parent_has_stress = taxon_has_explicit_stress(workspace, parent_id)
    return (
        not parent_has_stress
        and res.stress_only_residual_count > 0
        and res.stress_adjusted_exact_match_rate is not None
    )


def _effective_branch_fit_metrics(
    workspace: FamilyWorkspace,
    parent_id: str,
    res: VerifyBranchDerivationResult | FamilyBranchRollup,
    *,
    force_seg_adj: bool | None = None,
) -> tuple[float, float]:
    """Return ``(effective_exact_match_rate, effective_mean_feature_ned)`` matching ``verifier.py``."""
    use_seg_stress_adj = (
        force_seg_adj
        if force_seg_adj is not None
        else _uses_seg_stress_adj(workspace, parent_id, res)
    )
    eff_rate = (
        float(res.stress_adjusted_exact_match_rate)
        if use_seg_stress_adj and res.stress_adjusted_exact_match_rate is not None
        else float(res.exact_match_rate)
    )
    eff_ned = (
        float(res.stress_adjusted_mean_feature_ned)
        if use_seg_stress_adj and res.stress_adjusted_mean_feature_ned is not None
        else float(res.mean_feature_ned)
    )
    return eff_rate, eff_ned


def _entry_effective_pass_map(
    workspace: FamilyWorkspace,
    parent_id: str,
    res: VerifyBranchDerivationResult,
    *,
    force_seg_adj: bool | None = None,
) -> dict[str, bool]:
    """Return per-concept effective pass/fail map aligned with stress-adjusted branch fit."""
    use_seg_stress_adj = (
        force_seg_adj
        if force_seg_adj is not None
        else _uses_seg_stress_adj(workspace, parent_id, res)
    )
    passed: dict[str, bool] = {}
    for entry in res.entries:
        if entry.exact_match:
            passed[entry.concept_id] = True
        elif use_seg_stress_adj:
            seg_ok, _ = segments_match_target(
                entry.predicted_segments,
                entry.observed_segments,
                target_stress_transcribed=False,
            )
            passed[entry.concept_id] = seg_ok
        else:
            passed[entry.concept_id] = False
    return passed


def _branch_stress_rule_signatures(
    engine: ForwardRuleEngine,
    rules: Sequence[OrderedSoundRule],
) -> tuple[str, ...]:
    """Return canonical ordered STRESS-shift target signatures on a branch."""
    sigs: list[str] = []
    for r in rules:
        try:
            pr = engine.parse(
                r.dsl,
                operation=r.operation,
                rule_id=r.rule_id,
                tier=r.tier,
                notes=r.notes,
            )
        except ValueError:
            continue
        if is_stress_shift_rule(pr):
            target = pr.replacements[0].literal if pr.replacements else r.dsl.strip()
            sigs.append(str(target or r.dsl.strip()).strip().lower())
    return tuple(sigs)


def _extract_simple_substitution_pairs(
    parsed_rule: ParsedForwardRule,
) -> list[tuple[str, str]]:
    """Extract 1-to-1 ``(src, dst)`` substitution pairs with ``src != dst`` from a parsed rule."""
    if (
        parsed_rule.operation != ForwardRuleOperation.SUBSTITUTE
        or is_stress_shift_rule(parsed_rule)
        or is_syllable_grammar_rule(parsed_rule)
        or len(parsed_rule.targets) != 1
        or len(parsed_rule.replacements) != 1
    ):
        return []
    target = parsed_rule.targets[0]
    rep = parsed_rule.replacements[0]
    pairs: list[tuple[str, str]] = []
    if rep.kind == "set_map" and rep.set_map:
        for src, dst in rep.set_map:
            if src and dst and src != dst:
                pairs.append((src, dst))
    elif rep.kind == "literal" and rep.literal:
        if target.kind in {"literal", "disjunction"} and target.literals:
            for src in target.literals:
                if src and src != rep.literal:
                    pairs.append((src, rep.literal))
    return list(dict.fromkeys(pairs))


def _replace_segment_preserving_stress(tok: str, new_base: str) -> str:
    """Replace ``tok`` with ``new_base`` while preserving any leading stress mark on ``tok``."""
    for mark in STRESS_MARKS:
        if mark in tok:
            return apply_stress_mark(new_base, mark)
    return new_base


def _detect_parent_contains_daughter_innovation_advisories(
    workspace: FamilyWorkspace,
    *,
    parent_id: str,
    child_id: str,
    edge_key: str,
    added_parsed_rules: Sequence[ParsedForwardRule],
) -> list[str]:
    """Emit ``PARENT_CONTAINS_DAUGHTER_INNOVATION`` when parent proto holds a daughter's innovation.

    For each simple 1-to-1 substitution ``X -> Y`` added on ``parent_id -> child_id`` (when
    ``parent_id`` has >= 3 children and a committed proto-lexicon), tests whether reverse-substituting
    ``Y -> X`` in ``parent_segs`` preserves/improves the forward derivation to ``child_id``
    (``<= current_child_ned + 1e-6``) while strictly lowering ``feature_ned`` (``<= 0.40``) toward
    ``>= 2`` sibling branches of ``parent_id``. Emits an advisory when ``>= 2`` concepts match.
    """
    snap = workspace.current_snapshot
    parent_node = snap.nodes.get(parent_id)
    if parent_node is None or len(parent_node.children) < 3:
        return []
    parent_lex = snap.node_proto_lexicons.get(parent_id)
    if parent_lex is None or not parent_lex.proto_forms_by_concept:
        return []

    sub_pairs: list[tuple[str, str]] = []
    for pr in added_parsed_rules:
        for pair in _extract_simple_substitution_pairs(pr):
            if pair not in sub_pairs:
                sub_pairs.append(pair)
    if not sub_pairs:
        return []

    sibling_ids = tuple(ch for ch in parent_node.children if ch != child_id)
    if len(sibling_ids) < 2:
        return []

    phoneme_classes = _workspace_phoneme_classes(workspace)
    eval_engine = ForwardRuleEngine(
        phoneme_classes=phoneme_classes,
        candidate_inventory=_workspace_candidate_inventory(workspace),
    )
    try:
        edge_rules = _compile_existing_branch_prefix_rules(
            workspace, eval_engine, parent_id, child_id
        )
    except ValueError:
        return []

    sib_rules_by_id: dict[str, tuple[ParsedForwardRule, ...]] = {}
    for sib in sibling_ids:
        try:
            sib_rules_by_id[sib] = _compile_existing_branch_prefix_rules(
                workspace, eval_engine, parent_id, sib
            )
        except ValueError:
            sib_rules_by_id[sib] = ()

    child_forms_by_c, _ = resolve_node_forms(
        workspace,
        child_id,
        exclude_borrowed=True,
        apply_morpheme_patterns=True,
        apply_semantic_shifts=True,
        observer_node_id=parent_id,
    )
    if not child_forms_by_c:
        return []

    sib_forms_by_id: dict[str, Mapping[str, Sequence[Any]]] = {}
    for sib in sibling_ids:
        sf, _ = resolve_node_forms(
            workspace,
            sib,
            exclude_borrowed=True,
            apply_morpheme_patterns=True,
            apply_semantic_shifts=True,
            observer_node_id=parent_id,
        )
        if sf:
            sib_forms_by_id[sib] = sf
    if len(sib_forms_by_id) < 2:
        return []

    parent_has_stress = taxon_has_explicit_stress(workspace, parent_id)
    child_stress_raw = taxon_has_explicit_stress(workspace, child_id)
    child_has_stress_rule = any(
        is_stress_shift_rule(r) or _rule_references_stress(r) for r in edge_rules
    )
    eff_child_stress = child_stress_raw and (parent_has_stress or child_has_stress_rule)

    eff_sib_stress: dict[str, bool] = {}
    for sib in sib_forms_by_id:
        s_raw = taxon_has_explicit_stress(workspace, sib)
        s_rule = any(
            is_stress_shift_rule(r) or _rule_references_stress(r)
            for r in sib_rules_by_id.get(sib, ())
        )
        eff_sib_stress[sib] = s_raw and (parent_has_stress or s_rule)

    advisories: list[str] = []
    proto_forms = parent_lex.proto_forms_by_concept

    for x_i, y_i in sub_pairs:
        y_clean = strip_stress_marks(y_i)
        matching_concepts: list[str] = []
        for cid in sorted(proto_forms):
            parent_segs = proto_forms[cid]
            child_targets = child_forms_by_c.get(cid)
            if not parent_segs or not child_targets:
                continue
            y_positions = [
                pos
                for pos, tok in enumerate(parent_segs)
                if tok == y_i or (y_clean and strip_stress_marks(tok) == y_clean)
            ]
            if not y_positions:
                continue

            # Candidate reverse-substitutions: all Y->X first, then single-position variants.
            cand_list: list[tuple[str, ...]] = []
            all_rest = list(parent_segs)
            for pos in y_positions:
                all_rest[pos] = _replace_segment_preserving_stress(parent_segs[pos], x_i)
            all_rest_t = tuple(all_rest)
            if all_rest_t != parent_segs:
                cand_list.append(all_rest_t)
            if len(y_positions) > 1:
                for pos in y_positions[:6]:
                    single_rest = list(parent_segs)
                    single_rest[pos] = _replace_segment_preserving_stress(
                        parent_segs[pos], x_i
                    )
                    single_t = tuple(single_rest)
                    if single_t != parent_segs and single_t not in cand_list:
                        cand_list.append(single_t)
            if not cand_list:
                continue

            cur_child_pred = (
                eval_engine.apply_cascade(
                    edge_rules, parent_segs, concept_id=cid
                ).predicted_segments
                if edge_rules
                else parent_segs
            )
            _, _, _, cur_child_ned = _best_target_match(
                cur_child_pred,
                child_targets,
                target_stress_transcribed=eff_child_stress,
            )

            # Precompute current sibling NEDs for this concept once.
            sib_cur_neds: dict[str, tuple[float, Sequence[Any]]] = {}
            for sib, sf_map in sib_forms_by_id.items():
                sib_targets = sf_map.get(cid)
                if not sib_targets:
                    continue
                s_rules = sib_rules_by_id.get(sib, ())
                cur_sib_pred = (
                    eval_engine.apply_cascade(
                        s_rules, parent_segs, concept_id=cid
                    ).predicted_segments
                    if s_rules
                    else parent_segs
                )
                _, _, _, cur_sib_ned = _best_target_match(
                    cur_sib_pred,
                    sib_targets,
                    target_stress_transcribed=eff_sib_stress[sib],
                )
                sib_cur_neds[sib] = (cur_sib_ned, sib_targets)
            if len(sib_cur_neds) < 2:
                continue

            matched_cid = False
            for rest_segs in cand_list:
                rest_child_pred = (
                    eval_engine.apply_cascade(
                        edge_rules, rest_segs, concept_id=cid
                    ).predicted_segments
                    if edge_rules
                    else rest_segs
                )
                _, _, _, rest_child_ned = _best_target_match(
                    rest_child_pred,
                    child_targets,
                    target_stress_transcribed=eff_child_stress,
                )
                if rest_child_ned > cur_child_ned + 1e-6:
                    continue

                improved_sibs = 0
                for sib, (cur_sib_ned, sib_targets) in sib_cur_neds.items():
                    s_rules = sib_rules_by_id.get(sib, ())
                    rest_sib_pred = (
                        eval_engine.apply_cascade(
                            s_rules, rest_segs, concept_id=cid
                        ).predicted_segments
                        if s_rules
                        else rest_segs
                    )
                    _, _, _, rest_sib_ned = _best_target_match(
                        rest_sib_pred,
                        sib_targets,
                        target_stress_transcribed=eff_sib_stress[sib],
                    )
                    if rest_sib_ned < cur_sib_ned - 1e-6 and rest_sib_ned <= 0.40:
                        improved_sibs += 1
                if improved_sibs >= 2:
                    matched_cid = True
                    break

            if matched_cid:
                matching_concepts.append(cid)

        if len(matching_concepts) >= 2:
            sample = matching_concepts[:10]
            extra = (
                f" (+{len(matching_concepts) - 10} more)"
                if len(matching_concepts) > 10
                else ""
            )
            advisories.append(
                f"PARENT_CONTAINS_DAUGHTER_INNOVATION ({edge_key}, {x_i} > {y_i}): "
                f"{parent_id} proto-lexicon appears to contain {child_id}'s innovated segment "
                f"{y_i!r} instead of *{x_i!r} in {len(matching_concepts)} concept(s): "
                f"{sample}{extra} (reverse-substituting {y_i} -> {x_i} preserves {child_id} "
                f"derivation via {edge_key} while strictly lowering feature_ned toward >=2 "
                f"sibling branches). Recommend override_proto_forms / re-assembly on {parent_id}."
            )

    return advisories


def _can_verify_branch_pair(
    snap: Any,
    parent_id: str,
    child_id: str,
) -> bool:
    parent_lex = snap.node_proto_lexicons.get(parent_id)
    if parent_lex is None or not parent_lex.proto_forms_by_concept:
        return False
    child_node = snap.nodes.get(child_id)
    if child_node is None:
        return False
    if child_node.is_leaf:
        return True
    child_lex = snap.node_proto_lexicons.get(child_id)
    return child_lex is not None and bool(child_lex.proto_forms_by_concept)


def edit_branch_rules(
    raw_arguments: WorkbenchModel,
    context: Any,
    call_id: str,
) -> EditBranchRulesResult:
    """Atomically mutate ordered sound rules on ``parent_id -> child_id`` in ``FamilyWorkspace``."""
    del call_id
    args = EditBranchRulesArgs.model_validate(raw_arguments)
    workspace = _resolve_workspace(context)
    snap = workspace.current_snapshot

    if args.parent_id not in snap.nodes:
        raise ToolInputError(
            f"Unknown parent_id {args.parent_id!r} in edit_branch_rules.",
            code="unknown-node",
            remediation=f"Choose a valid node from {sorted(snap.nodes)}.",
        )
    if args.child_id not in snap.nodes:
        raise ToolInputError(
            f"Unknown child_id {args.child_id!r} in edit_branch_rules.",
            code="unknown-node",
            remediation=f"Choose a valid node from {sorted(snap.nodes)}.",
        )
    if args.child_id not in snap.nodes[args.parent_id].children:
        raise ToolInputError(
            f"Branch '{args.parent_id}->{args.child_id}' does not exist in the current tree.",
            code="invalid-topology-operation",
            remediation=f"Children of {args.parent_id!r} are {list(snap.nodes[args.parent_id].children)}.",
        )

    edge_key = f"{args.parent_id}->{args.child_id}"
    # Validate every supplied DSL via ForwardRuleEngine BEFORE mutating state,
    # capturing resolved operation/tier so default "substitute" never hides structural DSL ops.
    phoneme_classes = _workspace_phoneme_classes(workspace)
    engine = ForwardRuleEngine(phoneme_classes=phoneme_classes)
    parsed_by_idx: dict[int, Any] = {}
    edit_advisories: list[str] = []
    for idx, spec in enumerate(args.rules):
        if spec.rule_id is not None:
            try:
                validate_branch_rule_id(spec.rule_id)
            except ValueError as err:
                raise ToolInputError(
                    f"Invalid branch rule_id {spec.rule_id!r} on rules[{idx}]: {err}",
                    code="invalid-branch-rule-id",
                    remediation="Use compact IDs matching ^[A-Za-z][A-Za-z0-9_]{0,11}$ or omit rule_id.",
                ) from err
        try:
            parsed_rule = engine.parse(
                spec.dsl,
                operation=spec.operation,
                rule_id=spec.rule_id or f"check{idx}",
                tier=spec.tier,
                notes=spec.notes,
            )
            parsed_by_idx[idx] = parsed_rule
            vh_adv = _vowel_harmony_consonant_advisory(
                dsl=spec.dsl,
                requested_operation=spec.operation,
                requested_tier=spec.tier,
                parsed=parsed_rule,
                phoneme_classes=phoneme_classes,
                rule_label=spec.rule_id or f"rules[{idx}]",
            )
            if vh_adv is not None:
                edit_advisories.append(vh_adv)
        except ValueError as err:
            raise ToolInputError(
                f"Invalid forward rule DSL on rules[{idx}] ({spec.dsl!r}): {err}",
                code="dsl-parse-error",
                remediation="Fix the rule syntax (target > replacement / environment) and retry.",
            ) from err

    existing = list(snap.branch_rules.get(edge_key, ()))
    existing_ids = [r.rule_id for r in existing]
    other_branch_rule_ids = {
        r.rule_id
        for ek, rlist in snap.branch_rules.items()
        if ek != edge_key
        for r in rlist
    }

    if args.action == "insert_at" and args.insert_index is not None:
        if args.insert_index > len(existing):
            raise ToolInputError(
                f"insert_index={args.insert_index} out of bounds for branch {edge_key} (len={len(existing)}).",
                code="invalid-topology-operation",
                remediation=f"Choose insert_index in 0..{len(existing)}.",
            )
    if args.action in {"replace", "remove"} and args.target_rule_id not in existing_ids:
        raise ToolInputError(
            f"target_rule_id {args.target_rule_id!r} not found on branch {edge_key} (existing: {existing_ids}).",
            code="invalid-branch-rule-id",
            remediation=f"Choose target_rule_id from {existing_ids}.",
        )
    if args.action == "reorder":
        if set(args.new_rule_order) != set(existing_ids) or len(args.new_rule_order) != len(existing_ids):
            raise ToolInputError(
                f"new_rule_order {list(args.new_rule_order)} must be an exact permutation of "
                f"existing rule IDs {existing_ids} on {edge_key}.",
                code="invalid-branch-rule-id",
                remediation=f"Supply an exact permutation of {existing_ids}.",
            )

    refreshed_nodes_holder: list[str] = []
    reconciled_borrowing_refs_holder: list[str] = []
    reconcile_advisories_holder: list[str] = []

    def _delta(cur_snap: Any, alloc: Any) -> dict[str, Any]:
        # Pre-observe ALL explicit rule_ids in the batch before auto-minting None entries (#58 Note 1).
        for spec in args.rules:
            if spec.rule_id is not None:
                alloc.observe("branch_rule", spec.rule_id)

        cur_list = list(cur_snap.branch_rules.get(edge_key, ()))
        cur_by_id = {r.rule_id: r for r in cur_list}
        used_in_batch: set[str] = set()
        if args.action in {"append", "insert_at"}:
            used_in_batch.update(cur_by_id.keys())
        elif args.action == "replace" and args.target_rule_id is not None:
            used_in_batch.update(rid for rid in cur_by_id if rid != args.target_rule_id)

        def _materialize(spec_idx: int, spec: OrderedSoundRuleSpec) -> OrderedSoundRule:
            rid = spec.rule_id
            if rid is None:
                rid = alloc.next_branch_rule_id()
                while rid in other_branch_rule_ids or rid in used_in_batch:
                    rid = alloc.next_branch_rule_id()
            else:
                if rid in other_branch_rule_ids or rid in used_in_batch:
                    raise ToolInputError(
                        f"Duplicate branch rule_id {rid!r} already exists in workspace.",
                        code="invalid-branch-rule-id",
                        remediation="Choose a unique rule_id or omit it to auto-mint.",
                    )
            used_in_batch.add(rid)
            parsed = parsed_by_idx[spec_idx]
            return OrderedSoundRule(
                rule_id=rid,
                operation=parsed.operation.value,
                dsl=spec.dsl,
                tier=parsed.tier.value,
                rationale=spec.rationale,
                notes=spec.notes,
                status="active",
                created_at_rev=cur_snap.rev + 1,
            )

        if args.action == "append":
            new_list = cur_list + [_materialize(i, s) for i, s in enumerate(args.rules)]
        elif args.action == "insert_at":
            assert args.insert_index is not None
            inserted = [_materialize(i, s) for i, s in enumerate(args.rules)]
            new_list = cur_list[: args.insert_index] + inserted + cur_list[args.insert_index :]
        elif args.action == "replace":
            assert args.target_rule_id is not None
            rep_rule = _materialize(0, args.rules[0])
            new_list = [
                rep_rule if r.rule_id == args.target_rule_id else r
                for r in cur_list
            ]
        elif args.action == "remove":
            new_list = [r for r in cur_list if r.rule_id != args.target_rule_id]
        elif args.action == "reorder":
            new_list = [
                cur_by_id[rid].model_copy(update={"status": "active"})
                for rid in args.new_rule_order
            ]
        else:  # batch_set
            new_list = [_materialize(i, s) for i, s in enumerate(args.rules)]

        # Updating rules on a branch clears stale `needs_reorientation` status on that branch.
        cleaned_list = tuple(
            r.model_copy(update={"status": "active"}) if r.status == "needs_reorientation" else r
            for r in new_list
        )
        new_branch_rules = dict(cur_snap.branch_rules)
        new_branch_rules[edge_key] = cleaned_list

        # Sync TreeNodeState.defining_rule_ids on child_id cleanly (#58 Note 2).
        new_nodes = dict(cur_snap.nodes)
        child_node = new_nodes[args.child_id]
        new_nodes[args.child_id] = child_node.model_copy(
            update={"defining_rule_ids": tuple(r.rule_id for r in cleaned_list)}
        )

        # Clear any reorientation diagnostics for this edge.
        new_diags = tuple(
            d for d in cur_snap.open_diagnostics if edge_key not in d or "reorientation" not in d.lower()
        )
        updates: dict[str, Any] = {
            "branch_rules": new_branch_rules,
            "nodes": new_nodes,
            "open_diagnostics": new_diags,
        }

        updated_borrowings, rec_refs, rec_advs = _reconcile_borrowings_for_branch_edit(
            cur_snap=cur_snap,
            new_nodes=new_nodes,
            new_branch_rules=new_branch_rules,
            edge_key=edge_key,
            action=args.action,
            old_edge_rules=cur_list,
            new_edge_rules=cleaned_list,
            target_rule_id=args.target_rule_id,
        )
        reconciled_borrowing_refs_holder.clear()
        reconciled_borrowing_refs_holder.extend(rec_refs)
        reconcile_advisories_holder.clear()
        reconcile_advisories_holder.extend(rec_advs)
        if updated_borrowings is not None:
            updates["borrowings"] = updated_borrowings

        # Re-evaluate all missing & previously backfilled intermediate proto slots against
        # the updated branch rule cascades (eliminates Phase-4 -> Phase-5 stale unshifted forms!).
        if len(cur_snap.node_proto_lexicons) >= 2:
            from cognate_reconstruction.agent.tools.node_assembly_tools import (
                backfill_ancestor_descendant_proto_gaps,
            )

            refreshed_lexicons, _refreshed_gaps = backfill_ancestor_descendant_proto_gaps(
                workspace,
                cur_snap.node_proto_lexicons,
                branch_rules_override=new_branch_rules,
                nodes_override=new_nodes,
            )
            if refreshed_lexicons != cur_snap.node_proto_lexicons:
                updates["node_proto_lexicons"] = refreshed_lexicons
                refreshed_nodes_holder.clear()
                refreshed_nodes_holder.extend(
                    sorted(
                        nid
                        for nid in set(refreshed_lexicons) | set(cur_snap.node_proto_lexicons)
                        if refreshed_lexicons.get(nid) != cur_snap.node_proto_lexicons.get(nid)
                    )
                )
        return updates

    before_ver: VerifyBranchDerivationResult | None = None
    if _can_verify_branch_pair(snap, args.parent_id, args.child_id):
        try:
            before_ver = run_verify_branch_derivation(
                workspace,
                args.parent_id,
                args.child_id,
                test_pairwise_order_swaps=False,
                failures_only=False,
                include_passing=True,
                max_residuals=10_000,
            )
        except ToolInputError:
            before_ver = None

    before_count = len(existing)
    commit = workspace.commit_mutation(
        "edit_branch_rules",
        args.rationale,
        _delta,
        auto_focus_node_ids=(args.parent_id,) if args.parent_id in snap.nodes else None,
        summary=f"edit_branch_rules({args.action}) on {edge_key} (from {before_count} rule(s))",
    )
    if refreshed_nodes_holder:
        from cognate_reconstruction.agent.tools.node_assembly_tools import (
            _build_node_units_v3_map,
        )

        cur_snap = workspace.current_snapshot
        bf_parents = {
            cur_snap.nodes[bf_nid].parent_id
            for bf_nid in refreshed_nodes_holder
            if bf_nid in cur_snap.nodes
        }
        for bf_parent in sorted(p for p in bf_parents if p is not None):
            for ak in ("feature_msa", "syllable_tier"):
                ck = f"{bf_parent}:{ak}"
                if ck in workspace._node_alignment_maps:
                    _build_node_units_v3_map(
                        workspace, bf_parent, aligner_kind=ak, use_rebind_cache=True
                    )

    cur_snap = workspace.current_snapshot
    after_ver: VerifyBranchDerivationResult | None = None
    if _can_verify_branch_pair(cur_snap, args.parent_id, args.child_id):
        try:
            after_ver = run_verify_branch_derivation(
                workspace,
                args.parent_id,
                args.child_id,
                test_pairwise_order_swaps=False,
                failures_only=False,
                include_passing=True,
                max_residuals=10_000,
            )
        except ToolInputError:
            after_ver = None

    before_exact_rate: float | None = None
    after_exact_rate: float | None = None
    exact_delta: float | None = None
    before_eval_count: int | None = (
        before_ver.evaluated_concept_count if before_ver is not None else None
    )
    after_eval_count: int | None = (
        after_ver.evaluated_concept_count if after_ver is not None else None
    )
    readmitted_cids: tuple[str, ...] = ()
    before_mean_ned: float | None = None
    after_mean_ned: float | None = None
    newly_broken: tuple[str, ...] = ()

    if after_ver is not None and after_ver.evaluated_concept_count > 0:
        after_exact_rate, after_mean_ned = _effective_branch_fit_metrics(
            workspace, args.parent_id, after_ver
        )
        if hasattr(workspace, "record_live_branch_fit"):
            workspace.record_live_branch_fit(commit.rev, edge_key, after_exact_rate)

    if (
        before_ver is not None
        and before_ver.evaluated_concept_count > 0
        and after_ver is not None
        and after_ver.evaluated_concept_count > 0
        and after_exact_rate is not None
    ):
        before_uses_seg = _uses_seg_stress_adj(workspace, args.parent_id, before_ver)
        after_uses_seg = _uses_seg_stress_adj(workspace, args.parent_id, after_ver)
        lock_seg_adj = before_uses_seg or after_uses_seg
        before_exact_rate, before_mean_ned = _effective_branch_fit_metrics(
            workspace, args.parent_id, before_ver, force_seg_adj=lock_seg_adj
        )
        before_pass_map = _entry_effective_pass_map(
            workspace, args.parent_id, before_ver, force_seg_adj=lock_seg_adj
        )
        after_pass_map = _entry_effective_pass_map(
            workspace, args.parent_id, after_ver, force_seg_adj=lock_seg_adj
        )
        readmitted_cids = tuple(sorted(set(after_pass_map) - set(before_pass_map)))
        common_cids = sorted(set(before_pass_map) & set(after_pass_map))
        if common_cids:
            common_before_pass = sum(1 for cid in common_cids if before_pass_map[cid])
            common_after_pass = sum(1 for cid in common_cids if after_pass_map[cid])
            locked_before_rate = round(common_before_pass / float(len(common_cids)), 6)
            locked_after_rate = round(common_after_pass / float(len(common_cids)), 6)
            exact_delta = round(
                (common_after_pass - common_before_pass) / float(len(common_cids)),
                6,
            )
            if lock_seg_adj and before_uses_seg != after_uses_seg:
                before_exact_rate = (
                    round(
                        sum(1 for ok in before_pass_map.values() if ok)
                        / float(len(before_pass_map)),
                        6,
                    )
                    if before_pass_map
                    else locked_before_rate
                )
                after_exact_rate = (
                    round(
                        sum(1 for ok in after_pass_map.values() if ok)
                        / float(len(after_pass_map)),
                        6,
                    )
                    if after_pass_map
                    else locked_after_rate
                )
        else:
            locked_before_rate = before_exact_rate
            locked_after_rate = after_exact_rate
            exact_delta = round(after_exact_rate - before_exact_rate, 6)
        newly_broken = tuple(
            sorted(
                cid
                for cid, was_ok in before_pass_map.items()
                if was_ok and cid in after_pass_map and not after_pass_map[cid]
            )
        )
        if exact_delta < -0.02 and len(newly_broken) >= 1:
            broken_sample = list(newly_broken[:10])
            extra_broken = (
                f" (+{len(newly_broken) - 10} more)"
                if len(newly_broken) > 10
                else ""
            )
            edit_advisories.append(
                f"REGRESSION WARNING ({edge_key}): exact_match dropped "
                f"{locked_before_rate:.1%} -> {locked_after_rate:.1%} ({exact_delta:+.1%}); "
                f"{len(newly_broken)} newly broken concept(s): {broken_sample}{extra_broken}. "
                "Inspect residuals or narrow/revert the offending rule before proceeding."
            )
        before_stress_sigs = _branch_stress_rule_signatures(engine, existing)
        after_stress_sigs = _branch_stress_rule_signatures(
            engine, cur_snap.branch_rules.get(edge_key, ())
        )
        if before_stress_sigs != after_stress_sigs:
            raw_before = float(before_ver.exact_match_rate)
            raw_after = float(after_ver.exact_match_rate)
            raw_delta = round(raw_after - raw_before, 6)
            if lock_seg_adj:
                edit_advisories.append(
                    f"STRESS_RULE_CHANGE ({edge_key}): raw stress-strict exact_match "
                    f"{raw_before:.1%} -> {raw_after:.1%} ({raw_delta:+.1%}); "
                    f"segmental comparison locked ({locked_before_rate:.1%} -> "
                    f"{locked_after_rate:.1%}, {exact_delta:+.1%})."
                )
            else:
                edit_advisories.append(
                    f"STRESS_RULE_CHANGE ({edge_key}): raw stress-strict exact_match "
                    f"{raw_before:.1%} -> {raw_after:.1%} ({raw_delta:+.1%})."
                )

    if args.action in {"append", "insert_at", "replace", "batch_set"} and parsed_by_idx:
        edit_advisories.extend(
            _detect_parent_contains_daughter_innovation_advisories(
                workspace,
                parent_id=args.parent_id,
                child_id=args.child_id,
                edge_key=edge_key,
                added_parsed_rules=tuple(parsed_by_idx[i] for i in sorted(parsed_by_idx)),
            )
        )

    final_ids = tuple(
        r.rule_id for r in cur_snap.branch_rules.get(edge_key, ())
    )
    all_advisories = tuple(dict.fromkeys([*edit_advisories, *reconcile_advisories_holder]))
    summary_txt = f"Branch {edge_key} updated via {args.action}: rule order = {list(final_ids)}"
    if before_exact_rate is not None and after_exact_rate is not None and exact_delta is not None:
        if (
            before_eval_count is not None
            and after_eval_count is not None
            and before_eval_count != after_eval_count
        ):
            summary_txt += (
                f"; exact_match {before_exact_rate:.1%} (n={before_eval_count}) -> "
                f"{after_exact_rate:.1%} (n={after_eval_count}; fixed-set delta {exact_delta:+.1%}, "
                f"readmitted={len(readmitted_cids)})"
            )
        else:
            summary_txt += (
                f"; exact_match {before_exact_rate:.1%} -> {after_exact_rate:.1%} "
                f"({exact_delta:+.1%})"
            )
    if refreshed_nodes_holder:
        summary_txt += f"; refreshed backfilled proto-lexicons on {refreshed_nodes_holder}"
    return EditBranchRulesResult(
        rev=commit.rev,
        edge_key=edge_key,
        action=args.action,
        rule_ids=final_ids,
        before_exact_match_rate=before_exact_rate,
        after_exact_match_rate=after_exact_rate,
        exact_match_delta=exact_delta,
        before_evaluated_concept_count=before_eval_count,
        after_evaluated_concept_count=after_eval_count,
        readmitted_concept_ids=readmitted_cids,
        before_mean_feature_ned=before_mean_ned,
        after_mean_feature_ned=after_mean_ned,
        newly_broken_concepts=newly_broken,
        refreshed_backfill_nodes=tuple(refreshed_nodes_holder),
        reconciled_borrowing_refs=tuple(reconciled_borrowing_refs_holder),
        advisories=all_advisories,
        summary=summary_txt,
        board_delta=commit.board_delta,
    )


def verify_branch_derivation_tool(
    raw_arguments: WorkbenchModel,
    context: Any,
    call_id: str,
) -> VerifyBranchDerivationResult:
    """Read-only handler for ``verify_branch_derivation`` (no rationale, default ``failures_only=True``)."""
    del call_id
    args = VerifyBranchDerivationArgs.model_validate(raw_arguments)
    workspace = _resolve_workspace(context)
    res = run_verify_branch_derivation(
        workspace,
        args.parent_id,
        args.child_id,
        concept_ids=args.concept_ids,
        test_pairwise_order_swaps=args.test_pairwise_order_swaps,
        failures_only=args.failures_only,
        include_passing=args.include_passing,
        max_residuals=args.max_residuals,
        residual_offset=args.residual_offset,
    )
    if (
        not args.concept_ids
        and res.evaluated_concept_count > 0
        and hasattr(workspace, "record_live_branch_fit")
    ):
        edge_key = f"{args.parent_id}->{args.child_id}"
        eff_rate, _ = _effective_branch_fit_metrics(workspace, args.parent_id, res)
        cached = getattr(workspace, "_live_branch_fit_cache", {}).get(edge_key)
        if not (isinstance(cached, tuple) and len(cached) == 3 and cached[2] == workspace.rev):
            workspace.record_live_branch_fit(workspace.rev, edge_key, eff_rate)
    return res


def verify_family_derivation_tool(
    raw_arguments: WorkbenchModel,
    context: Any,
    call_id: str,
) -> VerifyFamilyDerivationResult:
    """Read-only handler for ``verify_family_derivation`` (no rationale, default ``failures_only=True``)."""
    del call_id
    args = VerifyFamilyDerivationArgs.model_validate(raw_arguments)
    workspace = _resolve_workspace(context)
    res = run_verify_family_derivation(
        workspace,
        concept_ids=args.concept_ids,
        failures_only=args.failures_only,
        include_passing=args.include_passing,
        max_residuals=args.max_residuals,
    )
    if not args.concept_ids and hasattr(workspace, "record_live_branch_fit"):
        cache_map = getattr(workspace, "_live_branch_fit_cache", {})
        for rollup in res.branch_rollups:
            if rollup.evaluated_concept_count <= 0:
                continue
            eff_rate, _ = _effective_branch_fit_metrics(
                workspace, rollup.parent_id, rollup
            )
            cached = cache_map.get(rollup.edge_key)
            if not (
                isinstance(cached, tuple) and len(cached) == 3 and cached[2] == workspace.rev
            ):
                workspace.record_live_branch_fit(workspace.rev, rollup.edge_key, eff_rate)
    return res


def _compile_existing_branch_prefix_rules(
    workspace: FamilyWorkspace,
    engine: ForwardRuleEngine,
    parent_id: str,
    child_id: str,
) -> tuple[ParsedForwardRule, ...]:
    """Compile existing committed branch rules on ``parent_id->child_id`` if any."""
    edge_key = f"{parent_id}->{child_id}"
    raw_rules = workspace.current_snapshot.branch_rules.get(edge_key, ())
    if not raw_rules:
        return ()
    compiled: list[ParsedForwardRule] = []
    for r in raw_rules:
        compiled.append(
            engine.parse(
                r.dsl,
                operation=r.operation,
                rule_id=r.rule_id,
                tier=r.tier,
                notes=r.notes,
            )
        )
    return tuple(compiled)


def _evaluate_preview_target_delta(
    workspace: FamilyWorkspace,
    engine: ForwardRuleEngine,
    *,
    parent_id: str,
    child_id: str,
    parent_forms_by_c: Mapping[str, Sequence[Any]],
    prefix_rules: Sequence[ParsedForwardRule],
    preview_rules: Sequence[ParsedForwardRule],
    concept_ids: Sequence[str] = (),
) -> tuple[int, int, float, float, tuple[str, ...], tuple[str, ...], int]:
    """Compute stress-adjusted before/after exact-match delta, helped, hurt, and evaluated count against ``child_id``."""
    child_forms_by_c, _ = resolve_node_forms(
        workspace,
        child_id,
        concept_ids=concept_ids,
        exclude_borrowed=True,
        apply_morpheme_patterns=True,
        apply_semantic_shifts=True,
        observer_node_id=parent_id,
    )
    shared_cids = sorted(set(parent_forms_by_c) & set(child_forms_by_c))
    paired = [
        (cid, parent_forms_by_c[cid][0], child_forms_by_c[cid])
        for cid in shared_cids
        if parent_forms_by_c[cid] and child_forms_by_c[cid]
    ]
    if not paired:
        return 0, 0, 1.0, 1.0, (), (), 0

    parent_has_stress = taxon_has_explicit_stress(workspace, parent_id)
    child_stress = taxon_has_explicit_stress(workspace, child_id)
    all_rules = (*prefix_rules, *preview_rules)
    any_stress_rule = any(
        is_stress_shift_rule(r) or _rule_references_stress(r) for r in all_rules
    )
    use_seg_stress_adj = (
        not parent_has_stress and child_stress and not any_stress_rule
    )

    before_eff_n = 0
    after_eff_n = 0
    before_seg_n = 0
    after_seg_n = 0
    helped: list[str] = []
    hurt: list[str] = []

    for cid, pf, cfs in paired:
        before_segs = (
            engine.apply_cascade(
                prefix_rules,
                pf.segments,
                concept_id=cid,
                parent_form_id=pf.form_id,
            ).predicted_segments
            if prefix_rules
            else pf.segments
        )
        after_segs = engine.apply_cascade(
            all_rules,
            pf.segments,
            concept_id=cid,
            parent_form_id=pf.form_id,
        ).predicted_segments

        _, before_raw_ok, _, _ = _best_target_match(
            before_segs, cfs, target_stress_transcribed=child_stress
        )
        _, after_raw_ok, _, _ = _best_target_match(
            after_segs, cfs, target_stress_transcribed=child_stress
        )
        if child_stress:
            _, before_seg_ok, _, _ = _best_target_match(
                before_segs, cfs, target_stress_transcribed=False
            )
            _, after_seg_ok, _, _ = _best_target_match(
                after_segs, cfs, target_stress_transcribed=False
            )
        else:
            before_seg_ok = before_raw_ok
            after_seg_ok = after_raw_ok

        before_seg_n += int(before_seg_ok)
        after_seg_n += int(after_seg_ok)
        eff_before = before_seg_ok if use_seg_stress_adj else before_raw_ok
        eff_after = after_seg_ok if use_seg_stress_adj else after_raw_ok
        before_eff_n += int(eff_before)
        after_eff_n += int(eff_after)
        if not eff_before and eff_after:
            helped.append(cid)
        elif eff_before and not eff_after:
            hurt.append(cid)

    total_n = float(len(paired))
    before_rate = round(before_eff_n / total_n, 6)
    after_rate = round(after_eff_n / total_n, 6)
    return (
        after_eff_n - before_eff_n,
        after_seg_n - before_seg_n,
        before_rate,
        after_rate,
        tuple(helped),
        tuple(hurt),
        len(paired),
    )


def workspace_test_sound_law(
    raw_arguments: WorkbenchModel,
    context: Any,
    call_id: str,
) -> WorkspaceTestSoundLawResult:
    """Read-only preview of one 10-op forward rule on a workspace node's active forms."""
    del call_id
    args = WorkspaceTestSoundLawArgs.model_validate(raw_arguments)
    workspace = _resolve_workspace(context)
    if args.node_id not in workspace.current_snapshot.nodes:
        raise ToolInputError(
            f"Unknown node_id {args.node_id!r} in test_sound_law.",
            code="unknown-node",
            remediation=f"Choose a valid node from {sorted(workspace.current_snapshot.nodes)}.",
        )
    if args.child_id is not None:
        if args.child_id not in workspace.current_snapshot.nodes:
            raise ToolInputError(
                f"Unknown child_id {args.child_id!r} in test_sound_law.",
                code="unknown-node",
                remediation=f"Choose a valid node from {sorted(workspace.current_snapshot.nodes)}.",
            )
        if args.child_id not in workspace.current_snapshot.nodes[args.node_id].children:
            raise ToolInputError(
                f"Branch '{args.node_id}->{args.child_id}' does not exist in current tree "
                f"(children of {args.node_id}: {list(workspace.current_snapshot.nodes[args.node_id].children)}).",
                code="invalid-topology-operation",
                remediation=f"Pass a direct child of {args.node_id!r} as child_id.",
            )
    forms_by_c, _ = resolve_node_forms(
        workspace,
        args.node_id,
        concept_ids=args.concept_ids,
        observer_node_id=args.node_id,
    )
    if not forms_by_c:
        raise ToolInputError(
            f"Node {args.node_id!r} has no active forms to test.",
            code="empty-scope",
            remediation="Specify a leaf taxon or an internal node with a drafted proto-lexicon.",
        )
    attested_tones = sorted(
        {
            tok
            for flist in forms_by_c.values()
            for f in flist
            for tok in f.segments
            if is_chao_tone_token(tok)
        }
    )
    phoneme_classes = _workspace_phoneme_classes(workspace)
    engine = ForwardRuleEngine(
        phoneme_classes=phoneme_classes,
        tone_inventory=attested_tones or None,
        candidate_inventory=_preview_candidate_inventory(
            workspace,
            forms_by_c,
            node_id=args.node_id,
            child_id=args.child_id,
            concept_ids=args.concept_ids,
        ),
    )
    try:
        parsed = engine.parse(args.dsl, operation=args.operation, rule_id="preview", tier=args.tier)
    except ValueError as err:
        raise ToolInputError(
            f"Invalid sound-law DSL {args.dsl!r}: {err}",
            code="dsl-parse-error",
            remediation="Fix the rule syntax and retry.",
        ) from err

    test_advisories: list[str] = []
    vh_adv = _vowel_harmony_consonant_advisory(
        dsl=args.dsl,
        requested_operation=args.operation,
        requested_tier=args.tier,
        parsed=parsed,
        phoneme_classes=phoneme_classes,
        rule_label="preview",
    )
    if vh_adv is not None:
        test_advisories.append(vh_adv)

    prefix_rules: tuple[ParsedForwardRule, ...] = ()
    if args.child_id is not None and args.after_existing_branch_rules:
        try:
            prefix_rules = _compile_existing_branch_prefix_rules(
                workspace, engine, args.node_id, args.child_id
            )
        except ValueError as err:
            raise ToolInputError(
                f"Invalid existing branch rule DSL on {args.node_id}->{args.child_id}: {err}",
                code="dsl-parse-error",
                remediation="Fix the existing branch rule syntax via edit_branch_rules.",
            ) from err

    applied = 0
    would_empty = 0
    total = 0
    samples: list[SoundLawSampleDiff] = []
    for cid, flist in sorted(forms_by_c.items()):
        for f in flist:
            total += 1
            in_segs = (
                engine.apply_cascade(
                    prefix_rules,
                    f.segments,
                    concept_id=cid,
                    parent_form_id=f.form_id,
                ).predicted_segments
                if prefix_rules
                else f.segments
            )
            step = engine.apply_rule(parsed, in_segs, form_id=f.form_id)
            if step.applied:
                applied += 1
                if len(samples) < args.max_samples:
                    samples.append(
                        SoundLawSampleDiff(
                            concept_id=cid,
                            input_segments=step.input_segments,
                            output_segments=step.output_segments,
                            status=step.status.value,
                        )
                    )
            elif step.status.value == "would_empty_form":
                would_empty += 1

    delta_exact: int | None = None
    delta_seg: int | None = None
    before_rate: float | None = None
    after_rate: float | None = None
    eval_count: int | None = None
    scope_note: str | None = None
    helped: tuple[str, ...] = ()
    hurt: tuple[str, ...] = ()
    if args.child_id is not None:
        (
            delta_exact,
            delta_seg,
            before_rate,
            after_rate,
            helped,
            hurt,
            eval_count,
        ) = _evaluate_preview_target_delta(
            workspace,
            engine,
            parent_id=args.node_id,
            child_id=args.child_id,
            parent_forms_by_c=forms_by_c,
            prefix_rules=prefix_rules,
            preview_rules=(parsed,),
            concept_ids=args.concept_ids,
        )
        scope_note = (
            f"Preview evaluates all {eval_count} shared non-borrowed concept(s) "
            "(without rule-dependent lexical-replacement exclusions)."
        )

    return WorkspaceTestSoundLawResult(
        rev=workspace.rev,
        node_id=args.node_id,
        child_id=args.child_id,
        operation=parsed.operation,
        dsl=parsed.dsl,
        total_forms=total,
        applied_count=applied,
        would_empty_count=would_empty,
        branch_exact_match_delta=delta_exact,
        branch_segmental_exact_match_delta=delta_seg,
        before_exact_match_rate=before_rate,
        after_exact_match_rate=after_rate,
        evaluated_concept_count=eval_count,
        evaluation_scope_note=scope_note,
        helped_concepts=helped,
        hurt_concepts=hurt,
        changed_samples=tuple(samples),
        advisories=tuple(test_advisories),
    )


def workspace_test_rule_cascade(
    raw_arguments: WorkbenchModel,
    context: Any,
    call_id: str,
) -> WorkspaceTestRuleCascadeResult:
    """Read-only preview of an ordered 10-op forward rule cascade on a workspace node."""
    del call_id
    args = WorkspaceTestRuleCascadeArgs.model_validate(raw_arguments)
    workspace = _resolve_workspace(context)
    if args.node_id not in workspace.current_snapshot.nodes:
        raise ToolInputError(
            f"Unknown node_id {args.node_id!r} in test_rule_cascade.",
            code="unknown-node",
            remediation=f"Choose a valid node from {sorted(workspace.current_snapshot.nodes)}.",
        )
    if args.child_id is not None:
        if args.child_id not in workspace.current_snapshot.nodes:
            raise ToolInputError(
                f"Unknown child_id {args.child_id!r} in test_rule_cascade.",
                code="unknown-node",
                remediation=f"Choose a valid node from {sorted(workspace.current_snapshot.nodes)}.",
            )
        if args.child_id not in workspace.current_snapshot.nodes[args.node_id].children:
            raise ToolInputError(
                f"Branch '{args.node_id}->{args.child_id}' does not exist in current tree "
                f"(children of {args.node_id}: {list(workspace.current_snapshot.nodes[args.node_id].children)}).",
                code="invalid-topology-operation",
                remediation=f"Pass a direct child of {args.node_id!r} as child_id.",
            )
    forms_by_c, _ = resolve_node_forms(
        workspace,
        args.node_id,
        concept_ids=args.concept_ids,
        observer_node_id=args.node_id,
    )
    if not forms_by_c:
        raise ToolInputError(
            f"Node {args.node_id!r} has no active forms to test.",
            code="empty-scope",
            remediation="Specify a leaf taxon or an internal node with a drafted proto-lexicon.",
        )

    attested_tones = sorted(
        {
            tok
            for flist in forms_by_c.values()
            for f in flist
            for tok in f.segments
            if is_chao_tone_token(tok)
        }
    )
    phoneme_classes = _workspace_phoneme_classes(workspace)
    engine = ForwardRuleEngine(
        phoneme_classes=phoneme_classes,
        tone_inventory=attested_tones or None,
        candidate_inventory=_preview_candidate_inventory(
            workspace,
            forms_by_c,
            node_id=args.node_id,
            child_id=args.child_id,
            concept_ids=args.concept_ids,
        ),
    )
    parsed_rules: list[ParsedForwardRule] = []
    test_advisories: list[str] = []
    for idx, spec in enumerate(args.rules, start=1):
        rid = spec.rule_id or f"p{idx}"
        try:
            pr = engine.parse(spec.dsl, operation=spec.operation, rule_id=rid, tier=spec.tier)
            parsed_rules.append(pr)
            vh_adv = _vowel_harmony_consonant_advisory(
                dsl=spec.dsl,
                requested_operation=spec.operation,
                requested_tier=spec.tier,
                parsed=pr,
                phoneme_classes=phoneme_classes,
                rule_label=rid,
            )
            if vh_adv is not None:
                test_advisories.append(vh_adv)
        except ValueError as err:
            raise ToolInputError(
                f"Invalid cascade rule DSL on rules[{idx - 1}] ({spec.dsl!r}): {err}",
                code="dsl-parse-error",
                remediation="Fix the rule syntax and retry.",
            ) from err

    prefix_rules: tuple[ParsedForwardRule, ...] = ()
    if args.child_id is not None and args.after_existing_branch_rules:
        try:
            prefix_rules = _compile_existing_branch_prefix_rules(
                workspace, engine, args.node_id, args.child_id
            )
        except ValueError as err:
            raise ToolInputError(
                f"Invalid existing branch rule DSL on {args.node_id}->{args.child_id}: {err}",
                code="dsl-parse-error",
                remediation="Fix the existing branch rule syntax via edit_branch_rules.",
            ) from err

    apps_by_rule: dict[str, int] = {r.rule_id: 0 for r in parsed_rules}
    total = 0
    changed = 0
    would_empty = 0
    samples: list[SoundLawSampleDiff] = []
    for cid, flist in sorted(forms_by_c.items()):
        for f in flist:
            total += 1
            in_segs = (
                engine.apply_cascade(
                    prefix_rules,
                    f.segments,
                    concept_id=cid,
                    parent_form_id=f.form_id,
                ).predicted_segments
                if prefix_rules
                else f.segments
            )
            trace = engine.apply_cascade(
                parsed_rules,
                in_segs,
                concept_id=cid,
                parent_form_id=f.form_id,
            )
            for step in trace.steps:
                if step.applied:
                    apps_by_rule[step.rule_id] += 1
                elif step.status.value == "would_empty_form":
                    would_empty += 1
            if trace.predicted_segments != trace.input_segments:
                changed += 1
                if len(samples) < args.max_samples:
                    samples.append(
                        SoundLawSampleDiff(
                            concept_id=cid,
                            input_segments=trace.input_segments,
                            output_segments=trace.predicted_segments,
                            status="applied",
                        )
                    )

    delta_exact: int | None = None
    delta_seg: int | None = None
    before_rate: float | None = None
    after_rate: float | None = None
    eval_count: int | None = None
    scope_note: str | None = None
    helped: tuple[str, ...] = ()
    hurt: tuple[str, ...] = ()
    if args.child_id is not None:
        (
            delta_exact,
            delta_seg,
            before_rate,
            after_rate,
            helped,
            hurt,
            eval_count,
        ) = _evaluate_preview_target_delta(
            workspace,
            engine,
            parent_id=args.node_id,
            child_id=args.child_id,
            parent_forms_by_c=forms_by_c,
            prefix_rules=prefix_rules,
            preview_rules=parsed_rules,
            concept_ids=args.concept_ids,
        )
        scope_note = (
            f"Preview evaluates all {eval_count} shared non-borrowed concept(s) "
            "(without rule-dependent lexical-replacement exclusions)."
        )

    return WorkspaceTestRuleCascadeResult(
        rev=workspace.rev,
        node_id=args.node_id,
        child_id=args.child_id,
        rule_ids=tuple(r.rule_id for r in parsed_rules),
        total_forms=total,
        changed_form_count=changed,
        would_empty_count=would_empty,
        applications_by_rule=apps_by_rule,
        branch_exact_match_delta=delta_exact,
        branch_segmental_exact_match_delta=delta_seg,
        before_exact_match_rate=before_rate,
        after_exact_match_rate=after_rate,
        evaluated_concept_count=eval_count,
        evaluation_scope_note=scope_note,
        helped_concepts=helped,
        hurt_concepts=hurt,
        changed_samples=tuple(samples),
        advisories=tuple(dict.fromkeys(test_advisories)),
    )


def chronology_tool_specs() -> tuple[ToolSpec, ...]:
    """Return ``ToolSpec``s for all 5 M4 branch chronology & forward verification tools."""
    return (
        ToolSpec(
            name="edit_branch_rules",
            description=(
                "Mutate the ordered 10-op sound-change rule list on branch (parent_id -> child_id): "
                "append, insert_at, replace, remove, reorder, or batch_set (rationale strictly first)."
            ),
            args_model=EditBranchRulesArgs,
            handler=edit_branch_rules,
        ),
        ToolSpec(
            name="verify_branch_derivation",
            description=(
                "Read-only downward verification along (parent_id -> child_id) using ForwardRuleEngine: "
                "reports exact_match_rate, 28-feature NED, vacuous rules, residual clusters, and "
                "feeding/bleeding/counterbleeding pairwise order swap diagnostics (default failures_only=True)."
            ),
            args_model=VerifyBranchDerivationArgs,
            handler=verify_branch_derivation_tool,
        ),
        ToolSpec(
            name="verify_family_derivation",
            description=(
                "Read-only Root-to-Leaves forward cascade across the entire tree in 1 call, "
                "reporting end-to-end exact match/NED and pinpointing which branch introduces each leaf residual."
            ),
            args_model=VerifyFamilyDerivationArgs,
            handler=verify_family_derivation_tool,
        ),
        ToolSpec(
            name="test_sound_law",
            description=(
                "Read-only preview applying a single 10-op ForwardRuleEngine rule to a workspace node's active forms."
            ),
            args_model=WorkspaceTestSoundLawArgs,
            handler=workspace_test_sound_law,
        ),
        ToolSpec(
            name="test_rule_cascade",
            description=(
                "Read-only preview applying an ordered sequence of 10-op ForwardRuleEngine rules to a workspace node."
            ),
            args_model=WorkspaceTestRuleCascadeArgs,
            handler=workspace_test_rule_cascade,
        ),
    )


def register_chronology_tools(registry: ToolRegistry) -> ToolRegistry:
    """Register all 5 branch chronology & forward verification tools into ``registry``."""
    for spec in chronology_tool_specs():
        registry.register(spec)
    return registry


__all__ = [
    "EditBranchRulesArgs",
    "EditBranchRulesResult",
    "SoundLawSampleDiff",
    "WorkspaceCascadeRulePreviewSpec",
    "WorkspaceTestRuleCascadeArgs",
    "WorkspaceTestRuleCascadeResult",
    "WorkspaceTestSoundLawArgs",
    "WorkspaceTestSoundLawResult",
    "chronology_tool_specs",
    "edit_branch_rules",
    "register_chronology_tools",
    "verify_branch_derivation_tool",
    "verify_family_derivation_tool",
    "workspace_test_rule_cascade",
    "workspace_test_sound_law",
]
