"""Localized ``units-v3`` Merkle correspondence set and stored-hypothesis re-binding.

When a localized edit (``realign``, ``segment_morphemes``, ``apply_morpheme_pattern``,
``emend_form_orthography``, ``revise_promoted_proto_form``, ``mark_borrowing``,
or ``edit_cognate_clusters``) touches 1-2 concepts out of 100-300, ``units-v3``
computes per-concept ``concept_revision[c]`` Merkle hashes so unaffected ``P*``/``U*``
correspondence set IDs remain stable (>= 99% preserved) and stored hypotheses
re-bind deterministically without discarding prior work.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import Field

from cognate_reconstruction.alignment.correspondence_sets import (
    _collect_all_unit_occurrences,
    _compute_canonical_id_maps,
    install_stable_units_v3_id_maps,
    is_boundary_only_column,
)
from cognate_reconstruction.alignment.short_ids import (
    format_local_set_id,
    format_pattern_id,
)
from cognate_reconstruction.schemas.alignment import MultipleAlignmentMap
from cognate_reconstruction.schemas.common import NonEmptyStr, WorkbenchModel

_NUM_SUFFIX_RE = re.compile(r"^[PU](\d+)")


def _extract_id_index(compact_id: str) -> int:
    m = _NUM_SUFFIX_RE.match(compact_id)
    return int(m.group(1)) if m else 0


class OverlayRebindSummary(WorkbenchModel):
    """Deterministic report of localized ``units-v3`` correspondence & hypothesis re-binding."""

    old_evidence_revision: NonEmptyStr | None = None
    new_evidence_revision: NonEmptyStr | None = None
    affected_concept_ids: tuple[NonEmptyStr, ...] = ()
    unaffected_concept_count: int = Field(default=0, ge=0)
    total_concept_count: int = Field(default=0, ge=0)
    preserved_pattern_id_count: int = Field(default=0, ge=0)
    total_base_pattern_count: int = Field(default=0, ge=0)
    preserved_pattern_ratio: float = Field(default=1.0, ge=0.0, le=1.0)
    preserved_local_set_id_count: int = Field(default=0, ge=0)
    total_base_local_set_count: int = Field(default=0, ge=0)
    preserved_local_set_ratio: float = Field(default=1.0, ge=0.0, le=1.0)
    newly_minted_pattern_ids: tuple[NonEmptyStr, ...] = ()
    newly_minted_local_set_ids: tuple[NonEmptyStr, ...] = ()
    invalidated_pattern_ids: tuple[NonEmptyStr, ...] = ()
    invalidated_local_set_ids: tuple[NonEmptyStr, ...] = ()
    rebound_commitment_count: int = Field(default=0, ge=0)
    rebound_shared_claim_count: int = Field(default=0, ge=0)
    dropped_claim_count: int = Field(default=0, ge=0)
    rebound_hypothesis_id: NonEmptyStr | None = None


def _pattern_records_from_occurrences(
    occurrences: Mapping[tuple[tuple[str | None, ...], str | None], dict[str, Any]],
) -> dict[tuple[tuple[str | None, ...], str], set[str]]:
    """Map ``(reflexes, category) -> set of concept_ids``."""
    pat_concepts: dict[tuple[tuple[str | None, ...], str], set[str]] = {}
    for (reflexes, _scope), records in occurrences.items():
        category = (
            "boundary"
            if all(e.kind == "boundary" for _, e, _, _, _ in records.values())
            else "material"
        )
        concepts = {c for c, _, _, _, _ in records.values()}
        pat_concepts.setdefault((reflexes, category), set()).update(concepts)
    return pat_concepts


def rebind_units_v3_correspondences(
    old_map: MultipleAlignmentMap,
    new_map: MultipleAlignmentMap,
    *,
    columns: Sequence[str] | None = None,
    base_local_ids: Mapping[tuple[tuple[str | None, ...], str | None], str] | None = None,
    base_pattern_ids: Mapping[tuple[tuple[str | None, ...], str], str] | None = None,
) -> tuple[
    dict[tuple[tuple[str | None, ...], str | None], str],
    dict[tuple[tuple[str | None, ...], str], str],
    OverlayRebindSummary,
]:
    """Re-bind ``units-v3`` compact ``P*``/``U*`` IDs across a localized edit.

    Compares ``old_map.concept_revisions`` vs ``new_map.concept_revisions``,
    determines the exact ``affected_concept_ids``, preserves every unaffected
    ``U*`` and surviving ``P*`` ID identically on ``new_map``, and mints fresh
    monotonic IDs strictly for genuinely new/modified correspondence sets.
    """
    col_tuple = tuple(columns) if columns is not None else tuple(new_map.variety_ids)
    old_occ = _collect_all_unit_occurrences(old_map, col_tuple)
    new_occ = _collect_all_unit_occurrences(new_map, col_tuple)

    if base_local_ids is None or base_pattern_ids is None:
        computed_local, computed_pattern = _compute_canonical_id_maps(
            old_map, col_tuple, old_occ, ""
        )
        old_local_ids = dict(base_local_ids) if base_local_ids is not None else dict(computed_local)
        old_pattern_ids = dict(base_pattern_ids) if base_pattern_ids is not None else dict(computed_pattern)
    else:
        old_local_ids = dict(base_local_ids)
        old_pattern_ids = dict(base_pattern_ids)

    old_crevs = old_map.concept_revisions
    new_crevs = new_map.concept_revisions
    all_concepts = sorted(set(old_crevs) | set(new_crevs))
    if not all_concepts:
        # Fallback if maps lacked concept_revisions: infer from alignment differences.
        old_by_c = {a.concept_id: a.model_dump(mode="json") for a in old_map.alignments}
        new_by_c = {a.concept_id: a.model_dump(mode="json") for a in new_map.alignments}
        all_concepts = sorted(set(old_by_c) | set(new_by_c))
        affected = tuple(c for c in all_concepts if old_by_c.get(c) != new_by_c.get(c))
    else:
        affected = tuple(c for c in all_concepts if old_crevs.get(c) != new_crevs.get(c))
    affected_set = set(affected)

    # Local sets (U*): preserve exact ID when key still exists and no occurrence concept was mutated,
    # or when key is unchanged in (reflexes, scope_id) with overlapping unaffected concepts.
    max_local_idx = max((_extract_id_index(uid) for uid in old_local_ids.values()), default=0)
    new_local_ids: dict[tuple[tuple[str | None, ...], str | None], str] = {}
    newly_minted_locals: list[str] = []
    preserved_local_count = 0

    for key in sorted(
        new_occ.keys(),
        key=lambda k: (
            is_boundary_only_column(k[0]),
            tuple("" if x is None else x for x in k[0]),
            k[1] or "",
        ),
    ):
        key_concepts = {c for c, _, _, _, _ in new_occ[key].values()}
        if key in old_local_ids and not (key_concepts <= affected_set):
            new_local_ids[key] = old_local_ids[key]
            preserved_local_count += 1
        elif key in old_local_ids and key_concepts == {c for c, _, _, _, _ in old_occ.get(key, {}).values()}:
            new_local_ids[key] = old_local_ids[key]
            preserved_local_count += 1
        else:
            max_local_idx += 1
            minted = format_local_set_id(max_local_idx, "")
            new_local_ids[key] = minted
            newly_minted_locals.append(minted)

    surviving_local_values = set(new_local_ids.values())
    invalidated_locals = tuple(
        sorted(uid for uid in old_local_ids.values() if uid not in surviving_local_values)
    )

    # Recurrence patterns (P*): preserve exact ID for every surviving (reflexes, category).
    new_pats = _pattern_records_from_occurrences(new_occ)
    max_pat_idx = max((_extract_id_index(pid) for pid in old_pattern_ids.values()), default=0)
    new_pattern_ids: dict[tuple[tuple[str | None, ...], str], str] = {}
    newly_minted_pats: list[str] = []
    preserved_pat_count = 0

    for pk in sorted(
        new_pats.keys(),
        key=lambda k: (
            k[1] == "boundary",
            tuple("" if x is None else x for x in k[0]),
            k[1],
        ),
    ):
        if pk in old_pattern_ids:
            new_pattern_ids[pk] = old_pattern_ids[pk]
            preserved_pat_count += 1
        else:
            max_pat_idx += 1
            minted = format_pattern_id(max_pat_idx, "")
            new_pattern_ids[pk] = minted
            newly_minted_pats.append(minted)

    surviving_pat_values = set(new_pattern_ids.values())
    invalidated_pats = tuple(
        sorted(pid for pid in old_pattern_ids.values() if pid not in surviving_pat_values)
    )

    install_stable_units_v3_id_maps(
        new_map,
        col_tuple,
        new_local_ids,
        new_pattern_ids,
        tag="",
    )

    total_base_pats = len(old_pattern_ids)
    total_base_locals = len(old_local_ids)
    pat_ratio = (
        preserved_pat_count / float(total_base_pats)
        if total_base_pats > 0
        else 1.0
    )
    local_ratio = (
        preserved_local_count / float(total_base_locals)
        if total_base_locals > 0
        else 1.0
    )

    summary = OverlayRebindSummary(
        old_evidence_revision=old_map.evidence_revision,
        new_evidence_revision=new_map.evidence_revision,
        affected_concept_ids=affected,
        unaffected_concept_count=max(0, len(all_concepts) - len(affected)),
        total_concept_count=len(all_concepts),
        preserved_pattern_id_count=preserved_pat_count,
        total_base_pattern_count=total_base_pats,
        preserved_pattern_ratio=round(pat_ratio, 6),
        preserved_local_set_id_count=preserved_local_count,
        total_base_local_set_count=total_base_locals,
        preserved_local_set_ratio=round(local_ratio, 6),
        newly_minted_pattern_ids=tuple(newly_minted_pats),
        newly_minted_local_set_ids=tuple(newly_minted_locals),
        invalidated_pattern_ids=invalidated_pats,
        invalidated_local_set_ids=invalidated_locals,
    )
    return new_local_ids, new_pattern_ids, summary


def rebind_hypothesis_claims(
    *,
    commitments: Sequence[Mapping[str, Any]],
    shared_claims: Sequence[Mapping[str, Any]],
    old_map: MultipleAlignmentMap,
    new_map: MultipleAlignmentMap,
    columns: Sequence[str] | None = None,
    rebound_hypothesis_id: str | None = None,
    precomputed_rebind: tuple[
        Mapping[tuple[tuple[str | None, ...], str | None], str],
        Mapping[tuple[tuple[str | None, ...], str], str],
        OverlayRebindSummary,
    ]
    | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], OverlayRebindSummary]:
    """Deterministically re-bind stored hypothesis claims across a localized ``units-v3`` edit."""
    if precomputed_rebind is not None:
        new_local_ids, new_pattern_ids, base_summary = precomputed_rebind
    else:
        new_local_ids, new_pattern_ids, base_summary = rebind_units_v3_correspondences(
            old_map,
            new_map,
            columns=columns,
        )
    valid_local_ids = set(new_local_ids.values())
    valid_pattern_ids = set(new_pattern_ids.values())
    # Map both pattern_id -> reflexes AND reflexes -> new pattern_id so claims referencing
    # reflexes never bind to a swapped pattern ID even if numbers shift.
    pat_to_reflexes = {
        pid: reflexes
        for (reflexes, cat), pid in new_pattern_ids.items()
        if cat == "material"
    }
    reflexes_to_pat = {
        reflexes: pid
        for (reflexes, cat), pid in new_pattern_ids.items()
        if cat == "material"
    }

    rebound_commitments: list[dict[str, Any]] = []
    rebound_shared: list[dict[str, Any]] = []
    dropped = 0

    for item in commitments:
        cid = str(item.get("set_id", ""))
        if cid in valid_local_ids or cid in valid_pattern_ids:
            rebound_commitments.append(dict(item))
        else:
            dropped += 1

    for claim in shared_claims:
        pid = str(claim.get("pattern_id", ""))
        raw_reflexes = claim.get("reflexes")
        expected_reflexes = (
            tuple(raw_reflexes) if isinstance(raw_reflexes, (list, tuple)) else None
        )
        # Prefer exact reflex match when supplied so a claim never binds to a different pattern.
        resolved_pid: str | None = None
        if expected_reflexes is not None:
            if pid in pat_to_reflexes and pat_to_reflexes[pid] == expected_reflexes:
                resolved_pid = pid
            elif expected_reflexes in reflexes_to_pat:
                resolved_pid = reflexes_to_pat[expected_reflexes]
        elif pid in valid_pattern_ids:
            resolved_pid = pid

        if resolved_pid is not None:
            cleaned = dict(claim)
            cleaned["pattern_id"] = resolved_pid
            if "exclude_set_ids" in cleaned and cleaned["exclude_set_ids"]:
                cleaned["exclude_set_ids"] = [
                    eid for eid in cleaned["exclude_set_ids"] if eid in valid_local_ids
                ]
            if "member_set_ids" in cleaned and cleaned["member_set_ids"]:
                kept_members = [
                    mid for mid in cleaned["member_set_ids"] if mid in valid_local_ids
                ]
                if not kept_members:
                    dropped += 1
                    continue
                cleaned["member_set_ids"] = kept_members
            rebound_shared.append(cleaned)
        else:
            dropped += 1

    summary = base_summary.model_copy(
        update={
            "rebound_commitment_count": len(rebound_commitments),
            "rebound_shared_claim_count": len(rebound_shared),
            "dropped_claim_count": dropped,
            "rebound_hypothesis_id": rebound_hypothesis_id,
        }
    )
    return rebound_commitments, rebound_shared, summary


__all__ = [
    "OverlayRebindSummary",
    "rebind_hypothesis_claims",
    "rebind_units_v3_correspondences",
]
