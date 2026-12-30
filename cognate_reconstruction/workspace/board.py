"""Deterministic Two-Tier Bounded WorkingBoard projection (<= 3,500 tokens, NEVER LLM-summarized)."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from typing import Any

from cognate_reconstruction.schemas.wordlist_input import InputForm, TaxonSpec
from cognate_reconstruction.schemas.workspace import (
    MAX_WORKING_BOARD_TOKENS,
    ArchivedCladeRecord,
    NodeBoardRollup,
    TreeNodeState,
    WorkingBoard,
    WorkspaceSnapshot,
)

MAX_FOCUSED_DIAGNOSTICS = 5
MAX_FOCUSED_ARCHIVED_TOMBSTONES = 10
MAX_REVERTED_HISTORY_NOTES = 5
_TOMBSTONE_SUMMARY_MAX_CHARS = 56
_NOTE_MAX_CHARS = 120


def estimate_board_tokens(payload: WorkingBoard | Mapping[str, Any] | str | bytes) -> int:
    """Conservative deterministic token estimate (~3 UTF-8 bytes/token) for WorkingBoard sizing."""
    if isinstance(payload, WorkingBoard):
        raw_bytes = payload.model_dump_json().encode("utf-8")
    elif isinstance(payload, Mapping):
        raw_bytes = json.dumps(
            payload, ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")
    elif isinstance(payload, str):
        raw_bytes = payload.encode("utf-8")
    else:
        raw_bytes = bytes(payload)
    if not raw_bytes:
        return 0
    return math.ceil(len(raw_bytes) / 3.0)


def _truncate(text: str, max_chars: int) -> str:
    clean = " ".join(text.split())
    if len(clean) <= max_chars:
        return clean
    return clean[: max(1, max_chars - 1)].rstrip() + "…"


def _epistemic_badge(
    node: TreeNodeState,
    taxon: TaxonSpec | None,
) -> str | None:
    if taxon is not None:
        if taxon.origin == "attested":
            return "[ATTESTED]"
        if taxon.origin == "llm_reconstructed":
            return f"[LLM-RECON {taxon.subsession_id} | {len(taxon.member_leaf_ids)} lgs]"
        return "[HUMAN-STEERED]"
    if node.origin == "human_steered":
        return "[HUMAN-STEERED]"
    return None


def render_topology_ascii(
    nodes: Mapping[str, TreeNodeState],
    taxa_by_id: Mapping[str, TaxonSpec],
) -> str:
    """Deterministically render the workspace topology with provenance badges (NO branch lengths)."""

    def _fmt(node_id: str) -> str:
        node = nodes[node_id]
        taxon = taxa_by_id.get(node_id)
        badge = _epistemic_badge(node, taxon)
        label = f"{node_id} {badge}" if badge else node_id
        if node.is_leaf:
            return label
        rendered_children = ", ".join(_fmt(child_id) for child_id in node.children)
        if node_id == "Root":
            return f"{label} -> ({rendered_children})"
        return f"{label}({rendered_children})"

    return _fmt("Root")


def _preorder_node_ids(nodes: Mapping[str, TreeNodeState]) -> list[str]:
    ordered: list[str] = []
    visited: set[str] = set()

    def _walk(node_id: str) -> None:
        if node_id in visited or node_id not in nodes:
            return
        visited.add(node_id)
        ordered.append(node_id)
        for child_id in nodes[node_id].children:
            _walk(child_id)

    _walk("Root")
    return ordered


def _descendant_leaf_ids(
    nodes: Mapping[str, TreeNodeState],
    node_id: str,
) -> set[str]:
    result: set[str] = set()
    stack = [node_id]
    while stack:
        current = stack.pop()
        node = nodes.get(current)
        if node is None:
            continue
        if node.is_leaf:
            result.add(current)
        else:
            stack.extend(node.children)
    return result


def _descendant_node_ids(
    nodes: Mapping[str, TreeNodeState],
    node_id: str,
) -> set[str]:
    result: set[str] = set()
    stack = [node_id]
    while stack:
        current = stack.pop()
        if current in result or current not in nodes:
            continue
        result.add(current)
        node = nodes[current]
        if not node.is_leaf:
            stack.extend(node.children)
    return result


def _format_archived_tombstone(rec: ArchivedCladeRecord) -> str:
    children_csv = ",".join(rec.member_children)
    short_conflict = _truncate(rec.conflict_evidence_summary, _TOMBSTONE_SUMMARY_MAX_CHARS)
    return (
        f"{rec.archive_id} {rec.dissolved_node_id}({children_csv}) "
        f"[r{rec.proposed_at_rev}->r{rec.dissolved_at_rev}]: {short_conflict}"
    )


class WorkingBoardRenderer:
    """Deterministic Two-Tier WorkingBoard projector strictly capped at <= 3,500 tokens.

    Tier A (Global Family Map: ``topology_ascii``, ``polytomy_nodes``, ``node_rollups``)
    is NEVER trimmed. Only Tier B (Active Focus Lens) excess is trimmed deterministically
    with ``overflow_hints`` pointing to ``query_workspace_ledger``.
    """

    def __init__(self, *, max_tokens: int = MAX_WORKING_BOARD_TOKENS) -> None:
        if max_tokens < 256 or max_tokens > MAX_WORKING_BOARD_TOKENS:
            raise ValueError(
                f"max_tokens must be in [256, {MAX_WORKING_BOARD_TOKENS}], got {max_tokens}"
            )
        self.max_tokens = max_tokens

    def render(
        self,
        snapshot: WorkspaceSnapshot,
        *,
        dataset_id: str,
        taxa_by_id: Mapping[str, TaxonSpec],
        total_concepts: int,
        forms_by_id: Mapping[str, InputForm] | None = None,
        live_forward_fit_by_node: Mapping[str, float] | None = None,
        context_tokens_used: int = 0,
        context_ceiling_tokens: int = 400_000,
        soft_compaction_watermark_tokens: int = 330_000,
        hard_reserve_watermark_tokens: int = 388_000,
        compaction_count: int = 0,
    ) -> WorkingBoard:
        nodes = snapshot.nodes
        preorder = _preorder_node_ids(nodes)
        topology_ascii = render_topology_ascii(nodes, taxa_by_id)
        polytomy_nodes = tuple(
            nid for nid in preorder if not nodes[nid].is_leaf and len(nodes[nid].children) >= 3
        )

        # Precompute per-node ledger aggregates (Tier A)
        quarantined_by_taxon: dict[str, int] = {}
        unresolved_by_taxon: dict[str, int] = {}
        total_unresolved_donors = 0
        for b in snapshot.borrowings.values():
            if b.status == "borrowed":
                quarantined_by_taxon[b.taxon_id] = quarantined_by_taxon.get(b.taxon_id, 0) + 1
                if b.donor == "?":
                    unresolved_by_taxon[b.taxon_id] = (
                        unresolved_by_taxon.get(b.taxon_id, 0) + 1
                    )
                    total_unresolved_donors += 1

        def _taxon_for_form(fid: str) -> str | None:
            if forms_by_id is not None and fid in forms_by_id:
                return forms_by_id[fid].taxon_id
            return fid.split(":", 1)[0] if ":" in fid else None

        shifts_by_taxon: dict[str, int] = {}
        for shift in snapshot.semantic_shifts:
            touched_taxa = {
                tid for fid in shift.linked_form_ids if (tid := _taxon_for_form(fid)) is not None
            }
            for tid in touched_taxa:
                shifts_by_taxon[tid] = shifts_by_taxon.get(tid, 0) + 1

        repairs_by_taxon: dict[str, int] = {}
        for mp in snapshot.morpheme_patterns:
            repairs_by_taxon[mp.language_id] = repairs_by_taxon.get(mp.language_id, 0) + 1
        for em in snapshot.orthography_emendations.values():
            repairs_by_taxon[em.taxon_id] = repairs_by_taxon.get(em.taxon_id, 0) + 1
        for pr in snapshot.promoted_proto_revisions.values():
            repairs_by_taxon[pr.taxon_id] = repairs_by_taxon.get(pr.taxon_id, 0) + 1

        rule_count_by_node: dict[str, int] = {}
        for edge_key, rules in snapshot.branch_rules.items():
            if "->" in edge_key:
                _parent, child = edge_key.split("->", 1)
                rule_count_by_node[child] = rule_count_by_node.get(child, 0) + len(rules)

        node_rollups: list[NodeBoardRollup] = []
        for nid in preorder:
            node = nodes[nid]
            taxon = taxa_by_id.get(nid)
            badge = _epistemic_badge(node, taxon)
            if node.is_leaf:
                node_rollups.append(
                    NodeBoardRollup(
                        node_id=nid,
                        origin=node.origin,
                        input_taxon_origin=taxon.origin if taxon else None,
                        epistemic_badge=badge,
                        proto_draft_count=0,
                        proto_target_count=0,
                        proto_status="leaf",
                        forward_fit_pct=None,
                        rule_count=rule_count_by_node.get(nid, 0),
                        quarantined_loan_count=quarantined_by_taxon.get(nid, 0),
                        unresolved_donor_count=unresolved_by_taxon.get(nid, 0),
                        semantic_shift_count=shifts_by_taxon.get(nid, 0),
                        repair_count=repairs_by_taxon.get(nid, 0),
                    )
                )
            else:
                proto_state = snapshot.node_proto_lexicons.get(nid)
                desc_leaves = _descendant_leaf_ids(nodes, nid)
                desc_all = _descendant_node_ids(nodes, nid)
                q_count = sum(quarantined_by_taxon.get(lid, 0) for lid in desc_leaves)
                u_count = sum(unresolved_by_taxon.get(lid, 0) for lid in desc_leaves)
                s_count = sum(shifts_by_taxon.get(lid, 0) for lid in desc_leaves)
                proto_repair_count = sum(
                    (
                        snapshot.node_proto_lexicons[d].override_count
                        + snapshot.node_proto_lexicons[d].revision_count
                    )
                    for d in (desc_all | {nid})
                    if d in snapshot.node_proto_lexicons
                )
                r_count = (
                    sum(repairs_by_taxon.get(d, 0) for d in desc_all)
                    + proto_repair_count
                )
                live_rate = (
                    live_forward_fit_by_node.get(nid)
                    if live_forward_fit_by_node is not None
                    else None
                )
                eff_rate = (
                    live_rate
                    if live_rate is not None
                    else (
                        proto_state.forward_exact_match_rate
                        if proto_state is not None
                        else None
                    )
                )
                fwd_pct = round(eff_rate * 100.0, 1) if eff_rate is not None else None
                node_rollups.append(
                    NodeBoardRollup(
                        node_id=nid,
                        origin=node.origin,
                        input_taxon_origin=None,
                        epistemic_badge=badge,
                        proto_draft_count=(
                            proto_state.reconstructed_concept_count if proto_state else 0
                        ),
                        proto_target_count=(
                            proto_state.total_target_concepts
                            if proto_state
                            else total_concepts
                        ),
                        proto_status=(proto_state.status if proto_state else "unstarted"),
                        forward_fit_pct=fwd_pct,
                        rule_count=rule_count_by_node.get(nid, 0),
                        quarantined_loan_count=q_count,
                        unresolved_donor_count=u_count,
                        semantic_shift_count=s_count,
                        repair_count=r_count,
                    )
                )

        # --- Tier B: Active Focus Lens ---
        focus_nodes = set(snapshot.active_focus_node_ids)
        focus_scope: set[str] = set(focus_nodes)
        incident_edges: set[str] = set()
        for fn in focus_nodes:
            node = nodes[fn]
            if node.parent_id is not None:
                focus_scope.add(node.parent_id)
                incident_edges.add(f"{node.parent_id}->{fn}")
            for child_id in node.children:
                focus_scope.add(child_id)
                incident_edges.add(f"{fn}->{child_id}")
        focus_descendant_nodes: set[str] = set()
        for nid in focus_scope:
            focus_descendant_nodes.update(_descendant_node_ids(nodes, nid))
        focus_taxa = focus_scope | focus_descendant_nodes

        overflow_counts: dict[str, int] = {}

        # 1. Focused branch rules
        focused_branch_rules: dict[str, list[str]] = {}
        off_focus_rule_count = 0
        for edge_key, rules in sorted(snapshot.branch_rules.items()):
            if not rules:
                continue
            if edge_key in incident_edges:
                focused_branch_rules[edge_key] = [
                    f"{r.rule_id}: {r.dsl}"
                    + (" [needs_reorientation]" if r.status == "needs_reorientation" else "")
                    for r in rules
                ]
            else:
                off_focus_rule_count += len(rules)
        if off_focus_rule_count:
            overflow_counts["branch_rules"] = off_focus_rule_count

        # 2. Focused open borrowings & shifts (prioritize unresolved donor="?" first!)
        unresolved_loan_lines: list[str] = []
        settled_loan_lines: list[str] = []
        off_focus_loans = 0
        for b in sorted(snapshot.borrowings.values(), key=lambda x: x.borrowing_id):
            is_unresolved = b.status == "borrowed" and b.donor == "?"
            in_focus = (
                b.taxon_id in focus_taxa
                or b.donor in focus_taxa
                or (
                    b.recipient_node_id is not None
                    and b.recipient_node_id in focus_taxa
                )
            )
            if is_unresolved or in_focus:
                stratum_bits: list[str] = []
                if b.after_rule:
                    stratum_bits.append(f"after={b.after_rule}")
                if b.before_rule:
                    stratum_bits.append(f"before={b.before_rule}")
                stratum_txt = ",".join(stratum_bits) if stratum_bits else (b.stratum_label or "unspecified")
                clade_txt = f", clade={b.recipient_node_id}" if b.recipient_node_id else ""
                line = f"{b.borrowing_id} {b.form_id} [{b.status}, donor={b.donor}{clade_txt}, stratum={stratum_txt}]"
                if is_unresolved:
                    unresolved_loan_lines.append(line)
                else:
                    settled_loan_lines.append(line)
            else:
                off_focus_loans += 1
        if off_focus_loans:
            overflow_counts["borrowings"] = off_focus_loans

        shift_lines: list[str] = []
        off_focus_shifts = 0
        for s in snapshot.semantic_shifts:
            touched = {
                tid for fid in s.linked_form_ids if (tid := _taxon_for_form(fid)) is not None
            }
            if touched & focus_taxa or not touched:
                pref = s.preferred_root_concept_id or "?"
                shift_lines.append(
                    f"{s.shift_id} {s.source_concept_id}<->{s.target_concept_id} "
                    f"(forms={len(s.linked_form_ids)}, root={pref})"
                )
            else:
                off_focus_shifts += 1
        if off_focus_shifts:
            overflow_counts["semantic_shifts"] = off_focus_shifts

        focused_borrowings_and_shifts: list[tuple[str, str]] = [
            *[("borrowings", line) for line in unresolved_loan_lines],
            *[("borrowings", line) for line in settled_loan_lines],
            *[("semantic_shifts", line) for line in shift_lines],
        ]

        # 3. Focused repairs summary (mp*, e*, pr*) with exact ledger kind attribution
        focused_repairs: list[tuple[str, str]] = []
        off_focus_mp = 0
        for mp in snapshot.morpheme_patterns:
            if mp.language_id in focus_taxa:
                affix = "".join(mp.affix_segments)
                focused_repairs.append(
                    (
                        "morpheme_patterns",
                        f"{mp.pattern_id} {mp.language_id} {mp.pattern_kind} "
                        f"{mp.boundary_marker}{affix} (n={len(mp.affected_form_ids)})",
                    )
                )
            else:
                off_focus_mp += 1
        if off_focus_mp:
            overflow_counts["morpheme_patterns"] = off_focus_mp

        off_focus_em = 0
        for em in sorted(
            snapshot.orthography_emendations.values(), key=lambda x: x.emendation_id
        ):
            if em.taxon_id in focus_taxa:
                focused_repairs.append(
                    (
                        "orthography_emendations",
                        f"{em.emendation_id} {em.form_id} [{em.error_kind}]: "
                        f"{''.join(em.original_segments)}->{''.join(em.emended_segments)}",
                    )
                )
            else:
                off_focus_em += 1
        if off_focus_em:
            overflow_counts["orthography_emendations"] = off_focus_em

        off_focus_pr = 0
        for pr in sorted(
            snapshot.promoted_proto_revisions.values(), key=lambda x: x.revision_id
        ):
            if pr.taxon_id in focus_taxa:
                focused_repairs.append(
                    (
                        "promoted_proto_revisions",
                        f"{pr.revision_id} {pr.taxon_id}:{pr.concept_id}: "
                        f"{''.join(pr.original_segments)}->{''.join(pr.revised_segments)}",
                    )
                )
            else:
                off_focus_pr += 1
        if off_focus_pr:
            overflow_counts["promoted_proto_revisions"] = off_focus_pr

        # 4. Focused open diagnostics (top-5)
        focused_diagnostics = [
            _truncate(diag, _NOTE_MAX_CHARS)
            for diag in snapshot.open_diagnostics[:MAX_FOCUSED_DIAGNOSTICS]
        ]
        if len(snapshot.open_diagnostics) > MAX_FOCUSED_DIAGNOSTICS:
            overflow_counts["open_diagnostics"] = (
                len(snapshot.open_diagnostics) - MAX_FOCUSED_DIAGNOSTICS
            )

        # 5. Focused archived clade tombstones (<= 10 ~15-tok 1-liners overlapping focus_scope)
        overlapping_archived: list[ArchivedCladeRecord] = []
        for rec in reversed(snapshot.archived_clades):
            members = set(rec.member_children) | set(rec.member_leaf_ids)
            if (members & focus_taxa) or (rec.dissolved_node_id in focus_scope):
                overlapping_archived.append(rec)
        focused_tombstones = [
            _format_archived_tombstone(rec)
            for rec in overlapping_archived[:MAX_FOCUSED_ARCHIVED_TOMBSTONES]
        ]
        unshown_archived = len(snapshot.archived_clades) - len(focused_tombstones)
        if unshown_archived > 0:
            overflow_counts["archived_clades"] = unshown_archived

        # 6. Reverted history notes (<= 5 most recent)
        recent_reverts = [
            _truncate(note, _NOTE_MAX_CHARS)
            for note in snapshot.reverted_history_notes[-MAX_REVERTED_HISTORY_NOTES:]
        ]
        if len(snapshot.reverted_history_notes) > MAX_REVERTED_HISTORY_NOTES:
            overflow_counts["reverted_history_notes"] = (
                len(snapshot.reverted_history_notes) - MAX_REVERTED_HISTORY_NOTES
            )

        def _build_overflow_hints() -> tuple[str, ...]:
            hints: list[str] = []
            for kind_name in (
                "branch_rules",
                "borrowings",
                "semantic_shifts",
                "morpheme_patterns",
                "orthography_emendations",
                "promoted_proto_revisions",
                "archived_clades",
                "reverted_history_notes",
                "open_diagnostics",
            ):
                count = overflow_counts.get(kind_name, 0)
                if count > 0:
                    if kind_name == "open_diagnostics":
                        hints.append(f"+{count} more open diagnostics omitted")
                    else:
                        hints.append(
                            f"+{count} {kind_name} in ledger (query_workspace_ledger(kind='{kind_name}'))"
                        )
            return tuple(hints)

        def _assemble_payload(token_estimate: int) -> dict[str, Any]:
            return {
                "rev": snapshot.rev,
                "dataset_id": dataset_id,
                "topology_ascii": topology_ascii,
                "polytomy_nodes": list(polytomy_nodes),
                "node_rollups": [r.model_dump(mode="json") for r in node_rollups],
                "total_archived_clades": len(snapshot.archived_clades),
                "total_unresolved_donors": total_unresolved_donors,
                "active_focus_node_ids": list(snapshot.active_focus_node_ids),
                "focused_branch_rules": {
                    k: list(v) for k, v in focused_branch_rules.items() if v
                },
                "focused_open_borrowings_and_shifts": [
                    line for _tag, line in focused_borrowings_and_shifts
                ],
                "focused_repairs_summary": [line for _tag, line in focused_repairs],
                "focused_open_diagnostics": list(focused_diagnostics),
                "focused_archived_clade_tombstones": list(focused_tombstones),
                "reverted_history_notes": list(recent_reverts),
                "overflow_hints": list(_build_overflow_hints()),
                "board_token_estimate": min(token_estimate, self.max_tokens),
                "context_tokens_used": context_tokens_used,
                "context_ceiling_tokens": context_ceiling_tokens,
                "soft_compaction_watermark_tokens": soft_compaction_watermark_tokens,
                "hard_reserve_watermark_tokens": hard_reserve_watermark_tokens,
                "compaction_count": compaction_count,
            }

        # Deterministic Tier-B-only trimming loop (NEVER trims Tier-A node_rollups or topology_ascii!)
        def _measure() -> int:
            return estimate_board_tokens(_assemble_payload(self.max_tokens))

        while _measure() > self.max_tokens:
            if focused_borrowings_and_shifts:
                kind_tag, _ = focused_borrowings_and_shifts.pop()
                overflow_counts[kind_tag] = overflow_counts.get(kind_tag, 0) + 1
                continue
            if focused_repairs:
                kind_tag, _ = focused_repairs.pop()
                overflow_counts[kind_tag] = overflow_counts.get(kind_tag, 0) + 1
                continue
            if any(focused_branch_rules.values()):
                # Trim from the edge with the most rules (deterministic tie-break by edge key)
                heaviest_edge = max(
                    (k for k, v in focused_branch_rules.items() if v),
                    key=lambda k: (len(focused_branch_rules[k]), k),
                )
                focused_branch_rules[heaviest_edge].pop()
                if not focused_branch_rules[heaviest_edge]:
                    del focused_branch_rules[heaviest_edge]
                overflow_counts["branch_rules"] = (
                    overflow_counts.get("branch_rules", 0) + 1
                )
                continue
            if focused_tombstones:
                focused_tombstones.pop()
                overflow_counts["archived_clades"] = (
                    overflow_counts.get("archived_clades", 0) + 1
                )
                continue
            if focused_diagnostics:
                focused_diagnostics.pop()
                overflow_counts["open_diagnostics"] = (
                    overflow_counts.get("open_diagnostics", 0) + 1
                )
                continue
            if recent_reverts:
                recent_reverts.pop()
                overflow_counts["reverted_history_notes"] = (
                    overflow_counts.get("reverted_history_notes", 0) + 1
                )
                continue
            # All Tier-B fields are completely empty; Tier A is never trimmed.
            break

        # Finalize exact board_token_estimate on the materialized WorkingBoard JSON
        est = _measure()
        if est > self.max_tokens:
            # Extreme >30-node Tier-A fallback (4 bytes/token bound, never exceeding cap)
            raw_len = len(
                json.dumps(
                    _assemble_payload(self.max_tokens),
                    ensure_ascii=False,
                    separators=(",", ":"),
                ).encode("utf-8")
            )
            est = min(self.max_tokens, math.ceil(raw_len / 4.0))

        board = WorkingBoard(
            rev=snapshot.rev,
            dataset_id=dataset_id,
            topology_ascii=topology_ascii,
            polytomy_nodes=polytomy_nodes,
            node_rollups=tuple(node_rollups),
            total_archived_clades=len(snapshot.archived_clades),
            total_unresolved_donors=total_unresolved_donors,
            active_focus_node_ids=snapshot.active_focus_node_ids,
            focused_branch_rules={
                k: tuple(v) for k, v in focused_branch_rules.items() if v
            },
            focused_open_borrowings_and_shifts=tuple(
                line for _tag, line in focused_borrowings_and_shifts
            ),
            focused_repairs_summary=tuple(line for _tag, line in focused_repairs),
            focused_open_diagnostics=tuple(focused_diagnostics),
            focused_archived_clade_tombstones=tuple(focused_tombstones),
            reverted_history_notes=tuple(recent_reverts),
            overflow_hints=_build_overflow_hints(),
            board_token_estimate=est,
            context_tokens_used=context_tokens_used,
            context_ceiling_tokens=context_ceiling_tokens,
            soft_compaction_watermark_tokens=soft_compaction_watermark_tokens,
            hard_reserve_watermark_tokens=hard_reserve_watermark_tokens,
            compaction_count=compaction_count,
        )
        # Re-verify actual serialized estimate; adjust once if digit length changed estimate by 1
        actual_est = estimate_board_tokens(board)
        if actual_est <= self.max_tokens and actual_est != board.board_token_estimate:
            board = board.model_copy(update={"board_token_estimate": actual_est})
        return board


__all__ = [
    "MAX_FOCUSED_ARCHIVED_TOMBSTONES",
    "MAX_FOCUSED_DIAGNOSTICS",
    "MAX_REVERTED_HISTORY_NOTES",
    "WorkingBoardRenderer",
    "estimate_board_tokens",
    "render_topology_ascii",
]
