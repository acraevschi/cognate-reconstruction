"""Versioned FamilyWorkspace state machine consuming WordlistInput directly."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
import hashlib
import json
from typing import Any

from cognate_reconstruction.alignment.short_ids import (
    WorkspaceIdAllocator,
    WorkspaceIdCounters,
    is_branch_rule_id,
)
from cognate_reconstruction.schemas.wordlist_input import (
    InputForm,
    PartialStructuredPriors,
    TaxonSpec,
    WordlistInput,
)
from cognate_reconstruction.schemas.workspace import (
    ArchivedCladeRecord,
    BoardDelta,
    BorrowingAnnotation,
    CognateClusterState,
    LedgerKind,
    MutationCommitResult,
    OrderedSoundRule,
    PersistedNodeHypothesis,
    PersistedUnitsV3IdMap,
    PersistedUnitsV3LocalIdEntry,
    PersistedUnitsV3PatternIdEntry,
    TreeNodeState,
    WorkingBoard,
    WorkspaceAlignmentOverlayRecord,
    WorkspaceDeltaEntry,
    WorkspaceEvent,
    WorkspaceSnapshot,
)
from cognate_reconstruction.tree import TreeNode, parse_newick, validate_unique_leaf_labels
from cognate_reconstruction.workspace.board import (
    WorkingBoardRenderer,
    render_topology_ascii,
)
from cognate_reconstruction.workspace.snapshots import WorkspaceSnapshotStore

EventListener = Callable[[WorkspaceEvent], None]
DeltaFn = Callable[
    [WorkspaceSnapshot, WorkspaceIdAllocator],
    WorkspaceSnapshot | Mapping[str, Any],
]


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _build_initial_nodes_from_priors(
    wordlist_input: WordlistInput,
    priors: PartialStructuredPriors | None,
) -> tuple[dict[str, TreeNodeState], dict[str, tuple[OrderedSoundRule, ...]]]:
    taxon_ids = wordlist_input.taxon_ids
    taxon_set = set(taxon_ids)

    if priors is None or priors.initial_tree_newick is None:
        nodes: dict[str, TreeNodeState] = {
            "Root": TreeNodeState(
                node_id="Root",
                rationale="Initial flat root polytomy (zero prior topology).",
                parent_id=None,
                children=taxon_ids,
                is_leaf=False,
                created_at_rev=0,
                origin="initial_polytomy",
            )
        }
        for tid in taxon_ids:
            nodes[tid] = TreeNodeState(
                node_id=tid,
                rationale="",
                parent_id="Root",
                children=(),
                is_leaf=True,
                created_at_rev=0,
                origin="initial_polytomy",
            )
        edges = {f"Root->{tid}": () for tid in taxon_ids}
        return nodes, edges

    # Parse partial/full initial Newick topology strictly stripping branch lengths!
    parsed_root = parse_newick(priors.initial_tree_newick)
    validate_unique_leaf_labels(parsed_root)
    parsed_leaves = parsed_root.get_leaf_labels()
    unknown_leaves = sorted(parsed_leaves - taxon_set)
    if unknown_leaves:
        raise ValueError(
            f"PartialStructuredPriors.initial_tree_newick contains unknown taxa: {unknown_leaves}"
        )

    nodes = {}
    used_ids: set[str] = set()
    auto_clade_counter = 0

    def _next_clade_name() -> str:
        nonlocal auto_clade_counter
        while True:
            auto_clade_counter += 1
            candidate = f"Clade_{auto_clade_counter}"
            if candidate not in used_ids and candidate not in taxon_set and candidate != "Root":
                return candidate

    def _register(tree_node: TreeNode, parent_id: str | None) -> str:
        if tree_node.is_leaf:
            assert tree_node.label is not None
            nid = tree_node.label
            used_ids.add(nid)
            nodes[nid] = TreeNodeState(
                node_id=nid,
                rationale="",
                parent_id=parent_id,
                children=(),
                is_leaf=True,
                created_at_rev=0,
                origin="human_steered",
            )
            return nid

        if parent_id is None:
            nid = "Root"
        else:
            raw_label = (tree_node.label or "").strip()
            if not raw_label or raw_label == "Root" or raw_label in used_ids or raw_label in taxon_set:
                nid = _next_clade_name()
            else:
                nid = raw_label
        used_ids.add(nid)

        # Collapse unary internal wrappers cleanly
        effective_children: list[TreeNode] = list(tree_node.children)
        if len(effective_children) == 1 and parent_id is not None:
            return _register(effective_children[0], parent_id)

        child_ids: list[str] = []
        for child in effective_children:
            child_ids.append(_register(child, nid))

        # Attach any unmentioned taxa from WordlistInput directly under Root polytomy
        if nid == "Root":
            for tid in taxon_ids:
                if tid not in parsed_leaves:
                    used_ids.add(tid)
                    nodes[tid] = TreeNodeState(
                        node_id=tid,
                        rationale="",
                        parent_id="Root",
                        children=(),
                        is_leaf=True,
                        created_at_rev=0,
                        origin="initial_polytomy",
                    )
                    child_ids.append(tid)

        nodes[nid] = TreeNodeState(
            node_id=nid,
            rationale="Seeded from PartialStructuredPriors.initial_tree_newick (topology only).",
            parent_id=parent_id,
            children=tuple(child_ids),
            is_leaf=False,
            created_at_rev=0,
            origin="human_steered",
        )
        return nid

    _register(parsed_root, None)
    edges: dict[str, tuple[OrderedSoundRule, ...]] = {}
    for nid, node in nodes.items():
        if not node.is_leaf:
            for child_id in node.children:
                edges[f"{nid}->{child_id}"] = ()
    return nodes, edges


def _validate_workspace_invariants(
    snapshot: WorkspaceSnapshot,
    *,
    taxa_by_id: Mapping[str, TaxonSpec],
    forms_by_id: Mapping[str, InputForm],
) -> None:
    """Validate structural topology, edge consistency, compact IDs, and epistemic guards."""
    nodes = snapshot.nodes
    if "Root" not in nodes:
        raise ValueError("Workspace must contain 'Root' node")
    root = nodes["Root"]
    if root.parent_id is not None or root.is_leaf:
        raise ValueError("Root must be an internal node with parent_id=None")

    # Tree reachability, acyclicity, bidirectional parent<->child links
    visited: set[str] = set()
    stack: list[tuple[str, str | None]] = [("Root", None)]
    valid_edges: set[str] = set()
    while stack:
        nid, expected_parent = stack.pop()
        if nid in visited:
            raise ValueError(f"Cycle or shared child detected at node {nid!r}")
        node = nodes.get(nid)
        if node is None:
            raise ValueError(f"Referenced child node {nid!r} missing from nodes")
        if node.parent_id != expected_parent:
            raise ValueError(
                f"Node {nid!r} parent_id={node.parent_id!r} disagrees with parent {expected_parent!r}"
            )
        visited.add(nid)
        if not node.is_leaf:
            for child_id in node.children:
                valid_edges.add(f"{nid}->{child_id}")
                stack.append((child_id, nid))

    unreachable = set(nodes.keys()) - visited
    if unreachable:
        raise ValueError(f"Disconnected workspace nodes: {sorted(unreachable)}")

    leaf_ids = {nid for nid, node in nodes.items() if node.is_leaf}
    expected_taxa = set(taxa_by_id.keys())
    if leaf_ids != expected_taxa:
        raise ValueError(
            f"Workspace leaves {sorted(leaf_ids)} do not match input taxa {sorted(expected_taxa)}"
        )

    # Focus nodes must be non-empty (1..4) and exist in workspace nodes
    if not (1 <= len(snapshot.active_focus_node_ids) <= 4):
        raise ValueError(
            f"active_focus_node_ids must have 1..4 entries, got {len(snapshot.active_focus_node_ids)}"
        )
    unknown_focus = [nid for nid in snapshot.active_focus_node_ids if nid not in nodes]
    if unknown_focus:
        raise ValueError(
            f"active_focus_node_ids reference unknown nodes: {unknown_focus}"
        )

    # Branch rules edges & rule IDs
    for edge_key, rules in snapshot.branch_rules.items():
        if edge_key not in valid_edges:
            raise ValueError(f"branch_rules references non-existent edge {edge_key!r}")
        seen_rule_ids: set[str] = set()
        for rule in rules:
            if not is_branch_rule_id(rule.rule_id):
                raise ValueError(f"Invalid branch rule_id {rule.rule_id!r}")
            if rule.rule_id in seen_rule_ids:
                raise ValueError(f"Duplicate rule_id {rule.rule_id!r} on edge {edge_key!r}")
            seen_rule_ids.add(rule.rule_id)

    # Epistemic guard: orthography emendations strictly for origin == "attested"
    for form_id, em in snapshot.orthography_emendations.items():
        form = forms_by_id.get(form_id)
        if form is None:
            raise ValueError(f"OrthographyEmendation references unknown form_id {form_id!r}")
        if form.origin != "attested":
            raise ValueError(
                f"emend_form_orthography is restricted strictly to origin='attested' forms; "
                f"{form_id!r} has origin={form.origin!r}. Use revise_promoted_proto_form instead."
            )
        if em.form_id != form_id:
            raise ValueError(f"OrthographyEmendation key {form_id!r} != form_id {em.form_id!r}")

    # Epistemic guard: promoted proto revisions strictly for origin == "llm_reconstructed"
    # (or stitched internal clade nodes that were promoted from Stage-2 subsessions).
    for rev_key, pr in snapshot.promoted_proto_revisions.items():
        taxon = taxa_by_id.get(pr.taxon_id)
        if taxon is not None:
            if taxon.origin != "llm_reconstructed":
                raise ValueError(
                    f"revise_promoted_proto_form is restricted strictly to origin='llm_reconstructed' taxa; "
                    f"{pr.taxon_id!r} has origin={taxon.origin!r}."
                )
        else:
            stitched_node = nodes.get(pr.taxon_id)
            if stitched_node is None or stitched_node.is_leaf:
                raise ValueError(
                    f"PromotedProtoRevision references unknown taxon {pr.taxon_id!r}"
                )
        expected_key = f"{pr.taxon_id}:{pr.concept_id}"
        if rev_key != expected_key:
            raise ValueError(
                f"PromotedProtoRevision key {rev_key!r} must equal {expected_key!r}"
            )

    # Borrowings reference valid forms
    for form_id, b in snapshot.borrowings.items():
        if form_id not in forms_by_id:
            raise ValueError(f"BorrowingAnnotation references unknown form_id {form_id!r}")
        if b.form_id != form_id:
            raise ValueError(f"BorrowingAnnotation key {form_id!r} != form_id {b.form_id!r}")


class FamilyWorkspace:
    """Mutable versioned family reconstruction state machine (rev = 0, 1, 2, ...).

    Stores 100% of ledgers in Python at 0 prompt tokens while projecting a bounded
    Two-Tier ``WorkingBoard`` (<= 3,500 tokens) via ``WorkingBoardRenderer``.
    """

    def __init__(
        self,
        wordlist_input: WordlistInput,
        *,
        event_listener: EventListener | None = None,
        board_renderer: WorkingBoardRenderer | None = None,
        id_counters: WorkspaceIdCounters | Mapping[str, int] | None = None,
        snapshot_store: WorkspaceSnapshotStore | None = None,
        last_event_id: int = 0,
    ) -> None:
        self.wordlist_input = wordlist_input
        self.dataset_id: str = wordlist_input.dataset_id
        self.taxa_by_id: dict[str, TaxonSpec] = dict(wordlist_input.taxa_by_id)
        self.forms_by_id: dict[str, InputForm] = {
            form.form_id: form for form in wordlist_input.forms
        }
        forms_by_cell_lists: dict[tuple[str, str], list[InputForm]] = {}
        for form in wordlist_input.forms:
            forms_by_cell_lists.setdefault((form.taxon_id, form.concept_id), []).append(form)
        self._forms_by_cell: dict[tuple[str, str], tuple[InputForm, ...]] = {
            cell: tuple(cell_forms) for cell, cell_forms in forms_by_cell_lists.items()
        }
        self._canonical_ref_to_form_id: dict[str, str] = {}
        for (tid, cid), cell_forms in self._forms_by_cell.items():
            for idx, form in enumerate(cell_forms, start=1):
                self._canonical_ref_to_form_id[f"F_{tid}_{cid}_{idx:02d}"] = form.form_id
        self._event_listeners: list[EventListener] = (
            [event_listener] if event_listener is not None else []
        )
        self._event_counter: int = max(0, int(last_event_id))
        self._board_telemetry_provider: Callable[[], Mapping[str, int]] | None = None
        self.board_renderer = board_renderer or WorkingBoardRenderer()
        self.id_allocator = WorkspaceIdAllocator(id_counters)
        # Runtime node-scoped caches for M4 multi-pass synthesis, units-v3 rebinding & overlays
        self._node_hypotheses: dict[str, dict[str, Any]] = {}
        self._node_alignment_maps: dict[str, Any] = {}
        self._restored_units_v3_id_maps: dict[str, PersistedUnitsV3IdMap] = {}
        self._segmentation_overlays: dict[str, dict[str, tuple[str, ...]]] = {}
        self._alignment_overlays: dict[str, tuple[WorkspaceAlignmentOverlayRecord, ...]] = {}
        self._node_beam_candidates: dict[str, dict[str, list[tuple[tuple[str, ...], float]]]] = {}
        self._node_anomalies: dict[str, tuple[Any, ...]] = {}
        # Sticky edge-signature-keyed live branch forward-fit cache populated by branch verification
        self._live_branch_fit_cache: dict[str, tuple[str, float, int]] = {}
        # Lazy read-only promotion dossier / Stage-2 subsession checkpoint caches (0 prompt tokens)
        self._promoted_clade_dossiers: dict[str, Any] = {}
        self._subsession_checkpoint_cache: dict[str, Any] = {}

        if snapshot_store is not None:
            self._snapshots = snapshot_store
            self._sync_allocator_from_snapshot(self._snapshots.latest)
            self._sync_runtime_mirrors_from_snapshot(self._snapshots.latest)
            _validate_workspace_invariants(
                self._snapshots.latest,
                taxa_by_id=self.taxa_by_id,
                forms_by_id=self.forms_by_id,
            )
            return

        priors = wordlist_input.partial_priors
        initial_nodes, initial_edges = _build_initial_nodes_from_priors(
            wordlist_input, priors
        )

        initial_clusters: dict[str, CognateClusterState] = {}
        initial_borrowings: dict[str, BorrowingAnnotation] = {}
        if priors is not None:
            for concept_id, form_ids in sorted(priors.cognate_clusters.items()):
                if not form_ids:
                    continue
                missing = [fid for fid in form_ids if fid not in self.forms_by_id]
                if missing:
                    raise ValueError(
                        f"PartialStructuredPriors.cognate_clusters[{concept_id!r}] "
                        f"references unknown form_ids: {missing}"
                    )
                cg_id = self.id_allocator.next_cognate_cluster_id()
                initial_clusters[cg_id] = CognateClusterState(
                    cluster_id=cg_id,
                    concept_id=concept_id,
                    form_ids=tuple(form_ids),
                    origin="human_steered",
                    rationale="Seeded from PartialStructuredPriors.cognate_clusters.",
                    updated_at_rev=0,
                )
            for form_id in sorted(priors.known_loan_form_ids):
                form = self.forms_by_id.get(form_id)
                if form is None:
                    raise ValueError(
                        f"PartialStructuredPriors.known_loan_form_ids references unknown form_id {form_id!r}"
                    )
                b_id = self.id_allocator.next_borrowing_id()
                initial_borrowings[form_id] = BorrowingAnnotation(
                    borrowing_id=b_id,
                    form_id=form_id,
                    taxon_id=form.taxon_id,
                    concept_id=form.concept_id,
                    status="borrowed",
                    donor="?",
                    rationale="Seeded from PartialStructuredPriors.known_loan_form_ids.",
                    created_at_rev=0,
                    updated_at_rev=0,
                )

        if not initial_clusters:
            from cognate_reconstruction.cognacy.bootstrap import (
                DEFAULT_TAU_SEED,
                bootstrap_cognate_clusters,
            )

            initial_clusters = bootstrap_cognate_clusters(
                wordlist_input,
                id_allocator=self.id_allocator,
                excluded_form_ids=frozenset(initial_borrowings.keys()),
                tau_seed=DEFAULT_TAU_SEED,
            )

        rev0 = WorkspaceSnapshot(
            rev=0,
            trigger_tool="init_workspace",
            trigger_rationale=(
                "Initialized from WordlistInput with PartialStructuredPriors."
                if priors is not None
                else "Initialized rev=0 flat root polytomy from WordlistInput."
            ),
            nodes=initial_nodes,
            active_focus_node_ids=("Root",),
            branch_rules=initial_edges,
            cognate_clusters=initial_clusters,
            borrowings=initial_borrowings,
        )
        _validate_workspace_invariants(
            rev0, taxa_by_id=self.taxa_by_id, forms_by_id=self.forms_by_id
        )
        self._snapshots = WorkspaceSnapshotStore(rev0)

    def _sync_allocator_from_snapshot(self, snapshot: WorkspaceSnapshot) -> None:
        for rules in snapshot.branch_rules.values():
            for rule in rules:
                self.id_allocator.observe("branch_rule", rule.rule_id)
        for cg_id in snapshot.cognate_clusters:
            self.id_allocator.observe("cognate_cluster", cg_id)
        for b in snapshot.borrowings.values():
            self.id_allocator.observe("borrowing", b.borrowing_id)
        for s in snapshot.semantic_shifts:
            self.id_allocator.observe("semantic_shift", s.shift_id)
        for mp in snapshot.morpheme_patterns:
            self.id_allocator.observe("morpheme_pattern", mp.pattern_id)
        for em in snapshot.orthography_emendations.values():
            self.id_allocator.observe("orthography_emendation", em.emendation_id)
        for pr in snapshot.promoted_proto_revisions.values():
            self.id_allocator.observe("promoted_revision", pr.revision_id)
        for arch in snapshot.archived_clades:
            self.id_allocator.observe("archived_clade", arch.archive_id)
        if snapshot.active_segmentation_overlay_id:
            self.id_allocator.observe("seg_overlay", snapshot.active_segmentation_overlay_id)
        for seg_ov_id in snapshot.segmentation_overlays:
            self.id_allocator.observe("seg_overlay", seg_ov_id)
        if snapshot.active_alignment_overlay_id:
            self.id_allocator.observe("aln_overlay", snapshot.active_alignment_overlay_id)
        for aln_ov_id in snapshot.alignment_overlays:
            self.id_allocator.observe("aln_overlay", aln_ov_id)
        for proto in snapshot.node_proto_lexicons.values():
            if proto.hypothesis_id:
                self.id_allocator.observe("hypothesis", proto.hypothesis_id)

    def _sync_runtime_mirrors_from_snapshot(
        self,
        snapshot: WorkspaceSnapshot,
        *,
        previous_snapshot: WorkspaceSnapshot | None = None,
    ) -> None:
        """Keep in-memory runtime overlay/beam/anomaly mirrors aligned with ``snapshot``."""
        if (
            previous_snapshot is None
            or snapshot.segmentation_overlays != previous_snapshot.segmentation_overlays
        ):
            self._segmentation_overlays = {
                ov_id: {fid: tuple(segs) for fid, segs in entries.items()}
                for ov_id, entries in snapshot.segmentation_overlays.items()
            }
        if (
            previous_snapshot is None
            or snapshot.alignment_overlays != previous_snapshot.alignment_overlays
        ):
            self._alignment_overlays = {
                ov_id: tuple(records)
                for ov_id, records in snapshot.alignment_overlays.items()
            }
        if (
            previous_snapshot is None
            or snapshot.node_proto_lexicons != previous_snapshot.node_proto_lexicons
        ):
            prev_nids = (
                set(previous_snapshot.node_proto_lexicons.keys())
                if previous_snapshot is not None
                else set()
            )
            curr_nids = set(snapshot.node_proto_lexicons.keys())
            for removed_nid in prev_nids - curr_nids:
                self._node_beam_candidates.pop(removed_nid, None)
                self._node_anomalies.pop(removed_nid, None)
            for nid, proto in snapshot.node_proto_lexicons.items():
                if proto.beam_candidates_by_concept:
                    self._node_beam_candidates[nid] = {
                        cid: [(tuple(segs), float(prob)) for segs, prob in cands]
                        for cid, cands in proto.beam_candidates_by_concept.items()
                    }
                elif previous_snapshot is not None and (
                    nid not in previous_snapshot.node_proto_lexicons
                    or previous_snapshot.node_proto_lexicons[nid].beam_candidates_by_concept
                ):
                    self._node_beam_candidates.pop(nid, None)
                if proto.anomalies:
                    self._node_anomalies[nid] = tuple(proto.anomalies)
                elif previous_snapshot is not None and (
                    nid not in previous_snapshot.node_proto_lexicons
                    or previous_snapshot.node_proto_lexicons[nid].anomalies
                ):
                    self._node_anomalies.pop(nid, None)

    @property
    def last_event_id(self) -> int:
        """Monotonic counter of the most recently emitted ``WorkspaceEvent.event_id``."""
        return self._event_counter

    def advance_event_counter(self, min_event_id: int) -> None:
        """Advance ``_event_counter`` monotonically (e.g. from persisted JSONL / v4.0 checkpoint)."""
        if min_event_id > self._event_counter:
            self._event_counter = int(min_event_id)

    def add_event_listener(self, listener: EventListener) -> None:
        """Attach an optional WorkspaceEvent listener (e.g. WorkspaceEventBus)."""
        if listener not in self._event_listeners:
            self._event_listeners.append(listener)

    def set_board_telemetry_provider(
        self,
        provider: Callable[[], Mapping[str, int]] | None,
    ) -> None:
        """Register an optional callback supplying live context-meter telemetry for emitted boards."""
        self._board_telemetry_provider = provider

    def _live_board_for_event(self) -> WorkingBoard:
        if self._board_telemetry_provider is not None:
            try:
                tel = self._board_telemetry_provider()
                return self.render_working_board(
                    context_tokens_used=int(tel.get("context_tokens_used", 0)),
                    context_ceiling_tokens=int(tel.get("context_ceiling_tokens", 400_000)),
                    soft_compaction_watermark_tokens=int(
                        tel.get("soft_compaction_watermark_tokens", 330_000)
                    ),
                    hard_reserve_watermark_tokens=int(
                        tel.get("hard_reserve_watermark_tokens", 388_000)
                    ),
                    compaction_count=int(tel.get("compaction_count", 0)),
                )
            except Exception:
                pass
        return self.render_working_board()

    def emit_board_snapshot(
        self,
        *,
        summary: str | None = None,
        tool_name: str | None = None,
        board: WorkingBoard | None = None,
        payload_excerpt: Mapping[str, Any] | None = None,
    ) -> WorkspaceEvent:
        """Emit a typed ``board_snapshot`` event carrying the current bounded Two-Tier ``WorkingBoard``."""
        resolved_board = board if board is not None else self._live_board_for_event()
        return self.emit_event(
            "board_snapshot",
            tool_name=tool_name,
            summary=summary or f"WorkingBoard snapshot at rev={self.rev}",
            board=resolved_board,
            payload_excerpt=payload_excerpt,
        )

    def emit_event(
        self,
        kind: WorkspaceEvent.__annotations__["kind"] | Any,
        *,
        summary: str,
        tool_name: str | None = None,
        board: WorkingBoard | None = None,
        payload_excerpt: Mapping[str, Any] | None = None,
    ) -> WorkspaceEvent:
        self._event_counter += 1
        event = WorkspaceEvent(
            event_id=self._event_counter,
            timestamp_utc=_utc_now_iso(),
            rev=self.rev,
            kind=kind,
            tool_name=tool_name,
            summary=summary,
            board=board,
            payload_excerpt=dict(payload_excerpt or {}),
        )
        for listener in tuple(self._event_listeners):
            listener(event)
        return event

    @property
    def rev(self) -> int:
        return self._snapshots.latest_rev

    @property
    def current_snapshot(self) -> WorkspaceSnapshot:
        return self._snapshots.latest

    @property
    def snapshots(self) -> WorkspaceSnapshotStore:
        return self._snapshots

    @property
    def root_ambiguity_declared(self) -> bool:
        return self.current_snapshot.root_ambiguity_declared

    @property
    def declared_ambiguities(self) -> tuple[str, ...]:
        return self.current_snapshot.declared_ambiguities

    @property
    def final_summary_notes(self) -> str:
        return self.current_snapshot.final_summary_notes

    @property
    def leaf_ids(self) -> tuple[str, ...]:
        """Return sorted leaf taxon IDs in the current workspace snapshot."""
        return tuple(
            sorted(
                nid for nid, node in self.current_snapshot.nodes.items() if node.is_leaf
            )
        )

    def get_snapshot(self, rev: int) -> WorkspaceSnapshot:
        return self._snapshots.get(rev)

    def id_counters(self) -> WorkspaceIdCounters:
        return self.id_allocator.snapshot()

    def attach_promoted_clade_dossier(self, dossier: Any) -> None:
        """Attach an in-memory Stage-2 ``PromotedCladeDossier`` for lazy Stage-3 witness drill-down."""
        taxon_id = str(dossier.taxon_spec.taxon_id)
        self._promoted_clade_dossiers[taxon_id] = dossier

    def attach_promoted_clade_dossiers(self, dossiers: Sequence[Any]) -> None:
        """Attach multiple Stage-2 ``PromotedCladeDossier`` records for Stage-3 drill-down."""
        for dossier in dossiers:
            self.attach_promoted_clade_dossier(dossier)

    def get_promoted_clade_dossier(self, taxon_id: str) -> Any | None:
        """Return the attached in-memory ``PromotedCladeDossier`` for ``taxon_id`` if present."""
        return self._promoted_clade_dossiers.get(taxon_id)

    def resolve_form_ref(self, raw_ref: str) -> str:
        """Resolve an exact ``form_id``, canonical ``F_<taxon>_<concept>_<k:02d>``, or ``<taxon>:<concept>[#<k>]`` ref.

        Returns the underlying ``InputForm.form_id`` present in ``self.forms_by_id``.
        Raises ``ToolInputError`` with ``code='ambiguous-form-reference'`` when
        ``<taxon_id>:<concept_id>`` omits ``#<k>`` on a doublet cell, or
        ``code='unknown-form'`` when no matching form exists.
        """
        if raw_ref in self.forms_by_id:
            return raw_ref
        ref = raw_ref.strip()
        if ref in self.forms_by_id:
            return ref
        canonical_hit = self._canonical_ref_to_form_id.get(ref)
        if canonical_hit is not None:
            return canonical_hit

        from cognate_reconstruction.agent.error_codes import ToolInputError

        base_ref = ref
        explicit_k: int | None = None
        if "#" in ref:
            left, _, suffix = ref.rpartition("#")
            if suffix.isdigit():
                explicit_k = int(suffix)
                base_ref = left

        if ":" in base_ref:
            tid, _, cid = base_ref.partition(":")
            cell_forms = self._forms_by_cell.get((tid, cid))
            if cell_forms is None:
                for known_tid in self.taxa_by_id:
                    prefix = f"{known_tid}:"
                    if base_ref.startswith(prefix):
                        cand_cid = base_ref[len(prefix) :]
                        hit = self._forms_by_cell.get((known_tid, cand_cid))
                        if hit is not None:
                            tid, cid, cell_forms = known_tid, cand_cid, hit
                            break
            if cell_forms is not None:
                matching_form_ids = [f.form_id for f in cell_forms]
                if explicit_k is not None:
                    if 1 <= explicit_k <= len(cell_forms):
                        return cell_forms[explicit_k - 1].form_id
                    raise ToolInputError(
                        f"Form reference {raw_ref!r} index #{explicit_k} is out of range for "
                        f"cell ({tid}, {cid}) with {len(cell_forms)} form(s).",
                        code="unknown-form",
                        remediation=(
                            f"Specify one of {matching_form_ids} or "
                            f"{tid}:{cid}#1..#{len(matching_form_ids)}."
                        ),
                    )
                if len(cell_forms) == 1:
                    return cell_forms[0].form_id
                raise ToolInputError(
                    f"Ambiguous form reference {raw_ref!r}: cell ({tid}, {cid}) has "
                    f"{len(matching_form_ids)} forms ({matching_form_ids}).",
                    code="ambiguous-form-reference",
                    remediation=(
                        f"Specify one of {matching_form_ids} or "
                        f"{tid}:{cid}#1..#{len(matching_form_ids)}."
                    ),
                )

        raise ToolInputError(
            f"Unknown form_id {raw_ref!r}.",
            code="unknown-form",
            remediation=(
                "Supply a valid form_id from [FORMS_GRID] (e.g. 'F_<taxon_id>_<concept_id>_01', "
                "'<taxon_id>:<concept_id>', or '<taxon_id>:<concept_id>#<k>')."
            ),
        )

    def descendant_leaves(self, node_id: str) -> frozenset[str]:
        """Return the set of leaf taxon IDs descending from ``node_id`` in the current snapshot."""
        nodes = self.current_snapshot.nodes
        if node_id not in nodes:
            return frozenset()
        leaves: set[str] = set()
        stack = [node_id]
        while stack:
            current = stack.pop()
            node = nodes.get(current)
            if node is None:
                continue
            if node.is_leaf:
                leaves.add(current)
            else:
                stack.extend(node.children)
        return frozenset(leaves)

    def check_archived_clade_duplicate(
        self,
        children: Sequence[str],
        *,
        reopen_archived_id: str | None = None,
    ) -> ArchivedCladeRecord | None:
        """Zero-token Python duplicate guard checking children & descendant leaf sets against all archived clades.

        Checks 100% of ``FamilyWorkspace.archived_clades`` (even entries scrolled off
        Tier B's 10-tombstone cap or outside ``active_focus_node_ids``). Returns the
        most recent blocking ``ArchivedCladeRecord`` if ``frozenset(children)`` or the
        resolved descendant leaf set matches a previously dissolved clade and
        ``reopen_archived_id`` does not explicitly match that archive ID.
        """
        nodes = self.current_snapshot.nodes
        target_children = frozenset(children)
        target_leaves_set: set[str] = set()
        for child_id in children:
            if child_id in nodes:
                target_leaves_set.update(self.descendant_leaves(child_id))
            else:
                target_leaves_set.add(child_id)
        target_leaves = frozenset(target_leaves_set)

        matches: list[ArchivedCladeRecord] = []
        for rec in self.current_snapshot.archived_clades:
            rec_children = frozenset(rec.member_children)
            if rec.member_leaf_ids:
                rec_leaves = frozenset(rec.member_leaf_ids)
            else:
                resolved: set[str] = set()
                for member in rec.member_children:
                    if member in nodes:
                        resolved.update(self.descendant_leaves(member))
                    else:
                        resolved.add(member)
                rec_leaves = frozenset(resolved)
            if rec_children == target_children or (
                len(target_leaves) >= 2 and rec_leaves == target_leaves
            ):
                matches.append(rec)

        if not matches:
            return None
        latest_match = matches[-1]
        if reopen_archived_id == latest_match.archive_id:
            return None
        return latest_match

    def commit_mutation(
        self,
        tool_name: str,
        rationale: str,
        delta_fn: DeltaFn,
        *,
        auto_focus_node_ids: Sequence[str] | None = None,
        summary: str | None = None,
        diagnostics: Sequence[str] = (),
        emit_board_in_event: bool = True,
    ) -> MutationCommitResult:
        """Atomically validate, apply, snapshot, and emit a compact delta for one mutation.

        On any validation error inside ``delta_fn`` or invariant checking, ``self.rev``,
        ``self.current_snapshot``, and ``self.id_allocator`` remain 100% untouched.
        """
        clean_tool = (tool_name or "").strip()
        if not clean_tool:
            raise ValueError("tool_name must be non-empty")
        clean_rationale = (rationale or "").strip()
        if not clean_rationale:
            raise ValueError("Mutating workspace commits require a non-empty rationale")

        prev_snapshot = self.current_snapshot
        staged_allocator = self.id_allocator.copy()
        next_rev = prev_snapshot.rev + 1

        raw_next = delta_fn(prev_snapshot, staged_allocator)
        if isinstance(raw_next, WorkspaceSnapshot):
            updates: dict[str, Any] = {
                "rev": next_rev,
                "trigger_tool": clean_tool,
                "trigger_rationale": clean_rationale,
            }
            if auto_focus_node_ids is not None:
                updates["active_focus_node_ids"] = tuple(auto_focus_node_ids)
            candidate = raw_next.model_copy(update=updates)
        elif isinstance(raw_next, Mapping):
            updates = dict(raw_next)
            updates["rev"] = next_rev
            updates["trigger_tool"] = clean_tool
            updates["trigger_rationale"] = clean_rationale
            if auto_focus_node_ids is not None:
                updates["active_focus_node_ids"] = tuple(auto_focus_node_ids)
            # Re-validate via model constructor so strict WorkbenchModel validators run,
            # then preserve exact copy-on-write references for unchanged fields.
            merged = {
                field_name: updates.get(field_name, getattr(prev_snapshot, field_name))
                for field_name in WorkspaceSnapshot.model_fields
            }
            candidate = WorkspaceSnapshot(**merged)
            cow_shared = {
                field_name: getattr(prev_snapshot, field_name)
                for field_name in WorkspaceSnapshot.model_fields
                if field_name not in updates
                and getattr(candidate, field_name) == getattr(prev_snapshot, field_name)
            }
            if cow_shared:
                candidate = candidate.model_copy(update=cow_shared)
        else:
            raise TypeError(
                "delta_fn must return a WorkspaceSnapshot or mapping of updated fields"
            )

        # Ensure strict copy-on-write safety: no newly committed dict shares a mutable dict object
        # if the caller passed a modified copy, while unchanged fields keep their references.
        _validate_workspace_invariants(
            candidate, taxa_by_id=self.taxa_by_id, forms_by_id=self.forms_by_id
        )

        delta_entry = self._snapshots.record(candidate)
        self.id_allocator.restore(staged_allocator.snapshot())
        self._sync_runtime_mirrors_from_snapshot(
            candidate, previous_snapshot=prev_snapshot
        )

        added_nodes = tuple(sorted(set(candidate.nodes) - set(prev_snapshot.nodes)))
        removed_nodes = tuple(sorted(set(prev_snapshot.nodes) - set(candidate.nodes)))
        topology_changed = (
            {
                nid: (node.parent_id, node.children, node.is_leaf)
                for nid, node in candidate.nodes.items()
            }
            != {
                nid: (node.parent_id, node.children, node.is_leaf)
                for nid, node in prev_snapshot.nodes.items()
            }
        )
        updated_edges = tuple(
            sorted(
                edge
                for edge in (set(candidate.branch_rules) | set(prev_snapshot.branch_rules))
                if candidate.branch_rules.get(edge) != prev_snapshot.branch_rules.get(edge)
            )
        )
        changed_fields = tuple(
            f
            for f in delta_entry.changed_fields
            if f not in {"rev", "trigger_tool", "trigger_rationale"}
        )
        commit_summary = summary or (
            f"{clean_tool} committed rev={next_rev} "
            f"(changed: {', '.join(changed_fields) if changed_fields else 'none'})"
        )
        board_delta = BoardDelta(
            from_rev=prev_snapshot.rev,
            to_rev=next_rev,
            trigger_tool=clean_tool,
            changed_fields=changed_fields,
            added_node_ids=added_nodes,
            removed_node_ids=removed_nodes,
            updated_edges=updated_edges,
            active_focus_node_ids=candidate.active_focus_node_ids,
            topology_changed=topology_changed,
            topology_ascii=(
                render_topology_ascii(candidate.nodes, self.taxa_by_id)
                if topology_changed
                else None
            ),
            summary=commit_summary,
        )

        if self._event_listeners:
            event_board = self._live_board_for_event() if emit_board_in_event else None
            self.emit_event(
                "workspace_mutated",
                tool_name=clean_tool,
                summary=commit_summary,
                board=event_board,
                payload_excerpt={
                    **board_delta.model_dump(mode="json"),
                    "rationale": clean_rationale,
                },
            )

        return MutationCommitResult(
            rev=next_rev,
            status="committed",
            summary=commit_summary,
            board_delta=board_delta,
            diagnostics=tuple(diagnostics),
        )

    def set_board_focus(
        self,
        rationale: str,
        node_ids: Sequence[str],
    ) -> MutationCommitResult:
        """Update Tier-B ``active_focus_node_ids`` atomically."""
        unique_ids = tuple(dict.fromkeys(node_ids))
        if not (1 <= len(unique_ids) <= 4):
            raise ValueError("active_focus_node_ids must contain 1..4 unique node IDs")
        unknown = [nid for nid in unique_ids if nid not in self.current_snapshot.nodes]
        if unknown:
            raise ValueError(f"Unknown node_ids for set_board_focus: {unknown}")

        return self.commit_mutation(
            "set_board_focus",
            rationale,
            lambda snap, _alloc: {"active_focus_node_ids": unique_ids},
            summary=f"Shifted WorkingBoard focus to {', '.join(unique_ids)}",
        )

    def _snapshot_for_rev(self, rev: int) -> WorkspaceSnapshot:
        """Resolve historical snapshot ``rev`` if present, else safely fall back to current snapshot."""
        try:
            return self._snapshots.get(int(rev))
        except KeyError:
            return self.current_snapshot

    def _edge_fit_signature(self, snap: WorkspaceSnapshot, edge_key: str) -> str:
        """Compute deterministic content signature for branch ``edge_key`` on ``snap``.

        Ignores ``NodeProtoLexiconState.status`` and object identity so unrelated mutations
        (e.g. ``mark_borrowing`` on another branch or ``finalize_reconstruction`` setting
        ``status='finalized'``) keep cached ``forward_fit_pct`` values sticky, while any
        change to parent proto forms, branch rules, child forms/overlays, or child-scoped
        borrowings/clusters/shifts immediately invalidates the cached rate.
        """
        if "->" not in edge_key:
            return hashlib.blake2b(edge_key.encode("utf-8"), digest_size=16).hexdigest()
        parent_id, _, child_id = edge_key.partition("->")

        parent_lex = snap.node_proto_lexicons.get(parent_id)
        if parent_lex is not None:
            parent_sig: Any = {
                "forms": [
                    [cid, list(segs)]
                    for cid, segs in sorted(parent_lex.proto_forms_by_concept.items())
                ],
                "leveling_masks": sorted(
                    [
                        str(a.form_id or ""),
                        str(a.concept_id or ""),
                    ]
                    for a in parent_lex.anomalies
                    if getattr(a, "exclude_from_sound_law_fit", False)
                ),
            }
        else:
            parent_sig = None

        rules_sig = [
            [r.rule_id, r.operation, r.dsl, r.tier, r.status]
            for r in snap.branch_rules.get(edge_key, ())
        ]

        # Collect descendant nodes & leaves under child_id strictly from ``snap.nodes``.
        child_scope_nodes: set[str] = set()
        child_desc_leaves: set[str] = set()
        if child_id in snap.nodes:
            stack = [child_id]
            while stack:
                cur = stack.pop()
                if cur in child_scope_nodes:
                    continue
                node_obj = snap.nodes.get(cur)
                if node_obj is None:
                    continue
                child_scope_nodes.add(cur)
                if node_obj.is_leaf:
                    child_desc_leaves.add(cur)
                else:
                    stack.extend(node_obj.children)
        else:
            child_scope_nodes.add(child_id)
            child_desc_leaves.add(child_id)

        def _form_taxon(fid: str) -> str | None:
            f_obj = self.forms_by_id.get(fid)
            if f_obj is not None:
                return f_obj.taxon_id
            return fid.split(":", 1)[0] if ":" in fid else None

        child_node = snap.nodes.get(child_id)
        if child_node is not None and not child_node.is_leaf:
            child_lex = snap.node_proto_lexicons.get(child_id)
            if child_lex is not None:
                child_sig: Any = {
                    "kind": "internal",
                    "forms": [
                        [cid, list(segs)]
                        for cid, segs in sorted(child_lex.proto_forms_by_concept.items())
                    ],
                    "leveling_masks": sorted(
                        [
                            str(a.form_id or ""),
                            str(a.concept_id or ""),
                        ]
                        for a in child_lex.anomalies
                        if getattr(a, "exclude_from_sound_law_fit", False)
                    ),
                }
            else:
                child_sig = {"kind": "internal", "forms": None}
        else:
            active_seg_ov_id = snap.active_segmentation_overlay_id
            seg_ov_entries: Mapping[str, tuple[str, ...]] = {}
            if active_seg_ov_id is not None:
                if active_seg_ov_id in snap.segmentation_overlays:
                    seg_ov_entries = snap.segmentation_overlays[active_seg_ov_id]
                elif active_seg_ov_id in self._segmentation_overlays:
                    seg_ov_entries = self._segmentation_overlays[active_seg_ov_id]
            child_sig = {
                "kind": "leaf",
                "emendations": [
                    [fid, list(em.emended_segments)]
                    for fid, em in sorted(snap.orthography_emendations.items())
                    if em.taxon_id == child_id
                ],
                "morpheme_patterns": [
                    [
                        mp.pattern_id,
                        mp.pattern_kind,
                        list(mp.affix_segments),
                        mp.boundary_marker,
                        mp.pos_filter,
                        mp.min_stem_length,
                        list(mp.exclude_form_ids),
                        mp.irregular_exception,
                        list(mp.exception_form_ids),
                        list(mp.affected_form_ids),
                        mp.segmentation_overlay_id,
                    ]
                    for mp in snap.morpheme_patterns
                    if mp.language_id == child_id
                ],
                "promoted_revisions": [
                    [key, list(pr.revised_segments)]
                    for key, pr in sorted(snap.promoted_proto_revisions.items())
                    if pr.taxon_id == child_id
                ],
                "seg_overlay": [
                    [fid, list(segs)]
                    for fid, segs in sorted(seg_ov_entries.items())
                    if _form_taxon(fid) == child_id
                ],
            }

        scoped_borrowings = [
            [
                fid,
                b.status,
                b.donor,
                b.recipient_node_id,
                b.after_rule,
                b.before_rule,
            ]
            for fid, b in sorted(snap.borrowings.items())
            if b.taxon_id in child_desc_leaves
            or (b.recipient_node_id is not None and b.recipient_node_id in child_scope_nodes)
        ]
        scoped_clusters = [
            [cg.cluster_id, cg.concept_id, list(cg.form_ids)]
            for _, cg in sorted(snap.cognate_clusters.items())
            if any(_form_taxon(fid) in child_desc_leaves for fid in cg.form_ids)
        ]
        scoped_shifts = [
            [
                s.shift_id,
                s.source_concept_id,
                s.target_concept_id,
                list(s.linked_form_ids),
                s.preferred_root_concept_id,
            ]
            for s in snap.semantic_shifts
            if any(_form_taxon(fid) in child_desc_leaves for fid in s.linked_form_ids)
        ]

        payload = {
            "edge": edge_key,
            "parent": parent_sig,
            "rules": rules_sig,
            "child": child_sig,
            "borrowings": scoped_borrowings,
            "clusters": scoped_clusters,
            "shifts": scoped_shifts,
        }
        encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode(
            "utf-8"
        )
        return hashlib.blake2b(encoded, digest_size=16).hexdigest()

    def record_live_branch_fit(self, rev: int, edge_key: str, rate: float) -> None:
        """Cache a sticky edge-signature-keyed live branch forward exact-match rate."""
        clean_rev = int(rev)
        clamped = max(0.0, min(1.0, float(rate)))
        snap = self._snapshot_for_rev(clean_rev)
        sig = self._edge_fit_signature(snap, edge_key)
        self._live_branch_fit_cache[edge_key] = (sig, clamped, clean_rev)

    def _live_forward_fit_by_node(self, rev: int) -> dict[str, float]:
        """Compute mean cached branch forward-fit rate per parent node for ``rev``."""
        snap = self._snapshot_for_rev(int(rev))
        rates_by_parent: dict[str, list[float]] = {}
        for edge_key, (cached_sig, rate, recorded_rev) in self._live_branch_fit_cache.items():
            if "->" not in edge_key:
                continue
            parent_id, _, child_id = edge_key.partition("->")
            parent_node = snap.nodes.get(parent_id)
            if parent_node is None or child_id not in parent_node.children:
                continue
            if recorded_rev == rev or self._edge_fit_signature(snap, edge_key) == cached_sig:
                rates_by_parent.setdefault(parent_id, []).append(rate)
        return {
            parent_id: round(sum(vals) / len(vals), 6)
            for parent_id, vals in rates_by_parent.items()
            if vals
        }

    def render_working_board(
        self,
        *,
        context_tokens_used: int = 0,
        context_ceiling_tokens: int = 400_000,
        soft_compaction_watermark_tokens: int = 330_000,
        hard_reserve_watermark_tokens: int = 388_000,
        compaction_count: int = 0,
    ) -> WorkingBoard:
        """Project a fresh deterministic Two-Tier WorkingBoard (<= 3,500 tokens)."""
        live_fit = self._live_forward_fit_by_node(self.rev)
        return self.board_renderer.render(
            self.current_snapshot,
            dataset_id=self.dataset_id,
            taxa_by_id=self.taxa_by_id,
            total_concepts=len(self.wordlist_input.concept_ids),
            forms_by_id=self.forms_by_id,
            live_forward_fit_by_node=live_fit or None,
            context_tokens_used=context_tokens_used,
            context_ceiling_tokens=context_ceiling_tokens,
            soft_compaction_watermark_tokens=soft_compaction_watermark_tokens,
            hard_reserve_watermark_tokens=hard_reserve_watermark_tokens,
            compaction_count=compaction_count,
        )

    def query_ledger(
        self,
        kind: LedgerKind,
        *,
        scope: str | None = None,
        unresolved_only: bool = False,
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Pure read-only paginated inspection of all 9 FamilyWorkspace ledgers."""
        snap = self.current_snapshot
        items: list[dict[str, Any]] = []
        resolved_scope_fid: str | None = None
        if scope is not None:
            try:
                resolved_scope_fid = self.resolve_form_ref(scope)
            except Exception:
                resolved_scope_fid = None

        def _taxon_for_form(fid: str) -> str | None:
            if fid in self.forms_by_id:
                return self.forms_by_id[fid].taxon_id
            return fid.split(":", 1)[0] if ":" in fid else None

        if kind == "branch_rules":
            for edge_key, rules in sorted(snap.branch_rules.items()):
                parent_id, _, child_id = edge_key.partition("->")
                if scope and scope not in (edge_key, parent_id, child_id):
                    continue
                for idx, rule in enumerate(rules):
                    if unresolved_only and rule.status != "needs_reorientation":
                        continue
                    items.append(
                        {
                            "edge": edge_key,
                            "parent_id": parent_id,
                            "child_id": child_id,
                            "order_index": idx,
                            **rule.model_dump(mode="json"),
                        }
                    )
        elif kind == "borrowings":
            scope_is_internal = (
                scope is not None
                and scope in snap.nodes
                and not snap.nodes[scope].is_leaf
            )
            scope_desc_leaves = (
                self.descendant_leaves(scope)
                if scope_is_internal and scope is not None
                else frozenset()
            )
            for b in sorted(snap.borrowings.values(), key=lambda x: x.borrowing_id):
                if scope:
                    matches_direct = (
                        scope
                        in (
                            b.taxon_id,
                            b.donor,
                            b.concept_id,
                            b.form_id,
                            b.recipient_node_id,
                        )
                        or resolved_scope_fid == b.form_id
                    )
                    matches_clade = scope_is_internal and (
                        b.recipient_node_id == scope
                        or b.taxon_id in scope_desc_leaves
                        or b.donor == scope
                    )
                    if not (matches_direct or matches_clade):
                        continue
                if unresolved_only and not (b.status == "borrowed" and b.donor == "?"):
                    continue
                items.append(b.model_dump(mode="json"))
        elif kind == "semantic_shifts":
            for s in snap.semantic_shifts:
                touched_taxa = {
                    tid for fid in s.linked_form_ids if (tid := _taxon_for_form(fid)) is not None
                }
                if scope and scope not in (
                    s.source_concept_id,
                    s.target_concept_id,
                    *touched_taxa,
                ):
                    continue
                if unresolved_only and s.preferred_root_concept_id is not None:
                    continue
                items.append(s.model_dump(mode="json"))
        elif kind == "morpheme_patterns":
            for mp in snap.morpheme_patterns:
                if scope and scope != mp.language_id:
                    continue
                items.append(mp.model_dump(mode="json"))
        elif kind == "orthography_emendations":
            for em in sorted(
                snap.orthography_emendations.values(), key=lambda x: x.emendation_id
            ):
                if (
                    scope
                    and scope not in (em.taxon_id, em.concept_id, em.form_id)
                    and resolved_scope_fid != em.form_id
                ):
                    continue
                items.append(em.model_dump(mode="json"))
        elif kind == "promoted_proto_revisions":
            for pr in sorted(
                snap.promoted_proto_revisions.values(), key=lambda x: x.revision_id
            ):
                if scope and scope not in (pr.taxon_id, pr.concept_id):
                    continue
                items.append(pr.model_dump(mode="json"))
        elif kind == "archived_clades":
            for rec in snap.archived_clades:
                if scope and scope not in (
                    rec.dissolved_node_id,
                    *rec.member_children,
                    *rec.member_leaf_ids,
                ):
                    continue
                items.append(rec.model_dump(mode="json"))
        elif kind == "cognate_clusters":
            for cg in sorted(snap.cognate_clusters.values(), key=lambda x: x.cluster_id):
                touched_taxa = {
                    tid for fid in cg.form_ids if (tid := _taxon_for_form(fid)) is not None
                }
                if scope and scope not in (cg.concept_id, cg.cluster_id, *touched_taxa):
                    continue
                if unresolved_only and len(cg.form_ids) > 1:
                    continue
                items.append(cg.model_dump(mode="json"))
        elif kind == "reverted_history_notes":
            for idx, note in enumerate(snap.reverted_history_notes):
                if scope and scope not in note:
                    continue
                items.append({"index": idx, "note": note})
        else:
            raise ValueError(f"Unsupported workspace ledger kind: {kind!r}")

        total_count = len(items)
        page = items[offset : offset + limit]
        next_offset = offset + len(page) if offset + len(page) < total_count else None
        return {
            "rev": snap.rev,
            "kind": kind,
            "scope": scope,
            "unresolved_only": unresolved_only,
            "total_count": total_count,
            "offset": offset,
            "limit": limit,
            "next_offset": next_offset,
            "items": page,
        }

    def export_checkpoint_state(
        self,
    ) -> tuple[WorkspaceSnapshot, tuple[WorkspaceDeltaEntry, ...], WorkspaceIdCounters]:
        """Export copy-on-write persistence tuple for ``FamilyCheckpoint`` v4.0."""
        latest, deltas = self._snapshots.export_checkpoint_pair()
        return latest, deltas, self.id_counters()

    def export_runtime_state(
        self,
    ) -> tuple[dict[str, PersistedNodeHypothesis], dict[str, PersistedUnitsV3IdMap]]:
        """Export stored ``h*`` node hypotheses and canonical ``units-v3`` ID maps for v4.0 resume."""
        from cognate_reconstruction.alignment.correspondence_sets import (
            _collect_all_unit_occurrences,
            _compute_canonical_id_maps,
        )

        persisted_hyps: dict[str, PersistedNodeHypothesis] = {}
        for h_id, rec in sorted(self._node_hypotheses.items()):
            raw_claims = rec.get("claims_by_pattern", {})
            dumped_claims: dict[str, dict[str, Any]] = {}
            for pid, claim in sorted(raw_claims.items()):
                if hasattr(claim, "model_dump"):
                    dumped_claims[str(pid)] = claim.model_dump(mode="json")
                elif isinstance(claim, Mapping):
                    dumped_claims[str(pid)] = dict(claim)
            raw_reflexes = rec.get("claim_reflexes_by_pattern", {})
            dumped_reflexes = {
                str(pid): tuple(ref)
                for pid, ref in sorted(raw_reflexes.items())
            }
            raw_overrides = rec.get("concept_overrides", {})
            dumped_overrides = {
                str(cid): tuple(segs)
                for cid, segs in sorted(raw_overrides.items())
            }
            raw_protos = rec.get("proto_forms_by_concept", {})
            dumped_protos = {
                str(cid): tuple(segs)
                for cid, segs in sorted(raw_protos.items())
            }
            raw_displayed = rec.get("displayed_proto_forms_by_concept", {})
            dumped_displayed = {
                str(cid): tuple(segs)
                for cid, segs in sorted(raw_displayed.items())
            }
            raw_source_clusters = rec.get("source_cluster_by_concept", {})
            dumped_source_clusters = {
                str(cid): str(cg_id)
                for cid, cg_id in sorted(raw_source_clusters.items())
            }
            raw_beam = rec.get("beam_by_concept", {})
            dumped_beam = {
                str(cid): tuple((tuple(segs), float(prob)) for segs, prob in cands)
                for cid, cands in sorted(raw_beam.items())
            }
            persisted_hyps[h_id] = PersistedNodeHypothesis(
                hypothesis_id=h_id,
                node_id=str(rec["node_id"]),
                child_ids=tuple(rec.get("child_ids", ())),
                evidence_revision=rec.get("evidence_revision"),
                claims_by_pattern=dumped_claims,
                claim_reflexes_by_pattern=dumped_reflexes,
                concept_overrides=dumped_overrides,
                residue_policy=rec.get("residue_policy", "retain_from_witness"),
                residue_witness_child_id=rec.get("residue_witness_child_id"),
                proto_forms_by_concept=dumped_protos,
                displayed_proto_forms_by_concept=dumped_displayed,
                source_cluster_by_concept=dumped_source_clusters,
                beam_by_concept=dumped_beam,
                unaccounted_column_rate=float(rec.get("unaccounted_column_rate", 0.0)),
                tie_break_policy=str(rec.get("tie_break_policy", "segment-lexicographic")),
                aligner_kind=rec.get("aligner_kind", "feature_msa"),
            )

        persisted_maps: dict[str, PersistedUnitsV3IdMap] = dict(
            self._restored_units_v3_id_maps
        )
        for cache_key, aln_map in sorted(self._node_alignment_maps.items()):
            node_id, _, aligner_kind = cache_key.partition(":")
            cols = tuple(aln_map.variety_ids)
            map_key = (cols, "")
            local_map = aln_map._canonical_unit_set_ids.get(map_key)
            pat_map = aln_map._canonical_pattern_ids.get(map_key)
            if local_map is None or pat_map is None:
                occ = _collect_all_unit_occurrences(aln_map, cols)
                local_map, pat_map = _compute_canonical_id_maps(aln_map, cols, occ, "")
            persisted_maps[cache_key] = PersistedUnitsV3IdMap(
                cache_key=cache_key,
                node_id=node_id,
                aligner_kind=(
                    "syllable_tier" if aligner_kind == "syllable_tier" else "feature_msa"
                ),
                variety_ids=cols,
                evidence_revision=aln_map.evidence_revision,
                concept_revisions=dict(aln_map.concept_revisions),
                local_id_entries=tuple(
                    PersistedUnitsV3LocalIdEntry(
                        reflexes=tuple(ref),
                        scope_id=scope_id,
                        set_id=uid,
                    )
                    for (ref, scope_id), uid in sorted(
                        local_map.items(),
                        key=lambda kv: (
                            kv[1],
                            tuple("" if x is None else x for x in kv[0][0]),
                            kv[0][1] or "",
                        ),
                    )
                ),
                pattern_id_entries=tuple(
                    PersistedUnitsV3PatternIdEntry(
                        reflexes=tuple(ref),
                        category=cat,
                        pattern_id=pid,
                    )
                    for (ref, cat), pid in sorted(
                        pat_map.items(),
                        key=lambda kv: (
                            kv[1],
                            tuple("" if x is None else x for x in kv[0][0]),
                            kv[0][1],
                        ),
                    )
                ),
            )
        return persisted_hyps, persisted_maps

    def restore_runtime_state(
        self,
        *,
        stored_node_hypotheses: Mapping[str, PersistedNodeHypothesis | Mapping[str, Any]] | None = None,
        units_v3_id_maps: Mapping[str, PersistedUnitsV3IdMap | Mapping[str, Any]] | None = None,
    ) -> None:
        """Restore persisted ``h*`` node hypotheses and ``units-v3`` canonical ID maps."""
        if stored_node_hypotheses:
            for h_id, raw in stored_node_hypotheses.items():
                model = (
                    raw
                    if isinstance(raw, PersistedNodeHypothesis)
                    else PersistedNodeHypothesis.model_validate(raw)
                )
                self.id_allocator.observe("hypothesis", model.hypothesis_id)
                self._node_hypotheses[model.hypothesis_id] = {
                    "hypothesis_id": model.hypothesis_id,
                    "node_id": model.node_id,
                    "child_ids": tuple(model.child_ids),
                    "evidence_revision": model.evidence_revision,
                    "claims_by_pattern": {
                        pid: dict(spec)
                        for pid, spec in model.claims_by_pattern.items()
                    },
                    "claim_reflexes_by_pattern": {
                        pid: tuple(ref)
                        for pid, ref in model.claim_reflexes_by_pattern.items()
                    },
                    "concept_overrides": {
                        cid: tuple(segs)
                        for cid, segs in model.concept_overrides.items()
                    },
                    "residue_policy": model.residue_policy,
                    "residue_witness_child_id": model.residue_witness_child_id,
                    "proto_forms_by_concept": {
                        cid: tuple(segs)
                        for cid, segs in model.proto_forms_by_concept.items()
                    },
                    "displayed_proto_forms_by_concept": {
                        cid: tuple(segs)
                        for cid, segs in model.displayed_proto_forms_by_concept.items()
                    },
                    "source_cluster_by_concept": {
                        cid: cg_id
                        for cid, cg_id in model.source_cluster_by_concept.items()
                    },
                    "beam_by_concept": {
                        cid: [(tuple(segs), float(prob)) for segs, prob in cands]
                        for cid, cands in model.beam_by_concept.items()
                    },
                    "unaccounted_column_rate": float(model.unaccounted_column_rate),
                    "tie_break_policy": model.tie_break_policy,
                    "aligner_kind": model.aligner_kind,
                }
        if units_v3_id_maps:
            for cache_key, raw_map in units_v3_id_maps.items():
                model_map = (
                    raw_map
                    if isinstance(raw_map, PersistedUnitsV3IdMap)
                    else PersistedUnitsV3IdMap.model_validate(raw_map)
                )
                self._restored_units_v3_id_maps[cache_key] = model_map

    @classmethod
    def from_checkpoint_state(
        cls,
        wordlist_input: WordlistInput,
        *,
        latest_snapshot: WorkspaceSnapshot,
        delta_journal: Sequence[WorkspaceDeltaEntry],
        id_counters: WorkspaceIdCounters,
        event_listener: EventListener | None = None,
        board_renderer: WorkingBoardRenderer | None = None,
        stored_node_hypotheses: Mapping[str, PersistedNodeHypothesis | Mapping[str, Any]] | None = None,
        units_v3_id_maps: Mapping[str, PersistedUnitsV3IdMap | Mapping[str, Any]] | None = None,
        last_event_id: int = 0,
    ) -> FamilyWorkspace:
        """Rehydrate ``FamilyWorkspace`` (all revisions 0..R + monotonic counters + M4 runtime state) from checkpoint."""
        store = WorkspaceSnapshotStore.from_checkpoint(latest_snapshot, delta_journal)
        ws = cls(
            wordlist_input,
            event_listener=event_listener,
            board_renderer=board_renderer,
            id_counters=id_counters,
            snapshot_store=store,
            last_event_id=last_event_id,
        )
        ws.restore_runtime_state(
            stored_node_hypotheses=stored_node_hypotheses,
            units_v3_id_maps=units_v3_id_maps,
        )
        return ws


__all__ = [
    "DeltaFn",
    "EventListener",
    "FamilyWorkspace",
]
