"""Bottom-up state manager for normalized native n-ary Newick trees."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

from cognate_reconstruction.schemas.ingestion import IngestedDataset
from cognate_reconstruction.schemas.lexicon import LexicalForm
from cognate_reconstruction.schemas.rules import (
    AnomalyReport,
    ParsedSoundRule,
    ReconstructionRule,
)
from cognate_reconstruction.schemas.traversal import (
    EvidenceKind,
    EvidenceRelation,
    NodeEvidence,
    NodeReconstructionContext,
    ReconstructionStep,
    TraversalSnapshot,
    build_topology_tree,
)
from cognate_reconstruction.tree import (
    TreeNode,
    assign_node_ids,
    parse_newick,
    postorder_groups,
)
from cognate_reconstruction.traversal.beam import beam_to_lexicon, make_leaf_beam
from cognate_reconstruction.traversal.protocol import NodeReconstructor
from cognate_reconstruction.traversal.reconstructor import RuleBasedReconstructor


class PlannedStop(RuntimeError):
    """The traversal reached the node it was asked to stop after.

    Raised, not returned, so the caller's ordinary interruption path keeps the
    completed steps and the usage record exactly as for any other stop, while
    `failure_kind` tells a reader that no node failed and no cap was hit."""

    failure_kind = "planned_stop"


def fallback_tainted_by_node(
    steps: Sequence[ReconstructionStep],
) -> dict[str, tuple[str, ...]]:
    """Derive transitive fallback provenance from postorder traversal steps.

    Returns a mapping from every tainted ``parent_node_id`` (a node that either
    failed directly via ``failure_fallback`` or has a fallback-tainted child) to
    the sorted tuple of direct-fallback node IDs in its subtree.
    """
    tainted: dict[str, tuple[str, ...]] = {}
    for step in steps:
        sources: set[str] = set()
        if step.diagnostics.failure_fallback:
            sources.add(step.parent_node_id)
        for child_id in step.child_node_ids:
            if child_id in tainted:
                sources.update(tainted[child_id])
        if sources:
            tainted[step.parent_node_id] = tuple(sorted(sources))
    return tainted


class TreeTraverser:
    def __init__(
        self,
        *,
        beam_width: int = 5,
        reconstructor: NodeReconstructor | None = None,
    ) -> None:
        self.beam_width = beam_width
        self.reconstructor = reconstructor or RuleBasedReconstructor(beam_width=beam_width)
        self.last_fallback_tainted_nodes: frozenset[str] = frozenset()
        self.last_fallback_tainted_sources: dict[str, tuple[str, ...]] = {}

    def traverse(
        self,
        dataset: IngestedDataset,
        *,
        rules_by_node: Mapping[
            str, Sequence[ReconstructionRule | ParsedSoundRule]
        ] | None = None,
        anomalies_by_node: Mapping[str, Sequence[AnomalyReport]] | None = None,
        anchors_by_node: Mapping[str, Sequence[LexicalForm]] | None = None,
        resume_steps: Mapping[str, ReconstructionStep] | None = None,
        on_step_complete: Callable[[ReconstructionStep], None] | None = None,
        on_step_recorded: Callable[[ReconstructionStep], None] | None = None,
        stop_after_node: str | None = None,
    ) -> TraversalSnapshot:
        root = parse_newick(dataset.tree.newick)
        node_ids = assign_node_ids(root)
        topology_tree = build_topology_tree(root, node_ids)
        lexicons = {lexicon.variety_id: lexicon for lexicon in dataset.lexicons}
        beams = {}
        observed_evidence: dict[str, tuple[LanguageLexicon, tuple[str, ...]]] = {}
        for leaf in root.get_leaves():
            if leaf.label is None or leaf.label not in lexicons:
                raise ValueError(f"no lexicon for tree leaf {leaf.label!r}")
            beams[id(leaf)] = make_leaf_beam(
                lexicons[leaf.label], beam_width=self.beam_width
            )
            observed_evidence[leaf.label] = (lexicons[leaf.label], (leaf.label,))

        steps = []
        completed = []
        node_rules = rules_by_node or {}
        node_anomalies = anomalies_by_node or {}
        node_anchors = anchors_by_node or {}
        resumed = resume_steps or {}
        valid_internal_ids = {
            node_ids[id(parent)] for _, parent in postorder_groups(root)
        }
        if unknown := sorted(set(resumed) - valid_internal_ids):
            raise ValueError(f"checkpoint contains unknown internal node IDs: {unknown}")
        if stop_after_node is not None and stop_after_node not in valid_internal_ids:
            raise ValueError(
                f"stop_after_node {stop_after_node!r} is not an internal node: "
                f"{sorted(valid_internal_ids)}"
            )
        reconstructed_evidence: dict[str, tuple[LanguageLexicon, tuple[str, ...]]] = {}
        # Nodes whose beam came from, or was built on, a failure fallback. They
        # are deliberately kept out of the checkpoint: a resumed run must
        # re-run the node that failed, and every node above it was combined
        # from a beam that node did not produce. Checkpointing them would make
        # the failure permanent — which is exactly backwards, since loosening
        # the give-up thresholds and resuming is the recovery the stall invites.
        fallback_tainted: set[str] = set()
        fallback_tainted_sources: dict[str, tuple[str, ...]] = {}
        self.last_fallback_tainted_nodes = frozenset()
        self.last_fallback_tainted_sources = {}
        for children, parent in postorder_groups(root):
            parent_id = node_ids[id(parent)]
            active_child_ids = tuple(node_ids[id(child)] for child in children)
            parent_leaf_ids = tuple(sorted(parent.get_leaf_labels()))
            available_nodes = []
            for kind, evidence_items in (
                (EvidenceKind.OBSERVED, observed_evidence),
                (EvidenceKind.RECONSTRUCTED, reconstructed_evidence),
            ):
                for node_id, (lexicon, descendant_ids) in sorted(evidence_items.items()):
                    if node_id in active_child_ids:
                        relation = EvidenceRelation.ACTIVE_CHILD
                    elif set(descendant_ids) <= set(parent_leaf_ids):
                        relation = EvidenceRelation.DESCENDANT
                    else:
                        relation = EvidenceRelation.OUTGROUP
                    available_nodes.append(
                        NodeEvidence(
                            node_id=node_id,
                            kind=kind,
                            relation=relation,
                            lexicon=lexicon,
                            descendant_leaf_ids=descendant_ids,
                        )
                    )
            descendant_fallback_sources = sorted(
                {
                    source
                    for child_id in active_child_ids
                    if child_id in fallback_tainted_sources
                    for source in fallback_tainted_sources[child_id]
                }
            )
            evidence_context = NodeReconstructionContext(
                parent_node_id=parent_id,
                active_child_ids=active_child_ids,
                available_nodes=tuple(available_nodes),
                concepts=dataset.concepts,
                fallback_tainted_descendants=tuple(descendant_fallback_sources),
                tree=topology_tree,
            )
            child_beams = tuple(beams[id(child)] for child in children)
            if parent_id in resumed:
                step = resumed[parent_id]
                if step.parent_node_id != parent_id:
                    raise ValueError(
                        f"checkpoint step {step.parent_node_id!r} is stored "
                        f"under node {parent_id!r}"
                    )
                if step.child_node_ids != active_child_ids:
                    raise ValueError(
                        f"checkpoint children for {parent_id!r} do not match "
                        "the normalized classification tree"
                    )
                if step.diagnostics.failure_fallback:
                    raise ValueError("checkpoint cannot resume a direct fallback")
                if any(not child.is_leaf and child_id not in resumed
                       for child, child_id in zip(children, active_child_ids)):
                    raise ValueError("checkpoint lacks a completed internal child")
                if step.input_beams != child_beams:
                    raise ValueError(
                        f"checkpoint inputs for {parent_id!r} are inconsistent "
                        "with completed child nodes"
                    )
            else:
                step = self.reconstructor.reconstruct(
                    parent_id,
                    child_beams,
                    rules=node_rules.get(parent_id, ()),
                    anomalies=node_anomalies.get(parent_id, ()),
                    anchors=node_anchors.get(parent_id, ()),
                    evidence_context=evidence_context,
                )
                direct_fallback = bool(step.diagnostics.failure_fallback)
                if direct_fallback or descendant_fallback_sources:
                    all_sources = tuple(
                        sorted(
                            {
                                *descendant_fallback_sources,
                                *(
                                    (parent_id,)
                                    if direct_fallback
                                    else ()
                                ),
                            }
                        )
                    )
                    fallback_tainted.add(parent_id)
                    fallback_tainted_sources[parent_id] = all_sources
                    self.last_fallback_tainted_nodes = frozenset(fallback_tainted)
                    self.last_fallback_tainted_sources = dict(fallback_tainted_sources)
                    # Defensively populate optional provenance fields on
                    # ReconstructionDiagnostics when present in the schema and
                    # not already stamped by the reconstructor, without mutating
                    # direct `failure_fallback` on ancestors.
                    diag_fields = type(step.diagnostics).model_fields
                    diag_update: dict[str, object] = {}
                    if (
                        "fallback_tainted" in diag_fields
                        and getattr(step.diagnostics, "fallback_tainted", False) is not True
                    ):
                        diag_update["fallback_tainted"] = True
                    expected_desc = tuple(descendant_fallback_sources)
                    if (
                        "fallback_tainted_descendants" in diag_fields
                        and getattr(step.diagnostics, "fallback_tainted_descendants", ()) != expected_desc
                    ):
                        diag_update["fallback_tainted_descendants"] = expected_desc
                    if diag_update:
                        step = step.model_copy(
                            update={
                                "diagnostics": step.diagnostics.model_copy(
                                    update=diag_update
                                )
                            }
                        )
                elif on_step_complete is not None:
                    on_step_complete(step)
            beams[id(parent)] = step.output_beam
            reconstructed_evidence[parent_id] = (
                beam_to_lexicon(step.output_beam),
                parent_leaf_ids,
            )
            steps.append(step)
            completed.append(parent_id)
            if on_step_recorded is not None:
                on_step_recorded(step)
            if parent_id == stop_after_node and len(completed) < len(valid_internal_ids):
                raise PlannedStop(
                    f"planned stop after node {parent_id}; "
                    f"{len(valid_internal_ids) - len(completed)} later node(s) not attempted"
                )
        return TraversalSnapshot(
            root_node_id=node_ids[id(root)],
            completed_node_ids=tuple(completed),
            node_beams=tuple(beams[key] for key in sorted(beams, key=lambda key: node_ids[key])),
            steps=tuple(steps),
        )
