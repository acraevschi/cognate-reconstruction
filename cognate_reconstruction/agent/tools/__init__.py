"""Default deterministic tool registry."""

from cognate_reconstruction.agent.instructions import normalize_inventory_protocol
from cognate_reconstruction.agent.schemas import (
    CommitReconstructionArgs,
    GetAlignmentsArgs,
    GetNodeReconstructionArgs,
    ListAvailableNodesArgs,
    ListConceptsArgs,
    PolarizeArgs,
    RealignArgs,
    SearchFormsArgs,
    SegmentMorphemesArgs,
    SummarizeCorrespondencesArgs,
    TestProtoAssemblyArgs,
    TestRuleCascadeArgs,
    TestSoundLawArgs,
)
from cognate_reconstruction.agent.tools.commit_reconstruction import (
    commit_reconstruction,
    describe_session_validations,
)
from cognate_reconstruction.agent.tools.correspondences import (
    summarize_correspondences,
)
from cognate_reconstruction.agent.tools.errors import ToolInputError
from cognate_reconstruction.agent.tools.get_alignments import get_alignments
from cognate_reconstruction.agent.tools.get_node_reconstruction import (
    get_node_reconstruction,
    summarize_commit,
    summarize_inventory,
)
from cognate_reconstruction.agent.tools.evidence import (
    list_available_nodes,
    list_concepts,
    search_forms,
)
from cognate_reconstruction.agent.tools.polarize import polarize
from cognate_reconstruction.agent.tools.proto_assembly import test_proto_assembly
from cognate_reconstruction.agent.tools.realign import realign
from cognate_reconstruction.agent.tools.registry import ToolRegistry, ToolSpec
from cognate_reconstruction.agent.tools.segment_morphemes import segment_morphemes
from cognate_reconstruction.agent.tools.test_sound_law import test_sound_law
from cognate_reconstruction.agent.tools.test_rule_cascade import test_rule_cascade
from cognate_reconstruction.agent.tools.ask_linguist import (
    AskLinguistArgs,
    AskLinguistResult,
    ask_linguist,
    ask_linguist_tool_spec,
    register_ask_linguist_tool,
)
from cognate_reconstruction.agent.tools.chronology_tools import (
    chronology_tool_specs,
    register_chronology_tools,
)
from cognate_reconstruction.agent.tools.cognacy_tools import (
    cognacy_tool_specs,
    register_cognacy_tools,
)
from cognate_reconstruction.agent.tools.contact_tools import (
    contact_tool_specs,
    register_contact_tools,
)
from cognate_reconstruction.agent.tools.inspect_paradigms import (
    inspect_paradigms_tool_spec,
    register_paradigm_tools,
)
from cognate_reconstruction.agent.tools.lexical_repair_tools import (
    lexical_repair_tool_specs,
    register_lexical_repair_tools,
)
from cognate_reconstruction.agent.tools.node_assembly_tools import (
    node_assembly_tool_specs,
    register_node_assembly_tools,
)
from cognate_reconstruction.agent.tools.promotion_tools import (
    CommitMacroTriageArgs,
    CommitMacroTriageResult,
    InspectCladeWitnessesArgs,
    InspectCladeWitnessesResult,
    RevisePromotedProtoFormArgs,
    RevisePromotedProtoFormResult,
    commit_macro_triage,
    commit_macro_triage_tool_spec,
    inspect_clade_witnesses,
    macro_triage_tool_registry,
    promotion_tool_specs,
    register_promotion_tools,
    revise_promoted_proto_form,
)
from cognate_reconstruction.agent.tools.topology_tools import (
    register_topology_tools,
    topology_tool_specs,
)
from cognate_reconstruction.agent.tools.workspace_tools import (
    FinalizeReconstructionArgs,
    FinalizeReconstructionResult,
    default_workspace_tool_registry,
    finalize_reconstruction,
    finalize_reconstruction_tool_spec,
    register_finalize_tool,
    register_workspace_tools,
    workspace_tool_specs,
)


def default_tool_registry(*, inventory_protocol: str = "stored-hypothesis") -> ToolRegistry:
    canonical = normalize_inventory_protocol(inventory_protocol)
    from cognate_reconstruction.agent.tools.stored_hypothesis import (
        StoredAssemblyArgs,
        StoredCommitArgs,
        commit_stored_hypothesis,
        describe_inventory_input,
        test_stored_assembly,
    )
    stored = canonical == "stored-hypothesis"
    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="summarize_correspondences",
            description=(
                "Survey descriptive recurrence (P*), or exact local sets (U*). Start here; inspect filters/pagination. support counts supplied etyma plus unresolved units; top1_support counts those attested in rank-1 reconstructed child tuples (equals support on leaves); alternatives/source columns are separate. min_support=2 is a filter, not a sparse-value prohibition; use 1 to inspect singleton material. shared_claims auto-expand all local members of pattern_id when member_set_ids is omitted (optionally minus exclude_set_ids). Use min_attested_children>=2 with min_support=1 to inspect multi-daughter singleton correspondences without 1-daughter compound noise. respect_cognate_sets=false is exploratory-only because its cs-* IDs cannot be committed."
            ),
            args_model=SummarizeCorrespondencesArgs,
            handler=summarize_correspondences,
        )
    )
    registry.register(
        ToolSpec(
            name="get_alignments",
            description=(
                "Inspect n-way unit alignments and source positions for at most 24 concepts, 48 forms, or 24 cognate_set_ids. Summary (default) returns n-way alignments without pairwise tables; full adds pairwise_correspondences with per-pair counts and column pointers. candidate_mode='top1' (default) aligns rank-1 candidates for reconstructed children (leaving observed leaf synonyms uncapped); pass candidate_mode='beam' or explicit form_ids to inspect lower-ranked child-beam variants. Select concepts from summarize_correspondences, search_forms.matched_concept_ids, or cognate_set_ids (with respect_cognate_sets=false to inspect split-cognate forms side by side)."
            ),
            args_model=GetAlignmentsArgs,
            handler=get_alignments,
        )
    )
    registry.register(
        ToolSpec(
            name="list_concepts",
            description=(
                "List searchable concept metadata and form counts across active children or the available tree (plain-text case-insensitive substring query)."
            ),
            args_model=ListConceptsArgs,
            handler=list_concepts,
        )
    )
    registry.register(
        ToolSpec(
            name="search_forms",
            description=(
                "Search active children or available-tree forms by concept, segment pattern, position, node, or cognate set. Supports token_match='contains' (NFD per-token substring for diacritics/tones) and '*' single-token wildcards; auto-enables boundaries when '+'/'-' is queried and auto-widens scope when node_ids names outgroups/descendants. Batch all concepts to verify into one call; returns total_match_count, match_counts_by_node, and matched_concept_ids (capped at 24) ready for get_alignments."
            ),
            args_model=SearchFormsArgs,
            handler=search_forms,
        )
    )
    registry.register(
        ToolSpec(
            name="polarize",
            description=(
                'Describe witnesses for one scoped correspondence using set_id, overlays and unit_orders; tuple/pattern queries are recurrence summaries. It does not choose historical polarity. Read relation, observed/reconstructed status, full counts and truncation. Descendants are inside the subtree; the root has no outgroup. Missing witnesses or gaps do not establish innovation. Prior reconstructed nodes are hypotheses, not independent attestation.'
            ),
            args_model=PolarizeArgs,
            handler=polarize,
        )
    )
    registry.register(
        ToolSpec(
            name="list_available_nodes",
            description=(
                "List observed leaves and completed reconstructed internal nodes in the available tree, their subtree relations (active_child, descendant, outgroup), and whether a committed hypothesis can be retrieved via get_node_reconstruction."
            ),
            args_model=ListAvailableNodesArgs,
            handler=list_available_nodes,
        )
    )
    registry.register(
        ToolSpec(
            name="get_node_reconstruction",
            description=(
                "Retrieve one completed node's inventory or rules. This is a previous hypothesis, not independent attestation; use it to inspect consistency, not add support."
            ),
            args_model=GetNodeReconstructionArgs,
            handler=get_node_reconstruction,
        )
    )
    registry.register(
        ToolSpec(
            name="test_sound_law",
            description=(
                'Parse and execute one literal child-to-parent rule. Replacement tokens/sequences may be new. Empty targets and identity rules are refused; commit rules=[] for identity. Execution does not establish historical truth.'
            ),
            args_model=TestSoundLawArgs,
            handler=test_sound_law,
        )
    )
    registry.register(
        ToolSpec(
            name="test_rule_cascade",
            description=(
                "Preview at least one ordered, branch-scoped child-to-parent rule and child convergence. detail='summary' (default) returns convergence, every exception, application counts/IDs, and bounded changed/unchanged diff samples while omitting full final_forms (still commit-compatible); use detail='full' with bounded concept_ids for full per-form outputs. Each rule takes DSL and active source_child_ids; no validation_call_id belongs in this test. Its rules also count as individual validations. Empty rules are committed directly for identity."
            ),
            args_model=TestRuleCascadeArgs,
            handler=test_rule_cascade,
        )
    )
    registry.register(
        ToolSpec(
            name="test_proto_assembly",
            description=(
                "Execute the exact inventory and report forms, unit/column traces, residue and commit readiness. Executable is distinct from commit_ready: supply missing rationales/directionality in a new preview. Changed decisions, member selections, policy, orders, overlays or evidence need exact revalidation; identical evidence reinspection is safe. Full commitments copy reflexes/support exactly; explicit null/value and confidence are always required. Shared claims auto-expand all pattern members when member_set_ids is omitted (optionally minus exclude_set_ids), or accept explicit member_set_ids."
                + (
                    " The choices field resolves local reflexes/support from IDs. A returned hypothesis_id freezes the preview for commit without retranscription."
                    " Pass base_hypothesis_id to patch an earlier same-session preview incrementally via choices, shared_claims, drop_set_ids, or drop_pattern_ids."
                    if stored
                    else ""
                )
            ),
            args_model=StoredAssemblyArgs if stored else TestProtoAssemblyArgs,
            handler=test_stored_assembly if stored else test_proto_assembly,
            remediation=describe_inventory_input if stored else None,
        )
    )
    registry.register(
        ToolSpec(
            name="realign",
            description=(
                "Repair a specific unit alignment while preserving each selected child's tokens in order. Partial evidence requires unit_id; ambiguous readings need analysis_ids. joins_set_id verifies source-column gain, reported separately from independent-support gain; null permits first attestation. Use the resulting overlay consistently, re-survey for new IDs and preview again."
            ),
            args_model=RealignArgs,
            handler=realign,
        )
    )
    registry.register(
        ToolSpec(
            name="segment_morphemes",
            description=(
                "Create a temporary boundary-only segmentation or cognate-unit analysis overlay adding, moving, or removing '+'/'-' boundaries while preserving every phonetic token in order. Keeping segments unchanged with analysis_claim=[{unit_id: 'cog:<target>', cognate_set_id: '<target>', segment_indices: [0..n-1]}] unifies split cognate annotations when comparative inspection establishes cognacy. Pass the returned segmentation_overlay_id consistently to subsequent survey, alignment, and assembly calls."
            ),
            args_model=SegmentMorphemesArgs,
            handler=segment_morphemes,
        )
    )
    registry.register(
        ToolSpec(
            name="commit_reconstruction",
            description=(
                (
                    "Commit the exact inspected hypothesis with node_id, summary and anomalies. Both inventory and ordered rules are supported. Nonempty choices require same-session validation; multi-choice reasoning and mechanically detected loss/merger explanations are required. "
                    + (
                        "Unacknowledged >5% drop residue or concept erasure requires retain_from_witness, coverage, or allow_high_drop_residue=true. "
                        if stored
                        else "Unexplained residue is reported, not rejected. "
                    )
                    + "Full inventory/rule payloads remain supported; never submit both shapes."
                    + (
                        " A commit_ready hypothesis_id commits its immutable inventory without payload or overlays; edits need a new preview."
                        if stored
                        else ""
                    )
                )
            ),
            args_model=StoredCommitArgs if stored else CommitReconstructionArgs,
            handler=commit_stored_hypothesis if stored else commit_reconstruction,
            remediation=describe_session_validations,
        )
    )
    return registry


__all__ = [
    "AskLinguistArgs",
    "AskLinguistResult",
    "CommitMacroTriageArgs",
    "CommitMacroTriageResult",
    "FinalizeReconstructionArgs",
    "FinalizeReconstructionResult",
    "InspectCladeWitnessesArgs",
    "InspectCladeWitnessesResult",
    "RevisePromotedProtoFormArgs",
    "RevisePromotedProtoFormResult",
    "ToolInputError",
    "ToolRegistry",
    "ToolSpec",
    "ask_linguist",
    "ask_linguist_tool_spec",
    "chronology_tool_specs",
    "cognacy_tool_specs",
    "commit_macro_triage",
    "commit_macro_triage_tool_spec",
    "contact_tool_specs",
    "default_tool_registry",
    "default_workspace_tool_registry",
    "describe_session_validations",
    "finalize_reconstruction",
    "finalize_reconstruction_tool_spec",
    "inspect_clade_witnesses",
    "inspect_paradigms_tool_spec",
    "lexical_repair_tool_specs",
    "macro_triage_tool_registry",
    "node_assembly_tool_specs",
    "polarize",
    "promotion_tool_specs",
    "realign",
    "register_ask_linguist_tool",
    "register_chronology_tools",
    "register_cognacy_tools",
    "register_contact_tools",
    "register_finalize_tool",
    "register_lexical_repair_tools",
    "register_node_assembly_tools",
    "register_paradigm_tools",
    "register_promotion_tools",
    "register_topology_tools",
    "register_workspace_tools",
    "revise_promoted_proto_form",
    "summarize_commit",
    "summarize_inventory",
    "summarize_correspondences",
    "test_proto_assembly",
    "topology_tool_specs",
    "workspace_tool_specs",
]
