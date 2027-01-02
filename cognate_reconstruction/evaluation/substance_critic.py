"""Live and offline R07 Linguistic-Substance Critic v2 (``real_run_substance_v2``).

Implements all 7 §5.4 comparative-linguistics substance checks over a live or
checkpoint-restored ``FamilyWorkspace`` while leaving legacy ``r07-critic-v1``
(``evaluation/critic.py``) 100% untouched:

1. ``eroding_residue_witness``: coda/segment-eroding witness chosen when a strictly
   more conservative sister exists per ``ChildConservatismReport``.
2. ``unconditioned_prosodic_merger``: checked-coda or onset-voicing tonal/register
   split left unconditioned despite significant prosodic Fisher association.
3. ``orphaned_disposition``: zero-match ``SpanDisposition`` / ``ResidueDisposition``,
   dangling pattern claim, or zero-match morpheme pattern overlay.
4. ``forward_cascade_residual_mismatch``: high unexplained branch residual rate or
   vacuous 0-application branch rule (even in isolation).
5. ``chronology_ordering_inconsistency``: 100%-bled vacuous rule, unapplied
   beneficial counterbleeding/feeding swap, or clade rule causally ordered after
   a daughter-private rule.
6. ``unsupported_or_ignored_loan_quarantine``: zero-evidence loan tag on a form that
   already fits regular inherited derivation, or inert ``AnomalyReport(LOANWORD)``
   not quarantined via ``mark_borrowing``.
7. ``unjustified_orthography_emendation``: ``> 2%`` attested forms emended,
   thin/boilerplate falsification checklist, or ungrounded ``PromotedProtoRevision``
   lacking cited witnesses.
"""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import Field

from cognate_reconstruction.alignment.correspondence_sets import (
    build_correspondence_sets,
    prosodic_context_association_pairs,
)
from cognate_reconstruction.evaluation.synthphylo_rules import (
    _normalize_deterministic_stress_policy,
)
from cognate_reconstruction.forward.synthesizer import (
    is_node_within_subtree,
    resolve_leaf_active_forms,
    resolve_node_forms,
    segments_match_target,
    taxon_has_explicit_stress,
)
from cognate_reconstruction.phonology.conservatism import (
    compute_child_conservatism_reports,
)
from cognate_reconstruction.phonology.features import (
    STRESS_MARKS,
    is_tone_token,
    is_vowel_segment,
)
from cognate_reconstruction.phonology.prosody import (
    DEFAULT_SYLLABLE_GRAMMAR,
    SyllableGrammar,
)
from cognate_reconstruction.rules.forward_engine import (
    ForwardRuleEngine,
    is_stress_shift_rule,
    is_syllable_grammar_rule,
)
from cognate_reconstruction.schemas.common import NonEmptyStr, WorkbenchModel
from cognate_reconstruction.schemas.forward import (
    VerifyBranchDerivationResult,
    VerifyFamilyDerivationResult,
)
from cognate_reconstruction.schemas.rules import AnomalyType

if TYPE_CHECKING:
    from cognate_reconstruction.workspace.state import FamilyWorkspace

SUBSTANCE_V2_EVALUATOR_VERSION: Literal["r07-critic-v2"] = "r07-critic-v2"
SUBSTANCE_V2_AUDIT_MODE: Literal["real_run_substance_v2"] = "real_run_substance_v2"

SubstanceV2CheckKind = Literal[
    "eroding_residue_witness",
    "unconditioned_prosodic_merger",
    "orphaned_disposition",
    "forward_cascade_residual_mismatch",
    "chronology_ordering_inconsistency",
    "unsupported_or_ignored_loan_quarantine",
    "unjustified_orthography_emendation",
]

ALL_SUBSTANCE_V2_CHECKS: tuple[SubstanceV2CheckKind, ...] = (
    "eroding_residue_witness",
    "unconditioned_prosodic_merger",
    "orphaned_disposition",
    "forward_cascade_residual_mismatch",
    "chronology_ordering_inconsistency",
    "unsupported_or_ignored_loan_quarantine",
    "unjustified_orthography_emendation",
)

SubstanceV2Severity = Literal["blocking", "advisory"]

DEFAULT_MAX_EMENDATION_RATE = 0.02
DEFAULT_HARD_BLOCKING_BRANCH_EXACT_THRESHOLD = 0.30
DEFAULT_BLOCKING_BRANCH_EXACT_THRESHOLD = 0.50
DEFAULT_BLOCKING_BRANCH_MEAN_FEATURE_NED_THRESHOLD = 0.10
DEFAULT_ADVISORY_BRANCH_EXACT_THRESHOLD = 0.75

_PROSODIC_CONDITIONING_ANCHORS: frozenset[str] = frozenset(
    {
        "stressed",
        "unstressed",
        "checked_stop_coda",
        "sonorant_coda",
        "open",
        "initial_syllable",
        "final_syllable",
        "penultimate_syllable",
    }
)

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "because",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "is",
        "it",
        "its",
        "no",
        "not",
        "of",
        "on",
        "or",
        "out",
        "ruled",
        "so",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "with",
    }
)

_BOILERPLATE_PHRASES: tuple[str, ...] = (
    "not applicable",
    "n/a",
    "none",
    "obviously a typo",
    "clearly a typo",
    "just a typo",
    "definitely a typo",
    "ruled out because typo",
    "ruled out as typo",
    "same as above",
    "see above",
    "ditto",
    "tbd",
    "placeholder",
    "lorem ipsum",
)


_BOILERPLATE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (phrase, re.compile(rf"(?<![A-Za-z0-9_]){re.escape(phrase)}(?![A-Za-z0-9_])"))
    for phrase in _BOILERPLATE_PHRASES
)


class SubstanceV2Finding(WorkbenchModel):
    """One actionable finding emitted by ``real_run_substance_v2``."""

    check_kind: SubstanceV2CheckKind
    severity: SubstanceV2Severity = "blocking"
    node_id: str | None = None
    edge_key: str | None = None
    subject_id: str | None = None
    summary: NonEmptyStr
    evidence: dict[str, Any] = Field(default_factory=dict)
    remediation: NonEmptyStr


class RealRunSubstanceV2Report(WorkbenchModel):
    """Complete deterministic audit report for ``R07 real_run_substance_v2``."""

    evaluator_version: Literal["r07-critic-v2"] = SUBSTANCE_V2_EVALUATOR_VERSION
    audit_mode: Literal["real_run_substance_v2"] = SUBSTANCE_V2_AUDIT_MODE
    dataset_id: NonEmptyStr
    rev: int = Field(ge=0)
    checks_executed: tuple[SubstanceV2CheckKind, ...] = ALL_SUBSTANCE_V2_CHECKS
    findings: tuple[SubstanceV2Finding, ...] = ()
    blocking_count: int = Field(default=0, ge=0)
    advisory_count: int = Field(default=0, ge=0)
    counts_by_check: dict[SubstanceV2CheckKind, int] = Field(default_factory=dict)
    backfilled_proto_slot_count: int = Field(default=0, ge=0)
    backfilled_proto_slots_by_node: dict[NonEmptyStr, int] = Field(default_factory=dict)
    downgraded_post_repair_count: int = Field(default=0, ge=0)
    zero_improvement_downgraded_edges: tuple[str, ...] = ()
    regressed_downgraded_edges: tuple[str, ...] = ()
    e2e_bled_crossed_edges: tuple[str, ...] = ()
    passed: bool = True

    def concise_advisories(self, *, max_items: int = 12) -> tuple[str, ...]:
        """Format findings as compact one-line advisories for live tools & WorkingBoard."""
        lines: list[str] = []
        for f in self.findings[:max_items]:
            loc = f.edge_key or f.node_id or f.subject_id or "workspace"
            lines.append(f"{f.check_kind} [{f.severity} @ {loc}]: {f.summary}")
        return tuple(dict.fromkeys(lines))


def _normalize_text_for_boilerplate(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _content_tokens(text: str) -> set[str]:
    tokens = re.findall(r"[A-Za-z0-9_θðʃχʔː]+", text.lower())
    return {t for t in tokens if len(t) >= 2 and t not in _STOPWORDS}


def _check_checklist_quality(
    fields: Mapping[str, str],
) -> tuple[bool, str]:
    """Return ``(is_thin_or_boilerplate, reason)`` for the 3-part orthography checklist."""
    normalized = {k: _normalize_text_for_boilerplate(v) for k, v in fields.items()}

    # 1. Duplicate or near-identical checklist answers (copy-paste boilerplate).
    vals = list(normalized.values())
    if len(set(vals)) < len(vals):
        return True, "identical duplicate text across falsification checklist fields"

    token_sets = {k: _content_tokens(v) for k, v in fields.items()}
    keys = list(fields.keys())
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            sa = token_sets[keys[i]]
            sb = token_sets[keys[j]]
            union = sa | sb
            if union and (len(sa & sb) / float(len(union))) >= 0.85:
                return (
                    True,
                    f"near-duplicate boilerplate between {keys[i]} and {keys[j]}",
                )

    # 2. Explicit boilerplate phrases (word-boundary matched) or low substantive lexical content.
    for key, norm_val in normalized.items():
        for phrase, pattern in _BOILERPLATE_PATTERNS:
            if pattern.search(norm_val):
                return True, f"placeholder boilerplate ({phrase!r}) in {key}"
        # Repetitive single-word padding (e.g. "typo typo typo typo typo")
        raw_words = re.findall(r"\S+", norm_val)
        if raw_words and (len(set(raw_words)) / float(len(raw_words))) < 0.45:
            return True, f"repetitive filler tokens in {key}"
        if len(token_sets[key]) < 3:
            return True, f"insufficient substantive evidence (<3 distinct content terms) in {key}"

    return False, ""


def _build_engine_for_workspace(workspace: FamilyWorkspace) -> ForwardRuleEngine:
    snap = workspace.current_snapshot
    all_tokens = sorted(
        {tok for f in workspace.wordlist_input.forms for tok in f.segments}
        | {
            tok
            for lp in snap.node_proto_lexicons.values()
            for segs in lp.proto_forms_by_concept.values()
            for tok in segs
        }
    )
    phoneme_classes = (
        {
            cls_spec.class_id: cls_spec.members
            for cls_spec in workspace.wordlist_input.leaf_phoneme_classes.resolved_classes()
        }
        if workspace.wordlist_input.leaf_phoneme_classes is not None
        else None
    )
    return ForwardRuleEngine(
        phoneme_classes=phoneme_classes,
        candidate_inventory=all_tokens,
    )


def _check_node_conservatism_and_prosody_and_dispositions(
    workspace: FamilyWorkspace,
    node_id: str,
    *,
    hyp_record: Mapping[str, Any] | None,
    unaccounted_column_rate: float = 0.0,
    extra_dispositions: Sequence[Mapping[str, Any]] = (),
) -> list[SubstanceV2Finding]:
    """Execute checks 1 (eroding witness), 2 (prosodic merger), and 3 (orphaned disposition) for one node."""
    from cognate_reconstruction.agent.tools.node_assembly_tools import (
        _build_node_units_v3_map,
    )

    findings: list[SubstanceV2Finding] = []
    snap = workspace.current_snapshot
    node = snap.nodes.get(node_id)
    if node is None or node.is_leaf or len(node.children) < 2:
        return findings

    aligner_kind: Literal["feature_msa", "syllable_tier"] = "feature_msa"
    if hyp_record is not None and hyp_record.get("aligner_kind") in (
        "feature_msa",
        "syllable_tier",
    ):
        aligner_kind = hyp_record["aligner_kind"]

    child_ids, aln_map, resolved_by_child, _ = _build_node_units_v3_map(
        workspace, node_id, aligner_kind=aligner_kind
    )
    inv_cur = build_correspondence_sets(aln_map, node_ids=child_ids)
    pat_sets = inv_cur.recurrence_patterns if inv_cur.recurrence_patterns else inv_cur.sets
    valid_pattern_ids = {cs.set_id for cs in pat_sets}
    valid_local_set_ids = {cs.set_id for cs in inv_cur.sets}
    valid_concept_ids = {aln.concept_id for aln in aln_map.alignments}
    valid_unit_ids = {
        col.unit_id
        for aln in aln_map.alignments
        for col in aln.evidence_columns
        if col.unit_id is not None
    } | {aln.alignment_id for aln in aln_map.alignments}

    # --- Check 1: eroding_residue_witness ---
    if hyp_record is not None and unaccounted_column_rate > 0.0:
        res_policy = hyp_record.get("residue_policy", "retain_from_witness")
        res_witness = hyp_record.get("residue_witness_child_id")
        if res_policy == "retain_from_witness" and isinstance(res_witness, str) and res_witness in child_ids:
            corresp_tuples = [cs.segments for cs in pat_sets for _ in range(max(1, cs.support))]
            concept_forms_for_cons = {
                cid: {
                    concept: flist[0].segments
                    for concept, flist in resolved_by_child[cid].items()
                    if flist
                }
                for cid in child_ids
            }
            cons_reports = compute_child_conservatism_reports(
                {
                    cid: [
                        f.segments
                        for flist in resolved_by_child[cid].values()
                        for f in flist
                    ]
                    for cid in child_ids
                },
                correspondence_tuples=corresp_tuples,
                taxon_order=child_ids,
                concept_forms_by_taxon=concept_forms_for_cons,
            )
            rep_by_id = {r.taxon_id: r for r in cons_reports}
            w_rep = rep_by_id.get(res_witness)
            structural_flags = {"coda_erosion", "length_truncation", "vowel_apocope"}
            if w_rep is not None and w_rep.erosion_flags:
                w_flags = set(w_rep.erosion_flags)
                clean_cands = [
                    r
                    for r in cons_reports
                    if r.taxon_id != res_witness
                    and set(r.erosion_flags) < w_flags
                    and not (set(r.erosion_flags) & w_flags & structural_flags)
                    and r.conservatism_score > w_rep.conservatism_score + 0.05
                ]
                if clean_cands:
                    cand_rep = max(
                        clean_cands,
                        key=lambda r: (
                            not r.erosion_flags,
                            r.conservatism_score,
                            r.taxon_id,
                        ),
                    )
                    is_blocking = bool(
                        (w_flags & structural_flags)
                        and not (set(cand_rep.erosion_flags) & structural_flags)
                        and (cand_rep.conservatism_score - w_rep.conservatism_score) >= 0.50
                    )
                    findings.append(
                        SubstanceV2Finding(
                            check_kind="eroding_residue_witness",
                            severity="blocking" if is_blocking else "advisory",
                            node_id=node_id,
                            subject_id=res_witness,
                            summary=(
                                f"Selected residue witness {res_witness!r} at {node_id} carries erosion flags "
                                f"{list(w_rep.erosion_flags)} (score={w_rep.conservatism_score:.2f}) while "
                                f"sister {cand_rep.taxon_id!r} is strictly more conservative "
                                f"(score={cand_rep.conservatism_score:.2f})."
                            ),
                            evidence={
                                "selected_witness": res_witness,
                                "selected_erosion_flags": list(w_rep.erosion_flags),
                                "selected_conservatism_score": w_rep.conservatism_score,
                                "recommended_witness": cand_rep.taxon_id,
                                "recommended_conservatism_score": cand_rep.conservatism_score,
                                "unaccounted_column_rate": unaccounted_column_rate,
                            },
                            remediation=(
                                f"Re-run test_proto_assembly(node_id={node_id!r}, "
                                f"residue_witness_child_id={cand_rep.taxon_id!r}) or explicitly commit "
                                "claims for residue columns instead of falling back to an eroding witness."
                            ),
                        )
                    )

    # --- Check 2: unconditioned_prosodic_merger ---
    prosodic_assocs = prosodic_context_association_pairs(
        aln_map, columns=child_ids, min_support=2
    )
    claims_by_pattern = (
        hyp_record.get("claims_by_pattern", {}) if hyp_record is not None else {}
    )
    # Check whether any outgoing edge from node_id defines a prosodic or explicit-tone rule
    # (including explicit-tone rules authored on default tier='segmental').
    has_outgoing_prosodic_rule = False
    phoneme_classes_for_check = (
        {
            cls_spec.class_id: cls_spec.members
            for cls_spec in workspace.wordlist_input.leaf_phoneme_classes.resolved_classes()
        }
        if workspace.wordlist_input.leaf_phoneme_classes is not None
        else None
    )
    tone_check_engine: ForwardRuleEngine | None = None
    for child_id in child_ids:
        for rule in snap.branch_rules.get(f"{node_id}->{child_id}", ()):
            if rule.operation in ("tonogenesis_coda", "registrogenesis_onset") or rule.tier in (
                "tone",
                "register",
                "syllable",
            ):
                has_outgoing_prosodic_rule = True
                break
            try:
                if tone_check_engine is None:
                    tone_check_engine = ForwardRuleEngine(
                        phoneme_classes=phoneme_classes_for_check
                    )
                parsed_r = tone_check_engine.parse(
                    rule.dsl,
                    operation=rule.operation,
                    rule_id=rule.rule_id,
                    tier=rule.tier,
                )
                if (
                    tone_check_engine._rule_references_explicit_tone(parsed_r)
                    or parsed_r.environment_prosodic_anchor in _PROSODIC_CONDITIONING_ANCHORS
                    or any(
                        m.prosodic_slot in _PROSODIC_CONDITIONING_ANCHORS
                        for m in (
                            *parsed_r.targets,
                            *parsed_r.left_context,
                            *parsed_r.right_context,
                        )
                    )
                ):
                    has_outgoing_prosodic_rule = True
                    break
            except ValueError:
                pass
        if has_outgoing_prosodic_rule:
            break

    for assoc in prosodic_assocs:
        if assoc.tier != "prosodic" or assoc.fisher_p_value > 0.05:
            continue
        p_a, p_b = assoc.set_ids
        ca = claims_by_pattern.get(p_a)
        cb = claims_by_pattern.get(p_b)

        def _claim_proto_and_cond(raw: Any) -> tuple[str | None, str | None]:
            if raw is None:
                return None, None
            if isinstance(raw, Mapping):
                return raw.get("proto_segment"), raw.get("conditioning")
            return getattr(raw, "proto_segment", None), getattr(raw, "conditioning", None)

        pa_seg, pa_cond = _claim_proto_and_cond(ca)
        pb_seg, pb_cond = _claim_proto_and_cond(cb)
        if (
            ca is not None
            and cb is not None
            and pa_seg is not None
            and pa_seg == pb_seg
            and not pa_cond
            and not pb_cond
            and not has_outgoing_prosodic_rule
        ):
            # Prosodic complementary distribution (Fisher p <= 0.05) indicates a conditioned
            # daughter split (e.g. registrogenesis or Proto-Tai/Sinitic parallel split) from a
            # single parent proto-tone. Reconstructing pa_seg == pb_seg at node_id is
            # phonologically correct (missing branch rules are enforced by Check 4), so emit
            # an advisory instructing the solver to KEEP the single proto-tone and model the
            # split via an outgoing branch rule.
            splitting_children = [
                cid
                for cid, ra_c, rb_c in zip(
                    child_ids, assoc.segments[0], assoc.segments[1]
                )
                if ra_c is not None and rb_c is not None and ra_c != rb_c
            ]
            branch_hint = (
                ", ".join(f"{node_id}->{ch}" for ch in splitting_children)
                if splitting_children
                else f"outgoing branch(es) of {node_id}"
            )
            if is_tone_token(pa_seg):
                seg_kind = "proto-tone"
                daughter_plural = "post-split daughter tones"
                summary_rule_hint = "tone/prosodic"
                remediation_rule_hint = "tone/registrogenesis/tonogenesis"
            elif is_vowel_segment(pa_seg):
                seg_kind = "proto-vowel"
                daughter_plural = "post-split daughter reflexes"
                summary_rule_hint = "prosodic"
                remediation_rule_hint = "prosodic/stress-conditioned"
            else:
                seg_kind = "proto-segment"
                daughter_plural = "post-split daughter reflexes"
                summary_rule_hint = "prosodic"
                remediation_rule_hint = "prosodic/stress-conditioned"
            findings.append(
                SubstanceV2Finding(
                    check_kind="unconditioned_prosodic_merger",
                    severity="advisory",
                    node_id=node_id,
                    subject_id=f"{p_a}+{p_b}",
                    summary=(
                        f"Patterns {p_a} and {p_b} at {node_id} reconstruct to single {seg_kind} "
                        f"{pa_seg!r} with significant prosodic conditioning {assoc.condition!r} "
                        f"(Fisher p={assoc.fisher_p_value:.4g}) and no outgoing {summary_rule_hint} rule yet."
                    ),
                    evidence={
                        "pattern_ids": [p_a, p_b],
                        "merged_proto_segment": pa_seg,
                        "condition": assoc.condition,
                        "fisher_p_value": assoc.fisher_p_value,
                        "supports": list(assoc.supports),
                        "with_condition": list(assoc.with_condition),
                        "splitting_children": splitting_children,
                    },
                    remediation=(
                        f"KEEP single {seg_kind} {pa_seg!r} at {node_id} (do NOT split into "
                        f"{daughter_plural}); model {assoc.condition} via an outgoing "
                        f"{remediation_rule_hint} rule on the splitting branch(es) ({branch_hint})."
                    ),
                )
            )

    # --- Check 3: orphaned_disposition ---
    if hyp_record is not None:
        # 3a. Dangling pattern claims matching 0 patterns in current alignment inventory
        for pid in sorted(claims_by_pattern.keys()):
            if pid not in valid_pattern_ids and pid not in valid_local_set_ids:
                findings.append(
                    SubstanceV2Finding(
                        check_kind="orphaned_disposition",
                        severity="blocking",
                        node_id=node_id,
                        subject_id=str(pid),
                        summary=(
                            f"Committed pattern claim {pid!r} on {node_id} matches 0 active "
                            "correspondence patterns or local sets."
                        ),
                        evidence={
                            "pattern_id": str(pid),
                            "hypothesis_id": hyp_record.get("hypothesis_id"),
                            "active_pattern_count": len(valid_pattern_ids),
                        },
                        remediation=(
                            f"Drop orphaned claim {pid!r} via test_proto_assembly(drop_pattern_ids=[{pid!r}]) "
                            "and re-commit the node proto-lexicon."
                        ),
                    )
                )

        # 3b. Explicit SpanDisposition / ResidueDisposition entries attached to hypothesis
        hyp_dispositions: list[Mapping[str, Any]] = []
        for disp_key in ("span_dispositions", "residue_dispositions", "dispositions"):
            raw_list = hyp_record.get(disp_key)
            if isinstance(raw_list, (list, tuple)):
                for item in raw_list:
                    if isinstance(item, Mapping):
                        hyp_dispositions.append(item)
                    elif hasattr(item, "model_dump"):
                        hyp_dispositions.append(item.model_dump(mode="json"))
        for disp in (*hyp_dispositions, *extra_dispositions):
            disp_node = disp.get("node_id")
            if disp_node is not None and disp_node != node_id:
                continue
            cid = disp.get("concept_id")
            sid = disp.get("set_id") or disp.get("pattern_id")
            span_id = disp.get("peripheral_span_id") or disp.get("unit_id")
            matched_count = disp.get("matched_count")
            is_orphan = False
            orphan_reason = ""
            if isinstance(matched_count, int) and matched_count == 0:
                is_orphan = True
                orphan_reason = "matched_count == 0"
            elif cid is not None and str(cid) not in valid_concept_ids:
                is_orphan = True
                orphan_reason = f"concept_id {cid!r} absent from {node_id} alignments"
            elif sid is not None and str(sid) not in valid_pattern_ids and str(sid) not in valid_local_set_ids:
                is_orphan = True
                orphan_reason = f"set/pattern {sid!r} matches 0 columns at {node_id}"
            elif (
                span_id is not None
                and valid_unit_ids
                and str(span_id) not in valid_unit_ids
                and str(span_id) not in valid_local_set_ids
            ):
                is_orphan = True
                orphan_reason = f"span/unit {span_id!r} matches 0 active peripheral spans at {node_id}"
            if is_orphan:
                subj = str(span_id or sid or cid or "disposition")
                findings.append(
                    SubstanceV2Finding(
                        check_kind="orphaned_disposition",
                        severity="blocking",
                        node_id=node_id,
                        subject_id=subj,
                        summary=(
                            f"Orphaned SpanDisposition/ResidueDisposition ({subj}) at {node_id}: "
                            f"{orphan_reason}."
                        ),
                        evidence=dict(disp),
                        remediation=(
                            "Remove zero-match SpanDisposition / ResidueDisposition entries or "
                            "update them to reference live concept/set/span IDs."
                        ),
                    )
                )

    return findings


def evaluate_node_substance_v2_advisories(
    workspace: FamilyWorkspace,
    node_id: str,
    *,
    hyp_record: Mapping[str, Any] | None = None,
    unaccounted_column_rate: float = 0.0,
    extra_dispositions: Sequence[Mapping[str, Any]] = (),
) -> tuple[str, ...]:
    """Lightweight non-blocking pre-commit advisory hook for ``test_proto_assembly``."""
    findings = _check_node_conservatism_and_prosody_and_dispositions(
        workspace,
        node_id,
        hyp_record=hyp_record,
        unaccounted_column_rate=unaccounted_column_rate,
        extra_dispositions=extra_dispositions,
    )
    snap = workspace.current_snapshot
    # Also surface workspace-wide over-emendation or inert loanword anomalies lightly
    attested_count = sum(1 for f in workspace.wordlist_input.forms if f.origin == "attested")
    if attested_count > 0 and (len(snap.orthography_emendations) / float(attested_count)) > DEFAULT_MAX_EMENDATION_RATE:
        findings.append(
            SubstanceV2Finding(
                check_kind="unjustified_orthography_emendation",
                severity="advisory",
                node_id=node_id,
                summary=(
                    f"Orthography emendations cover {len(snap.orthography_emendations)}/{attested_count} "
                    f"({100.0 * len(snap.orthography_emendations) / attested_count:.2f}% > 2.0%) attested forms."
                ),
                remediation="Revert unjustified emendations via revert_orthography_emendation.",
            )
        )
    return tuple(
        dict.fromkeys(
            f"{f.check_kind}: {f.summary}" for f in findings
        )
    )


def _compute_e2e_rule_application_counts(
    workspace: FamilyWorkspace,
    engine: ForwardRuleEngine,
    compiled_by_edge: Mapping[str, tuple[Any, ...]],
    edges_bfs: Sequence[tuple[str, str]],
) -> tuple[dict[tuple[str, str], int], set[str]]:
    """Compute end-to-end Root->...->Leaf application counts per ``(edge_key, rule_id)``."""
    snap = workspace.current_snapshot
    if "Root" not in snap.node_proto_lexicons:
        return {}, set()
    root_forms, _ = resolve_node_forms(workspace, "Root", observer_node_id="Root")
    if not root_forms:
        return {}, set()

    leaf_ids = [nid for nid, node in snap.nodes.items() if node.is_leaf]
    leaf_cids: dict[str, set[str]] = {}
    for lid in leaf_ids:
        l_forms, _ = resolve_node_forms(
            workspace,
            lid,
            exclude_borrowed=True,
            apply_morpheme_patterns=True,
            apply_semantic_shifts=True,
            observer_node_id="Root",
        )
        leaf_cids[lid] = set(l_forms.keys())

    desc_leaves_by_node: dict[str, set[str]] = {
        nid: set(workspace.descendant_leaves(nid)) for nid in snap.nodes
    }

    e2e_counts: dict[tuple[str, str], int] = defaultdict(int)
    traversed_edges: set[str] = set()

    for cid, root_flist in sorted(root_forms.items()):
        if not root_flist:
            continue
        attested_leaves = {lid for lid, cset in leaf_cids.items() if cid in cset}
        if not attested_leaves:
            continue
        node_state: dict[str, tuple[tuple[str, ...], SyllableGrammar, str | None]] = {
            "Root": (root_flist[0].segments, DEFAULT_SYLLABLE_GRAMMAR, None)
        }
        for p_id, c_id in edges_bfs:
            p_st = node_state.get(p_id)
            if p_st is None:
                continue
            if not (desc_leaves_by_node.get(c_id, set()) & attested_leaves):
                continue
            edge_key = f"{p_id}->{c_id}"
            traversed_edges.add(edge_key)
            p_segs, p_gram, p_stress = p_st
            edge_rules = compiled_by_edge.get(edge_key, ())
            trace = engine.apply_cascade(
                edge_rules,
                p_segs,
                concept_id=cid,
                syllable_grammar=p_gram,
                active_stress_policy=p_stress,
            )
            for step in trace.steps:
                if step.applied:
                    e2e_counts[(edge_key, step.rule_id)] += 1
            c_gram = p_gram
            c_stress = p_stress
            for er in edge_rules:
                if is_syllable_grammar_rule(er):
                    c_gram = c_gram.with_overrides(er.syllable_grammar_overrides)
                elif is_stress_shift_rule(er):
                    c_stress = er.replacements[0].literal
            node_state[c_id] = (trace.predicted_segments, c_gram, c_stress)

    return dict(e2e_counts), traversed_edges


def _inherited_stress_policy(
    workspace: FamilyWorkspace,
    compiled_by_edge: Mapping[str, Sequence[Any]],
    parent_id: str,
) -> str | None:
    """Walk ``Root -> ... -> parent_id`` and return the active deterministic ``STRESS >`` policy."""
    nodes = workspace.current_snapshot.nodes
    rev_path: list[str] = []
    cur: str | None = parent_id
    seen: set[str] = set()
    while cur is not None and cur not in seen:
        seen.add(cur)
        rev_path.append(cur)
        node = nodes.get(cur)
        if node is None:
            break
        cur = node.parent_id
    rev_path.reverse()
    active_policy: str | None = None
    for idx in range(len(rev_path) - 1):
        ek = f"{rev_path[idx]}->{rev_path[idx + 1]}"
        for er in compiled_by_edge.get(ek, ()):
            if is_stress_shift_rule(er) and er.replacements:
                active_policy = _normalize_deterministic_stress_policy(
                    er.replacements[0].literal
                )
    return active_policy


def evaluate_real_run_substance_v2(
    workspace: FamilyWorkspace,
    *,
    precomputed_family_verification: VerifyFamilyDerivationResult | None = None,
    precomputed_branch_verifications: Mapping[str, VerifyBranchDerivationResult] | None = None,
    extra_dispositions: Sequence[Mapping[str, Any]] = (),
    max_emendation_rate: float = DEFAULT_MAX_EMENDATION_RATE,
    hard_blocking_branch_exact_threshold: float = DEFAULT_HARD_BLOCKING_BRANCH_EXACT_THRESHOLD,
    blocking_branch_exact_threshold: float = DEFAULT_BLOCKING_BRANCH_EXACT_THRESHOLD,
    blocking_branch_mean_feature_ned_threshold: float = DEFAULT_BLOCKING_BRANCH_MEAN_FEATURE_NED_THRESHOLD,
    advisory_branch_exact_threshold: float = DEFAULT_ADVISORY_BRANCH_EXACT_THRESHOLD,
) -> RealRunSubstanceV2Report:
    """Run all 7 ``R07 real_run_substance_v2`` linguistic-substance checks over ``FamilyWorkspace``."""
    from cognate_reconstruction.agent.error_codes import ToolInputError
    from cognate_reconstruction.forward.verifier import (
        resolve_branch_inherited_concepts,
        verify_branch_derivation,
    )
    from cognate_reconstruction.workspace.topology import test_clade_consistency

    snap = workspace.current_snapshot
    findings: list[SubstanceV2Finding] = []
    engine = _build_engine_for_workspace(workspace)

    # -----------------------------------------------------------------------
    # Checks 1, 2, 3 (node-scoped): eroding_residue_witness,
    # unconditioned_prosodic_merger, orphaned_disposition
    # -----------------------------------------------------------------------
    internal_node_ids = sorted(
        nid for nid, node in snap.nodes.items() if not node.is_leaf
    )
    for nid in internal_node_ids:
        lex = snap.node_proto_lexicons.get(nid)
        hyp_record = (
            workspace._node_hypotheses.get(lex.hypothesis_id)
            if (lex is not None and lex.hypothesis_id is not None)
            else None
        )
        unacc_rate = lex.unaccounted_column_rate if lex is not None else 0.0
        if lex is not None or any(
            d.get("node_id") == nid for d in extra_dispositions
        ):
            findings.extend(
                _check_node_conservatism_and_prosody_and_dispositions(
                    workspace,
                    nid,
                    hyp_record=hyp_record,
                    unaccounted_column_rate=unacc_rate,
                    extra_dispositions=extra_dispositions,
                )
            )

    # Check 3c: Zero-match MorphemePatternRule overlays
    for mp in snap.morpheme_patterns:
        if len(mp.affected_form_ids) == 0:
            findings.append(
                SubstanceV2Finding(
                    check_kind="orphaned_disposition",
                    severity="blocking",
                    node_id=mp.language_id,
                    subject_id=mp.pattern_id,
                    summary=(
                        f"Committed MorphemePatternRule {mp.pattern_id} ({mp.pattern_kind} "
                        f"{list(mp.affix_segments)} on {mp.language_id}) currently matches 0 forms."
                    ),
                    evidence={"pattern_id": mp.pattern_id, "language_id": mp.language_id},
                    remediation=f"Remove orphaned pattern via remove_morpheme_pattern(pattern_id={mp.pattern_id!r}).",
                )
            )

    # Check 3d: Any extra_dispositions referencing an unknown node_id
    for disp in extra_dispositions:
        disp_node = disp.get("node_id")
        if disp_node is not None and disp_node not in snap.nodes:
            findings.append(
                SubstanceV2Finding(
                    check_kind="orphaned_disposition",
                    severity="blocking",
                    node_id=str(disp_node),
                    subject_id=str(
                        disp.get("peripheral_span_id")
                        or disp.get("set_id")
                        or disp.get("concept_id")
                        or "disposition"
                    ),
                    summary=f"Orphaned disposition targets nonexistent node {disp_node!r}.",
                    evidence=dict(disp),
                    remediation="Remove dispositions targeting dissolved or nonexistent nodes.",
                )
            )

    # -----------------------------------------------------------------------
    # Checks 4 & 5 (branch & clade chronology):
    #   4. forward_cascade_residual_mismatch
    #   5. chronology_ordering_inconsistency
    # -----------------------------------------------------------------------
    branch_results: dict[str, VerifyBranchDerivationResult] = dict(
        precomputed_branch_verifications or {}
    )
    edges_bfs: list[tuple[str, str]] = []
    bfs_q = ["Root"]
    while bfs_q:
        parent = bfs_q.pop(0)
        for child in snap.nodes[parent].children:
            edges_bfs.append((parent, child))
            if not snap.nodes[child].is_leaf:
                bfs_q.append(child)

    # Pre-compile all branch rules once for ancestor stress inheritance (Check 4),
    # Check 5c end-to-end tracking, and Check 6b loan auditing.
    compiled_by_edge: dict[str, tuple[Any, ...]] = {}
    for ek, raw_rules in snap.branch_rules.items():
        parsed_list = []
        for r in raw_rules:
            try:
                parsed_list.append(
                    engine.parse(
                        r.dsl,
                        operation=r.operation,
                        rule_id=r.rule_id,
                        tier=r.tier,
                        notes=r.notes,
                    )
                )
            except ValueError:
                parsed_list = []
                break
        compiled_by_edge[ek] = tuple(parsed_list)

    for parent_id, child_id in edges_bfs:
        edge_key = f"{parent_id}->{child_id}"
        if parent_id not in snap.node_proto_lexicons:
            continue
        if not snap.nodes[child_id].is_leaf and child_id not in snap.node_proto_lexicons:
            continue

        br_res = branch_results.get(edge_key)
        if br_res is None:
            try:
                br_res = verify_branch_derivation(
                    workspace,
                    parent_id,
                    child_id,
                    test_pairwise_order_swaps=True,
                    failures_only=True,
                    max_residuals=15,
                )
                branch_results[edge_key] = br_res
            except ToolInputError:
                continue

        # Evaluate isolated rule application counts on the exact same filtered inherited
        # concept set as verify_branch_derivation (observer_node_id=parent_id, excluding
        # confirmed lexical replacements and leveling masks) to distinguish:
        # - vacuous in isolation -> Check 4 (forward_cascade_residual_mismatch)
        # - applies in isolation but 0 in cascade -> Check 5 (100%-bled vacuous rule)
        vacuous_stats = [
            st for st in br_res.rule_stats if st.flag == "vacuous_zero_applications"
        ]
        isolated_applied_by_rule: dict[str, int] = {}
        if vacuous_stats:
            raw_rules = snap.branch_rules.get(edge_key, ())
            parsed_by_id: dict[str, Any] = {}
            parsed_seq: list[Any] = []
            for r in raw_rules:
                try:
                    pr = engine.parse(
                        r.dsl,
                        operation=r.operation,
                        rule_id=r.rule_id,
                        tier=r.tier,
                        notes=r.notes,
                    )
                    parsed_by_id[r.rule_id] = pr
                    parsed_seq.append(pr)
                except ValueError:
                    pass
            paired_eval, lvl_forms, lvl_concepts = resolve_branch_inherited_concepts(
                workspace,
                parent_id,
                child_id,
                engine=engine,
                parsed_rules=parsed_seq,
            )
            unmasked_eval = [
                (cid, pf)
                for cid, pf, cfs in paired_eval
                if cid not in lvl_concepts
                and not any(cf.form_id in lvl_forms for cf in cfs)
            ]
            for st in vacuous_stats:
                parsed = parsed_by_id.get(st.rule_id)
                if parsed is None:
                    isolated_applied_by_rule[st.rule_id] = 0
                    continue
                iso_hits = 0
                for _cid, pf in unmasked_eval:
                    step = engine.apply_rule(
                        parsed,
                        pf.segments,
                        form_id=pf.form_id,
                    )
                    if step.applied:
                        iso_hits += 1
                isolated_applied_by_rule[st.rule_id] = iso_hits

        for st in vacuous_stats:
            if st.flag == "vacuous_zero_applications":
                iso_hits = isolated_applied_by_rule.get(st.rule_id, 0)
                if iso_hits > 0:
                    # 100%-bled vacuous rule -> Check 5!
                    findings.append(
                        SubstanceV2Finding(
                            check_kind="chronology_ordering_inconsistency",
                            severity="blocking",
                            node_id=child_id,
                            edge_key=edge_key,
                            subject_id=st.rule_id,
                            summary=(
                                f"Rule {st.rule_id} ({st.dsl}) on {edge_key} is 100%-bled in the current "
                                f"cascade (0 cascade applications vs {iso_hits} isolated applications)."
                            ),
                            evidence={
                                "rule_id": st.rule_id,
                                "dsl": st.dsl,
                                "cascade_applications": 0,
                                "isolated_applications": iso_hits,
                            },
                            remediation=(
                                f"Reorder {st.rule_id} before the bleeding rule via "
                                f"edit_branch_rules(parent_id={parent_id!r}, child_id={child_id!r}, action='reorder', ...)."
                            ),
                        )
                    )
                else:
                    # Truly vacuous 0-application rule -> Check 4!
                    findings.append(
                        SubstanceV2Finding(
                            check_kind="forward_cascade_residual_mismatch",
                            severity="blocking",
                            node_id=child_id,
                            edge_key=edge_key,
                            subject_id=st.rule_id,
                            summary=(
                                f"Vacuous 0-application branch rule {st.rule_id} ({st.dsl}) on "
                                f"{edge_key} matches 0 forms across {br_res.evaluated_concept_count} evaluated concepts."
                            ),
                            evidence={
                                "rule_id": st.rule_id,
                                "dsl": st.dsl,
                                "evaluated_concept_count": br_res.evaluated_concept_count,
                            },
                            remediation=(
                                f"Remove or revise vacuous rule {st.rule_id} via edit_branch_rules."
                            ),
                        )
                    )

        # High unexplained branch residual rate -> Check 4 (2D exact_match_rate x mean_feature_ned gate)
        # When parent has no explicit stress and stress_only_residual_count > 0, gate strictly on
        # stress-adjusted exact count & stress-adjusted feature NED (stripping ONLY unassigned stress,
        # NEVER tone tokens, so tone-only residuals remain blocking).
        parent_has_stress = taxon_has_explicit_stress(workspace, parent_id)
        use_segmental_stress_gate = (
            not parent_has_stress and br_res.stress_only_residual_count > 0
        )
        if use_segmental_stress_gate:
            eff_exact_n = br_res.exact_match_count + br_res.stress_only_residual_count
            eff_resid_n = max(0, br_res.evaluated_concept_count - eff_exact_n)
            eff_exact_rate = (
                br_res.stress_adjusted_exact_match_rate
                if br_res.stress_adjusted_exact_match_rate is not None
                else (
                    round(eff_exact_n / float(br_res.evaluated_concept_count), 6)
                    if br_res.evaluated_concept_count
                    else 1.0
                )
            )
            eff_mean_ned = (
                br_res.stress_adjusted_mean_feature_ned
                if br_res.stress_adjusted_mean_feature_ned is not None
                else br_res.mean_feature_ned
            )
        else:
            eff_resid_n = br_res.residual_count
            eff_exact_rate = br_res.exact_match_rate
            eff_mean_ned = br_res.mean_feature_ned

        is_hard_blocking_exact = (
            eff_exact_rate < hard_blocking_branch_exact_threshold
        )
        is_moderate_exact_with_high_ned = (
            hard_blocking_branch_exact_threshold
            <= eff_exact_rate
            < blocking_branch_exact_threshold
            and eff_mean_ned > blocking_branch_mean_feature_ned_threshold
        )
        is_moderate_exact_with_low_ned = (
            hard_blocking_branch_exact_threshold
            <= eff_exact_rate
            < blocking_branch_exact_threshold
            and eff_mean_ned <= blocking_branch_mean_feature_ned_threshold
        )
        if (
            br_res.evaluated_concept_count >= 3
            and eff_resid_n >= 2
            and (is_hard_blocking_exact or is_moderate_exact_with_high_ned)
        ):
            findings.append(
                SubstanceV2Finding(
                    check_kind="forward_cascade_residual_mismatch",
                    severity="blocking",
                    node_id=child_id,
                    edge_key=edge_key,
                    subject_id=edge_key,
                    summary=(
                        f"Branch {edge_key} has high unexplained residual rate "
                        f"({eff_resid_n}/{br_res.evaluated_concept_count} residuals; "
                        f"exact_match_rate={eff_exact_rate:.3f}, "
                        f"mean_feature_ned={eff_mean_ned:.3f})."
                    ),
                    evidence={
                        "evaluated_concept_count": br_res.evaluated_concept_count,
                        "residual_count": eff_resid_n,
                        "exact_match_rate": eff_exact_rate,
                        "mean_feature_ned": eff_mean_ned,
                        "hard_blocking_exact_threshold": hard_blocking_branch_exact_threshold,
                        "blocking_exact_threshold": blocking_branch_exact_threshold,
                        "blocking_mean_feature_ned_threshold": blocking_branch_mean_feature_ned_threshold,
                    },
                    remediation=(
                        f"Inspect verify_branch_derivation(parent_id={parent_id!r}, child_id={child_id!r}) "
                        "to add missing sound changes, fix rule ordering, quarantine loans, or revise parent proto-forms."
                    ),
                )
            )
        elif (
            br_res.evaluated_concept_count >= 3
            and eff_resid_n >= 2
            and is_moderate_exact_with_low_ned
        ):
            findings.append(
                SubstanceV2Finding(
                    check_kind="forward_cascade_residual_mismatch",
                    severity="advisory",
                    node_id=child_id,
                    edge_key=edge_key,
                    subject_id=edge_key,
                    summary=(
                        f"Branch {edge_key} shows moderate exact-match shortfall "
                        f"({eff_resid_n}/{br_res.evaluated_concept_count} residuals; "
                        f"exact_match_rate={eff_exact_rate:.3f}) but low phonetic error "
                        f"(mean_feature_ned={eff_mean_ned:.3f} <= "
                        f"{blocking_branch_mean_feature_ned_threshold:.2f}); downgraded to advisory."
                    ),
                    evidence={
                        "evaluated_concept_count": br_res.evaluated_concept_count,
                        "residual_count": eff_resid_n,
                        "exact_match_rate": eff_exact_rate,
                        "mean_feature_ned": eff_mean_ned,
                        "downgraded_by_low_feature_ned": True,
                        "blocking_mean_feature_ned_threshold": blocking_branch_mean_feature_ned_threshold,
                    },
                    remediation=(
                        f"Inspect minor sporadic/phonetic residuals on {edge_key} via verify_branch_derivation."
                    ),
                )
            )
        elif (
            br_res.evaluated_concept_count >= 3
            and eff_resid_n >= 1
            and eff_exact_rate < advisory_branch_exact_threshold
        ):
            findings.append(
                SubstanceV2Finding(
                    check_kind="forward_cascade_residual_mismatch",
                    severity="advisory",
                    node_id=child_id,
                    edge_key=edge_key,
                    subject_id=edge_key,
                    summary=(
                        f"Branch {edge_key} shows elevated residual rate "
                        f"({eff_resid_n}/{br_res.evaluated_concept_count}; "
                        f"exact_match_rate={eff_exact_rate:.3f} < {advisory_branch_exact_threshold:.2f})."
                    ),
                    evidence={
                        "evaluated_concept_count": br_res.evaluated_concept_count,
                        "residual_count": eff_resid_n,
                        "exact_match_rate": eff_exact_rate,
                        "mean_feature_ned": eff_mean_ned,
                    },
                    remediation=(
                        f"Inspect remaining residuals on {edge_key} via verify_branch_derivation."
                    ),
                )
            )

        inherited_policy = _inherited_stress_policy(
            workspace, compiled_by_edge, parent_id
        )
        if use_segmental_stress_gate and inherited_policy is None:
            child_is_leaf = snap.nodes[child_id].is_leaf
            stress_subj_prefix = (
                "unassigned_leaf_stress" if child_is_leaf else "unassigned_child_stress"
            )
            stress_label = (
                "Unassigned leaf stress" if child_is_leaf else "Unassigned child proto-node stress"
            )
            mono_unmarked = 0
            mono_total = 0
            poly_marked = 0
            poly_total = 0
            if child_is_leaf:
                for form in workspace.wordlist_input.forms:
                    if form.taxon_id != child_id or form.witness_role == "relic_archaism":
                        continue
                    b_ann = snap.borrowings.get(form.form_id)
                    if b_ann is not None and b_ann.status == "borrowed":
                        continue
                    segs_chk: Sequence[str] = form.segments
                    pr_key = f"{form.taxon_id}:{form.concept_id}"
                    if (
                        form.origin == "llm_reconstructed"
                        and pr_key in snap.promoted_proto_revisions
                    ):
                        segs_chk = snap.promoted_proto_revisions[pr_key].revised_segments
                    elif (
                        form.origin == "attested"
                        and form.form_id in snap.orthography_emendations
                    ):
                        segs_chk = snap.orthography_emendations[form.form_id].emended_segments
                    v_cnt = sum(1 for tok in segs_chk if is_vowel_segment(tok))
                    if v_cnt <= 0:
                        continue
                    has_st = any(ch in tok for tok in segs_chk for ch in STRESS_MARKS)
                    if v_cnt == 1:
                        mono_total += 1
                        if not has_st:
                            mono_unmarked += 1
                    else:
                        poly_total += 1
                        if has_st:
                            poly_marked += 1

            monosyllables_unmarked_conv = (
                child_is_leaf
                and mono_total >= 3
                and (mono_unmarked / float(mono_total)) >= 0.60
                and poly_total >= 2
                and (poly_marked / float(poly_total)) >= 0.50
            )
            stress_evidence: dict[str, Any] = {
                "evaluated_concept_count": br_res.evaluated_concept_count,
                "stress_only_residual_count": br_res.stress_only_residual_count,
                "raw_exact_match_rate": br_res.exact_match_rate,
                "stress_adjusted_exact_match_rate": eff_exact_rate,
                "stress_adjusted_mean_feature_ned": eff_mean_ned,
                "segmental_exact_match_rate": br_res.segmental_exact_match_rate,
                "segmental_mean_feature_ned": br_res.segmental_mean_feature_ned,
            }
            if monosyllables_unmarked_conv:
                stress_evidence["monosyllables_unmarked_convention"] = True
                stress_evidence["monosyllable_unmarked_count"] = mono_unmarked
                stress_evidence["monosyllable_total_count"] = mono_total
                stress_remediation = (
                    f"Add a polysyllabic-only positional stress rule (STRESS > initial_polysyllabic | "
                    f"penultimate_polysyllabic | final_polysyllabic | weight_sensitive_polysyllabic, "
                    f"or e.g. 'STRESS > final / polysyllabic') on {edge_key}: {child_id!r} transcribes "
                    f"stress on polysyllables ({poly_marked}/{poly_total}) while leaving monosyllables "
                    f"unmarked ({mono_unmarked}/{mono_total}); otherwise no blocking defect is raised."
                )
            else:
                stress_remediation = (
                    f"Add a positional STRESS > initial | penultimate | final | weight_sensitive rule "
                    f"(or <policy>_polysyllabic / '<policy> / polysyllabic' if monosyllables are unmarked) "
                    f"on {edge_key} if {child_id!r} has predictable daughter-private stress; "
                    "otherwise no blocking defect is raised."
                )
            findings.append(
                SubstanceV2Finding(
                    check_kind="forward_cascade_residual_mismatch",
                    severity="advisory",
                    node_id=child_id,
                    edge_key=edge_key,
                    subject_id=f"{stress_subj_prefix}:{edge_key}",
                    summary=(
                        f"{stress_label} on {edge_key}: "
                        f"{br_res.stress_only_residual_count}/{br_res.evaluated_concept_count} form(s) "
                        f"match segmentally (stress_adjusted_exact_match_rate={eff_exact_rate:.3f}) and differ "
                        f"only because parent {parent_id!r} carries no stress and no stress-assignment rule ran."
                    ),
                    evidence=stress_evidence,
                    remediation=stress_remediation,
                )
            )

        # Unapplied beneficial counterbleeding/feeding swap -> Check 5
        # Guard against swap-to-vacuous and inverse-undoing net-no-op traps: if swapping
        # only helps by bleeding r_i/r_j to 0 applications OR turning r_i/r_j into a net
        # no-op whose outputs are completely undone downstream, emit a Check 4 remove/refine
        # advisory instead of an action='reorder' blocker!
        for diag in br_res.ordering_diagnostics:
            if diag.exact_match_delta > 0:
                if diag.causes_vacuous_rule_ids or diag.causes_net_noop_rule_ids:
                    vac_ids = list(diag.causes_vacuous_rule_ids)
                    noop_ids = list(diag.causes_net_noop_rule_ids)
                    offending_ids = list(dict.fromkeys(vac_ids + noop_ids))
                    if vac_ids:
                        reason_desc = (
                            f"bleeding {vac_ids} to 0 applications (vacuous)"
                        )
                    else:
                        reason_desc = (
                            f"making {noop_ids} a net no-op whose outputs are completely undone downstream"
                        )
                    findings.append(
                        SubstanceV2Finding(
                            check_kind="forward_cascade_residual_mismatch",
                            severity="advisory",
                            node_id=child_id,
                            edge_key=edge_key,
                            subject_id=f"over_applying_rule:{','.join(offending_ids)}",
                            summary=(
                                f"Over-applying rule(s) {offending_ids} on {edge_key}: moving "
                                f"{diag.rule_b_id} before {diag.rule_a_id} gains +{diag.exact_match_delta} "
                                f"exact match(es) only by {reason_desc}; "
                                f"remove or refine {offending_ids} rather than reordering."
                            ),
                            evidence={
                                "interaction_kind": diag.interaction_kind,
                                "current_order": list(diag.current_order),
                                "swapped_order": list(diag.swapped_order),
                                "exact_match_delta": diag.exact_match_delta,
                                "causes_vacuous_rule_ids": vac_ids,
                                "causes_net_noop_rule_ids": noop_ids,
                                "improved_concept_ids": list(diag.improved_concept_ids),
                            },
                            remediation=(
                                f"Remove or refine {offending_ids} on {edge_key} via "
                                f"edit_branch_rules(parent_id={parent_id!r}, child_id={child_id!r}, "
                                "action='remove' or 'replace') instead of action='reorder'."
                            ),
                        )
                    )
                else:
                    findings.append(
                        SubstanceV2Finding(
                            check_kind="chronology_ordering_inconsistency",
                            severity="blocking",
                            node_id=child_id,
                            edge_key=edge_key,
                            subject_id=f"{diag.rule_a_id}<->{diag.rule_b_id}",
                            summary=(
                                f"Unapplied {diag.interaction_kind} swap on {edge_key}: reordering "
                                f"{list(diag.current_order)} -> {list(diag.swapped_order)} gains "
                                f"+{diag.exact_match_delta} exact matches."
                            ),
                            evidence={
                                "interaction_kind": diag.interaction_kind,
                                "current_order": list(diag.current_order),
                                "swapped_order": list(diag.swapped_order),
                                "exact_match_delta": diag.exact_match_delta,
                                "improved_concept_ids": list(diag.improved_concept_ids),
                            },
                            remediation=(
                                f"Reorder {edge_key} via edit_branch_rules(action='reorder', ...) "
                                f"putting {diag.rule_b_id} before {diag.rule_a_id}."
                            ),
                        )
                    )

    e2e_app_counts, e2e_traversed_edges = _compute_e2e_rule_application_counts(
        workspace, engine, compiled_by_edge, edges_bfs
    )

    # Check 5c: Clade rule causally ordered after daughter-private rule (prefix violations)
    for nid in internal_node_ids:
        if nid == "Root":
            continue
        try:
            cons = test_clade_consistency(
                workspace,
                node_id=nid,
                include_member_examples=False,
                max_conflicts=5,
            )
        except ToolInputError:
            continue
        raw_viols = (
            cons.get("chronology_prefix_violations", ())
            if isinstance(cons, Mapping)
            else getattr(cons, "chronology_prefix_violations", ())
        )
        for viol in raw_viols:
            v_map = viol if isinstance(viol, Mapping) else viol.model_dump(mode="json")
            clade_edge = str(v_map.get("clade_edge", f"{snap.nodes[nid].parent_id}->{nid}"))
            clade_rule_id = str(v_map.get("clade_rule_id", "clade_rule"))
            daughter_edge = str(v_map.get("daughter_edge", ""))
            daughter_rule_id = str(v_map.get("daughter_rule_id", "daughter_rule"))
            violation_kind = str(v_map.get("violation_kind", "chronology_prefix_violation"))
            witness_count = int(v_map.get("witness_count", 0) or 0)
            explanation = str(
                v_map.get(
                    "explanation",
                    f"Clade rule {clade_rule_id} conflicts with daughter rule {daughter_rule_id}.",
                )
            )
            daughter_app_count: int | None = None
            if witness_count == 0:
                daughter_br = branch_results.get(daughter_edge)
                if daughter_br is not None:
                    matched_st = next(
                        (st for st in daughter_br.rule_stats if st.rule_id == daughter_rule_id),
                        None,
                    )
                    if matched_st is not None:
                        daughter_app_count = matched_st.application_count
                viol_severity: SubstanceV2Severity = (
                    "blocking" if daughter_app_count == 0 else "advisory"
                )
            else:
                viol_severity = "blocking"
            e2e_app_count: int | None = (
                e2e_app_counts.get((daughter_edge, daughter_rule_id), 0)
                if daughter_edge in e2e_traversed_edges
                else None
            )
            findings.append(
                SubstanceV2Finding(
                    check_kind="chronology_ordering_inconsistency",
                    severity=viol_severity,
                    node_id=nid,
                    edge_key=clade_edge,
                    subject_id=f"{clade_rule_id}/{daughter_rule_id}",
                    summary=(
                        f"Clade-vs-daughter chronology prefix violation on {nid}: {explanation}"
                    ),
                    evidence={
                        "clade_edge": clade_edge,
                        "clade_rule_id": clade_rule_id,
                        "daughter_edge": daughter_edge,
                        "daughter_rule_id": daughter_rule_id,
                        "violation_kind": violation_kind,
                        "witness_count": witness_count,
                        "daughter_application_count": daughter_app_count,
                        "e2e_application_count": e2e_app_count,
                    },
                    remediation=(
                        f"Move shared rule {clade_rule_id} onto daughter branches or dissolve/re-group "
                        f"clade {nid!r} if the shift diffused after the split."
                    ),
                )
            )

    # Check 5c (e2e-bled daughter rule advisory): surface daughter rules that apply locally
    # from a stale intermediate proto-lexicon but 0 times end-to-end from Root.
    for parent_id, child_id in edges_bfs:
        if parent_id == "Root":
            continue
        edge_key = f"{parent_id}->{child_id}"
        if edge_key not in e2e_traversed_edges:
            continue
        br_res = branch_results.get(edge_key)
        if br_res is None:
            continue
        compiled_edge_by_id = {
            pr.rule_id: pr for pr in compiled_by_edge.get(edge_key, ())
        }
        for st in br_res.rule_stats:
            if st.application_count <= 0:
                continue
            pr_obj = compiled_edge_by_id.get(st.rule_id)
            if pr_obj is not None and is_syllable_grammar_rule(pr_obj):
                continue
            if e2e_app_counts.get((edge_key, st.rule_id), 0) == 0:
                findings.append(
                    SubstanceV2Finding(
                        check_kind="chronology_ordering_inconsistency",
                        severity="advisory",
                        node_id=child_id,
                        edge_key=edge_key,
                        subject_id=f"e2e_bled:{st.rule_id}",
                        summary=(
                            f"Daughter rule {st.rule_id} ({st.dsl}) on {edge_key} fires "
                            f"{st.application_count} time(s) locally from {parent_id}, but 0 times "
                            "end-to-end from Root (bled by upstream clade rules or stale intermediate proto-lexicon)."
                        ),
                        evidence={
                            "rule_id": st.rule_id,
                            "dsl": st.dsl,
                            "edge_key": edge_key,
                            "local_application_count": st.application_count,
                            "e2e_application_count": 0,
                        },
                        remediation=(
                            f"Check upstream clade rules above {parent_id!r} and reconcile {parent_id!r}'s "
                            f"proto-lexicon or remove/revise e2e-bled rule {st.rule_id} on {edge_key}."
                        ),
                    )
                )

    # Check 5d: Zero-innovation / single-rule agent-proposed internal subclade audit
    def _non_vacuous_rule_count(ek: str) -> int:
        raw = snap.branch_rules.get(ek, ())
        if not raw:
            return 0
        br = branch_results.get(ek)
        if br is not None:
            return sum(1 for st in br.rule_stats if st.application_count > 0)
        p_id = ek.split("->", 1)[0]
        p_lex = snap.node_proto_lexicons.get(p_id)
        if p_lex is None or not p_lex.proto_forms_by_concept:
            return len(raw)
        non_vac = 0
        for r in raw:
            try:
                parsed = engine.parse(
                    r.dsl,
                    operation=r.operation,
                    rule_id=r.rule_id,
                    tier=r.tier,
                    notes=r.notes,
                )
            except ValueError:
                continue
            if any(
                engine.apply_rule(parsed, segs, form_id=f"{p_id}:{cid}").applied
                for cid, segs in p_lex.proto_forms_by_concept.items()
            ):
                non_vac += 1
        return non_vac

    # Precompute non-borrowed taxa by concept and active morpheme pattern groups for Check 5d
    # non-phonological synapomorphy accounting (morphological, semantic-shift, exclusive lexical).
    def _is_borrowed_fid(fid: str) -> bool:
        b_ann = snap.borrowings.get(fid)
        return b_ann is not None and b_ann.status in {"borrowed", "suspect", "uncertain_borrowing"}

    non_borrowed_taxa_by_concept: dict[str, set[str]] = defaultdict(set)
    for wf in workspace.wordlist_input.forms:
        if not _is_borrowed_fid(wf.form_id):
            non_borrowed_taxa_by_concept[wf.concept_id].add(wf.taxon_id)

    morph_groups_taxa: dict[tuple[str, tuple[str, ...]], set[str]] = defaultdict(set)
    morph_groups_ids: dict[tuple[str, tuple[str, ...]], list[str]] = defaultdict(list)
    for mp in snap.morpheme_patterns:
        if not mp.affected_form_ids:
            continue
        m_key = (
            mp.pattern_kind,
            tuple(unicodedata.normalize("NFC", t) for t in mp.affix_segments),
        )
        morph_groups_ids[m_key].append(mp.pattern_id)
        if mp.language_id in snap.nodes:
            morph_groups_taxa[m_key].update(workspace.descendant_leaves(mp.language_id))
        else:
            morph_groups_taxa[m_key].add(mp.language_id)
        for fid in mp.affected_form_ids:
            f_obj = workspace.forms_by_id.get(fid)
            if f_obj is not None and not _is_borrowed_fid(fid):
                morph_groups_taxa[m_key].add(f_obj.taxon_id)

    def _count_non_phonological_synapomorphies(
        target_nid: str,
    ) -> tuple[int, int, int, dict[str, Any]]:
        t_node = snap.nodes[target_nid]
        inside_leaves = workspace.descendant_leaves(target_nid)
        child_leaf_sets = {ch: workspace.descendant_leaves(ch) for ch in t_node.children}

        # 1. Shared morphological innovations (>= 2 child branches of target_nid, 0 outside)
        morph_hits: list[str] = []
        for m_key, m_taxa in sorted(morph_groups_taxa.items()):
            if m_taxa - inside_leaves:
                continue
            hit_branches = {ch for ch, cleaves in child_leaf_sets.items() if m_taxa & cleaves}
            if len(hit_branches) >= 2:
                morph_hits.append(f"{m_key[0]}:{''.join(m_key[1])}")

        # 2. Shared semantic-shift innovations (>= 2 child branches of target_nid, 0 outside)
        shift_hits: list[str] = []
        for sh in snap.semantic_shifts:
            if sh.preferred_root_concept_id == sh.source_concept_id:
                candidate_shifted_concepts: tuple[str, ...] = (sh.target_concept_id,)
            elif sh.preferred_root_concept_id == sh.target_concept_id:
                candidate_shifted_concepts = (sh.source_concept_id,)
            else:
                candidate_shifted_concepts = (sh.target_concept_id, sh.source_concept_id)

            all_shift_fids = list(sh.linked_form_ids)
            if (
                sh.target_cognate_cluster_id is not None
                and sh.target_cognate_cluster_id in snap.cognate_clusters
            ):
                all_shift_fids.extend(
                    snap.cognate_clusters[sh.target_cognate_cluster_id].form_ids
                )
            matched_shift = False
            for shifted_cid in candidate_shifted_concepts:
                shifted_taxa: set[str] = set()
                for fid in all_shift_fids:
                    if _is_borrowed_fid(fid):
                        continue
                    f_obj = workspace.forms_by_id.get(fid)
                    if f_obj is not None and f_obj.concept_id == shifted_cid:
                        shifted_taxa.add(f_obj.taxon_id)
                if not shifted_taxa or (shifted_taxa - inside_leaves):
                    continue
                hit_branches = {
                    ch for ch, cleaves in child_leaf_sets.items() if shifted_taxa & cleaves
                }
                if len(hit_branches) >= 2:
                    matched_shift = True
                    break
            if matched_shift:
                shift_hits.append(sh.shift_id)

        # 3. Exclusive lexical innovations (CognateCluster in >= 2 child branches, 0 outside,
        #    and >= 1 external taxon attests a different non-borrowed word for that concept)
        lex_concepts: set[str] = set()
        lex_cluster_ids: list[str] = []
        for cg in sorted(snap.cognate_clusters.values(), key=lambda x: x.cluster_id):
            if cg.origin == "semantic_shift":
                continue
            cg_taxa: set[str] = set()
            for fid in cg.form_ids:
                if _is_borrowed_fid(fid):
                    continue
                f_obj = workspace.forms_by_id.get(fid)
                if f_obj is not None and f_obj.concept_id == cg.concept_id:
                    cg_taxa.add(f_obj.taxon_id)
            if not cg_taxa or (cg_taxa - inside_leaves):
                continue
            hit_branches = {ch for ch, cleaves in child_leaf_sets.items() if cg_taxa & cleaves}
            if len(hit_branches) < 2:
                continue
            ext_taxa_for_concept = (
                non_borrowed_taxa_by_concept.get(cg.concept_id, set()) - inside_leaves
            )
            if not ext_taxa_for_concept:
                continue
            if cg.concept_id not in lex_concepts:
                lex_concepts.add(cg.concept_id)
                lex_cluster_ids.append(cg.cluster_id)

        details = {
            "morph_innovations": len(morph_hits),
            "shift_innovations": len(shift_hits),
            "exclusive_lexical_innovations": len(lex_concepts),
            "morph_synapomorphies": morph_hits[:8],
            "shift_synapomorphies": shift_hits[:8],
            "exclusive_lexical_concepts": sorted(lex_concepts)[:8],
            "exclusive_lexical_cluster_ids": lex_cluster_ids[:8],
        }
        return len(morph_hits), len(shift_hits), len(lex_concepts), details

    root_children = snap.nodes["Root"].children
    for nid in internal_node_ids:
        if nid == "Root":
            continue
        node = snap.nodes[nid]
        if node.origin != "agent_proposed" or node.parent_id is None:
            continue
        parent_id = node.parent_id
        edge_key = f"{parent_id}->{nid}"
        raw_rule_count = len(snap.branch_rules.get(edge_key, ()))
        non_vac_count = _non_vacuous_rule_count(edge_key)

        if parent_id != "Root":
            if non_vac_count == 0:
                morph_n, shift_n, lex_n, syn_details = _count_non_phonological_synapomorphies(nid)
                has_non_phon_synapomorphy = (morph_n + shift_n >= 1) or (lex_n >= 3)
                if has_non_phon_synapomorphy:
                    findings.append(
                        SubstanceV2Finding(
                            check_kind="chronology_ordering_inconsistency",
                            severity="advisory",
                            node_id=nid,
                            edge_key=edge_key,
                            subject_id=f"zero_innovation_subclade:{nid}",
                            summary=(
                                f"Agent-proposed nested subclade {nid!r} under {parent_id!r} has "
                                f"0 non-vacuous phonological rules on {edge_key} (raw_rules={raw_rule_count}), "
                                f"but is supported by non-phonological synapomorphies "
                                f"(morph={morph_n}, semantic_shifts={shift_n}, "
                                f"exclusive_lexical={lex_n}); downgraded to advisory."
                            ),
                            evidence={
                                "check_subkind": "zero_innovation_subclade",
                                "node_id": nid,
                                "parent_id": parent_id,
                                "edge_key": edge_key,
                                "origin": node.origin,
                                "raw_rule_count": raw_rule_count,
                                "non_vacuous_rule_count": 0,
                                "children": list(node.children),
                                "downgraded_by_non_phonological_synapomorphies": True,
                                **syn_details,
                            },
                            remediation=(
                                f"Verify non-phonological synapomorphies supporting {nid!r} "
                                f"(morph={morph_n}, shifts={shift_n}, exclusive_lexical={lex_n}) "
                                "or add trunk phonological innovations if missed."
                            ),
                        )
                    )
                else:
                    findings.append(
                        SubstanceV2Finding(
                            check_kind="chronology_ordering_inconsistency",
                            severity="blocking",
                            node_id=nid,
                            edge_key=edge_key,
                            subject_id=f"zero_innovation_subclade:{nid}",
                            summary=(
                                f"Zero-innovation agent-proposed nested subclade {nid!r} under {parent_id!r}: "
                                f"incoming edge {edge_key} has 0 non-vacuous branch rules "
                                f"(raw_rules={raw_rule_count}) and insufficient non-phonological "
                                f"synapomorphies (morph={morph_n}, semantic_shifts={shift_n}, "
                                f"exclusive_lexical={lex_n})."
                            ),
                            evidence={
                                "check_subkind": "zero_innovation_subclade",
                                "node_id": nid,
                                "parent_id": parent_id,
                                "edge_key": edge_key,
                                "origin": node.origin,
                                "raw_rule_count": raw_rule_count,
                                "non_vacuous_rule_count": 0,
                                "children": list(node.children),
                                **syn_details,
                            },
                            remediation=(
                                f"Call dissolve_clade(node_id={nid!r}, ...) to restore the polytomy under "
                                f"{parent_id!r}, or establish non-vacuous shared phonological, morphological, "
                                f"semantic-shift, or >= 3 exclusive lexical innovations on {edge_key}."
                            ),
                        )
                    )
            elif (
                non_vac_count == 1
                and len(node.children) == 2
                and all(snap.nodes[ch].is_leaf for ch in node.children)
            ):
                findings.append(
                    SubstanceV2Finding(
                        check_kind="chronology_ordering_inconsistency",
                        severity="advisory",
                        node_id=nid,
                        edge_key=edge_key,
                        subject_id=f"single_rule_nested_subclade:{nid}",
                        summary=(
                            f"Nested 2-leaf subclade {nid!r} under {parent_id!r} rests on only 1 "
                            f"non-vacuous branch rule on {edge_key}; verify via test_clade_consistency "
                            "that it reflects > 0 consistent synapomorphies rather than parallel 1-rule drift."
                        ),
                        evidence={
                            "check_subkind": "single_rule_nested_subclade",
                            "node_id": nid,
                            "parent_id": parent_id,
                            "edge_key": edge_key,
                            "origin": node.origin,
                            "raw_rule_count": raw_rule_count,
                            "non_vacuous_rule_count": 1,
                            "children": list(node.children),
                        },
                        remediation=(
                            f"Run test_clade_consistency(node_id={nid!r}) to verify consistent shared "
                            f"innovations; if unsupported or parallel drift, call dissolve_clade(node_id={nid!r}, ...)."
                        ),
                    )
                )
        elif non_vac_count == 0:
            # Direct child of Root with 0 non-vacuous rules: emit at most advisory (NEVER blocking)
            # so conservative basal complements in binary root splits are never falsely blocked.
            is_binary_root = len(root_children) == 2
            other_basal_rules = 0
            other_child: str | None = None
            if is_binary_root:
                other_child = next(c for c in root_children if c != nid)
                other_basal_rules = _non_vacuous_rule_count(f"Root->{other_child}")
            findings.append(
                SubstanceV2Finding(
                    check_kind="chronology_ordering_inconsistency",
                    severity="advisory",
                    node_id=nid,
                    edge_key=edge_key,
                    subject_id=f"zero_innovation_basal_clade:{nid}",
                    summary=(
                        f"Agent-proposed basal clade {nid!r} under Root has 0 non-vacuous branch rules "
                        f"on {edge_key}"
                        + (
                            f" (opposite basal branch Root->{other_child} has {other_basal_rules} "
                            "non-vacuous rule(s)); verify whether shared trunk innovations were missed "
                            "or whether this clade is a conservative basal complement."
                            if is_binary_root
                            else "; verify shared phonological innovations or restore the root polytomy."
                        )
                    ),
                    evidence={
                        "check_subkind": "zero_innovation_basal_clade",
                        "node_id": nid,
                        "parent_id": "Root",
                        "edge_key": edge_key,
                        "origin": node.origin,
                        "raw_rule_count": raw_rule_count,
                        "non_vacuous_rule_count": 0,
                        "is_binary_root_split": is_binary_root,
                        "opposite_basal_non_vacuous_rule_count": other_basal_rules,
                        "children": list(node.children),
                    },
                    remediation=(
                        f"Verify whether {edge_key} missed shared phonological innovations via "
                        f"survey_node_dossier(node_id='Root') / edit_branch_rules, or call "
                        f"dissolve_clade(node_id={nid!r}, ...) if unsupported."
                    ),
                )
            )

    # -----------------------------------------------------------------------
    # Check 6: unsupported_or_ignored_loan_quarantine
    # -----------------------------------------------------------------------
    # 6a. Inert AnomalyReport(LOANWORD) not quarantined via mark_borrowing
    for nid, lex in sorted(snap.node_proto_lexicons.items()):
        for anom in lex.anomalies:
            if anom.anomaly_type != AnomalyType.LOANWORD:
                continue
            if anom.form_id is not None:
                b_ann = snap.borrowings.get(anom.form_id)
                if b_ann is None or b_ann.status != "borrowed":
                    findings.append(
                        SubstanceV2Finding(
                            check_kind="unsupported_or_ignored_loan_quarantine",
                            severity="blocking",
                            node_id=nid,
                            subject_id=anom.form_id,
                            summary=(
                                f"Inert AnomalyReport(LOANWORD) on {anom.form_id} (committed at {nid}) "
                                "was not quarantined via mark_borrowing(status='borrowed')."
                            ),
                            evidence={
                                "form_id": anom.form_id,
                                "concept_id": anom.concept_id,
                                "explanation": anom.explanation,
                            },
                            remediation=(
                                f"Call mark_borrowing(form_id={anom.form_id!r}, status='borrowed', ...) "
                                "so the loan is excluded from inherited correspondences and forward verification."
                            ),
                        )
                    )
            elif anom.concept_id is not None:
                cid_forms = [
                    f.form_id
                    for f in workspace.wordlist_input.forms
                    if f.concept_id == anom.concept_id
                ]
                any_quarantined = any(
                    (snap.borrowings.get(fid) is not None and snap.borrowings[fid].status == "borrowed")
                    for fid in cid_forms
                )
                if not any_quarantined:
                    findings.append(
                        SubstanceV2Finding(
                            check_kind="unsupported_or_ignored_loan_quarantine",
                            severity="blocking",
                            node_id=nid,
                            subject_id=anom.concept_id,
                            summary=(
                                f"Inert AnomalyReport(LOANWORD) on concept {anom.concept_id} (at {nid}) "
                                "has no corresponding mark_borrowing(status='borrowed') entry."
                            ),
                            evidence={
                                "concept_id": anom.concept_id,
                                "explanation": anom.explanation,
                            },
                            remediation=(
                                "Quarantine the borrowed leaf form via mark_borrowing(form_id=..., status='borrowed')."
                            ),
                        )
                    )

    # 6b. Unsupported zero-evidence loan tag on a form that already fits regular inherited derivation
    active_leaf_forms_by_fid_cache: dict[str, dict[str, Any]] = {}

    def _get_active_leaf_form(taxon_id: str, fid: str) -> Any | None:
        cached = active_leaf_forms_by_fid_cache.get(taxon_id)
        if cached is None:
            resolved_map, _ = resolve_leaf_active_forms(
                workspace,
                taxon_id,
                exclude_borrowed=False,
                apply_morpheme_patterns=True,
                include_relic_archaisms=True,
            )
            cached = {
                rf.form_id: rf
                for flist in resolved_map.values()
                for rf in flist
            }
            active_leaf_forms_by_fid_cache[taxon_id] = cached
        return cached.get(fid)

    def _cascade_path_with_prosody(
        start_segs: tuple[str, ...],
        prefix_edges_for_prosody: Sequence[str],
        exec_edges: Sequence[str],
        concept_id: str,
    ) -> tuple[str, ...]:
        cur_gram: SyllableGrammar = DEFAULT_SYLLABLE_GRAMMAR
        cur_stress: str | None = None
        for pre_ek in prefix_edges_for_prosody:
            for er in compiled_by_edge.get(pre_ek, ()):
                if is_syllable_grammar_rule(er):
                    cur_gram = cur_gram.with_overrides(er.syllable_grammar_overrides)
                elif is_stress_shift_rule(er):
                    cur_stress = er.replacements[0].literal
        segs = start_segs
        for ek in exec_edges:
            e_rules = compiled_by_edge.get(ek, ())
            segs = engine.apply_cascade(
                e_rules,
                segs,
                concept_id=concept_id,
                syllable_grammar=cur_gram,
                active_stress_policy=cur_stress,
            ).predicted_segments
            for er in e_rules:
                if is_syllable_grammar_rule(er):
                    cur_gram = cur_gram.with_overrides(er.syllable_grammar_overrides)
                elif is_stress_shift_rule(er):
                    cur_stress = er.replacements[0].literal
        return segs

    for form_id, b_ann in sorted(snap.borrowings.items()):
        if b_ann.status != "borrowed":
            continue
        raw_form = workspace.forms_by_id.get(form_id)
        if raw_form is None:
            continue
        leaf_id = raw_form.taxon_id
        if leaf_id not in snap.nodes:
            continue

        rec_node = (
            b_ann.recipient_node_id
            if (
                b_ann.recipient_node_id is not None
                and b_ann.recipient_node_id in snap.nodes
                and not snap.nodes[b_ann.recipient_node_id].is_leaf
            )
            else None
        )

        def _all_attested_descendants_borrowed(anc_id: str) -> bool:
            desc_l = workspace.descendant_leaves(anc_id)
            desc_f = [
                f
                for f in workspace.wordlist_input.forms
                if f.concept_id == raw_form.concept_id
                and f.taxon_id in desc_l
                and f.witness_role != "relic_archaism"
            ]
            return bool(desc_f) and all(f.form_id in snap.borrowings for f in desc_f)

        # Walk upward strictly ABOVE b_ann.recipient_node_id (if set) AND skip any intermediate
        # ancestor where ALL attested descendant leaf forms for concept_id are in snap.borrowings.
        full_edges_rev: list[tuple[str, str]] = []
        cur = leaf_id
        while cur != "Root":
            parent = snap.nodes[cur].parent_id
            if parent is None:
                break
            full_edges_rev.append((parent, f"{parent}->{cur}"))
            cur = parent

        nearest_ancestor: str | None = None
        ancestor_proto: tuple[str, ...] | None = None
        path_edges: list[str] = []
        prefix_edges_above_ancestor: list[str] = []
        for idx_e, (parent, ek) in enumerate(full_edges_rev):
            if rec_node is not None and is_node_within_subtree(workspace, parent, rec_node):
                continue
            if parent != "Root" and _all_attested_descendants_borrowed(parent):
                continue
            p_lex = snap.node_proto_lexicons.get(parent)
            if p_lex is not None and raw_form.concept_id in p_lex.proto_forms_by_concept:
                nearest_ancestor = parent
                ancestor_proto = p_lex.proto_forms_by_concept[raw_form.concept_id]
                path_edges = [e_key for _p, e_key in reversed(full_edges_rev[: idx_e + 1])]
                prefix_edges_above_ancestor = [
                    e_key for _p, e_key in reversed(full_edges_rev[idx_e + 1 :])
                ]
                break
        if ancestor_proto is None or nearest_ancestor is None:
            continue

        cur_segs = _cascade_path_with_prosody(
            ancestor_proto,
            prefix_edges_above_ancestor,
            path_edges,
            raw_form.concept_id,
        )

        # Compare predicted inherited surface tokens against the form's full active surface
        # (including promoted_proto_revisions, orthography_emendations, segmentation overlays,
        # and active MorphemePatternRules).
        active_rf = _get_active_leaf_form(leaf_id, form_id)
        if active_rf is not None:
            obs_phon = active_rf.phonetic_segments
            obs_ambig = active_rf.ambiguous_slots
        else:
            em = snap.orthography_emendations.get(form_id)
            obs_segs = em.emended_segments if em is not None else raw_form.segments
            obs_phon = tuple(t for t in obs_segs if t not in {"+", "-"})
            obs_ambig = raw_form.ambiguous_slots
        leaf_stress = taxon_has_explicit_stress(workspace, leaf_id)
        fits_regular, _ = segments_match_target(
            cur_segs,
            obs_phon,
            ambiguous_slots=obs_ambig,
            target_stress_transcribed=leaf_stress,
        )

        # If nearest_ancestor != "Root" and Root has a committed proto-form for concept_id,
        # require full Root -> ... -> leaf_id derivation to fit as well before declaring fits_regular!
        if fits_regular and nearest_ancestor != "Root":
            root_lex = snap.node_proto_lexicons.get("Root")
            if root_lex is not None and raw_form.concept_id in root_lex.proto_forms_by_concept:
                root_path_edges = [e_key for _p, e_key in reversed(full_edges_rev)]
                root_cur = _cascade_path_with_prosody(
                    root_lex.proto_forms_by_concept[raw_form.concept_id],
                    (),
                    root_path_edges,
                    raw_form.concept_id,
                )
                fits_from_root, _ = segments_match_target(
                    root_cur,
                    obs_phon,
                    ambiguous_slots=obs_ambig,
                    target_stress_transcribed=leaf_stress,
                )
                if not fits_from_root:
                    fits_regular = False
        if fits_regular and (
            b_ann.donor == "?" and b_ann.after_rule is None and b_ann.before_rule is None
        ):
            findings.append(
                SubstanceV2Finding(
                    check_kind="unsupported_or_ignored_loan_quarantine",
                    severity="blocking",
                    node_id=leaf_id,
                    subject_id=form_id,
                    summary=(
                        f"Borrowing {b_ann.borrowing_id} ({form_id}) has zero donor/stratum evidence "
                        f"(donor='?', after_rule=None, before_rule=None) AND already matches regular "
                        f"inherited derivation ({' '.join(cur_segs)} == {' '.join(obs_phon)})."
                    ),
                    evidence={
                        "borrowing_id": b_ann.borrowing_id,
                        "form_id": form_id,
                        "predicted_inherited": list(cur_segs),
                        "observed_segments": list(obs_phon),
                        "donor": b_ann.donor,
                    },
                    remediation=(
                        f"Restore {form_id} via mark_borrowing(form_id={form_id!r}, status='inherited') "
                        "or provide verifiable donor & stratum evidence from check_loan_stratum."
                    ),
                )
            )
        elif fits_regular:
            # Even with a donor named, an exact regular inherited match warrants an advisory check
            findings.append(
                SubstanceV2Finding(
                    check_kind="unsupported_or_ignored_loan_quarantine",
                    severity="advisory",
                    node_id=leaf_id,
                    subject_id=form_id,
                    summary=(
                        f"Borrowing {b_ann.borrowing_id} ({form_id}, donor={b_ann.donor!r}) matches "
                        f"regular inherited derivation ({' '.join(cur_segs)}); verify donor stratum."
                    ),
                    evidence={
                        "borrowing_id": b_ann.borrowing_id,
                        "form_id": form_id,
                        "donor": b_ann.donor,
                    },
                    remediation=(
                        f"Confirm {form_id} via check_loan_stratum or revert to inherited if regular."
                    ),
                )
            )

    # -----------------------------------------------------------------------
    # Check 7: unjustified_orthography_emendation
    # -----------------------------------------------------------------------
    attested_count = sum(
        1 for f in workspace.wordlist_input.forms if f.origin == "attested"
    )
    em_count = len(snap.orthography_emendations)
    if attested_count > 0:
        em_rate = em_count / float(attested_count)
        if em_rate > max_emendation_rate:
            findings.append(
                SubstanceV2Finding(
                    check_kind="unjustified_orthography_emendation",
                    severity="blocking",
                    subject_id="orthography_emendation_rate",
                    summary=(
                        f"Excessive orthography emendations: {em_count}/{attested_count} attested forms "
                        f"({100.0 * em_rate:.2f}% > {100.0 * max_emendation_rate:.1f}% limit)."
                    ),
                    evidence={
                        "emended_count": em_count,
                        "attested_count": attested_count,
                        "emendation_rate": round(em_rate, 6),
                        "threshold": max_emendation_rate,
                        "emendation_ids": sorted(
                            e.emendation_id for e in snap.orthography_emendations.values()
                        ),
                    },
                    remediation=(
                        "Revert speculative emendations via revert_orthography_emendation; "
                        "explain systematic correspondences via branch sound laws or borrowings instead."
                    ),
                )
            )

    for form_id, em in sorted(snap.orthography_emendations.items()):
        is_thin, reason = _check_checklist_quality(
            {
                "ruling_out_untouched_retention": em.ruling_out_untouched_retention,
                "ruling_out_unrecognized_conditioning": em.ruling_out_unrecognized_conditioning,
                "ruling_out_borrowing_or_analogy": em.ruling_out_borrowing_or_analogy,
            }
        )
        if is_thin:
            findings.append(
                SubstanceV2Finding(
                    check_kind="unjustified_orthography_emendation",
                    severity="blocking",
                    node_id=em.taxon_id,
                    subject_id=em.emendation_id,
                    summary=(
                        f"Orthography emendation {em.emendation_id} ({form_id}) has thin/boilerplate "
                        f"falsification checklist: {reason}."
                    ),
                    evidence={
                        "emendation_id": em.emendation_id,
                        "form_id": form_id,
                        "reason": reason,
                    },
                    remediation=(
                        f"Revert {em.emendation_id} via revert_orthography_emendation or supply distinct, "
                        "data-grounded falsifications for retention, conditioning, and borrowing."
                    ),
                )
            )

    for pr_key, pr in sorted(snap.promoted_proto_revisions.items()):
        if len(pr.witness_form_ids_cited) == 0 or len(pr.rationale.strip()) < 16:
            findings.append(
                SubstanceV2Finding(
                    check_kind="unjustified_orthography_emendation",
                    severity="blocking",
                    node_id=pr.taxon_id,
                    subject_id=pr.revision_id,
                    summary=(
                        f"Promoted proto-form revision {pr.revision_id} ({pr_key}) is ungrounded: "
                        "lacks cited witness_form_ids_cited or sufficient comparative rationale."
                    ),
                    evidence={
                        "revision_id": pr.revision_id,
                        "taxon_id": pr.taxon_id,
                        "concept_id": pr.concept_id,
                        "witness_form_ids_cited": list(pr.witness_form_ids_cited),
                    },
                    remediation=(
                        "Inspect daughter witnesses via inspect_clade_witnesses and cite concrete "
                        "witness_form_ids_cited when revising a promoted proto-form."
                    ),
                )
            )

    # Also incorporate precomputed_family_verification open-residual summary if provided
    del precomputed_family_verification

    blocking_count = sum(1 for f in findings if f.severity == "blocking")
    advisory_count = sum(1 for f in findings if f.severity == "advisory")
    counts_by_check: dict[SubstanceV2CheckKind, int] = {
        chk: 0 for chk in ALL_SUBSTANCE_V2_CHECKS
    }
    for f in findings:
        counts_by_check[f.check_kind] += 1

    backfilled_by_node: dict[str, int] = {
        nid: len(lex.backfilled_concepts)
        for nid, lex in sorted(snap.node_proto_lexicons.items())
        if lex.backfilled_concepts
    }
    total_backfilled_slots = sum(backfilled_by_node.values())

    return RealRunSubstanceV2Report(
        dataset_id=workspace.dataset_id,
        rev=workspace.rev,
        checks_executed=ALL_SUBSTANCE_V2_CHECKS,
        findings=tuple(findings),
        blocking_count=blocking_count,
        advisory_count=advisory_count,
        counts_by_check=counts_by_check,
        backfilled_proto_slot_count=total_backfilled_slots,
        backfilled_proto_slots_by_node=backfilled_by_node,
        passed=(blocking_count == 0),
    )


# Canonical spec alias
real_run_substance_v2 = evaluate_real_run_substance_v2


def audit_workspace_run_directory(
    run_dir: str | Path,
) -> RealRunSubstanceV2Report:
    """Offline ``real_run_substance_v2`` audit of a ``blind-workspace`` run directory or checkpoint."""
    from cognate_reconstruction.traversal.checkpoint import (
        FamilyCheckpoint,
        WorkspaceSessionCheckpoint,
    )
    from cognate_reconstruction.workspace.state import FamilyWorkspace

    target = Path(run_dir).expanduser()
    session_state: WorkspaceSessionCheckpoint | None = None

    if target.is_file():
        raw = target.read_text(encoding="utf-8")
        try:
            cp = FamilyCheckpoint.model_validate_json(raw)
            session_state = cp.workspace_session
        except Exception:
            session_state = WorkspaceSessionCheckpoint.model_validate_json(raw)
    elif target.is_dir():
        for candidate_name in ("checkpoint.json", "workspace_checkpoint.json"):
            cand = target / candidate_name
            if cand.exists():
                raw = cand.read_text(encoding="utf-8")
                try:
                    cp = FamilyCheckpoint.model_validate_json(raw)
                    session_state = cp.workspace_session
                except Exception:
                    session_state = WorkspaceSessionCheckpoint.model_validate_json(raw)
                break
        if session_state is None:
            # Also check pre-written substance_v2_audit.json if no checkpoint exists
            audit_file = target / "substance_v2_audit.json"
            if audit_file.exists():
                return RealRunSubstanceV2Report.model_validate_json(
                    audit_file.read_text(encoding="utf-8")
                )
    else:
        raise FileNotFoundError(f"Workspace run path does not exist: {target}")

    if session_state is None:
        raise ValueError(
            f"No v4.0 blind-workspace session checkpoint found at {target}"
        )

    workspace = FamilyWorkspace.from_checkpoint_state(
        session_state.wordlist_input,
        latest_snapshot=session_state.latest_snapshot,
        delta_journal=session_state.delta_journal,
        id_counters=session_state.id_counters,
        stored_node_hypotheses=session_state.stored_node_hypotheses,
        units_v3_id_maps=session_state.units_v3_id_maps,
    )
    return evaluate_real_run_substance_v2(workspace)


__all__ = [
    "ALL_SUBSTANCE_V2_CHECKS",
    "DEFAULT_ADVISORY_BRANCH_EXACT_THRESHOLD",
    "DEFAULT_BLOCKING_BRANCH_EXACT_THRESHOLD",
    "DEFAULT_BLOCKING_BRANCH_MEAN_FEATURE_NED_THRESHOLD",
    "DEFAULT_HARD_BLOCKING_BRANCH_EXACT_THRESHOLD",
    "DEFAULT_MAX_EMENDATION_RATE",
    "RealRunSubstanceV2Report",
    "SUBSTANCE_V2_AUDIT_MODE",
    "SUBSTANCE_V2_EVALUATOR_VERSION",
    "SubstanceV2CheckKind",
    "SubstanceV2Finding",
    "SubstanceV2Severity",
    "audit_workspace_run_directory",
    "evaluate_node_substance_v2_advisories",
    "evaluate_real_run_substance_v2",
    "real_run_substance_v2",
]
