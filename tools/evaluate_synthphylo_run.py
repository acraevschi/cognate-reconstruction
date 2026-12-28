#!/usr/bin/env python3
"""CLI evaluator (`synthphylo-eval-v2.1`) scoring blind/steered/hierarchical runs against held-out truth/."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import _bootstrap  # noqa: F401

from cognate_reconstruction.evaluation.synthphylo_eval import (
    DEFAULT_CRS_WEIGHTS,
    SynthPhyloRunSubmission,
    compare_paired_paradigm_runs,
    evaluate_synthphylo_reconstruction,
    workspace_to_synthphylo_submission,
)
from cognate_reconstruction.ingestion.synthphylo import (
    DEFAULT_SYNTHPHYLO_REGIME,
    DEFAULT_SYNTHPHYLO_VIEW,
    load_synthphylo_truth_bundle,
)
from cognate_reconstruction.traversal.checkpoint import (
    FamilyCheckpoint,
    WorkspaceSessionCheckpoint,
)
from cognate_reconstruction.workspace.state import FamilyWorkspace


def load_submission_or_workspace_run(path: Path) -> SynthPhyloRunSubmission:
    """Load a ``SynthPhyloRunSubmission`` JSON, a finalized blind-workspace run dir, or a v4.0 checkpoint."""
    target = path.expanduser()
    if target.is_dir():
        direct = target / "synthphylo_submission.json"
        if direct.exists():
            return SynthPhyloRunSubmission.model_validate_json(
                direct.read_text(encoding="utf-8")
            )
        for cp_name in ("checkpoint.json", "workspace_checkpoint.json"):
            cp_path = target / cp_name
            if cp_path.exists():
                return load_submission_or_workspace_run(cp_path)
        raise FileNotFoundError(
            f"Directory {target} contains neither synthphylo_submission.json nor checkpoint.json"
        )

    raw_text = target.read_text(encoding="utf-8")
    try:
        return SynthPhyloRunSubmission.model_validate_json(raw_text)
    except Exception:
        pass

    session_state: WorkspaceSessionCheckpoint | None = None
    try:
        cp = FamilyCheckpoint.model_validate_json(raw_text)
        session_state = cp.workspace_session
    except Exception:
        session_state = WorkspaceSessionCheckpoint.model_validate_json(raw_text)

    if session_state is None:
        raise ValueError(
            f"Checkpoint {target} has no blind-workspace workspace_session to export"
        )

    workspace = FamilyWorkspace.from_checkpoint_state(
        session_state.wordlist_input,
        latest_snapshot=session_state.latest_snapshot,
        delta_journal=session_state.delta_journal,
        id_counters=session_state.id_counters,
        stored_node_hypotheses=session_state.stored_node_hypotheses,
        units_v3_id_maps=session_state.units_v3_id_maps,
    )
    return workspace_to_synthphylo_submission(workspace)


def _parse_crs_weights(raw: str) -> tuple[float, float, float]:
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(
            f"--crs-weights must be 3 comma-separated numbers (w_root,w_sub,w_rules), got {raw!r}"
        )
    try:
        vals = (float(parts[0]), float(parts[1]), float(parts[2]))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"--crs-weights must be valid floats, got {raw!r}"
        ) from exc
    if any(v < 0.0 or v != v or v in (float("inf"), float("-inf")) for v in vals):
        raise argparse.ArgumentTypeError(
            f"--crs-weights values must be finite and non-negative, got {raw!r}"
        )
    total = sum(vals)
    if total <= 0.0:
        raise argparse.ArgumentTypeError(
            f"--crs-weights must have a strictly positive sum, got {raw!r}"
        )
    return (vals[0] / total, vals[1] / total, vals[2] / total)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="evaluate_synthphylo_run",
        description=(
            "Polytomy-aware, branch-length-free SynthPhylo evaluation suite "
            "(synthphylo-eval-v2.1) reading strictly held-out truth/ sidecars."
        ),
    )
    parser.add_argument(
        "--bundle",
        required=True,
        type=Path,
        help="Path to the SynthPhylo bundle directory (or its truth/ subdirectory).",
    )
    parser.add_argument(
        "--submission",
        required=True,
        type=Path,
        help=(
            "Path to a solver SynthPhyloRunSubmission JSON file, a finalized "
            "blind-workspace run directory, or a v4.0 FamilyCheckpoint JSON."
        ),
    )
    parser.add_argument(
        "--paired-with-paradigms",
        type=Path,
        default=None,
        help=(
            "Optional second SynthPhyloRunSubmission JSON / blind-workspace run dir / "
            "v4.0 checkpoint (include_paradigms=True) on the identical blind bundle for "
            "Axis 6 paired paradigm ablation."
        ),
    )
    parser.add_argument(
        "--regime",
        default=DEFAULT_SYNTHPHYLO_REGIME,
        help=f"Oracle evaluation regime (default: {DEFAULT_SYNTHPHYLO_REGIME}).",
    )
    parser.add_argument(
        "--view",
        default=DEFAULT_SYNTHPHYLO_VIEW,
        help=f"Oracle token view (default: {DEFAULT_SYNTHPHYLO_VIEW}).",
    )
    parser.add_argument(
        "--rule-match-threshold",
        type=float,
        default=0.50,
        help="Minimum Hungarian extension Dice/F1 threshold for rule matching (default: 0.50).",
    )
    parser.add_argument(
        "--crs-weights",
        type=_parse_crs_weights,
        default=DEFAULT_CRS_WEIGHTS,
        help=(
            "Comma-separated (w_root,w_sub,w_rules) weights for Comparative Reconstruction "
            "Score (default: 0.45,0.35,0.20; normalized automatically)."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write the JSON report.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="Print full JSON report to stdout.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    truth = load_synthphylo_truth_bundle(
        args.bundle,
        regime=args.regime,
        view=args.view,
    )
    submission = load_submission_or_workspace_run(args.submission)
    report = evaluate_synthphylo_reconstruction(
        truth,
        submission,
        regime=args.regime,
        view=args.view,
        rule_match_threshold=args.rule_match_threshold,
        crs_weights=args.crs_weights,
    )

    payload: dict[str, Any] = {
        **_bootstrap.measurement_envelope(args.bundle),
        "report": report.model_dump(mode="json"),
    }

    if args.paired_with_paradigms is not None:
        paired_sub = load_submission_or_workspace_run(args.paired_with_paradigms)
        paired_report = evaluate_synthphylo_reconstruction(
            truth,
            paired_sub,
            regime=args.regime,
            view=args.view,
            rule_match_threshold=args.rule_match_threshold,
            crs_weights=args.crs_weights,
        )
        ablation = compare_paired_paradigm_runs(report, paired_report, truth)
        payload["with_paradigms_report"] = paired_report.model_dump(mode="json")
        payload["paired_paradigm_ablation"] = ablation.model_dump(mode="json")

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    if args.json:
        _bootstrap.emit_json(payload)
    else:
        p = report.phylogeny
        r = report.rules_chronology
        b = report.borrowing
        c = report.cognacy_morphology_orthography
        pr = report.proto_reconstruction
        summary_lines = [
            f"[{report.schema_version}] {report.family_id} (regime={report.regime}, view={report.view})",
        ]
        crs = report.comparative_reconstruction
        if crs is not None:
            w_r, w_s, w_f = crs.weights
            root_fned_str = (
                f", RootFeatNED={crs.root_mean_feature_ned:.3f}"
                if crs.root_mean_feature_ned is not None
                else ""
            )
            int_str = (
                f", MatchedIntSetCons={crs.matched_internal_set_consistent_accuracy:.3f}"
                if crs.matched_internal_set_consistent_accuracy is not None
                else ""
            )
            int_inn_str = (
                f", MatchedIntInnov={crs.matched_internal_innovation_accuracy:.3f}"
                if crs.matched_internal_innovation_accuracy is not None
                else ""
            )
            summary_lines.append(
                f"  ★ Headline (Comparative Reconstruction Score): "
                f"CRS={crs.crs:.3f} ({crs.crs * 100:.1f}%) "
                f"[Root={crs.root_set_consistent_accuracy:.3f}{root_fned_str}, "
                f"Sub={crs.subgroup_innovation_score:.3f} "
                f"(Topo={crs.subgroup_topology_ceiling:.3f}, "
                f"FP_mass={crs.false_clade_penalty_mass:.3f}{int_str}{int_inn_str}), "
                f"Rules={crs.coalesced_rule_f1:.3f}; "
                f"gRF-Sim(T*_obs)={crs.observable_tree_grf_similarity:.3f}; "
                f"weights={w_r:.2f}/{w_s:.2f}/{w_f:.2f}]"
            )
        if pr.full_tree_oracle_normalized_accuracy is not None:
            oracle_parts = [
                f"Oracle-Norm Acc={pr.full_tree_oracle_normalized_accuracy:.3f} "
                f"({pr.full_tree_oracle_normalized_accuracy * 100:.1f}%)"
            ]
            if pr.full_tree_oracle_ceiling is not None:
                oracle_parts.append(
                    f"Ceiling={pr.full_tree_oracle_ceiling:.3f} "
                    f"({pr.full_tree_oracle_ceiling * 100:.1f}%)"
                )
            if pr.matched_clade_oracle_normalized_accuracy is not None:
                matched_str = (
                    f"Matched Oracle-Norm Acc={pr.matched_clade_oracle_normalized_accuracy:.3f} "
                    f"({pr.matched_clade_oracle_normalized_accuracy * 100:.1f}%)"
                )
                if pr.matched_clade_oracle_ceiling is not None:
                    matched_str += f" (Ceil={pr.matched_clade_oracle_ceiling:.3f})"
                oracle_parts.append(matched_str)
            if pr.full_tree_consistent_tie_normalized_accuracy is not None:
                oracle_parts.append(
                    f"Consistent-Tie Norm Acc={pr.full_tree_consistent_tie_normalized_accuracy:.3f} "
                    f"({pr.full_tree_consistent_tie_normalized_accuracy * 100:.1f}%)"
                )
            summary_lines.append(
                "  ★ Highlight (Full-Tree Oracle-Normalized Accuracy): "
                + ", ".join(oracle_parts)
            )
        if pr.full_tree_validated_target is not None:
            ft_vt = pr.full_tree_validated_target
            summary_lines.append(
                f"  ★ Highlight (Full-Tree Validated-Target, n={ft_vt.count}): "
                f"Exact={ft_vt.raw_exact_rate:.3f} ({ft_vt.raw_exact_rate * 100:.1f}%), "
                f"FeatNED={ft_vt.raw_mean_feature_ned:.3f}, "
                f"TokNED={ft_vt.raw_mean_token_ned:.3f}"
            )
        summary_lines.extend(
            [
                f"  Axis 1 Phylogeny: gRF-Sim(T*_obs)={p.observable_generalized_rf_similarity:.3f} "
                f"(contracted={len(p.contracted_zero_change_nodes)}), "
                f"CID={p.generalized_rf_cid:.3f}, "
                f"Unrooted P/R/F1={p.unrooted_splits.precision:.3f}/{p.unrooted_splits.recall:.3f}/{p.unrooted_splits.f1:.3f}, "
                f"Rooted F1={p.rooted_splits.f1:.3f}, RootExact={p.root_exact} (dist={p.root_distance_edges})",
                f"  Axis 2 Rules/Chronology: Ext F1={r.rule_extension_overall.f1:.3f}, "
                f"Coalesced F1={r.coalesced_extensional_f1:.3f}, "
                f"RelOrderAcc={r.relative_order_precedence_accuracy}, TauB={r.relative_order_kendall_tau_b}"
                + (
                    f", LoanStratPairs={r.loan_stratified_commuting_pair_count} "
                    f"(Acc={r.loan_stratified_ordering_accuracy})"
                    if r.loan_stratified_commuting_pair_count > 0
                    else ""
                ),
                f"  Axis 3 Borrowing: F1={b.loan_detection.f1:.3f}, "
                f"DonorExact={b.donor_clade_exact_rate}, StratumContainment={b.relative_stratum_containment_rate}",
                f"  Axis 4 Cognacy/Morph/Ortho: FormBCubed={c.form_cognacy_bcubed.f1:.3f}, "
                f"MorphF1={c.morpheme_boundary_overall.f1:.3f}, FalseEmendRate={c.orthography_false_emendation_rate:.4f}",
                f"  Axis 5 Proto: RawExact={pr.overall.raw_exact_rate:.3f}, "
                f"RawNED={pr.overall.raw_mean_token_ned:.3f}, "
                f"RelabelBCubed={pr.overall.raw_relabel_invariant_corpus_bcubed_f1:.3f}"
                + (
                    f", LexicalStressExact={pr.lexical_stress_exact_accuracy:.3f}"
                    if pr.lexical_stress_exact_accuracy is not None
                    else ""
                ),
            ]
        )
        if report.macro_promotion is not None:
            mp = report.macro_promotion
            summary_lines.append(
                f"  Axis 6 MacroPromotion: Revs={mp.total_revisions_evaluated} "
                f"(+{mp.improved_count}/-{mp.regressed_count}), "
                f"NEDNetGain={mp.promoted_proto_revision_net_gain:+.4f}, "
                f"ExactNetGain={mp.exact_net_gain:+.4f}"
            )
        if "paired_paradigm_ablation" in payload:
            ab = payload["paired_paradigm_ablation"]
            summary_lines.append(
                f"  Axis 6 ParadigmAblation: DeltaResolvableExact={ab['delta_resolvable_top1_exact']:+.4f}, "
                f"DeltaRootExact={ab['delta_root_exact']:+.4f}"
            )
        print("\n".join(summary_lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
