#!/usr/bin/env python3
"""CLI evaluator (`synthphylo-eval-v2`) scoring blind/steered/hierarchical runs against held-out truth/."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import _bootstrap  # noqa: F401

from cognate_reconstruction.evaluation.synthphylo_eval import (
    SynthPhyloRunSubmission,
    compare_paired_paradigm_runs,
    evaluate_synthphylo_reconstruction,
)
from cognate_reconstruction.ingestion.synthphylo import (
    DEFAULT_SYNTHPHYLO_REGIME,
    DEFAULT_SYNTHPHYLO_VIEW,
    load_synthphylo_truth_bundle,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="evaluate_synthphylo_run",
        description=(
            "Polytomy-aware, branch-length-free SynthPhylo evaluation suite "
            "(synthphylo-eval-v2) reading strictly held-out truth/ sidecars."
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
        help="Path to the solver SynthPhyloRunSubmission JSON file.",
    )
    parser.add_argument(
        "--paired-with-paradigms",
        type=Path,
        default=None,
        help=(
            "Optional second SynthPhyloRunSubmission JSON (include_paradigms=True) on the "
            "identical blind bundle for Axis 6 paired paradigm ablation."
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
    submission = SynthPhyloRunSubmission.model_validate_json(
        args.submission.read_text(encoding="utf-8")
    )
    report = evaluate_synthphylo_reconstruction(
        truth,
        submission,
        regime=args.regime,
        view=args.view,
        rule_match_threshold=args.rule_match_threshold,
    )

    payload: dict[str, Any] = {
        **_bootstrap.measurement_envelope(args.bundle),
        "report": report.model_dump(mode="json"),
    }

    if args.paired_with_paradigms is not None:
        paired_sub = SynthPhyloRunSubmission.model_validate_json(
            args.paired_with_paradigms.read_text(encoding="utf-8")
        )
        paired_report = evaluate_synthphylo_reconstruction(
            truth,
            paired_sub,
            regime=args.regime,
            view=args.view,
            rule_match_threshold=args.rule_match_threshold,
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
        print(
            f"[synthphylo-eval-v2] {report.family_id} (regime={report.regime}, view={report.view})\n"
            f"  Axis 1 Phylogeny: CID={p.generalized_rf_cid:.3f}, "
            f"Unrooted P/R/F1={p.unrooted_splits.precision:.3f}/{p.unrooted_splits.recall:.3f}/{p.unrooted_splits.f1:.3f}, "
            f"Rooted F1={p.rooted_splits.f1:.3f}, RootExact={p.root_exact} (dist={p.root_distance_edges})\n"
            f"  Axis 2 Rules/Chronology: Ext F1={r.rule_extension_overall.f1:.3f}, "
            f"RelOrderAcc={r.relative_order_precedence_accuracy}, TauB={r.relative_order_kendall_tau_b}\n"
            f"  Axis 3 Borrowing: F1={b.loan_detection.f1:.3f}, "
            f"DonorExact={b.donor_clade_exact_rate}, StratumContainment={b.relative_stratum_containment_rate}\n"
            f"  Axis 4 Cognacy/Morph/Ortho: FormBCubed={c.form_cognacy_bcubed.f1:.3f}, "
            f"MorphF1={c.morpheme_boundary_overall.f1:.3f}, FalseEmendRate={c.orthography_false_emendation_rate:.4f}\n"
            f"  Axis 5 Proto: RawExact={pr.overall.raw_exact_rate:.3f}, "
            f"RawNED={pr.overall.raw_mean_token_ned:.3f}, "
            f"RelabelBCubed={pr.overall.raw_relabel_invariant_corpus_bcubed_f1:.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
