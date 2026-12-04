# Research Contracts, Diagnostics, and Benchmarks

This directory collects the active technical contracts and empirical study
reports for the comparative cognate reconstruction workbench.

## Active Technical Contracts

| Document | Scope |
| --- | --- |
| [evaluation_contract.md](evaluation_contract.md) | Report-only scoring contract (`task02-v1`, `task04-units-v1`, `r02`/`r04`/`r06` additive diagnostics, and Stage 2 `suprasegmental-stripped-v1` + 2-pass `R06` contrast metrics). |
| [evidence_contract.md](evidence_contract.md) | `units-v2` piece/column evidence model, `independent-etyma-v1` count semantics, contrast and witness rules, `p0_components_v1` co-occurrence components, and Stage 2 boundary-free LingPy alignment. |
| [protocol_revision.md](protocol_revision.md) | Authoritative `stored-hypothesis` protocol contract: compact local `choices`, `shared_claims` auto-expansion and carving, `base_hypothesis_id` incremental patching, dispositions, `$CLASS_ID` phoneme classes, readiness/structural guards, and `full-payload` compatibility. |
| [provider_recovery.md](provider_recovery.md) | Structured provider error taxonomy, retry/timeout/budget scoping, `operational-retry-v1` completed-node checkpoints, and `request-journal-v1` abrupt-loss accounting. |

## Empirical Studies & Benchmarks

| Document | Scope |
| --- | --- |
| [model_diagnostics_r01_r04.md](model_diagnostics_r01_r04.md) | Post-review contract repairs (`R01`), usability and retention diagnostic design (`R02`), cloud/local capability sweeps (`R03`), and Stage C multi-outgroup judgment (`R04`). |
| [propagation_robustness_study.md](propagation_robustness_study.md) | Two-level intermediate propagation study (`R05`, `two-level-propagation-v1`): tied-alternative beam retention (`tied_confidence_threshold=0.5`), `FormAnalysis` provenance isolation, and banked checkpoint replays. |
| [forward_prediction_feasibility.md](forward_prediction_feasibility.md) | Withheld-daughter forward-prediction evaluator and feasibility prototype (`R06`, `r06-forward-v1`, `r06-etymon-split-v1`, plus Stage 2 relabelling-invariant and beam-best `R06`). |
| [hypothesis_criticism_feasibility.md](hypothesis_criticism_feasibility.md) | Source-linked deterministic and optional LLM hypothesis criticism prototype (`R07`, `r07-critic-v1`, plus Stage 2 tiered `audit_run_directory` hard defects and advisory warnings). |
| [real_family_benchmarks.md](real_family_benchmarks.md) | End-to-end real-family benchmark progression (`B01`–`B10b`) across Burmish and Polynesian, post-Stage-2 banked counterfactual replays, and `B10b` post-Part-1 live validation. |

## Diagnostic Outputs & History

Offline probe drivers (`tools/*_probe.py`) write raw JSON diagnostic outputs to
the git-ignored `runs/diagnostics/` directory rather than tracking generated
machine blobs beside prose reports. Historical task diaries, intermediate
delivery snapshots, and superseded design drafts are preserved in git history.
