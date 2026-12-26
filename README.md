# Cognate Reconstruction Harness

An experimental workbench for LLM-assisted historical language reconstruction.
The model proposes linguistic hypotheses; deterministic tools expose evidence,
validate commitments, assemble candidate proto-forms, and preserve an audit trail.

**Status, 2026-12-04:** post-review diagnostics (`R01`–`R07`), Part 1 Audit
Stabilization (Stages 1 & 2), and post-Part-1 live real-family validation
(`B10b` on `gemini/gemini-3.8-flash`: `10/10` nodes committed without fallback,
`0/1,803` positive `log_score`s, `0` invalid proto-symbol defects — Polynesian
`7/7` at `30/46` top / `34/46` beam exact and `R06` `0.7828`, Burmish `3/3`
with `2/54` full-symbol beam exact, `11/54` top / `17/54` beam
`suprasegmental-stripped-v1`, and `R06` `0.5841` / 2-pass `0.5987`) are
complete. See [current state](docs/current_state.md) for current metrics,
digests, and active limitations.

## Start here

- [Current state](docs/current_state.md): implemented architecture, latest
  benchmark and audit results, known limitations, and superseded decisions.
- [Research plan](docs/research_plan.md): completed phases, next priorities, and
  explicit scope boundaries.
- Session handoff (`docs/session_handoff.md`, local and untracked): live session
  status and handoff notes when present; absent from fresh checkouts.
- [Experiment policy](docs/experiment_policy.md): testing order, model guidance,
  budgets, provenance, and honest reporting rules. Read before any live run.

## How it works

1. Supply tokenized lexicons and a classification tree in Newick. CLDF ingestion
   retains source identity, cognacy memberships, partial slices, and provenance.
2. The harness traverses every internal node in post-order, preserving polytomies.
3. A node session examines its direct children and available evidence. Children
   may themselves be reconstructed candidate beams, not observed languages.
4. The model tests and commits either an ordered, child-scoped rewrite cascade
   or a proto-inventory mapping correspondence patterns to proto-segments.
5. Deterministic code executes the commitment, builds the parent beam, records
   diagnostics and trajectories, and checkpoints completed nodes.

Both commitment types remain supported. Inventories assemble a form across
aligned children; cascades transform each child's string. Rules can replace
segments with new symbols: inventories do not have an exclusive ability to emit
unattested proto-segments. Neither representation guarantees linguistic truth.

Historical targets are withheld evaluation data; anchors are explicitly visible
supplementary evidence with a declared policy. A supplied classification is
recommended; lexical tree induction is exploratory. A failed node may receive an
explicit identity fallback, which must be distinguished from a model commitment.

## Highlight evaluation metric (blind joint reconstruction)

For blind joint phylogeny + comparative reconstruction runs (scored by
`synthphylo-eval-v2.1`), we report one canonical Oracle-normalized headline
metric paired with complementary diagnostics (all normalized against the
canonical whole-family `blind_observed__with_outgroups` oracle regime,
invariant to CLI `--regime`):

- **Primary Oracle-normalized headline metric — Full-Tree Oracle-Normalized Accuracy**
  (short badge `Oracle-Norm Acc`;
  `proto_reconstruction.full_tree_oracle_normalized_accuracy`): full-tree exact
  proto-form accuracy normalized by **Full-Tree Oracle Ceiling**
  (`proto_reconstruction.full_tree_oracle_ceiling`, the mean
  `bayes_tie_expectation` under `blind_observed__with_outgroups`) across
  **all** ground-truth `(node_id, concept_id)` targets — including partially
  merged slots (`0 < bayes_tie_expectation < 1`) and every true internal node
  (`Root` and all true subclades `N01..N_k`). Any unrecovered ground-truth
  clade (`node_id not in matched_true_nodes`) or missing prediction scores
  `0.0` in the numerator while its true `bayes_tie_expectation` remains in the
  denominator, eliminating survivorship bias while keeping the score invariant
  to `--regime`. The companion **Consistent-Tie Normalized Accuracy**
  (`proto_reconstruction.full_tree_consistent_tie_normalized_accuracy`) divides
  the same full-tree numerator by mean `consistent_tie_upper_bound` under
  `blind_observed__with_outgroups`.
- **Clade-conditioned companion — Matched-Clade Oracle-Normalized Accuracy**
  (short badge `Matched Oracle-Norm Acc`;
  `proto_reconstruction.matched_clade_oracle_normalized_accuracy`, normalized
  by **Matched-Clade Oracle Ceiling**,
  `proto_reconstruction.matched_clade_oracle_ceiling`): restricts the same
  `blind_observed__with_outgroups` Bayes-tie normalization to recovered clades
  (`node_id in matched_true_nodes`) to isolate phonological and cognacy
  reconstruction quality from phylogenetic clade recall.
- **Unnormalized exact & phonetic-distance diagnostics — `Full-Tree Validated-Target Exact & Feature NED`**
  (`proto_reconstruction.full_tree_validated_target.raw_exact_rate` and
  `raw_mean_feature_ned`): unnormalized exact match rate and mean 28-feature
  BIPA normalized edit distance across all comparative-method-recoverable
  (`validated_target`) full-tree slots (scoring `Exact = 0.0` and
  `Feature NED = 1.0` on unrecovered clades or omitted predictions), separating
  1-feature phonetic near-misses (e.g. `*top` vs `*tɒp`) from structural/tree
  failures.

*(Deprecated backward-compatible aliases `full_tree_outgroup_oracle_efficiency`,
`full_tree_outgroup_oracle_ceiling`, `matched_clade_outgroup_oracle_efficiency`,
`matched_clade_outgroup_oracle_ceiling`, and
`full_tree_outgroup_consistent_tie_efficiency` remain populated with identical
values.)*

## Documentation map

| Document | Purpose |
| --- | --- |
| [Running inference](docs/running_inference.md) | CLI, inputs, tools, providers, checkpoints, reports |
| [Benchmarks](docs/benchmarks.md) | Dataset definitions, metrics, recorded experiments |
| [Analysis tools](docs/analysis_tools.md) | Offline probes, answer-key-assisted measurements, baselines |
| [Research index](docs/research/README.md) | Index of tracked contracts, diagnostics, and benchmark syntheses |
| [Evidence contract](docs/research/evidence_contract.md) | `units-v2` counts, exact bindings, and provenance propagation |
| [Evaluation contract](docs/research/evaluation_contract.md) | `task02-v1` binding validity, denominators, and diagnostic views |
| [Protocol revision](docs/research/protocol_revision.md) | `stored-hypothesis` commit readiness and immutable preview handles |
| [Provider recovery](docs/research/provider_recovery.md) | Bounded retries, `operational-retry-v1` resume, incomplete accounting |
| [Real-family benchmarks](docs/research/real_family_benchmarks.md) | Full-tree Burmish & Polynesian progression (`B01`–`B10b`) |
| [Report, reject, or score](docs/report_reject_or_score.md) | Separate mechanical validity, workflow quality, and linguistic judgment |
| [Operator skill](skills/run-cognate-reconstruction/SKILL.md) | Operational recipes for smokes, triage, and offline audit probes |
| [Runtime system prompt](cognate_reconstruction/agent/prompts/system_prompt.md) | Packaged core model instructions |
| [Stored-hypothesis addendum](cognate_reconstruction/agent/prompts/stored_hypothesis.md) | Incremental `base_hypothesis_id` patching, conditioning, and class workflow |
| [Inventory design archive](docs/proto_inventory_design.md) | Frozen 2026-08 design and experiment notebook; not the active queue |
| [Shared-innovation proposal](docs/history/shared_innovation_note.md) | Deferred historical report design, not an implemented feature |
| [Predecessor migration note](docs/history/migration_from_llm_cognate_reflexes.md) | Boundary with the predecessor corpus-generation repository |

## Repository map

```text
cognate_reconstruction/
  cli.py, inspect_run.py, visualize_run.py   CLI entrypoints, text/JSON inspection, HTML viewer
  schemas/       strict serialized contracts
  ingestion/     JSON/CLDF, provenance, tree preparation
  tree/          minimal Newick tree model and native n-ary traversal
  alignment/     LingPy alignment, correspondences, units-v2, environments
  rules/         literal DSL parser, execution, contrast diagnostics
  traversal/     tree walk, beams, inventory assembly, checkpoints
  agent/         provider adapters, typed tools, orchestrator, trajectories
  evaluation/    exact/graded scoring, R06 forward prediction, R07 critic
  benchmarks/    benchmark builder and repeated-run aggregation
  synthesis/     synthetic families and answer-key scoring
benchmarks/      published and synthetic definitions
examples/        fixtures, trees, sampling and price-table configurations
skills/          operator instructions and driver
tests/workbench/ supported product tests
tools/           offline research, ceiling, and audit probes
```

`runs/` and local corpus checkouts under `data/` are ignored. Never commit keys,
large corpus checkouts, or raw live runs. Small redacted regression fixtures and
compact research summaries may be committed when a task needs them.

## Development and first checks

Python 3.11+; the existing local environment is `llm_reconstruction`.

```bash
conda run -n llm_reconstruction python -m cognate_reconstruction.cli --help
conda run -n llm_reconstruction python -m pytest -q -k 'not local_run_artifacts'
```

For a new environment, see `environment.yml` and `make install`. Do not rebuild a
working environment just to inspect it. Historical test totals are provenance,
not quotas: add tests for failure modes, not to make the count rise.

Before running any local or hosted LLM, follow [experiment policy](docs/experiment_policy.md)
for model selection, budgets, sampling provenance, and serial execution rules.

## Development invariants

- Keep strict typed tools; no arbitrary model-supplied code execution.
- Preserve tokenization, dataset-scoped IDs, cognacy provenance and polytomies.
- Require exact same-session validation of the hypothesis being committed.
- Keep targets and synthetic answer keys outside model-visible evidence.
- Preserve uncertainty and distinguish observed evidence from reconstructed claims.
- Keep linguistic metrics report-only unless a later decision explicitly changes
  their role; workflow acceptance is not a linguistic grade.
- Preserve both commit paths and backward readability of recorded trajectories.
- Record failed and fallback nodes; never silently select them out of a comparison.
- Version behavior changes and compare frozen configurations. A repeated provider
  seed does not make an entire agent trajectory reproducible.
- Update the current-state summary when a task changes behavior or conclusions.
