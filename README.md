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
`synthphylo-eval-v2.1` via `tools/evaluate_synthphylo_run.py`), our primary
headline metric is the **Comparative Reconstruction Score (`CRS`)**, evaluated
against the **Observable Reference Tree** $T^*_{\text{obs}}$ (where chronological
internal edges with zero inherited phonological/lexical changes — both zero-event
timestamps and pure loan-only edges — are contracted with branch lengths summed)
and the regime-invariant `blind_observed__with_outgroups` oracle:

- **Primary headline metric — Comparative Reconstruction Score (`CRS`)**
  (`comparative_reconstruction.crs`, configurable via `--crs-weights`, default
  `0.45,0.35,0.20` for `(w_root, w_sub, w_rules)`):
  $$\mathrm{CRS} = \left(\tilde{w}_{\text{root}}\sqrt{\mathrm{Root}} + \tilde{w}_{\text{sub}}\sqrt{\mathrm{Sub}} + \tilde{w}_{\text{rules}}\sqrt{\mathrm{CoalescedRuleF1}}\right)^2 \in [0, 1].$$
  The order-$1/2$ power mean prevents star-tree gaming (a perfect root with zero
  subgroups and zero rules is capped at $\tilde{w}_{\text{root}}^2 = 0.2025$) while
  preserving smooth credit across all three pillars of the Comparative Method:
  1. **Proto-Root (`Root`):** `SetCons(Root, C)`
     (`comparative_reconstruction.root_set_consistent_accuracy`), the set-consistent
     recoverable accuracy strictly in `[0, 1]` over concepts with positive
     `consistent_tie_upper_bound` under `blind_observed__with_outgroups` (fixing
     tie double-counting), paired with `root_mean_feature_ned`.
  2. **Inherited Subgroup Innovation & Discovery (`Sub`) & Internal Nodes:**
     `comparative_reconstruction.subgroup_innovation_score`, a Jaccard/union-style
     inherited-innovation weighted score across observable subgroups
     $V^*_{\text{sub}} = V_{\text{int}}(T^*_{\text{obs}}) \setminus \{\text{Root}\}$:
     each subgroup $u$ is weighted by $\tilde{w}^*(u) \propto h(L(u)) \cdot \Delta_{\text{FNED, inh}}(u)$
     (Shannon split entropy times inherited feature-NED excluding borrowed concepts),
     scored by $q(u) = \sqrt{\mathrm{SetCons}(u, \mathcal{C}) \cdot \mathrm{SetCons}(u, \mathrm{inh\_changed}(u))}$
     (which crushes root-copying), and penalized symmetrically in the denominator
     $1 + \mathrm{FP\_mass}$ where crossing false clades incur $\alpha = 1.0$ and
     compatible polytomy over-resolutions incur $\alpha = 0.5$. Reported alongside
     **`Topo`** (`subgroup_topology_ceiling`, $q \equiv 1$),
     `matched_internal_set_consistent_accuracy`, and
     `matched_internal_innovation_accuracy`.
  3. **Sound-Change Discovery (`Rules`):**
     `rules_chronology.coalesced_extensional_f1` (`comparative_reconstruction.coalesced_rule_f1`),
     accompanied by strict 1-to-1 `rule_extension_overall`, interacting-pair
     chronology (`relative_order_precedence_accuracy`, `relative_order_kendall_tau_b`),
     and diagnostic loan-stratified commuting rule-pair ordering
     (`loan_stratified_commuting_pair_count`, `loan_stratified_ordering_accuracy`).
- **Primary one-line topology metric — Observable `gRF-Sim`**
  (`phylogeny.observable_generalized_rf_similarity` = `1 - CID` evaluated against
  $T^*_{\text{obs}}$, alongside `observable_tree_newick`,
  `contracted_zero_change_nodes`, `observable_rooted_splits`,
  `observable_unrooted_splits`, and `observable_quartets`).
- **Complementary & legacy Oracle-normalized diagnostics** (retained for full
  backward compatibility):
  - **Full-Tree & Matched-Clade Oracle-Normalized Accuracy**
    (`proto_reconstruction.full_tree_oracle_normalized_accuracy`,
    `matched_clade_oracle_normalized_accuracy`,
    `full_tree_consistent_tie_normalized_accuracy`, plus deprecated aliases
    `full_tree_outgroup_oracle_efficiency`, etc.).
  - **Unnormalized exact & phonetic-distance diagnostics** —
    `proto_reconstruction.full_tree_validated_target.raw_exact_rate` and
    `raw_mean_feature_ned`.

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
