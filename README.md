# Cognate Reconstruction Harness

A deterministic historical-linguistics workbench and agent harness for
LLM-assisted phylogenetic tree, sound-change chronology, borrowing, and
proto-lexicon reconstruction. The model proposes linguistic hypotheses through
strict Pydantic-validated tools; deterministic Python engines expose alignment
and correspondence evidence, verify forward sound-change derivations, assemble
proto-forms, checkpoint/revert workspace state, and emit replayable JSONL audit
trails.

## Key Capabilities

- **Blind Joint Phylogeny & Comparative Reconstruction (`FamilyWorkspace`)**
  ([workspace/](cognate_reconstruction/workspace/),
  [family_orchestrator.py](cognate_reconstruction/agent/family_orchestrator.py),
  [forward_engine.py](cognate_reconstruction/rules/forward_engine.py)):
  Starts from an ungrouped flat polytomy (`Root`) over attested wordlists
  (CLDF, SynthPhylo `solver_input/`, or `WordlistInput` JSON, with optional
  inflectional paradigms) and jointly infers subgroups, merger-asymmetry
  rooting, ordered 10-operation segmental/prosodic/tonal sound-change cascades,
  borrowing strata, semantic shifts, morphological patterns, and ancestral
  proto-lexicons — gated by deterministic forward verification and the `R07`
  substance critic ([substance_critic.py](cognate_reconstruction/evaluation/substance_critic.py)).
- **Context Compaction, Reversible Checkpoints & Replayable Audit Logs**
  ([compaction.py](cognate_reconstruction/agent/compaction.py),
  [checkpoint.py](cognate_reconstruction/traversal/checkpoint.py),
  [events.py](cognate_reconstruction/hitl/events.py)):
  Every mutating tool call advances a monotonic workspace revision (`rev`),
  supports clean rollback (`revert_workspace` / `dissolve_clade`), atomically
  persists v4.0 `checkpoint.json` snapshots for in-place resume, and streams
  replayable `workspace_events.jsonl` logs. Long multi-turn sessions compact
  older conversation history into a structured `CompactionNotebook` while
  preserving 100% of active `FamilyWorkspace` state and the live `WorkingBoard`.
- **Stdio MCP Server (`cognate_reconstruction.mcp_server`)**
  ([mcp_server.py](cognate_reconstruction/mcp_server.py)):
  Thin stdio MCP server dynamically wrapping `default_workspace_tool_registry`
  with zero duplicated tool logic — exposing **39 model-visible
  Pydantic-validated typed tools** (plus 2 app-only UI snapshot/diff helpers =
  41 total), deterministic inline response compaction (`<= 8.8 KB`), atomic
  v4.0 checkpointing, and full `workspace_events.jsonl` replay parity with the
  standalone CLI and web workbench.
- **Installable Custom Agent Plugin & Live Side-Pane Phylogeny UI**
  ([.agents/plugins/cognate-reconstructor/](.agents/plugins/cognate-reconstructor/README.md)):
  Packages the stdio MCP server (`mcp_config.json`), a strictly isolated blind
  custom agent (`agents/comparative-reconstructor.md` with
  `excludeDefaultComponents: true` so held-out files on disk are never
  reachable), a finalization `Stop` hook (`scripts/stop_hook.py`), and a live
  interactive **MCP App side-pane UI** (`ui://cognate-workspace/tree.html`,
  bundled in [tree.html](cognate_reconstruction/mcp_app_static/tree.html) from
  [frontend/](frontend/)). As the model builds clades, sound laws,
  proto-lexicons, and borrowing arcs, the tree updates live and clicking any
  node, branch, rule, or borrowing injects structured linguistic context back
  into the model via `updateModelContext`.
- **Standalone Web Workbench UI (`cognate-reconstruct ui`)**
  ([ui/](cognate_reconstruction/ui/), [frontend/](frontend/),
  [hitl/](cognate_reconstruction/hitl/)):
  Local FastAPI + SSE server and React/TypeScript workbench featuring CLDF +
  `paradigms.csv` upload/inspection, live provider discovery (OpenAI,
  Anthropic, Gemini, LM Studio, Unsloth Studio), live cladogram & rule-tick
  visualization, timeline revision scrubbing, human-in-the-loop mid-run steering,
  and one-click resume from crashed or paused checkpoints.

## Quickstart

Python 3.11+ is required (existing local conda environment: `llm_reconstruction`).

```bash
# Core harness (blind-workspace & post-order CLI)
pip install -e ".[agent]"
python -m cognate_reconstruction.cli --help

# Standalone web workbench UI (FastAPI + SSE + bundled React frontend)
pip install -e ".[agent,ui]"
python -m cognate_reconstruction.cli ui --runs-dir runs --datasets-dir data

# Stdio MCP server (used directly or via .agents/plugins/cognate-reconstructor/)
pip install -e ".[mcp]"
python -m cognate_reconstruction.mcp_server
```

To use the installable Antigravity plugin and live side-pane Phylogeny Tree MCP
App (`ui://cognate-workspace/tree.html`), see
[.agents/plugins/cognate-reconstructor/README.md](.agents/plugins/cognate-reconstructor/README.md).
To rebuild the frontend bundles from TypeScript/React sources:

```bash
pnpm --dir frontend install
pnpm --dir frontend run build                                         # Standalone UI -> cognate_reconstruction/ui/static/
pnpm --dir frontend exec vite build --config vite.mcp-app.config.ts   # MCP App -> cognate_reconstruction/mcp_app_static/tree.html
```

## Start here

- [Plugin & MCP App guide](.agents/plugins/cognate-reconstructor/README.md):
  stdio MCP server, isolated custom agent, `Stop` hook, and side-pane tree UI.
- [Current state](docs/current_state.md): implemented architecture, latest
  benchmark and audit results, known limitations, and superseded decisions.
- [Research plan](docs/research_plan.md): completed phases, next priorities, and
  explicit scope boundaries.
- Session handoff (`docs/session_handoff.md`, local and untracked): live session
  status and handoff notes when present; absent from fresh checkouts.
- [Experiment policy](docs/experiment_policy.md): testing order, model guidance,
  budgets, provenance, and honest reporting rules. Read before any live run.

## How it works

The harness supports two execution modes sharing the same deterministic
alignment, phonology, and evaluation core:

- **Blind joint `FamilyWorkspace` mode (`infer --mode blind-workspace`, MCP server, Web UI):**
  Begins from an ungrouped polytomy of attested varieties and lets the model
  interleave topology proposals (`propose_clade`, `move_subclade`,
  `dissolve_clade`, `reroot_tree`), ordered branch sound laws
  (`test_sound_law`, `test_rule_cascade`, `edit_branch_rules`), contact/loan
  stratification (`check_loan_stratum`, `mark_borrowing`), semantic shifts,
  morpheme segmentation, proto-lexicon assembly (`test_proto_assembly`,
  `commit_node_proto_lexicon`), and full-tree verification
  (`verify_family_derivation`, `finalize_reconstruction`).
- **Fixed-tree post-order node mode (`infer`):**
  1. Supply tokenized lexicons and a classification tree in Newick. CLDF
     ingestion retains source identity, cognacy memberships, partial slices,
     and provenance.
  2. The harness traverses every internal node in post-order, preserving
     polytomies.
  3. Each node session examines its direct children (observed languages or
     reconstructed candidate beams) and commits either an ordered rewrite
     cascade or a proto-inventory mapping correspondence patterns to
     proto-segments.
  4. Deterministic code executes the commitment, builds the parent beam,
     records diagnostics and trajectories, and checkpoints completed nodes.

Historical targets are withheld evaluation data; anchors are explicitly visible
supplementary evidence with a declared policy. A failed node in fixed-tree mode
may receive an explicit identity fallback, which is always distinguished from a
model commitment.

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
| [Blind workspace prompt](cognate_reconstruction/agent/prompts/family_workspace_prompt.md) | Packaged joint phylogeny + comparative-method system instructions |
| [Plugin & MCP App guide](.agents/plugins/cognate-reconstructor/README.md) | Installable custom agent, stdio MCP config, Stop hook, and tree side-pane |
| [Runtime system prompt](cognate_reconstruction/agent/prompts/system_prompt.md) | Packaged fixed-tree node-mode model instructions |
| [Stored-hypothesis addendum](cognate_reconstruction/agent/prompts/stored_hypothesis.md) | Incremental `base_hypothesis_id` patching, conditioning, and class workflow |
| [Inventory design archive](docs/proto_inventory_design.md) | Frozen 2026-08 design and experiment notebook; not the active queue |
| [Shared-innovation proposal](docs/history/shared_innovation_note.md) | Deferred historical report design, not an implemented feature |
| [Predecessor migration note](docs/history/migration_from_llm_cognate_reflexes.md) | Boundary with the predecessor corpus-generation repository |

## Repository map

```text
cognate_reconstruction/
  cli.py, inspect_run.py, visualize_run.py   CLI entrypoints, text/JSON inspection, HTML viewer
  mcp_server.py       stdio MCP server (39 model-visible + 2 app-only tools) & MCP App host
  mcp_app_static/     single-file side-pane Phylogeny Tree MCP App bundle (tree.html)
  ui/                 FastAPI + SSE standalone workbench backend, dataset/provider APIs, replay
  hitl/               workspace event bus (workspace_events.jsonl), UI traces, mid-run steering
  workspace/          FamilyWorkspace state, topology mutations, cognacy, contact/loan strata
  schemas/            strict Pydantic serialized contracts (WordlistInput, workspace, ingestion)
  ingestion/          JSON/CLDF/SynthPhylo loaders, paradigm ingestion, provenance
  tree/               minimal Newick tree model and native n-ary traversal
  alignment/          LingPy alignment, correspondences, units-v2/v3, environments
  phonology/          conservatism, tonal/prosodic profiles, natural classes
  rules/              10-op forward sound-change engine, literal DSL parser, contrast diagnostics
  forward/            forward branch & family derivation verifier
  traversal/          tree walk, beams, inventory assembly, v4.0 atomic checkpoints
  agent/              provider adapters, typed tools, orchestrators, context compaction
  evaluation/         exact/graded scoring, SynthPhylo CRS/gRF-Sim, R06 forward, R07 critic
  benchmarks/         benchmark builder and repeated-run aggregation
  synthesis/          synthetic families and answer-key scoring
frontend/             React + TypeScript + Tailwind v4 UI & MCP App source (Vite + Vitest)
.agents/plugins/      installable Antigravity plugin (agent, mcp_config.json, Stop hook, logo)
benchmarks/           published and synthetic definitions
examples/             fixtures, trees, sampling and price-table configurations
skills/               operator instructions and driver
tests/
  workbench/          core harness, phonology, evaluation, and protocol test suites
  mcp/                stdio MCP server, schema/size budgets, plugin manifest & Stop hook tests
  ui/                 FastAPI + SSE, replay, resume, CLDF cleanup, and security tests
tools/                offline research, ceiling, and audit probes
```

`runs/` and local corpus checkouts under `data/` are ignored. Never commit keys,
large corpus checkouts, or raw live runs. Small redacted regression fixtures and
compact research summaries may be committed when a task needs them.

## Development and first checks

Python 3.11+; the existing local environment is `llm_reconstruction`.

```bash
conda run -n llm_reconstruction python -m cognate_reconstruction.cli --help
conda run -n llm_reconstruction python -m pytest -q -k 'not local_run_artifacts'
pnpm --dir frontend test -- --run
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
