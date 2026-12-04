# Changelog

## Unreleased

### Post-Part-1 Live Validation (`B10b`) & Recovery Overrides (2026-12-04)

- **`B10b` live real-family validation (`gemini/gemini-3.8-flash`):** Completed
  serial full-tree Burmish (`3/3`, `93` turns, `$2.98` cached / `85.7%` hit) and
  Polynesian (`7/7`, `193` committed / `264` total turns across 2 resumes,
  `$7.12` cached + 1 timeout / `88.9%` hit) benchmarks on the stabilized
  codebase with `0/1,803` positive `log_score`s and `0`
  `invalid_proto_symbol_commitment` hard defects (`10/10` nodes bit-for-bit
  parity on `$0` replay; `0` conditioned claims / `0` phoneme classes live).
  Burmish `proto_burmish` (`N=54`) cut root unaccounted columns `65.0% -> 36.1%`,
  tied-top `12/54 -> 1/54`, and tiered `R07` hard defects `8 -> 3`, lifting top
  NED `0.6971 -> 0.6362`, `task01-v1` `9/54` top / `12/54` beam,
  `suprasegmental-stripped-v1` `11/54` (`20.37%`) top / `17/54` (`31.48%`) beam,
  and `R06` top `0.5841` / 2-pass `0.5987`. Polynesian `proto_polynesian`
  (`N=46`) held `30/46` (`65.22%`, NED `0.1535`, `suprasegmental-stripped-v1`
  `0.1400`) top / `34/46` (`73.91%`, NED `0.0832`) beam, lifted `R06` top
  `0.7828` (beam `0.8645`), cut root unaccounted columns `27.8% -> 16.6%`,
  eliminated top ties (`4/46 -> 0/46`, expected top-exact `30.0` vs `29.5`), and
  cut tiered `R07` hard defects `23 -> 11`.
- **Live-discovered recovery CLI overrides:** Added opt-in
  `--unknown-cost-reserve-usd` (positive per-request reserve charged against
  `--max-total-cost-usd` for bounded `--resume` after unknown-state timeouts)
  and resume-only `--resume-max-turns` / `--resume-max-tool-calls` (`0` =
  unlimited, relying on cost/time/stall caps). Both preserve checkpoint
  `configuration_sha256`, fail fast before writing checkpoints, log
  `RESUME_SETTINGS_CHANGED` events, and are validated/forwarded by
  `tools/real_family_benchmark_probe.py run-stage2-resume`. Verified at `1,421`
  passing tests (`--ignore=tests/workbench/test_failure_audit.py`).

### Part 1 Audit Stabilization — Stages 1 & 2 (2026-11-27)

- **Stage 1 hardening:** Repaired recursive Gemini `anyOf` null schema handling
  and truncated tool-call JSON recovery; hardened UTF-8 torn-tail request
  journaling, unknown-cost retry-wait accounting, and post-overlay `--resume`
  integrity; fixed `LingPyAligner` / `units.py` / `RuleEngine` / parser edge
  cases (`variant_0` empty guard, best-first `MAX_UNIT_TUPLES` truncation,
  override outgroup/anchor preservation); added structural guards forbidding
  literal `+`/`-`/`null` `proto_segment` commitments on new runs while keeping
  `tolerant_legacy_deserialization()` for archived artifacts; synced overlay
  visibility across `get_alignments`, `search_forms`, and `local_witnesses`;
  eliminated `R07` critic length-bias false positives and scoped oracle
  topological edges with cycle telemetry.
- **Stage 2 beam math:** Normalized `beam.normalize_and_prune` `log_score` to
  `ln(p) <= 0.0` (0 positive log-scores across 5,361 replayed candidates);
  tracked pre-normalization `raw_log_mass` for `evidence_quality_m`;
  renormalized `survey_child_beam_top_k` capped beams; added `ln(2)` singleton
  component cladistic margin cap, `60/40` witness secondary penalty, stem-first
  `cladistic_tie` tie-break at `d=2`, and `Δg`-exempt `cladistic_tie` spans.
- **Stage 2 alignment, boundaries, & rules:** Stripped `+`/`-` before LingPy SCA
  and deterministically re-inserted them at phonetic seams (superseding §12.5
  for new runs while preserving opt-in `legacy_boundary_blocks=True` for legacy
  replay so 364/364 historical scores and 11/11 beams/reports remain unchanged);
  made environments boundary-transparent unless `+`/`-` is named; preserved
  `FormAnalysis` through intact rule execution; added occurrence-indexed
  reduplication (`cog:<id>#2`) and strict `whole:unknown` separation.
- **Stage 2 context association, evaluation, critic, & oracle:** Upgraded
  `context_association_pairs` to Fisher p-value ranking (`alpha=0.05`) across
  boundaries with model-controlled natural-class testing (`19` built-in IPA
  classes + active/inline classes); added additive 2-pass relabelling-invariant
  `R06` (`relabel_invariant_corpus_bcubed_f1`) and beam-best `R06` in
  `evaluation/forward.py`, additive `suprasegmental-stripped-v1` diagnostic in
  `evaluation/diagnostics.py`, tiered `R07` `audit_run_directory` hard defects
  vs non-blocking advisory warnings, and `--units-v2` / `--strict-internal`
  modes on `tools/oracle_ceiling.py`. Verified at `1,417` passing tests.

### Real-Family Benchmarking, Protocol Consolidation, & Waves 1–2 (2026-11)

- **B01–B06b scaling & real-family benchmarks:** Wired
  `--tied-confidence-threshold`, watermark-gated compaction hysteresis
  (`--compaction-watermark-tokens`), `tools/hypothesis_critic_probe.py audit-run`,
  cached-aware `--price-table` billing, incremental `base_hypothesis_id`
  patching (`stored-hypothesis-v2`), true-merger scoping in contrast diagnostics,
  and `excessive-unaccounted-residue-drop` commit guards. Completed full-tree
  Burmish (`B04`) and `7/7`-node Polynesian (`B06b`, `30/46 = 65.22%` exact at
  `US$4.52` cached) on `gemini/gemini-3.8-flash`.
- **Phases B & C (tool ergonomics & consolidation):** Completed 100% 13-tool
  schema/`$defs` documentation, upgraded `search_forms` (NFC/NFD diacritic
  matching, wildcards, pre-pagination summaries), added `detail="summary"`
  preview slimming, extracted packaged markdown prompts (`system_prompt.md`,
  `stored_hypothesis.md`, `critic_system.md`), and consolidated
  `stored-hypothesis-v2` into canonical `stored-hypothesis` (alias preserved).
- **Wave 1 (`P4a`, `P0`, `P1`):** Added `SharedCorrespondenceClaim`
  `member_set_ids` auto-expansion and `exclude_set_ids` / local-choice carving;
  partitioned disjoint unit co-occurrence components to eliminate cross-etymon
  concatenation chimeras; added `k=3` `--survey-child-beam-top-k`, `g <= 1`
  `--max-group-deviations` pruning, `test_rule_cascade(detail="summary")`, and
  `get_alignments(candidate_mode="top1")` payload slimming.
- **Wave 2 (`P3`, `P2-Slim`, phoneme classes):** Added `cladistic_tie`
  peripheral-span scoring and incremental `span_dispositions`/`residue_dispositions`;
  introduced canonical `ContextExpression.slots` IR, monotone fixed-point
  `resolve_columns`, Strict Elsewhere Condition, and survey-to-assembly neighbor
  diagnostics; added `--phoneme-class-mode off|model|file` with `$CLASS_ID`
  desugaring and `PhonemeClassReviewHook`.
- **`B07`–`B09` live benchmarks (`gemini/gemini-3.8-flash`):** `B09` (Wave 1 +
  Wave 2 + `cladistic_tie` + model phoneme classes) committed `10/10` internal
  nodes without fallback (`$6.86` combined cached spend): Polynesian `7/7`
  reached `36/46` (`78.26%`) beam exact / `30/46` (`65.22%`) top exact
  (`$3.85`), and Burmish `3/3` achieved the first root full-symbol beam exact
  hits (`2/54`) and lifted `R06` F1 to `0.5401` (`$3.02`).

### Post-Review Diagnostics & Tools — R01–R07 (2026-10 to 2026-11)

- **R01 contract repairs:** Repaired token-conditioned native JSON/handle
  commits, pre-dispatch request journaling for abrupt-loss cap accounting,
  same-set condition-overlap diagnostics, and analysis-preserving `best_lexicon`.
- **R02–R04 model diagnostics:** Built Stage A usability and Stage B/C
  multi-outgroup judgment panels, `--price-table` (`examples/pricing/`),
  `tools/experiment_batch.py` whole-batch ledger, `--stop-after-node`,
  template-driven `--reasoning-history auto` (sustaining Gemma 4 thinking across
  tool loops), and creation-time tool-result slimming. Both `gemini/gemini-3.8-flash`
  and local dense `qwen3.8-27b` (`32,768` output cap) scored `19/19` on Stage C,
  while 3B-active `qwen3.6-35b-a3b` stalled without outgroup inspection.
- **R05–R07 offline research tools:** Added two-level propagation and robustness
  study (`tools/propagation_robustness_probe.py`), withheld-daughter forward
  prediction evaluator and probe (`evaluation/forward.py`,
  `tools/forward_prediction_probe.py`), and source-linked hypothesis critic
  (`evaluation/critic.py`, `tools/hypothesis_critic_probe.py`).

### Foundation Contracts — Tasks 02–06 (2026-10)

- **`task02-v1` evaluation contract:** Added historical target binding validity,
  provisional proxy annotations (Old Burmese at `burmic`), conditional vs
  end-to-end denominators, outside-selection diagnostics, and six targeted
  synthetic diagnostic cases.
- **`units-v2` evidence contract & repair:** Unified typed morpheme/cognate
  pieces and exact column bindings through parent beams (`independent-etyma-v1`
  support counts, scoped outgroup witnesses, normal serialized piece scoring,
  trajectory `5.0`, checkpoint `3.0`).
- **Protocol revision (`stored-hypothesis`):** Added compact choices, immutable
  preview handles distinguishing executable from commit-ready hypotheses, and
  corrected runtime instructions removing false cascade-impossibility claims.
- **Provider recovery:** Separated conservative provider failure causes from
  protocol fallbacks, disabled nested SDK retries, bounded retry/backoff with
  `Retry-After`, added `operational-retry-v1` completed-node-only resume, and
  wired atomic `run_summary.json` incomplete/VOID accounting.

### Proto-Inventory Architecture, Provider Controls, & Baselines (2026-08)

Detailed design rationale and dated experiments from this period are archived in
[docs/proto_inventory_design.md](docs/proto_inventory_design.md).

- **Per-correspondence-set proto-inventories:** Added the proto-inventory commit
  path, deterministic `ProtoInventoryAssembler`, `test_proto_assembly`, derived
  per-branch rules, trajectory `3.0` shape-specific `high_quality` gating,
  outgroup witness polarization (`polarize`), and sibling evidence exposure.
- **Morphological boundaries & partial cognacy:** Added CLDF `Partial_Cognacy`
  ingestion, multi-node gold target bindings, and morpheme boundary alignment
  (superseded for new runs by Stage 2 boundary-free alignment above).
- **Evidence ergonomics & inspection:** Added paginated `summarize_correspondences`,
  superseded read-only tool-result compaction, `ReconstructionStep.correspondence_maps`,
  and interactive HTML run reports (`visualize-run`).
- **Oracle & ceiling probes:** Added `tools/oracle_ceiling.py`,
  `tools/assembly_ceiling.py`, and selection-bar baselines, plus a guard
  preventing rule cascades from erasing whole words.
- **Provider controls & Gemini preset:** Added `--preset gemini` (thought-signature
  stripping/restoration, `--reasoning-effort`, refusal of unseeded
  `--provider-seed-base`, preset-aware `--temperature` default of `1.0` for
  Gemini vs `0.1` local), `cached_input_tokens` and `reasoning_output_tokens`
  tracking, and mechanical refusal of web-search/grounding options in
  `load_provider_options`.

## 0.2.0

- Refocused the installed project on `cognate_reconstruction`.
- Migrated CLDF ingestion and Newick traversal out of the legacy generator.
- Added strict historical-anchor files and CLI policies.
- Added provider-neutral LiteLLM configuration, safe secret handling, request
  normalization tests, retry controls, run budgets, and LM Studio as an
  optional preset.
- Added structured event JSONL, provider/usage metadata, per-node metrics,
  failed trajectories, and atomic checkpoint/resume.
- Added ordered cascade preview, mechanical quality diagnostics, and visible
  identity-without-inspection/testing flags.
- Rejected mechanically empty sound laws such as `p > p`; historical
  trajectories containing them remain auditable but are excluded from
  high-quality exports.
- Versioned trajectories at 2.0 and added validation, summary, filtering, and
  generic training-example export commands.
- Archived the former Stage-1/Stage-2 generator, commands, tests, and metadata
  in the [predecessor repository](https://github.com/acraevschi/llm_cognate_reflexes);
  only the curated lineage CSV is carried forward, as
  `data/historical_lineages.csv`.

## 0.1.0

- Initial Lexibank corpus-generation and reconstruction workbench experiments.
