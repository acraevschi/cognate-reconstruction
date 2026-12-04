# Benchmarks and evaluation

For current project status read [current state](current_state.md) and
[experiment policy](experiment_policy.md). For active evaluation, evidence, and
real-family benchmark specifications read
[evaluation contract](research/evaluation_contract.md),
[evidence contract](research/evidence_contract.md), and
[real-family benchmarks](research/real_family_benchmarks.md).

> **Interpretation notes:** Outside-selection exact hits exceed literal daughter
> copying, not proof of historical inference. Old Burmese at `burmic` is a
> provisional proxy target. Per-word B-Cubed F1 measures intra-word aligned
> repetition structure rather than cross-lexicon phoneme-mapping consistency —
> read it alongside exact match, NED, and corpus-wide `R06` B-Cubed F1.

Four benchmark and diagnostic layers are used here, each answering a different
question:

| Kind | Gold / truth | Answers | Leakage |
| --- | --- | --- | --- |
| **Published families** (`benchmarks/*.json`) | Published proto-form or attested ancestor | How the harness performs on real linguistic datasets and compares to literature | Severe and unfixable for older datasets |
| **Synthetic families** (`benchmarks/synthetic/*.json`) | Proto-lexicon and true cascades written in-repo | Whether the harness recovers sound changes, ordering, and directionality it could not memorize | None by construction |
| **Diagnostic suites** (`benchmarks/diagnostic/*.json`) | Targeted synthetic cases and paired claim packets | Isolated usability, outgroup judgment, two-level propagation, forward prediction, and criticism | None / controlled |
| **Offline ceilings** (`tools/oracle_ceiling.py`, `tools/assembly_ceiling.py`) | Same gold with answer-key-assisted rules or column assembly | Architectural bounds on rules, selection, and column-wise assembly | Not applicable |

An oracle or assembly ceiling bounds a deterministic procedure; a live run
measures a model. They are never interchangeable and are always printed in
separate blocks.

## Published benchmarks (`benchmarks/*.json`)

A published benchmark is defined declaratively in JSON and built from local
CLDF:

```bash
python -m cognate_reconstruction.cli build-benchmark --name polynesian
python -m cognate_reconstruction.cli build-benchmark --name burmish
```

This reads `benchmarks/<name>.json`, loads the named CLDF dataset, selects
concepts where every chosen daughter shares a cognate set with the target
variety, hides the target variety as a `target` binding, and writes the derived
(gitignored) payload to `runs/benchmarks/<name>.json`. Pass
`--definition <path> --output <path>` for a definition outside `benchmarks/`.

Three published definitions ship:

| Definition | Dataset | Gold target(s) | Daughters | Concepts |
| --- | --- | --- | --- | --- |
| `polynesian` | `data/lexibank/walworthpolynesian` | Proto-Polynesian (`reconstructed`) | 10 | 46 |
| `romance` | `data/lexibank/meloniromance` | Latin (`attested`) | 5 | 900 |
| `burmish` | `data/lexibank/hillburmish` | Proto-Burmish (`reconstructed`) & Old Burmese (`attested`, proxy) | 7 | 54 (37 at `burmic`) |

`romance` uses the Ab Antiquo dataset (Meloni, Ravfogel & Goldberg 2021), where
published neural baselines exist; requiring all five daughters to share cognacy
with Latin reduces 5,419 Latin entries to 900 concepts (bounded by Romanian's
1,506 forms). Further local-corpus candidates (`mcd` with multi-depth Oceanic
proto nodes; `acd` with 1,064 Austronesian varieties needing `max_concepts`) can
be added as JSON definitions without new code once a research owner defines
their evaluation claim.

### Concept selection and target hiding

`concept_selection: fully_cognate_with_target` requires every daughter to share
a cognate set with the gold entry rather than merely attesting the gloss. That
keeps the task focused on phonological reconstruction instead of lexical
replacement (e.g., Proto-Polynesian `*f a n o` vs. Hawaiian `h a e l e`).

Leaving a gold variety in the leaf lexicons would invalidate every score. The
definition schema refuses a target listed as a daughter before reading data,
`prepare_payload` removes all bound target varieties unconditionally, and
`assert_targets_are_hidden` verifies every target binding (not only the first).

### Leakage and provenance

Published reconstructions and attested ancestors such as Latin appear widely in
pretraining corpora. Because directionality reasoning deliberately lives in the
model rather than in a hard-coded table, a live score on a published family
cannot rule out memorization.

What trajectories do support is a structural audit: every `polarize` call is
logged, contrast-reducing commits require a `directionality_rationale`, and
`inspect-run` reports under `directionality` whether contrast-reducing commits
preceded `polarize` calls that actually returned out-groups (at the root, none
exist). This check never reads prose or gates commits; see
[report, reject, or score](report_reject_or_score.md). Benchmark definitions
also record `provenance.publication_date` so future post-cutoff datasets can be
added as leakage-controlled published definitions.

## Burmish: two gold nodes and partial cognacy

`benchmarks/burmish.json` tests multi-level reconstruction with seven daughters,
54 concepts, and two stacked gold nodes — `proto_burmish` (`hillburmish:ProtoBurmish`,
reconstructed) above `burmic` (`hillburmish:OldBurmese`, attested over 37 of the
54 concepts). Both copy baselines are **0.000** (no daughter attests the gold's
tone categories or pre-glottalized initials), so unlike Polynesian no live exact
hit can come from copying a daughter unchanged.

Stage 2 `tools/oracle_ceiling.py --oracle assembly` ceilings (beam width 5;
synced with [analysis tools](analysis_tools.md)):

| Gold node | Concepts | Legacy whole-string (`--oracle assembly`) | Partial cognacy (`--oracle assembly --units-v2`) |
| --- | --- | --- | --- |
| `proto_burmish` | 54 | **49/54 (90.7%)**, NED `0.040`, F1 `0.993` | **43/54 (79.6%)** top / **45/54 (83.3%)** beam, NED `0.051` / `0.042` |
| `burmic` (provisional proxy) | 37 | **27/37 (73.0%)**, NED `0.078`, F1 `0.977` | **30/37 (81.1%)** top / **31/37 (83.8%)** beam, NED `0.034` / `0.028` |

Tree and binding notes:

- **Subgrouping:** Nishi's (1999) Burmic/Maruic split groups Rangoon Burmese
  with Achang and Xiandao under `burmic` (giving a valid multi-child internal
  node, unlike Lama's 2012 split which leaves Rangoon unary and gets pruned by
  `normalize_tree`).
- **Provisional `burmic` binding:** Old Burmese is the ancestor of Burmese, not
  of Achang or Xiandao. It is approved as a temporary proxy (analogous to
  Classical Latin in `romance`) and can be removed by deleting the second entry
  of `targets` without changing concept selection (pinned via
  `concept_selection_source_variety_id` and tested by
  `test_dropping_the_temporary_binding_changes_nothing_else`).
- **Partial cognacy (`units-v2`):** `hillburmish` codes per-morpheme cognacy
  in `Partial_Cognacy` (see [running inference](running_inference.md#cognate-memberships)).
  Under `units-v2` ([evidence contract](research/evidence_contract.md)), both
  survey and assembly operate on cognate-unit analyses rather than mismatched
  whole strings, eliminating the legacy survey/assembler grouping mismatch.
- **`meloniromance` caveat (unmeasured):** Grapheme/phoneme pairs are reduced to
  their realized right-hand phoneme (`ɪ/j → j`, `u/w → w`; see
  [running inference](running_inference.md#graphemephoneme-tokens)). Because
  both sides in `meloniromance` are phonetic segments, a model reconstructing
  left-side `*ɪ` against gold `j` is currently scored wrong; whether Latin gold
  alternatives should accept both sides remains unmeasured.

## Synthetic families (`benchmarks/synthetic/*.json`)

Synthetic families generate daughter lexicons by running `RuleEngine.apply_rules`
forward down a tree from a known proto-lexicon and per-branch cascades, writing
the payload (`runs/benchmarks/<name>.json`) and the answer key
(`runs/benchmarks/<name>.answer-key.json`) to **separate files**:

```bash
python -m cognate_reconstruction.cli build-synthetic --name synthetic_hard
```

Branches are named by their lower node, so cascades on internal nodes create
true shared innovations. Fresh withheld synthetic families eliminate training
memorization, though repeated tuning on checked-in families can still overfit.

Three synthetic families ship:

| Family | Daughters | Concepts | Contents & context-free oracle ceiling (width 5) |
| --- | --- | --- | --- |
| `synthetic_regular` | 4 | 16 | One shared innovation per subgroup, one private per leaf, all invertible. Oracle: `16/16`. |
| `synthetic_hard` | 5 | 25 | Sister-disambiguated merger, single-branch segment retention (`*ʔ`), ordered chain shift, conditioned split; gold at `proto`, `west`, `east`. Oracle: `22/25` top / `25/25` beam at `proto` & `west`; `22/25` top & beam at `east` (both children lost `*ʔ` in `leaf`, `tooth`, `tree`). |
| `synthetic_noisy` | 4 | 16 | `synthetic_regular` plus two irregular forms, a loan, and a semantic mismatch. Oracle: `16/16`. |

Optional `noise` (`irregular_forms`, `loans`, `semantic_mismatches`, seeded) is
recorded in the answer key; answer-key lexicons represent the regular cascade
output prior to noise so anomaly reporting can be evaluated explicitly. Because
the rule DSL has no empty-target insertion, branches containing deletions are
marked `invertible: false` with no inverse cascade (see
`tools/branch_recoverability.py`).

Score committed rules and directionality against a synthetic answer key with:

```bash
python -m cognate_reconstruction.cli score-synthetic \
  --answer-key runs/benchmarks/synthetic_hard.answer-key.json \
  --run-dir runs/my-run
```

This reports three non-gating measures: **literal rule precision/recall** (lower
bound), **functional recovery** (applying committed cascades to child gold), and
**directionality** (`misdirected_rule_count`: rules scoped to branches that did
not innovate). Always read `misdirected_rule_count` beside `failed_nodes`: when
an intermediate node falls back to identity, a parent may validly account for
lower-level changes at the root, yielding high root accuracy with low branch
precision.

## Diagnostic suites (`benchmarks/diagnostic/`)

Seven checked-in diagnostic suites isolate specific harness, reasoning,
propagation, and evaluation capabilities:

| Suite file | Version | Scope & cases | Driver / study |
| --- | --- | --- | --- |
| `synthetic-diagnostic-suite-v1.json` | `task02-v1` | 6 cases (`retention`, `conditioned`, `morphology`, `propagation`, `identity`, `lost_contrast`) for offline controls and evaluation contracts | `tools/diagnostic_suite.py` |
| `stage-a-usability-v1.json` | `r02-stage-a-v1` | Stage A: supplied token-conditioned hypothesis, unit choice, revision, and handle commit | `tools/model_diagnostic_probe.py`, [model diagnostics](research/model_diagnostics_r01_r04.md) |
| `stage-b-retention-v1.json` | `r02-stage-b-v1` | Stage B: 16 synthetic etyma testing single-outgroup cognate-unit retention vs. counterevidence | `tools/model_diagnostic_probe.py`, [model diagnostics](research/model_diagnostics_r01_r04.md) |
| `stage-c-multi-outgroup-v1.json` | `r04-stage-c-v1` | Stage C: multi-outgroup parsimony judgment (19 decided opportunities, 4 tied items for warranted uncertainty) | `tools/multi_outgroup_judgment_probe.py`, [model diagnostics](research/model_diagnostics_r01_r04.md) |
| `two-level-propagation-v1.json` | `two-level-propagation-v1` | `R05`: two-level intermediate propagation, unit-analysis preservation, tied-beam retention, and tree rotation | `tools/propagation_robustness_probe.py`, [propagation study](research/propagation_robustness_study.md) |
| `forward-prediction-v1.json` | `r06-forward-v1` | `R06`: masked-daughter forward-prediction feasibility and corpus-wide B-Cubed evaluation | `tools/forward_prediction_probe.py`, [forward prediction](research/forward_prediction_feasibility.md) |
| `r07-hypothesis-critic-v1.json` | `r07-critic-corpus-v1` | `R07`: balanced paired corpus (6 dev, 10 held-out, 2 gold-boundary controls) for source-linked claim criticism | `tools/hypothesis_critic_probe.py`, [hypothesis criticism](research/hypothesis_criticism_feasibility.md) |

## Running benchmarks and staged real-family probes

A single run is useful for debugging or a labelled pilot, not a stable quality
estimate. `run-benchmark` executes each repetition in its own subprocess and
directory (`seed-00/`, …), writing `aggregate.json` and `aggregate.txt` with
spread across repetitions alongside a per-seed table:

```bash
python -m cognate_reconstruction.cli run-benchmark \
  --benchmark polynesian --model '<model-id>' --preset lm-studio \
  --provider-config examples/sampling/gemma-4-26b-a4b.json \
  --temperature 1.0 --seeds 3 --out-dir runs/sweep-polynesian
```

Seeds that finished with fallback nodes (`result.json` written, losses in
`node_failures`) are reported separately from **abandoned** seeds that exhausted
`--max-failed-nodes` (`TooManyNodeFailuresError`, no `result.json`, classified
as `run-abandoned-no-result`). Legacy raw sweep summaries exclude fallback nodes
from conditional quality means; `task02-v1` (`tools/evaluate_run.py`) evaluates
over the full intended node/concept set with explicit fallback and missing
labels. Pass `--provider-seed-base` for seeded OpenAI-compatible sweeps (refused
on Gemini, which has no seed) and `--infer-arg=--FLAG=VALUE` for extra `infer`
flags beyond those forwarded directly (see [running inference](running_inference.md#beam-policy-phoneme-classes-and-report-extensions)).

### Staged real-family driver (`tools/real_family_benchmark_probe.py`)

For real-family benchmark campaigns (`burmish` and `polynesian`),
`tools/real_family_benchmark_probe.py` drives the staged `B02`–`B09` workflow
(`B02`, `B04`, `B06`, `B07`, `B08`, `B09`):

1. **Manifest freeze:** locks model, sampler, protocol, beam policy,
   phoneme-class mode, instruction/tool digests, and stage caps before launch.
2. **Stage 1 gate & Stage 2 resume:** runs bounded initial nodes (`--stop-after-node`
   or Stage 1 caps), verifies audit/cost gates, and resumes through Stage 2
   under cumulative caps via `checkpoint.json` and `checkpoint.requests.jsonl`.
3. **Evaluation & counterfactual replay:** runs `task02-v1`, `task04-units-v1`,
   `suprasegmental-stripped-v1`, `R06`, and tiered `R07` audits, plus offline
   beam-policy counterfactual replays — including `b09_cladistic_tie` parity
   checks against banked commitments.

Inspect available subcommands and stage options with:

```bash
python tools/real_family_benchmark_probe.py --help
```

See [real-family benchmarks](research/real_family_benchmarks.md) for campaign
results and stage definitions.

### Pinning sampling configuration

A live score depends on the exact sampler, not only the model ID. Local servers
such as LM Studio otherwise inject UI defaults (for example `repeat_penalty:
1.1`, which alters logits even at greedy `temperature 0`), invisible to
`configuration_sha256`. Always pass an explicit `--provider-config` and
`--temperature` using the checked-in model profiles under
[examples/sampling/](../examples/sampling/README.md) (including
`examples/sampling/gemma-4-26b-a4b.json` and
`examples/sampling/qwen3.6-35b-a3b.json`). Non-zero temperature is required for
`--provider-seed-base` to vary anything beyond server nondeterminism.

## Graded metrics and evaluation stack

Exact token equality misses near-misses and conflates systematic relabelling
with unsystematic error. The active evaluation stack combines five complementary
layers (run offline against any finished or abandoned run directory via
`python tools/evaluate_run.py --run-dir <dir>`):

- **`task02-v1` (`tools/evaluate_run.py`, [evaluation contract](research/evaluation_contract.md)):**
  Primary run-directory evaluator over intended nodes and concepts, supporting
  finished and abandoned runs with explicit direct-fallback, descendant-fallback,
  and missing-output labels. Reports exact match, token edit distance,
  normalized edit distance (NED, lower is better), beam-best NED and graded
  selection gap, and per-word B-Cubed F1 (higher is better), all with
  distributions rather than pooled means alone.
- **`task04-units-v1` ([evidence contract](research/evidence_contract.md)):**
  Unit-level partial-cognacy evaluation (`cognate_unit_exact`) verifying that
  intermediate nodes preserve `FormAnalysis` provenance rather than collapsing
  to `whole:unknown`.
- **`task01-v1` & `suprasegmental-stripped-v1` (`evaluation/diagnostics.py`):**
  Preserves historical `task01-v1` diagnostics alongside the additive
  `suprasegmental_stripped` diagnostic, which evaluates exact match and NED
  after stripping tone/length/suprasegmental markers (separating segmental
  reconstruction from tone-notation mismatches on tonal families like Burmish
  without altering strict scores).
- **`R06` forward & corpus-wide B-Cubed (`evaluation/forward.py`, [forward prediction](research/forward_prediction_feasibility.md)):**
  Measures cross-lexicon phoneme-correspondence consistency via corpus-wide
  B-Cubed F1, Stage-2 2-pass relabelling-invariant
  `relabel_invariant_corpus_bcubed_f1`, and beam-best `R06` F1.
- **`R07` tiered hypothesis critic (`evaluation/critic.py`, `audit_run_directory`, [hypothesis criticism](research/hypothesis_criticism_feasibility.md)):**
  Source-linked mechanical checks separating **hard defects**
  (`invalid_proto_symbol_commitment`, `unanimous_outgroup_contradiction`,
  `uninspected_outgroup_citation`) from non-blocking **`advisory_warnings`**
  (`unaddressed_strong_context_split`, `commitment_sliced_peripheral_span`).

**"Held out" names two distinct quantities:** `held_out_convergence_rate` /
`held_out_unaccounted_column_rate` measure an internal concept split that never
leaves the node, whereas `HistoricalTargetEvaluation` / `gold_target_evaluation`
score against the withheld answer key (`inspect-run` prints them as `held-out
concepts` vs. `gold exact` / `gold distance` / `gold b-cubed`).

## Structural baselines and live results

Always read live figures beside a benchmark's gold-free single-daughter copy
baseline and its answer-key selection diagnostic (`tools/identity_commit_probe.py
--baseline`):

| Gold node | Copy one daughter | Best attested form per concept | Selection-bar mean NED |
| --- | --- | --- | --- |
| `proto_polynesian` (46 concepts) | 0.587 (East Futuna) | 0.826 (38/46) | 0.045 |
| `synthetic_hard:proto` (25 concepts) | 0.560 | 0.840 (21/25) | 0.038 |
| `synthetic_hard:west` / `east` (25 concepts) | 0.880 | 1.000 (25/25) | 0.000 |
| `burmish:proto_burmish` (54 concepts) | 0.000 | 0.000 (0/54) | 0.604 |
| `burmish:burmic` (37 concepts, proxy) | 0.000 | 0.000 (0/37) | 0.559 |

For full offline oracle and assembly ceilings across all modes and widths, see
[analysis tools](analysis_tools.md). For current live-model findings, `B02`–`B09`
real-family benchmark results, and Stage 2 offline counterfactual verification,
see [current state](current_state.md) and
[real-family benchmarks](research/real_family_benchmarks.md).
