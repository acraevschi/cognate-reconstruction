# Analysis tools

For current project status read [current state](current_state.md) and follow
[experiment policy](experiment_policy.md) before live runs. For evaluation and
evidence contracts read [evaluation contract](research/evaluation_contract.md)
and [evidence contract](research/evidence_contract.md).

> **How to read ceilings:** Named oracle and assembly “ceilings” below measure
> specific answer-key-assisted procedures under stated alignment and search
> assumptions — they are architectural diagnostics, not universal impossibility
> proofs or live-model targets. Outside-selection hits exceed literal daughter
> copying, not proof of historical inference, and correct reconstructions can
> equal conservative daughter forms.

Standalone analysis and probe scripts live under `tools/`. Core deterministic
instruments require no model, provider, or network access and run in seconds
against any prepared benchmark payload or named benchmark:

```bash
python tools/<script>.py <benchmark-name-or-payload.json>
python tools/oracle_ceiling.py polynesian --json
```

Every script imports `tools/_bootstrap.py`, binding imports to its own checkout
root and printing a `measuring:` path (in text and `--json`) so cross-worktree
comparisons cannot silently measure an editable install from another branch.

A benchmark input is a `WorkbenchPayload` carrying one or more
`historical_form_bindings` with role `target` (gold proto-forms withheld from
models). Build the Polynesian reference payload first when working from local
CLDF:

```bash
python -m cognate_reconstruction.cli build-benchmark --name polynesian
```

That reads `benchmarks/polynesian.json` and writes the gitignored payload
`runs/benchmarks/polynesian.json` (46 concepts across 10 daughters). See
[benchmarks and evaluation](benchmarks.md) for all published, synthetic, and
diagnostic benchmarks.

## `oracle_ceiling.py` — answer-key-assisted reconstruction probes

Constructs per-branch rule cascades (`context_free`, `contextual`) or per-node
correspondence inventories (`assembly`) against withheld gold, then runs the
real deterministic engine bottom-up. Three oracle modes are kept side by side;
none replaces another:

- **`context_free` (default):** assigns one global target per source segment per
  branch and runs `RuleBasedReconstructor`. Because it ignores DSL contexts, a
  miss here bounds this oracle rather than the rule language (for example,
  Tongan `ʔ e l e l o` reaches `*ʔ a l e l o` via `e > a / ʔ_`, which the DSL
  expresses and `context_free` cannot write).
- **`contextual`:** searches the DSL's bounded environment space (word edges,
  single left/right neighbor, two-part combinations) with attested rule-level
  topological ordering and SCC-scoped cycle dropping, falling back to
  `context_free` on any branch it would make worse.
- **`assembly`:** votes one proto-phoneme per correspondence set at each node
  (with bounded proto-environment conditioning and optimal residue policy,
  deliberately omitting per-concept `restorations` and `residue_dispositions`)
  and runs `ProtoInventoryAssembler`. Under assembly, a candidate tuple
  assembles into one form, so top-1 and beam-exact converge by construction —
  its `beam_exact` is **not** comparable by subtraction to a cascade beam's
  whole-string selection slack.

Common invocations:

```bash
python tools/oracle_ceiling.py polynesian --selection-overlap
python tools/oracle_ceiling.py polynesian --oracle assembly --selection-overlap
python tools/oracle_ceiling.py burmish --oracle assembly --units-v2 --gold-node burmic
python tools/oracle_ceiling.py polynesian --oracle contextual --cv-folds 5 --cv-rule-filter ge2hit
```

### Pinned Polynesian figures (`tests/workbench/test_oracle_ceiling_regression.py`)

Pinned against `tests/workbench/fixtures/polynesian_benchmark_segments.json`
(46 concepts, beam width 5, legacy whole-string mode; verified identical to
`runs/benchmarks/polynesian.json` when local CLDF is present):

| Measure | `context_free` (default) | `contextual` | `assembly` |
| --- | --- | --- | --- |
| top-1 exact | 27/46 (58.7%) | 32/46 (69.6%) | **41/46 (89.1%)** |
| beam exact | 40/46 (87.0%) | 41/46 (89.1%) | 41/46 (89.1%) |
| exact selection gap | 13 concepts (28.3 pts) | 9 concepts (19.6 pts) | **0 concepts (0.0 pts)** |
| mean top NED (lower is better) | 0.153 | 0.105 | **0.0275** (`0.028` printed) |
| mean beam-best NED | 0.030 | 0.018 | 0.025 (pinned `≈ 0.0275`) |
| mean top B-Cubed F1 (higher is better) | 0.963 | 0.959 | **0.987** |
| rules / sets written | 50 rules (16 branches) | 162 rules (1 fallback, 101 cycle drops) | 542 sets (16 branches) |
| hits outside selection bar (38/46) | 1 (`2098`) | 2 (`2098`, `646`) | **3 (`1028`, `1239`, `1439`)** |

Pinned width curve (`(top_exact, beam_exact)`):

| Beam width | `context_free` | `contextual` | `assembly` |
| --- | --- | --- | --- |
| 1 | (22, 22) | (23, 23) | (41, 41) |
| 3 | (26, 36) | (32, 40) | (41, 41) |
| 5 | (27, 40) | (32, 41) | (41, 41) |
| 10 | (27, 40) | (32, 41) | (41, 41) |

The regression test asserts both accuracies and the selection gap: a change that
raises top-1 while lowering beam-exact traded candidates away rather than
improving selection. Under Wave 2's conditioned-law update, the Polynesian
assembly oracle briefly reached `42/46` (`NED 0.021`) using literal `+`
commitments; Stage 1 structural boundary handling subsequently blocked literal
`proto_segment="+"` commitments, bringing both default whole-string and
`--units-v2` on Polynesian to **41/46 (89.1%, NED `0.028`, F1 `0.987`, `3/41`
outside the selection bar)**.

### Stage 2 Burmish `oracle_assembly` figures

Measured on `runs/benchmarks/burmish.json` (beam width 5; selection bar is
`0/54` at `proto_burmish` and `0/37` at `burmic`, so every hit is outside literal
daughter selection):

| Gold node | Concepts | `--oracle assembly` (legacy whole-string) | `--oracle assembly --units-v2` (partial cognacy) |
| --- | --- | --- | --- |
| `proto_burmish` | 54 | **49/54 (90.7%)** top & beam, NED `0.040`, F1 `0.993` | **43/54 (79.6%)** top / **45/54 (83.3%)** beam, NED `0.051` / `0.042`, F1 `1.000` |
| `burmic` (provisional Old Burmese proxy) | 37 | **27/37 (73.0%)** top & beam, NED `0.078`, F1 `0.977` | **30/37 (81.1%)** top / **31/37 (83.8%)** beam, NED `0.034` / `0.028`, F1 `0.996` |

### Key `oracle_ceiling.py` flags

- `--beam-width N` (default `5`), `--oracle {context_free,contextual,assembly}`,
  `--json`.
- `--gold-node NODE`: score a specific gold binding (defaults to the root's own
  binding; refuses to guess when the root has none). Every gold alternative is
  scored via `compare_to_nearest`.
- `--selection-overlap`: reports how many oracle hits are already attested by
  some daughter vs reached outside the selection bar.
- `--units-v2`: align and assemble via `units-v2` partial cognacy
  (`carry_analysis=True`) instead of legacy whole-string mode.
- `--strict-internal`: forbid root-gold leakage to internal nodes lacking their
  own attested target binding (those nodes run strictly gold-free).
- `--cycle-breaking {drop,greedy}`: `drop` (legacy `ceiling-v1`, default for
  in-sample) drops unorderable cycle members; `greedy` (default for
  `--cv-folds`, `ceiling-v2-greedy`, cascade oracles only) iteratively drops the
  minimum-support source in each Tarjan SCC until acyclic.
- `--cv-folds K` & `--cv-rule-filter {none,majority_min3,ge2hit}`: K-fold
  etymon-cluster-disjoint cross-validation for branch-cascade oracles (`context_free`
  / `contextual`; incompatible with `--oracle assembly` and `--selection-overlap`).

## `assembly_ceiling.py` — column-wise reachability bound

Computes a one-pass subsequence bound over aligned columns (no beam, no rules,
no model) asking whether a gold form can be assembled by choosing at most one
attested reflex per column:

```bash
python tools/assembly_ceiling.py polynesian
python tools/assembly_ceiling.py runs/benchmarks/synthetic_hard.json --gold-node east --json
```

| Variant (Polynesian, 46 concepts, `--boundaries include`) | Reachable | Cannot reach |
| --- | --- | --- |
| `flat` — align all 10 daughters once at the root | 43/46 (93.5%) | `1028`, `1217`, `778` |
| `node-local` — assemble bottom-up at each internal node | **44/46 (95.7%)** | `1028`, `778` |
| `free-choice` — any proto-phoneme (vacuous control) | 46/46 (100.0%) | — |

`node-local` is the honest architectural reading (smaller bottom-up alignments
also resolve `1217` FATHER where 10-way flat alignment splits two lexemes).
`1028` YAWN (`*w`) and `778` SMOKE (`*f`) are unattested in every daughter, so
reflex-restricted assembly is a lower bound, not a hard limit. On
`synthetic_hard`, `east` reaches `22/25` (missing `leaf`, `tooth`, `tree` where
both children deleted `*ʔ`), while `proto` reaches `25/25`.

**Stage 2 boundary-free SCA + seam re-insertion.** Both `LingPyAligner.align_multiple`
and `assembly_ceiling.py`'s independent `align_rows` strip `+`/`-` before
LingPy SCA (`Multiple.prog_align`) so boundary tokens never split phonetic
blocks, then deterministically re-insert boundary tokens at their phonetic seam
under the default `--boundaries include`. `tests/workbench/test_oracle_ceiling_regression.py`
pins 100% column-structure parity between the instrument and the harness.
`--boundaries strip` (`38/46` on Polynesian) is kept only for historical
comparisons; `legacy_boundary_blocks=True` on `LingPyAligner` is strictly opt-in
for replaying persisted `contract_version == "legacy"` artifacts.

## Core deterministic probes

### `tiebreak_probe.py` — branch support vs. Unicode tie-breaking

Runs three synthetic nodes (no arguments): four agreeing children against one
dissenter, with the minority segment renamed in Case B so it sorts earlier in
Unicode, plus Case C where a rule reconciles them. Branch-support weighting
makes the four-branch candidate win both A and B (`p = 0.80` vs `0.20`), and
Case C collapses to `p = 1.00`. In real runs,
`ReconstructionDiagnostics.tie_broken_concept_count` reports exact ties broken
by `TIE_BREAK_POLICY` (segment order); on Polynesian, ties cluster at binary
leaf-adjacent nodes (`tongic` 22/46, `marquesic` 18/46, `futunic` 16/46) and
harden into mass before the root (`1/46`).

### `outgroup_probe.py` — out-group tie-breaking policies

Evaluates four tie-break policies against withheld gold on every beam tie:

```bash
python tools/outgroup_probe.py polynesian --node tongic --granularity sibling
```

On Polynesian's 66 ties (29 winnable): alphabetical order 18, daughter-averaged
similarity 18, per-clade presence-only 23, and morphology-first + per-clade
presence-only **25**. The two losing policies stay in the probe to keep visible
why daughter-averaging collapses into majority vote and why counting absence
rewards empty forms. `--granularity subclade` tests whether splitting out-group
siblings changes the outcome (a divergence between `sibling` and `subclade` is
worth inspecting on a new family). Nothing here mutates the scorer; it serves as
the independent check for the `polarize` tool's per-clade, presence-only design.

### `correspondence_inventory.py` — independent check on `summarize_correspondences`

Independently builds the full correspondence-set inventory sorted by support
from `LingPyAligner.align_multiple`. Both `--reading {reported,all}` and
`--boundaries {include,strip}` change set counts materially, so always quote
counts with both flags:

```bash
python tools/correspondence_inventory.py polynesian --reading reported --boundaries include --min-support 1
```

Under the current tool-matching default (`--reading reported --boundaries
include`), Polynesian yields **246 distinct sets** (**50 at support ≥ 2**, 196
singletons) in ~25 KB (pre-boundary `--reading all --boundaries strip` yields
216 sets, 41 at support ≥ 2).

### `branch_recoverability.py` — single-branch vs. mixed reachability

Because the rule DSL has no empty-target insertion, a branch that deleted a
segment cannot restore it alone. This script partitions concepts into reachable
from one daughter, requiring cross-branch mixing, or unreachable from any
branch. On Polynesian (46 concepts):

| Invocation | Single daughter | Needs mixing | Unreachable |
| --- | --- | --- | --- |
| `--method map` (default) | 37/46 | 8 (`1028, 1212, 1217, 1221, 1408, 1439, 1443, 646`) | 1 (`778`) |
| `--method cascade --oracle context_free` | 39/46 | 6 (`1212, 1217, 1221, 1408, 1439, 646`) | 1 (`778`) |
| `--method cascade --oracle contextual` | 40/46 | 5 (`1212, 1217, 1408, 1439, 1443`) | 1 (`778`) |

The cascade lists are not nested because `--oracle contextual` maximizes exact
count per branch rather than per concept.

## Evaluation, benchmark, and diagnostic scripts

Active offline evaluators, drivers, and contract probes in `tools/`:

### Evaluation & auditing

- **`evaluate_synthphylo_run.py`** — Primary `synthphylo-eval-v2.1` evaluator
  for blind joint `FamilyWorkspace` runs (`CRS`, Observable `gRF-Sim`,
  `SetCons`, coalesced rule F1, and held-out `truth/` comparison).
- **`evaluate_run.py`** — Read-only `task02-v1` evaluator for fixed-tree
  finished and abandoned run directories (intended-set denominators, graded
  metrics, `suprasegmental_stripped` diagnostics).
- **`hypothesis_critic_probe.py`** — `R07` source-linked hypothesis critic
  driver, corpus evaluator (`benchmarks/diagnostic/r07-hypothesis-critic-v1.json`),
  and `audit-run` CLI wrapper over `evaluation.critic.audit_run_directory`.
- **`forward_prediction_probe.py`** — `R06` offline masked-daughter
  forward-prediction feasibility probe (`benchmarks/diagnostic/forward-prediction-v1.json`,
  corpus-wide and 2-pass `relabel_invariant_corpus_bcubed_f1`).

### Benchmark & batch drivers

- **`real_family_benchmark_probe.py`** — Staged real-family driver
  (`B02`/`B04`/`B06`/`B07`/`B08`/`B09` for `burmish` and `polynesian`): manifest
  freeze, Stage 1 gate, Stage 2 cumulative-cap resume, evaluation, and offline
  counterfactual beam replays (including `b09_cladistic_tie`).
- **`experiment_batch.py`** — Serial experiment launcher enforcing a
  whole-batch cost/time/turn resource ledger across multiple arms.

### Diagnostic & contract probes

- **`oracle_ceiling.py`** — Gold-assisted oracle ceilings (`context_free`,
  `contextual`, `assembly`, `--units-v2`, CV, cycle breaking).
- **`model_diagnostic_probe.py`** — `R02`/`R03` Stage A and Stage B
  instruments, scripted controls, and scorers.
- **`multi_outgroup_judgment_probe.py`** — `R04` Stage C multi-outgroup
  parsimony panel (`r04-stage-c-v1`), scripted baselines, and `r04-judgment-v1`
  scorer.
- **`evidence_repair_controls.py`** — Scripted two-level morphology controls
  exercised end to end through tools, JSONL, and the normal evaluator.
- **`protocol_revision_probe.py`** — Offline `Task 05` saved-call replay and
  immutable stored-hypothesis handle controls (`stored-hypothesis` vs
  `full-payload`).

*(Older one-off probes such as `assembly_ceiling.py`, `branch_recoverability.py`,
`correspondence_inventory.py`, `identity_commit_probe.py`, `outgroup_probe.py`,
`outgroup_coverage.py`, `propagation_robustness_probe.py`, and `tiebreak_probe.py`
were retired and remain available in git history.)*

## When to re-run

- **Blind joint `FamilyWorkspace` benchmark run** → `evaluate_synthphylo_run.py`
  for `CRS`, Observable `gRF-Sim`, rule chronology, and matched-clade metrics.
- **Beam, scorer, or rule-application change** → `oracle_ceiling.py` across
  `context_free`, `contextual`, and `assembly` (plus `--units-v2` on Burmish),
  reporting top-1, beam-exact, and selection gap separately; run
  `tests/workbench/test_oracle_ceiling_regression.py`.
- **Any fixed-tree live sweep or staged benchmark run** → `evaluate_run.py` for
  `task02-v1` outcomes and `hypothesis_critic_probe.py` /
  `forward_prediction_probe.py` for offline `R07` and `R06` audits.
