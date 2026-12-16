# Running inference

For current project status read [current state](current_state.md). Before live runs
follow [experiment policy](experiment_policy.md): local-first, bounded, and serial;
example model names below are illustrative configurations rather than defaults or
current price quotes.

Task 05's [protocol revision](research/protocol_revision.md) documents the
inventory-handle protocol and comparison controls. `infer --inventory-protocol
stored-hypothesis` (default; `stored-hypothesis-v2` is accepted as a
backwards-compatible alias) uses compact local choices, pattern-expanded
`shared_claims`, incremental patching via `base_hypothesis_id`, and exact handle
commitment. `full-payload` retranscribes complete inventories on commit; branch-scoped
`rules` cascades remain supported under both protocols. `--agent-instructions PATH`
selects system text by content hash. System text, native schemas, node commit notes, and
active beam/phoneme-class policies are strict resume inputs; changed arms require a new
run/checkpoint. Use the tracked operator skill/driver; an optional `.claude`
installation can be stale and preflight reports that state.

## Inputs

The `infer` command accepts a strict `WorkbenchPayload`. Every form is already
tokenized:

```json
{
  "lexicons": [
    {
      "variety_id": "language_a",
      "name": "Language A",
      "forms": [
        {"form_id": "language_a:water", "variety_id": "language_a", "concept_id": "water", "segments": ["p", "a"], "cognate_set_id": "water-1"}
      ]
    },
    {
      "variety_id": "language_b",
      "name": "Language B",
      "forms": [
        {"form_id": "language_b:water", "variety_id": "language_b", "concept_id": "water", "segments": ["f", "a"], "cognate_set_id": "water-1"}
      ]
    }
  ],
  "concepts": [{"concept_id": "water", "gloss": "water"}],
  "newick": "(language_a,language_b)PROTO;"
}
```

Rules and alignments operate on `segments`, not characters. `+` and `-` are structural
morpheme boundaries rather than proto-phonemes. A supplied tree is recommended; name
internal nodes when stable anchor, checkpoint, and output IDs matter. When `newick` is
absent, `tree_method` (`neighbor` or `upgma`) performs exploratory lexical-distance
induction rather than an independently justified classification.

## Lexibank preparation

The adapter reads existing CLDF only. It does not clone datasets or run `lexibank
makecldf`.

```bash
cognate-reconstruct list-lexibank-varieties --dataset data/lexibank/iecor
```

Output columns:

```text
DATASET_SCOPED_ID  NAME  TOKENIZED_FORM_COUNT  SOURCE_GLOTTOCODE  TREE_GLOTTOCODE
```

Select exact IDs and validate a supplied tree:

```bash
cognate-reconstruct prepare-lexibank \
  --dataset data/lexibank/iecor \
  --variety-id iecor:25 --variety-id iecor:42 \
  --concept-id 948 \
  --newick-file classifications/subset.nwk \
  --output runs/iecor-subset.json
```

`--concept-id` is repeatable and selects exact Concepticon IDs or dataset-scoped
fallback IDs for bounded local experiments; unknown IDs and selections leaving a variety
without tokenized cognate evidence are rejected. The adapter prefers CLDF `Segments`,
falls back to `Phonemic_Segments`, applies NFC normalization, skips unsegmented rows,
and never splits `Form`. Variety, cognate-set, and fallback parameter IDs are dataset
scoped; source Glottocode and tree Glottocode remain separate provenance fields.

### Grapheme/phoneme tokens

`pylexibank` writes one segment as `grapheme/phoneme` when an orthography profile mapped
a written character to a different sound (`ṅ/ŋ` is one token, not two). The adapter
reduces such a token to its right-hand phoneme, preserves the original tuple in
`provenance.source_segments`, and records `lexibank-grapheme-phoneme-split` in
`provenance.compatibility_rule_ids`.

A token containing two slashes, or nothing after the slash, fails the load and names the
form. An empty grapheme (`/h`) reduces to its phoneme (`h`). The right side is the
realized sound the profile mapped to — in `hillburmish`, orthographic symbols like `ṅ`
never appear as standalone phonemes, whereas in `meloniromance` pairs like `ɪ/j`, `u/w`,
and `w/u` map between two sounds and the right side records the realized observation.

### Cognate memberships

`cognate_memberships` preserves every FormTable or CognateTable judgement: stable
membership and dataset-scoped cognate-set IDs, `whole_form` or `segment_slice` scope,
`asserted` / `alternative_analysis` / `partial_cognate` interpretation, zero-based
segment positions for partial judgements, and full CLDF provenance (source table, row,
slice, alignment, sources, methods, doubt flag, comment, metadata reference).

Standard CLDF slices use one-based inclusive segment indices/ranges. Custom
morpheme-indexed columns (as in `liusinitic` and `tuled`) are normalized to exact
segment positions and tagged `lexibank-custom-morpheme-slice`; malformed, overlapping,
or out-of-range slices are rejected.

Datasets such as `hillburmish` code per-morpheme cognacy in a FormTable
`Partial_Cognacy` column rather than in `CognateTable` or `Cognateset_ID`. Two strict
rules govern it:

- **Exact morpheme-count match:** whitespace-separated set IDs are matched positionally
  to `+`-delimited morphemes and written as `segment_slice` memberships tagged
  `lexibank-custom-morpheme-slice`. Any count mismatch fails the load and names the
  form.
- **Single source of cognacy:** `Partial_Cognacy` is read only when the dataset
  publishes neither a `CognateTable` nor a FormTable `Cognateset_ID`. Unstructured
  `Cognacy` remains unread. Forms read this way omit the whole-form `cognate_set_id`
  shorthand and fan out per unit during alignment.

Multiple unsliced cognate sets are retained as unweighted alternatives. Two legacy
classification lookup repairs remain as explicit compatibility rules — local `tlopo` IDs
and missing `tuled` Glottocodes — changing only `tree_glottocode` while preserving the
source value. The heuristic `sidwellvietic` cognate-set merge is not applied. Reproduce
the preparation workflow on the checked-in fixture with `make smoke-lexibank`.

## SynthPhylo bundle ingestion (`prepare-synthphylo`)

On-disk SynthPhylo v1 synthetic bundles (CLDF wordlist plus `generation_manifest.json`,
Newick trees, `phoneme_classes.json`, `identifiability_oracle.json`, and
`truth/proto_lexicons.json`) can be converted directly into a strict `WorkbenchPayload`
without importing `conlang_cognate_generation`:

```bash
cognate-reconstruct prepare-synthphylo \
  --bundle /path/to/SYNTH_FAM_001 \
  --output runs/synth_fam_001.payload.json \
  --summary-json runs/synth_fam_001.summary.json
```

Key behaviors and flags:

- **Canonical identity & integrity:** Uses `family_id` from `generation_manifest.json`
  for all dataset-scoped IDs (invariant to bundle directory renames) and verifies
  `cldf/` SHA-256 against `manifest.dataset_sha256` unless `--no-verify-sha256` is passed.
- **Tree resolution:** Prefers `tree_dataset_scoped.nwk`, falling back to `tree.nwk` or
  `cldf/trees.csv` (`T01`) with deterministic `{family_id}:` scoping; `--tree-source induced`
  (with `--tree-method neighbor|upgma`) requires `--blind-only`.
- **Targets & oracle regimes:** `--regime` (default `blind_observed__subtree_only`) and
  `--view` (default `raw_tokens`) select per-form `TargetValidity` (`validated_target`,
  `provisional_proxy`, `underdetermined` with up to `--k-max-alternatives` tie forms) and
  Level 0/I/II oracle ceilings; `--blind-only` omits `historical_form_bindings`;
  `--exclude-flagged-loans` filters forms with CLDF `FormTable.Loan = true`.
- **Direct `infer` directory input:** `cognate-reconstruct infer --input <bundle_dir>`
  loads a SynthPhylo bundle directory directly while keeping file-based `--input <file.json>`
  digests unchanged. Pair with `--phoneme-class-mode file --phoneme-classes-file <bundle_dir>/phoneme_classes.json`
  when evaluating with the bundle's compiled natural classes.

## Historical source roles

`prepare-lexibank` can remove an attested or reconstructed source variety from leaf
evidence and bind copies of its tokenized forms to an exact internal tree node via
`--historical-bindings` (a supplied tree is mandatory):

```json
{
  "schema_version": "1.0",
  "bindings": [
    {
      "source_variety_id": "dataset:historical-language",
      "node_id": "explicit-internal-node",
      "role": "target",
      "source_reference": "Project configuration or citation",
      "gold_evidence_kind": "reconstructed"
    }
  ]
}
```

The source need not be marked historical by CLDF because the explicit binding is
authoritative (`source_declared_historical` records whether it was).
`gold_evidence_kind` (`attested`, `reconstructed`, or `synthetic`) is optional and
omitted rather than guessed when unknown; it travels into every score so agreement with
a published reconstruction is never conflated with an attested observation. Multiple
internal nodes may carry `target` bindings provided each names a distinct source variety
and node.

**For a benchmark, prefer `build-benchmark` over assembling bindings by hand**; see
[benchmarks and evaluation](benchmarks.md). Alternatively, pass `--historical-lineages`
with `--historical-role target|anchor`, where the CSV target variety ID becomes the
internal node ID.

Targets never enter the model prompt or tool context. Result JSON reports top-candidate
and beam-level exact matches per concept alongside edit distance, normalized edit
distance (NED), B-Cubed F1 against the nearest gold alternative, and beam-best NED.
Target-only concepts are reported as missing reconstruction coverage and excluded from
graded distances rather than folded in as NED 1.0. Anchors do enter the prompt and
trajectory, must exist in the evidence, and follow the configured anchor policy.

## External anchors

Anchor input (`--anchors`) is a strict node-to-form mapping:

```json
{
  "schema_version": "1.0",
  "anchors": {
    "PROTO": [
      {
        "form_id": "anchor:source:water",
        "variety_id": "PROTO",
        "concept_id": "water",
        "segments": ["p", "a"],
        "provenance": {
          "dataset_id": "historical-source",
          "source_form_id": "water-12",
          "source_reference": "Citation or stable catalog reference"
        }
      }
    ]
  }
}
```

Target IDs must be internal IDs in the normalized tree, concepts must occur in lexical
evidence, forms must be token arrays, IDs must be unique, and provenance is required.
Policies (`--anchor-policy`):

- `ignore`: retain anchors in prompt/trajectory provenance without affecting rule
  reports or scores;
- `advisory` (default): report matches and mismatches without score changes;
- `scored`: apply `log(--anchor-match-factor)` (default `100.0`) for a unique matching
  anchor.

## Provider configuration

```bash
export RECONSTRUCTION_API_KEY='...'

cognate-reconstruct infer \
  --input runs/input.json \
  --model '<litellm-model-identifier>' \
  --api-base 'https://provider.example/v1' \
  --api-key-env RECONSTRUCTION_API_KEY \
  --provider-config config/provider-options.json \
  --output runs/result.json \
  --trajectories runs/trajectories.jsonl \
  --events runs/events.jsonl
```

`--provider-config` holds non-secret JSON options. `model`, `messages`, `tools`,
`tool_choice`, `api_key`, secret-like nested keys, and external grounding options
(`web_search_options`, `search_parameters`, `google_search`, `url_context`, and similar)
are rejected across all providers so models can access evidence solely through typed
tools. API keys are read at runtime and never written to results, trajectories, events,
or checkpoints. The adapter normalizes the OpenAI-shaped LiteLLM chat/tool contract and
fails explicitly on invalid tool IDs, names, arguments, or empty choices.

### Gemini preset

```bash
export GEMINI_API_KEY='...'

cognate-reconstruct gemini-models

cognate-reconstruct infer \
  --preset gemini \
  --model gemini-3.8-flash \
  --reasoning-effort medium \
  --price-table config/price-table.json \
  --input runs/input.json \
  --output runs/result.json \
  --trajectories runs/trajectories.jsonl \
  --events runs/events.jsonl
```

The preset prefixes `--model` with `gemini/` unless already routed (`gemini/` or
`vertex_ai/`), reads `GEMINI_API_KEY` unless `--api-key-env` overrides it, and checks
`models.list` before starting (`--no-preflight` skips; `--api-base` overrides the
endpoint). Keys travel in the `x-goog-api-key` header rather than query strings.

Gemini-specific handling:

- **Thinking level:** Gemini 3+ models default to `low` thinking when unset.
  `--reasoning-effort {minimal,low,medium,high}` sets it explicitly (sent via
  `thinkingConfig.thinkingLevel` with `includeThoughts: true` for Gemini 3+ routes,
  avoiding LiteLLM cost-map remapping) and joins `configuration_sha256`.
- **Temperature:** An unset `--temperature` resolves to `1.0` under `--preset gemini`
  (and `0.1` elsewhere), because Gemini 3 models degrade or loop below `1.0`. An
  explicit `--temperature` always wins, and the resolved value is hashed.
- **No seed:** `--provider-seed-base` and a `seed` key in `--provider-config` are
  rejected up front so sweeps never claim seeded repetitions on Gemini.
- **Thought signatures:** Encrypted Gemini 3 reasoning signatures smuggled in tool-call
  IDs are stripped before the model or trajectory sees them and restored on replay.
- **Schema compatibility:** Tool schemas avoid top-level `anyOf` and `{"type": "null"}`
  wire nodes; `tests/workbench/test_gemini_provider.py` verifies complete offline
  request assembly across all tools and profiles.

#### Cost, prefix caching, and `--price-table`

Prompt tokens are dominated by the fixed preamble (agent instructions plus the 13 tool
schemas) rather than the lexicon payload, so run cost scales primarily with `turns ×
nodes`. Because that preamble is identical across turns and nodes, Gemini caches it
implicitly and reports cache hits in `cached_input_tokens` (a subset of input tokens,
never additive; `null` means unreported rather than zero). Likewise,
`reasoning_output_tokens` is a billed subset of output tokens. Keep instructions and
tool schemas stable within a sweep (perturbing the preamble invalidates the prefix
cache) and bound spend with `--max-total-cost-usd`.

For models LiteLLM cannot price directly (such as `gemini-3.8-flash`), pass
`--price-table PATH` pointing to a versioned `price-table-v1` JSON file. Its matching
model entry replaces LiteLLM's cost with a token-count upper bound, joins
`configuration_sha256`, and is refused outside its declared effective dates.

### LM Studio preset

```bash
cognate-reconstruct lm-studio-models

cognate-reconstruct infer \
  --preset lm-studio \
  --model '<model-id-from-discovery>' \
  --input examples/lm_studio_smoke_input.json
```

The preset targets `http://localhost:1234/v1` (override with `--api-base`), validates
`--model` against `/models` unless `--no-preflight` is set, prefixes the LiteLLM
identifier with `openai/`, and supplies the non-secret local placeholder key.

#### Reasoning history (`--reasoning-history`)

`--reasoning-history {auto,keep,drop}` controls whether a model's earlier reasoning
within the current node's tool loop is resent on OpenAI-shaped routes. `auto` is the
default and decides per model from its chat template
(`cognate_reconstruction/agent/providers/chat_template.py`):

| Resent reasoning reaches prompt | New turn opens after tool result | Resolved mode | Typical models |
| --- | --- | --- | --- |
| Yes | No (continues one model turn) | `keep` | Gemma 4 (omitting reasoning causes thoughtless imitation) |
| Yes | Yes (fresh thinking turn each step) | `drop` | Qwen 3.6 / Qwen 3.8 |
| No | Either | `drop` | Templates that ignore `reasoning_content` |

Under `--preset lm-studio`, `auto` locates the loaded model's Jinja template via `lms ps
--json`, the model folder, or a hub model's `model.yaml` (or reads `--chat-template
FILE`, required for GGUF models or custom overrides). Unless `--no-preflight` is set, it
sends two one-token probe requests to confirm the server renders `reasoning_content` as
the template predicts. Under `keep`, reasoning is resent only within the current node
(after the last user message, from tool-calling turns only): recent steps in full up to
`--reasoning-history-budget` (default `16000` tokens) and older steps trimmed to
`--reasoning-history-head` (default `200` tokens).

When nothing can be inferred (hosted route without `--chat-template`, `--no-preflight`,
unreadable template, or server/template disagreement), the implicit default falls back
to `drop` with a stderr notice, whereas an explicit `--reasoning-history auto` refuses.
Gemini always resolves to `drop` (it carries thought signatures, and
`--reasoning-history keep` is rejected on Gemini). Only `keep` joins
`configuration_sha256` so dropping runs preserve historical digests; every run records
its decision in `run_summary.json` under `reasoning_history`.

#### Bounded local smoke test

`starostintujia` plus `examples/starostintujia_classification.nwk` provides a fast
one-node local smoke payload (two Southern Tujia varieties, six shared concepts):

```bash
cognate-reconstruct prepare-lexibank \
  --dataset data/lexibank/starostintujia \
  --variety-id starostintujia:boluotujia --variety-id starostintujia:tanxitujia \
  --concept-id 1035 --concept-id 1040 --concept-id 1198 \
  --concept-id 1202 --concept-id 1203 --concept-id 1205 \
  --newick-file examples/starostintujia_classification.nwk \
  --output runs/tujia-smoke/input.json

cognate-reconstruct infer \
  --preset lm-studio --model '<local-model-id>' \
  --input runs/tujia-smoke/input.json \
  --provider-config examples/sampling/qwen3.6-35b-a3b.json \
  --output runs/tujia-smoke/result.json --checkpoint runs/tujia-smoke/checkpoint.json \
  --max-turns 16 --max-tool-calls 32 --max-run-seconds 600
```

When invoking via `conda run`, pass `--no-capture-output` so console traces stream live
instead of buffering until exit.

## Beam policy, phoneme classes, and report extensions

Beyond core provider and budget controls, `infer` exposes the following reconstruction,
beam, conditioning, compaction, and report flags (defaults preserve backwards-compatible
digests unless explicitly enabled):

| Flag | Default | Effect & digest participation |
| --- | --- | --- |
| `--inventory-protocol` | `stored-hypothesis` | `stored-hypothesis` (alias `stored-hypothesis-v2`) or `full-payload`. Always hashed. |
| `--beam-width` | `5` | Retained parent candidates per concept. Always hashed. |
| `--tied-confidence-threshold` | `None` | Float in `[0.0, 1.0)` (e.g. `0.5`) retaining tied proto-segments in assembled beams (R05). Hashed when set. |
| `--normalize-column-outcomes` | `false` | Normalize committed column masses so single-outcome columns carry `log(1.0)=0.0` (eliminating confidence length bias) while residue stays `log(0.25)`. Hashed when set. |
| `--soft-unequal-alternatives` | `false` | Expand committed columns with `c < 1.0` (and `<= --tied-confidence-threshold` when set), assigning `c` to the chosen value and splitting `(1-c)/(K-1)` across rivals. Hashed when set. |
| `--expand-single-unit-residue-ties` | `false` | On single-unit concepts, expand uncommitted multi-reflex residue columns at equal `log(0.25)` mass. Hashed when set. |
| `--survey-child-beam-top-k` | `5` | Cap reconstructed child beam candidates entering survey/assembly to top `K` (`none`/`all`/`0` for uncapped; observed leaves never capped). Hashed when set. |
| `--max-group-deviations` | `auto` | Max simultaneous subordinate outcome-group deviations during beam expansion (`auto` -> `1` when `--soft-unequal-alternatives` or `--expand-single-unit-residue-ties` is set, else `none`). Exact ties have zero deviation cost. |
| `--peripheral-residue-policy` | `witness_default` | Outer single-witness peripheral span policy under `--expand-single-unit-residue-ties`: `witness_default` or `cladistic_tie` (`1/d` vs `(d-1)/d` across `d` stem-attested children). Hashed when non-default. |
| `--phoneme-class-mode` | `off` | Natural-class conditioning: `off` (literals/disjunctions only), `model` (agent declares/uses `$CLASS_ID`), or `file` (read-only classes from `--phoneme-classes-file`). Hashed when non-`off`. |
| `--phoneme-classes-file` | `None` | JSON/YAML class spec; required iff `--phoneme-class-mode=file`. File SHA-256 hashed. |
| `--proposed-phoneme-classes-dir` | `None` | Directory for writing per-node proposed class JSON in `model` mode. Does **not** affect `configuration_sha256`. |
| `--report-extension` | none | Repeatable opt-in tool-report keys: `assembly_provenance`, `context_association`. Hashed when set. |
| `--compaction-watermark-tokens` | `None` | Prompt-token watermark (`>= 8192`, e.g. `256000` Gemini / `96000` local) gating watermark stub compaction. Hashed when set. |
| `--price-table` | `None` | Versioned `price-table-v1` JSON pricing table for unpriced models. Table digest hashed when set. |

`run-benchmark` directly forwards `--normalize-column-outcomes`,
`--soft-unequal-alternatives`, `--expand-single-unit-residue-ties`,
`--survey-child-beam-top-k`, `--max-group-deviations`, `--peripheral-residue-policy`,
`--phoneme-class-mode`, `--phoneme-classes-file`, and `--report-extension`; forward any
other `infer` flag with repeated `--infer-arg=--FLAG=VALUE`.

## Retry, limits, and checkpoints

Per-node defaults are `24` turns and `64` tool calls. Structured rejected provider
requests retry up to `6` times, starting at `10` seconds with a `60`-second backoff
ceiling and a `300`-second elapsed envelope (`Retry-After` may exceed the ceiling only
within remaining request/run patience). See [provider
recovery](research/provider_recovery.md) for error taxonomy and the distinction between
rejected requests and uncertain lost responses.

```text
--max-turns / --max-tool-calls                  per node (defaults: 24 / 64)
--resume-max-turns / --resume-max-tool-calls    resume-only per-node override (0 = unlimited)
--max-retries / --retry-backoff-seconds         per request retry sequence (defaults: 6 / 10.0)
--max-retry-seconds / --retry-max-delay-seconds per request retry sequence (defaults: 300.0 / 60.0)
--timeout                                       per adapter request (default: 300.0)
--max-total-turns / --max-total-tool-calls      per family/seed, across recorded resumes
--max-run-seconds / --max-total-cost-usd        per family/seed, across recorded resumes
--unknown-cost-reserve-usd                      worst-case USD reserve per unknown-cost request
--stop-after-node NODE                          stop cleanly after checkpointing NODE
```

The adapter bounds request timeouts by remaining patience and disables nested SDK
retries. Transport failures with uncertain responses stop without automatic replay.
Backoff polls cancellation and caps every `0.25` s (in-flight calls still depend on the
SDK/server honoring timeout). Reserve one max-size response of headroom before paid
work: missing cost under `--max-total-cost-usd` stops the run unless an explicit
positive `--unknown-cost-reserve-usd` is supplied (charging
`responses_without_cost × reserve` against `--max-total-cost-usd`, e.g. when resuming
after an HTTP timeout with unknown response state), and missing cumulative history
refuses further calls under cumulative caps. Paused time between processes is excluded.
On `--resume`, `--resume-max-turns` and `--resume-max-tool-calls` (`>= 0`, where `0`
removes the per-node limit and relies on cost/time/stall caps instead) override per-node
loop limits without changing `configuration_sha256`.

**Stopping after a single internal node (`--stop-after-node NODE`).** For diagnostic
panels or staged pilots scoring an intermediate node (such as `x` with outgroups
attached higher in the tree), `--stop-after-node x` halts traversal cleanly once `x` is
reconstructed and checkpointed (`status: "interrupted"`, `failure_kind: "planned_stop"`,
exit code `0`, no `result.json` written) without starting later nodes.

Protocol give-up controls (advisory on `operational-retry-v1` checkpoints):

```text
--max-repeated-tool-failures   repeated (tool, error_code) threshold (default 3)
--stall-window-calls           trailing call window (default 3x the threshold)
--max-truncated-responses      truncated no-tool responses before stall (default 3)
--fail-fast / --max-failed-nodes  protocol-fallback policy (default 3 failed nodes; 0 == --fail-fast)
```

### When a node stops

Protocol or loop failures can fall back to a recorded identity step and continue within
`--max-failed-nodes`. A direct fallback is not a model commitment; committed ancestors
record `fallback_tainted` and name failed descendants. Fallback nodes and their
ancestors stay outside the checkpoint and restart on an explicit `--resume`.

Provider exhaustion, hard quota/authentication failures, cancellation, journal failures,
and run budgets stop the family immediately. Completed earlier nodes survive; the
remaining tree has missing output coverage. `run_summary.json` is written atomically
beside `--output` with `complete=false`, interruption cause, planned/attempted/completed
node IDs, usage/unknown-cost accounting, and full `task02-v1` missing evaluations,
overriding any stale pre-resume `result.json` in artifact readers. Resuming skips
completed nodes and restarts the interrupted node from its initial context (no partial
conversation or preview handle is resumed).

### Truncation recovery

A response with `finish_reason="length"` and no tool call usually means the model spent
its output budget on reasoning prose. The harness automatically sends the next turn with
`tool_choice="required"` (falling back to `"auto"` if the provider refuses `"required"`,
which is remembered per node), logged as `truncation_recovery` and counted in
`forced_tool_choice_count`. When a node stalls on truncation, the error reports the
observed truncated output lengths.

Opt-in token backoff overrides `--provider-config`'s `max_tokens` only when both flags
are supplied:

```text
--allow-truncation-backoff          off by default
--truncation-max-tokens-ceiling     required whenever --allow-truncation-backoff is set
```

Each truncated no-tool response doubles effective `max_tokens` for the remainder of that
node from the truncated response's reported output length, capped at the ceiling and
counted in `truncation_backoff_applied`. Because `--max-truncated-responses` defaults to
`3`, effective `max_tokens` doubles at most twice unless both flags are raised together.
Both flags are model-visible and hashed into `configuration_sha256`.

### Checkpoints and resume

Enable atomic node-boundary checkpointing and resume with the same input and
configuration:

```bash
cognate-reconstruct infer ... --checkpoint runs/family.checkpoint.json
cognate-reconstruct infer ... --checkpoint runs/family.checkpoint.json --resume
```

Checkpoints (`schema_version` `3.0`) store deterministic reconstruction steps, never
secrets or partial LLM state. New 3.0 checkpoints declare `compatibility_policy:
"operational-retry-v1"`: the four operational retry settings (`--max-retries`,
`--retry-backoff-seconds`, `--max-retry-seconds`, `--retry-max-delay-seconds`) and
protocol give-up thresholds are recorded in `operational_settings` /
`configuration_components` as advisory — changing them on resume is permitted and logged
via `resume_settings_changed` events. Three operational resume overrides also preserve
`configuration_sha256` and emit `resume_settings_changed`: `--unknown-cost-reserve-usd`
(per unknown-cost request reserve against `--max-total-cost-usd`) and the resume-only
`--resume-max-turns` / `--resume-max-tool-calls` (`0` = unlimited per-node cap, requiring
`--resume`). All other model-visible settings (input dataset,
normalized tree, evidence/assembly contract, agent instructions, tool schemas, node
commit notes, anchors, model, sampler, base budgets, truncation backoff, beam policy,
phoneme-class config, and report extensions) remain strict; a refused resume names each
component that moved. Unmarked legacy `3.0` (`strict-v1`) checkpoints keep their
original strict hash and refuse Wave 1/2 flags on resume; `1.0`/`2.0` checkpoints remain
readable for audit only and cannot resume into `units-v2`.

**Request journal (`<checkpoint>.requests.jsonl`).** Every checkpointed run writes and
`fsync`s an append-only journal (`request-journal-v1`, recorded in
`checkpoint.operational_settings["request_journal"]`) at
`<checkpoint>.with_suffix(".requests.jsonl")` before each counted turn, provider
request, and tool call, and after each provider response with its cost. After replacing
`run_summary.json`, the CLI appends a `usage_recorded` marker paired with
`run_summary.json`'s `usage_journal_watermark`. On `--resume`, effort up to the last
marker comes from the saved summary and any records after it are reconciled against
trajectories (`abrupt-loss-v1`), so abrupt kills (`SIGKILL`, OOM, power loss) still
count lost turns/tool calls, mark `history_complete: false`, and refuse unknown
cost/time caps conservatively. Torn trailing lines (including interrupted multi-byte
UTF-8) are truncated safely before appending. A journaled checkpoint whose
`.requests.jsonl` file is missing is treated as missing history rather than zero effort.

Resuming also seeds prior committed hypotheses from `--trajectories` so
`get_node_reconstruction` still serves already-completed nodes. Records qualify only
when completed with a commit matching the checkpoint's node, step,
`configuration_sha256`, and `run_id`. A missing or unreadable trajectory file warns and
continues without prior hypotheses; a schema-invalid file stops the run.

## Events and failures

Readable traces print to stderr unless `--quiet` is set (bounded by `--max-event-chars`,
default `4000`). Structured events append to `reconstruction_events.jsonl` unless
`--no-events` is set, recording run/node IDs, timestamps, provider usage, turns, tool
calls/results, commits, retries, compactions, interruptions, changed resume settings,
diagnostics, and cost.

Provider failures, malformed responses, run budgets, and loop limits append an
incomplete trajectory before raising; completed earlier nodes remain checkpointed.
Sweeps retain planned coverage and exclude operator-marked VOID seeds from linguistic
aggregates even if an ancestor committed.

## Deterministic tools

The node prompt provides compact active-child summaries and anchors; evidence is
retrieved on demand through 13 typed tools:

| Tool | Deterministic behavior (`units-v2` + Wave 1/2) |
| --- | --- |
| `summarize_correspondences` | Paginated correspondence sets/patterns over cognate units by support (`min_support` default `2`); supports `min_attested_children`, `exclude_singleton_boundaries`, `pattern_id`, `include_member_set_ids`, and (with `--report-extension context_association`) `context_test_mode` & `context_classes` (inline classes > active `phoneme_classes` > 19 built-in IPA classes, Fisher exact `p <= 0.05`). |
| `list_concepts` | Paginated concepts, glosses, counts, and node IDs. |
| `search_forms` | Exact or NFD substring (`token_match="contains"`) filtering with `'*'` single-token wildcards; auto-enables boundaries when `+`/`-` is queried, auto-widens scope when `node_ids` names outgroups/descendants, overlay-aware, returns up to 24 `matched_concept_ids`. |
| `polarize` | Reports what available nodes outside active children show in aligned columns of a correspondence set, with counts and observed/reconstructed split; no directionality verdict. |
| `list_available_nodes` | Observed and completed internal nodes only, flagging nodes with a retrievable hypothesis. |
| `get_node_reconstruction` | Read-only hypothesis, anomalies, and summary committed at a completed node (`set_id`s stripped). |
| `get_alignments` | Boundary-free LingPy SCA alignment with deterministic seam re-insertion (capped at 24 concepts or 48 forms); `detail="summary"` (default) omits pairwise views; overlay-aware. |
| `segment_morphemes` | Immutable boundary-only overlay; phonetic tokens cannot change. |
| `realign` | Immutable alignment overlay over an exact `unit_id`/candidate analysis; rows preserve unit tokens and named joins must gain support. |
| `test_proto_assembly` | Shared `units-v2` preview returning an immutable `hypothesis_id`. Accepts local `choices`, auto-expanded `shared_claims` (with `exclude_set_ids`), incremental `base_hypothesis_id` patching (and `drop_*` removals), `span_dispositions` (`pspan-*`), `residue_dispositions`, `restorations`, `unit_orders`, and `phoneme_classes` (`$CLASS_ID` conditioning desugaring). Blocks literal `+`/`-` proto-segments (normalizing gap spellings to JSON `null`) and rejects `residue_policy="drop"` when >5% of columns/concepts are dropped (`excessive-unaccounted-residue-drop`) unless `allow_high_drop_residue=true`. |
| `test_sound_law` | Parses literal DSL (plus `$CLASS_ID` when phoneme classes are enabled) and returns exact per-form diffs, `contrast_reduction`, and `held_out`. |
| `test_rule_cascade` | Ordered, branch-scoped cascade preview; `detail="summary"` (default) omits full `final_forms` while remaining commit-compatible (`detail="full"` requires bounded `concept_ids`). |
| `commit_reconstruction` | Commits either an `inventory` (via `hypothesis_id` or full payload) or a `rules` cascade — never both — verifying exact previews, scopes, support, anomalies, and guards. |

Both commit paths (`inventory` and `rules`) remain live and supported.

**Rule commits and diagnostics.** Rule IDs are optional; when omitted, the harness
derives a deterministic ID from the exact DSL and ordered child scope. `test_sound_law`,
`test_rule_cascade`, and `commit_reconstruction` report
`contrast_reduction`/`contrast_reductions` (deletions and mergers) and `held_out` (a
node-seeded internal concept split, identical across resumes). Commits whose
contrast-reducing rules omit `directionality_rationale` are rejected under
`missing-directionality-rationale` (checked on presence only). Per-rule
`validation_call_id` may be omitted when a unique same-session `test_sound_law` match
exists; `supporting_form_ids` defaults to its forms. `rationale` is optional on
single-rule commits (covered by `summary`) and required on every rule of a multi-rule
commit. Sound laws are operational child-to-parent transformations (`f > p / #_`).

**Context compaction.** Prompt compaction shrinks only the live prompt sent to the
provider; `trajectories.jsonl` always keeps full uncompacted tool results. Two
mechanisms operate in sequence:

1. **Supersession compaction (always on):** When a read-only evidence tool re-requests a
   selection already covered by an earlier call, the earlier tool message is replaced by
   a short `{"compacted": true, ...}` stub (counted in `compacted_tool_results`, logged
   as `context_compaction`).
2. **Watermark-gated compaction (`--compaction-watermark-tokens`):** Below the watermark
   (or when unset), previews and distinct read-only pages are never rewritten, keeping
   provider prefix caches intact. Once prompt tokens cross the watermark, the
   orchestrator compacts down toward a low-watermark target (`0.65 × watermark`
   hysteresis, with a `128k`-token prefix-cache guard skipping low-savings
   micro-compactions): first replacing superseded accepted previews
   (`test_proto_assembly`, `test_rule_cascade`, `test_sound_law`) with stubs that
   preserve handles and counts, and then applying **Tier-3 read-only page stubbing**
   over older survey/inspection results — keeping the newest `2` pages per tool (and `2`
   globally across all tools) verbatim, or escalating large (`>= 16 KB`) 2nd-newest
   pages to `keep_live = 1` when needed to reach the low watermark.

## Outputs and trajectory curation

Result JSON contains the traversal snapshot, best internal lexicons, beams, rule and
anomaly reports, mechanical diagnostics, and held-out historical target evaluations
where configured (one per gold node, marking fallback nodes with `failure_fallback`).

New runs write trajectory `schema_version` `5.0` (`EVIDENCE_SCHEMA_VERSION`, `units-v2`,
[evidence contract](research/evidence_contract.md)) and checkpoint `schema_version`
`3.0`. Legacy `2.0`/`3.0`/`4.0` trajectories remain readable on their recorded execution
interpretation, and `1.0`/`2.0` checkpoints remain readable for audit. Candidate form
IDs name retained analyses while original form IDs stay in piece provenance. Changing
proto values, confidence, conditioning, unit orders, dispositions, restorations, or
overlays requires a fresh preview.

```bash
cognate-reconstruct validate-trajectories --input runs/trajectories.jsonl
cognate-reconstruct summarize-trajectories --input runs/trajectories.jsonl --result runs/result.json
cognate-reconstruct export-trajectories \
  --input runs/trajectories.jsonl --output runs/examples.jsonl \
  --high-quality-only --max-anomaly-rate 0.1
```

`summarize-trajectories` reports `schema_variants` (counts per
`trajectory_schema_sha256` with the current build marked), full distributions (mean, SD,
quartiles, range) plus `per_node` rows rather than pooled means alone, and optional
`--result` gold accuracy under `gold_target_evaluation` (excluding and counting fallback
nodes). Do not confuse `gold_target_evaluation` (the withheld answer key) with
`held_out_convergence_rate` (an internal concept split within the node).

`export-trajectories` emits generic multi-turn tool supervision (not a training backend)
and prints the per-commit-shape pass mix under `--high-quality-only` (two workflow
conditions for `rules`, one for `inventory`). New no-op rules (e.g. `p > p`) are
rejected at test/commit time; historical records carrying no-op rules are reported by
`validate-trajectories` (`committed_no_op_rules`, `trajectories_with_no_op_rules`) and
cannot pass `high_quality`.

### Reading one run: `inspect-run`

```bash
cognate-reconstruct inspect-run --run-dir runs/family
cognate-reconstruct inspect-run --run-dir runs/family --html runs/family/report.html --all-forms
```

Reads `result.json` (falling back to trajectory beams if absent), `trajectories.jsonl`,
and optional `events.jsonl`, printing plain text (and an optional self-contained HTML
report with `--html`, listing all forms instead of the first `40` per node with
`--all-forms`). Per node it summarizes session shape (turns, calls, protocol vs
exploratory rejections by error code, truncations/recoveries, retries, abrupt-loss usage
keys, tokens, cost), the committed hypothesis, mechanical diagnostics, reconstructed
forms, and `high_quality` with the specific failing condition if any.

Gold metrics (`gold exact`, `gold distance`, `gold beam best`, `gold b-cubed`) appear
inside `DETERMINISTIC OUTCOME` beneath coverage and contrast-loss lines (with a `gold
caveat` line on fallback nodes). `directionality` structurally cross-checks `polarize`
out-group retrieval against committed `directionality_rationale` counts without gating.
A final cross-node consistency section reports mechanical rule-text comparisons across
nodes without scoring. `inspect-run` is the artifact-facing report; the run-triage
skill's `driver.py triage` provides the event-facing turn timeline and shells out to
`inspect-run` for artifact sections.

### Watching one run: `visualize-run`

```bash
cognate-reconstruct visualize-run --run-dir runs/family
cognate-reconstruct visualize-run --run-dir runs/family --html /tmp/family.html
cognate-reconstruct visualize-run --run-dir runs/family --serve --port 8765
```

Writes a self-contained HTML viewer (`<run-dir>/trajectory_view.html` by default)
showing the traversal tree on the left (numbering visit order, flagging nodes built on
an identity fallback, and marking unrecorded internal nodes) and, per selected node, a
stage-colored tool-call strip (survey, inspect, test, commit; red rings on rejections),
an expandable/filterable call timeline with structural error codes and remediations, and
the exact commit/diagnostics view from `inspect_run.build_report`. Nothing in the viewer
filters or gates a run.

`--serve` serves on loopback and rebuilds per request so active runs can be watched live
(finished nodes render from `trajectories.jsonl`, in-flight nodes from `events.jsonl`).
Flags: `--run-dir` (required), `--html`, `--serve`, `--port` (default `8765`),
`--max-payload-chars` (default `20000`; full text stays in `trajectories.jsonl`), and
`--all-forms`.

## Benchmarks and evaluation

Published benchmarks, synthetic families, diagnostic suites, multi-seed sweeps, staged
`B02`–`B09` drivers, and the full graded evaluation stack (`task02-v1`,
`task04-units-v1`, `suprasegmental-stripped-v1`, `R06`, `R07`) are documented in
[benchmarks and evaluation](benchmarks.md):

```bash
python -m cognate_reconstruction.cli build-benchmark --name polynesian
python -m cognate_reconstruction.cli run-benchmark \
  --benchmark polynesian --model '<model-id>' --preset lm-studio --seeds 3 --out-dir runs/sweep
python -m cognate_reconstruction.cli build-synthetic --name synthetic_hard
python -m cognate_reconstruction.cli score-synthetic \
  --answer-key runs/benchmarks/synthetic_hard.answer-key.json --run-dir runs/my-run
```

## Diagnostics

Each `ReconstructionStep.diagnostics` (`cognate_reconstruction/schemas/traversal.py`)
reports transparent mechanical counters without turning them into hidden linguistic
gates:

- **Shared / traversal:** `anomaly_count`, `anomaly_rate`, `child_convergence_rate`,
  `divergent_concept_count`/`divergent_concept_ids`, `mean_branch_support`,
  `concepts_inspected`/`concepts_available`, `tie_broken_concept_count`,
  `correspondence_map_failure`, `identity_reconstruction`, `failure_fallback`,
  `fallback_tainted`, `fallback_tainted_descendants`.
- **Rule-cascade steps:** `rule_count`, `rule_complexity_cost` (1 per rule plus target,
  replacement, context tokens, and word-edge constraints), `rule_results_evaluated`,
  `successful_applications`, `target_absent`, `context_mismatches`, `anchor_mismatches`,
  `applicable_rule_results`, `rule_coverage` (`successful_applications /
  applicable_rule_results`), and `contrast_reducing_rule_count`.
- **Proto-inventory / assembly steps:** `committed_set_count`, `proto_phoneme_count`,
  `assembled_column_count`, `unaccounted_column_count`/`unaccounted_column_rate`,
  `cross_branch_assembly_rate`, `columns_decided_by_residue_policy`,
  `columns_decided_by_tie_break`, `columns_with_competing_choices`,
  `columns_decided_by_equal_confidence`, `mean_set_support`, `restored_segment_count`,
  `alignment_overrides`, `override_singleton_sets_created`,
  `held_out_unaccounted_column_rate`, `contrast_reducing_set_count`, `assembly_work`,
  and `partial_states_pruned`.

These diagnostics are visible for audit and analysis; none alters default beam scoring
or acts as a silent linguistic correctness gate.
