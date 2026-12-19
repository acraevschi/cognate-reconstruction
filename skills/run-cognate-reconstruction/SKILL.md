---
name: run-cognate-reconstruction
description: Operate and inspect the cognate-reconstruction harness: deterministic checks, bounded local interface smokes, separately authorized experiments, and evidence-based triage of rules or proto-inventory runs.
---

# Run the cognate-reconstruction harness

The harness gives each internal tree node a model session over its direct children.
The model commits a proto-inventory or ordered child-to-parent rules; deterministic
tools validate and construct parent beams. Protocol completion does not establish
linguistic correctness.

The source of truth is `skills/run-cognate-reconstruction/driver.py` and this
tracked skill. `.claude/skills/run-cognate-reconstruction/` is an installed copy
and can lag; prefer tracked paths. Read `docs/current_state.md`,
`docs/experiment_policy.md`, and (where present) local untracked
`docs/session_handoff.md` before live work. The latest direct user instruction
takes precedence; do not infer permission for a broad sweep from smoke permission.

## Offline checks first

Use the existing `llm_reconstruction` environment; the driver locates its Python,
with optional `COGNATE_PYTHON` override. Verify the actual environment rather than
assuming historical observations apply, and do not rebuild dependencies merely
because an environment check fails.

Run relevant focused tests after edits, then one portable suite at completion:

```sh
conda run -n llm_reconstruction python -m pytest -q -k 'not local_run_artifacts'
python3 skills/run-cognate-reconstruction/driver.py smoke
```

`driver.py smoke` runs the portable suite plus a small CLDF check; skip repeating
it if the same suite already passed without new edits. There is no fixed expected
test count.

Offline deterministic probes and controls (fresh `--output-dir` where written):

```sh
conda run -n llm_reconstruction python tools/evidence_repair_controls.py --output-dir /tmp/task04-controls
conda run -n llm_reconstruction python tools/protocol_revision_probe.py --output-dir /tmp/task05-controls
conda run -n llm_reconstruction python tools/hypothesis_critic_probe.py audit-run --run-dir RUN_DIR --definition burmish
conda run -n llm_reconstruction python tools/forward_prediction_probe.py
conda run -n llm_reconstruction python tools/experiment_batch.py ledger PLAN_JSON
```

Current evidence uses `units-v2` / `independent-etyma-v1`, raw evaluator
`task02-v1`, explicit piece evaluator `task04-units-v1`, additive
`suprasegmental-stripped-v1`, and 2-pass relabelling-invariant `R06` forward
metrics. Preserve scorer-only targets and all alternatives; no source-backed
tone-category equivalence mapping is licensed.

## Discover and select a local model

Check availability before live use; never pick an ID from memory:

```sh
python3 skills/run-cognate-reconstruction/driver.py preflight --no-autostart
conda run -n llm_reconstruction python -m cognate_reconstruction.cli lm-studio-models
conda run -n llm_reconstruction python -m cognate_reconstruction.cli unsloth-studio-models --loaded-only
curl -s --max-time 8 http://127.0.0.1:1234/v1/models
~/.lmstudio/bin/lms ps --json
```

Confirm loaded status, quantization, context, and idle state with `lms ps` (or
`unsloth-studio-models --verbose` / `--preset unsloth-studio`, which defaults to
`http://127.0.0.1:8888/v1`, reads `UNSLOTH_STUDIO_API_KEY` or
`UNSLOTH_STUDIO_AUTH_TOKEN` when present, and refuses unloaded models); a
reachable endpoint with zero loaded models cannot run a smoke. If unavailable,
continue offline work and report the missing prerequisite. Never load, download,
or displace a user's model, or silently fall back to a paid API.

Follow `docs/experiment_policy.md` on the local speed-vs-capability tradeoff:
smaller or MoE models (e.g., Gemma 4 26B A4B, Qwen3.6 35B-A3B) are faster for
quick protocol smokes, whereas dense `qwen3.8-27b` with a `32,768` output cap
matched Gemini 3.8 Flash (`19/19`) on Stage C multi-outgroup reasoning where
3B-active `qwen3.6-35b-a3b` stalled. Pass the exact served ID verbatim; LM Studio
adds `openai/` in trajectory metadata. `driver.py` verifies local loaded state
and refuses catalogue-only or busy models before creating a run. Keep inference
serial and check `--help` before launch:

```sh
python3 skills/run-cognate-reconstruction/driver.py run --help
conda run -n llm_reconstruction python -m cognate_reconstruction.cli infer --help
conda run -n llm_reconstruction python -m cognate_reconstruction.cli run-benchmark --help
```

## Bound and freeze a smoke

A smoke tests interface wiring on one representative fixture. Default policy cap:
one node/run, `--max-run-seconds 1800`, ≤36 turns and ≤80 tool calls per node
(start smaller when sufficient). Nested SDK retries are disabled, backoff checks
cancellation, and one-response cost headroom must be reserved under cost caps.
Do not launch broad sweeps because one smoke fails.

Freeze a manifest before inference: question, stopping/interpretation rules,
commit/dirty diff, input/tree hashes, target validity, evidence/evaluator
versions, actual model/quantization/context, effective sampler and reasoning
settings, instruction/schema/checklist hashes, protocol, and budgets.

Using `driver.py run` (for basic local smokes):

```sh
python3 skills/run-cognate-reconstruction/driver.py run --model ACTUAL_SERVED_ID --input FROZEN_INPUT --provider-config MODEL_SAMPLING_JSON --temperature 0.1 --max-turns 24 --max-tool-calls 60 --max-run-seconds 1800 --timeout 300 --max-retries 0 --no-autostart
```

Note flag scope: `driver.py run` forwards core smoke flags (`--model`, `--input`,
`--preset`, `--provider-config`, `--temperature`, `--reasoning-effort`,
`--inventory-protocol`, `--agent-instructions`, retry/turn/tool/time/cost caps).
Use `python -m cognate_reconstruction.cli infer` directly when you need
`cli.py`-only controls:
- `--reasoning-history {drop,keep,auto}` (default `auto`: detects from chat
  template when to resend thinking, keeping it for Gemma 4 and dropping for Qwen/Gemini)
- `--price-table PATH` (`examples/pricing/`, versioned explicit pricing with
  cached-token accounting)
- `--compaction-watermark-tokens N` (prefix-cache-friendly compaction hysteresis)
- `--tied-confidence-threshold FLOAT` (tied-outcome beam retention threshold)
- `--stop-after-node NODE` (planned single-node Stage 1 gate before `--resume`)
- Wave 1/2 controls: `--survey-child-beam-top-k`, `--max-group-deviations`,
  `--peripheral-residue-policy {witness_default,cladistic_tie}`,
  `--phoneme-class-mode {off,model,file}`, `--report-extension`

See `examples/sampling/README.md` for model-specific sampler provenance
(`gemma-4-26b-a4b.json`, `qwen3.6-35b-a3b.json`, `inkling-2-mini.json`); omit
temperature in JSON files and pass `--temperature` explicitly (unset defaults to
`1.0` for Gemini, `0.1` for local; Qwen thinking runs use `0.6`, Inkling 2 Mini
under `--preset unsloth-studio` uses `1.0` with `extra_body.enable_tools=false`).
LM Studio panel defaults fill omitted
parameters invisibly, so pass explicit `--provider-config`. `max_tokens` must fit
reasoning plus tool payloads (`32,768` for dense 27B thinking, `49,152` for heavy
Gemini real-family nodes).

## Inventory protocol and exact linkage

The canonical default `--inventory-protocol stored-hypothesis` (`stored-hypothesis-v2`
remains a backwards-compatible alias) supports:
- Compact `choices` and `shared_claims` (omitting `member_set_ids` auto-expands
  all current local `U*` members; `exclude_set_ids` or local `choices` carve
  exceptions), resolving only harness-owned reflexes/support.
- Incremental `base_hypothesis_id` patching on `test_proto_assembly` (`choices`,
  `shared_claims`, `drop_set_ids`, `drop_pattern_ids`, `span_dispositions`,
  `residue_dispositions`, `restorations`, and `phoneme_classes` under
  `--phoneme-class-mode model`). Changing overlays or `unit_orders` creates a new
  `evidence_revision` and requires a fresh preview without `base_hypothesis_id`.
- Structural guards: literal `+`, `-`, and `null` `proto_segment` commitments are
  rejected on new runs (morpheme boundaries are synthesized structurally), and
  excessive silent `residue_policy="drop"` concept erasure blocks `commit_ready`.
- Handle commits freeze the exact validated inventory by `hypothesis_id`; handles
  are session-local, while persisted commitments store the full validated inventory.

`--inventory-protocol full-payload` keeps full inventory and rule paths without
stored handles. `--agent-instructions PATH` overrides system text by content hash.

Instruction, tool-schema, evidence, phoneme-class, and node-checklist hashes are
strict resume boundaries. New trajectories write `5.0` and checkpoints `3.0`
(`operational-retry-v1` allows recorded retry-only changes; legacy `1.0`/`2.0`
checkpoints stay audit-only). Provider exhaustion, auth, quota, and cancellation
stop the tree and write an incomplete `run_summary.json`; only protocol failures
can fall back. Unknown/lost responses are never auto-replayed, and missing costs
under a cost cap halt the run.

## Inspect and triage

```sh
python3 skills/run-cognate-reconstruction/driver.py triage --run-dir RUN_DIR
conda run -n llm_reconstruction python -m cognate_reconstruction.cli inspect-run --run-dir RUN_DIR
conda run -n llm_reconstruction python -m cognate_reconstruction.cli visualize-run --run-dir RUN_DIR
conda run -n llm_reconstruction python tools/hypothesis_critic_probe.py audit-run --run-dir RUN_DIR
```

`triage` reads rejection counts and timelines; `inspect-run` reports beams,
commitments, and diagnostics (including `suprasegmental-stripped-v1` and `R06`
relabel-invariant corpus B-Cubed F1 where scored); `visualize-run` renders
interactive HTML; `audit-run` runs the `$0` tiered `R07` critic distinguishing
hard defects (`invalid_proto_symbol_commitment`, `unanimous_outgroup_contradiction`,
`uninspected_outgroup_citation`) from non-blocking advisory warnings.

`high_quality` is a protocol/export diagnostic, not a linguistic grade. Report
cumulative request tokens separately from peak prompt size and cached subsets.
Distinguish `ProtocolStallError` (inspect exact rejection codes/remediation),
`AgentLoopLimitError`, provider interruptions, abstention, direct fallbacks, and
ancestors consuming fallbacks. Preserve incomplete artifacts before any recovery.

## Comparative or hosted experiments

Follow `docs/experiment_policy.md` before any comparative or paid run:
- Freeze a manifest and enforce whole-batch ceilings serially with
  `tools/experiment_batch.py`.
- Hosted Gemini Flash is optional and bounded (standing default: US$2 aggregate /
  30 minutes; multi-node real-family benchmarks require explicit owner-approved
  expansion).
- Gate multi-node runs with `--stop-after-node` (Stage 1) and offline `audit-run`
  inspection before `--resume` on the full tree.
- Always pass a verified `--price-table` (`examples/pricing/`) when LiteLLM
  lacks current rates, reserve one-response cost headroom, read API keys only
  from environment variables, and never attempt web search or grounding
  (mechanically refused by `load_provider_options`).
