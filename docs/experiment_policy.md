# Experiment and testing policy

Standing resource, testing, and reporting rules for live and offline work in this
repository. These are defaults for future work, not an instruction to start
inference during documentation, audit, or review tasks.

## Standing governance

- Only the main agent launches reconstruction inference, always **serially**.
- A new prompt, branch, or experiment directory never resets spend or rolls over
  prior budget into a new study.
- Spend above standing defaults, new paid models, or expanded replications need
  explicit research-owner approval (a recommendation is not approval); approved
  decisions carry forward for their scope without re-asking.
- Prompt preparation, code review, and offline replay/analysis run no inference.

## Test in this order

1. **Offline checks first.** Inspect banked runs, run deterministic probes and
   counterfactual replays, test typed tools with fake providers, and add small
   regression fixtures for demonstrated failures. No server is necessary.
2. **Focused tests after edits.** Select relevant test modules. Test behavior
   and invariants, not source wording or a copy of the implementation.
3. **One full portable suite at completion of a substantive change:**
   `conda run -n llm_reconstruction python -m pytest -q -k 'not local_run_artifacts'`.
   Excluded cases opportunistically read local runs; checked-in fixtures must
   cover required compatibility. Run local-artifact cases only when relevant.
4. **A bounded usability check if model-facing behavior changed.** Prove the
   interface works, not that reconstruction quality improved. Pure metrics,
   schema migrations, and retry logic normally need no live model.
5. **Controlled experiments only for a stated unresolved question.** A repeated
   full-family sweep is not routine regression testing.

Do not insist that test totals increase, or rerun all tests without a new change
or unresolved failure. Record actual commands and outcomes. A failed environment
check is not a linguistic finding; do not silently rebuild dependencies.

## Local models and hardware

Local model choice trades speed against multi-outgroup reasoning capacity (see
[model diagnostics](research/model_diagnostics_r01_r04.md)):

- **Quick protocol smokes:** a loaded, tool-capable small or MoE model (e.g.,
  Gemma 4 26B A4B or Qwen3.6 35B-A3B) suffices to verify interface wiring, with
  its narrower evidentiary role stated.
- **Substantive local reasoning:** active-parameter capacity matters. On `R04`
  Stage C, dense `qwen3.8-27b` (`32,768` output cap) matched Gemini 3.8 Flash
  (`19/19`, `0` rejected calls), whereas 3B-active `qwen3.6-35b-a3b` stalled
  without inspecting outgroups. Budget extra wall time for dense 27B models.
- **Reasoning history:** `--reasoning-history auto` (default) checks the chat
  template and keeps thinking across tool steps where required (Gemma 4) while
  dropping it where each step re-opens thinking (Qwen, Gemini).

Discover identifiers via `cognate-reconstruct lm-studio-models`, driver
preflight, or `/v1/models`; confirm loaded status, quantization, context, and
idle state with LM Studio/`lms ps`. If no suitable model is loaded, report the
missing prerequisite and continue offline work. Never silently switch to a paid
API, download a model, or displace a user's loaded model.

Use `skills/run-cognate-reconstruction/SKILL.md` and its tracked `driver.py` for
operational recipes (`.claude/` copies may lag); use this policy for budgets and
governance, and check `--help` before launch. Keep local inference **serial**,
check existing server traffic first, never kill unrelated jobs, and monitor swap
and generation speed rather than assuming one model's context fits another.

## Default local run envelope

- **Implementation smokes:** one representative node/fixture, one run,
  `--max-run-seconds 1800`, ≤36 turns and ≤80 tool calls per node (start smaller
  when sufficient). Caps are bounds, not promises of completion.
- **Bounded pilots:** begin with a single-node or frozen diagnostic gate and cap
  initial serial local inference at **two hours total**. Multi-node real-family
  runs or replications require a concrete expanded plan with estimated runtime;
  do not keep appending seeds because results disappoint.

Check `infer --help` and `run-benchmark --help`: some controls are `cli.py
infer`-only or require repeated `--infer-arg=...`. Per-run caps bound single
subprocesses; enforce whole-batch ceilings with `tools/experiment_batch.py` or a
staged manifest. A hard cap ending a run is a resource outcome, not proof of
model incapability.

## Paid APIs (Gemini Flash): optional, sparse, and bounded

Sparing hosted Gemini Flash use is permitted for stated questions offline work
cannot resolve. It is never a test dependency or convenience fallback.

- **Standing default ceiling:** one small pilot, up to **US$2 aggregate** across
  requests and retries and a **30-minute** wall cap. Real-family benchmarks or
  higher budgets require explicit owner approval of a frozen manifest and staged
  budget (e.g., Stage 1 `--stop-after-node` gate before full-tree `--resume`).
- **Pricing and cached tokens:** confirm current model IDs and pass a versioned
  `--price-table` (`examples/pricing/`) whenever LiteLLM lacks reliable rates.
  Track both uncached upper-bound cost and cached-token actuals, and reserve one
  maximum-size in-flight response of headroom because cost checks run between
  requests. Missing cost metadata is never zero cost.
- **Secrets and search refusal:** read keys only via environment variables; never
  print or log them. Search and grounding options are mechanically refused by
  `load_provider_options` so published proto-forms cannot be retrieved online.
- **Stopping:** stop on budget, repeated unavailability, or an answered pilot
  question; never auto-queue paid seeds or switch models.

## Freeze the comparison

Before live inference record a compact manifest under `runs/experiments/<name>/`:

- question, hypothesis, primary metric, and secondary diagnostics;
- code revision, dirty-diff identity, input/tree hashes, and evaluator version;
- target bindings (valid target, provisional proxy, or synthetic);
- model ID, quantization, context, sampler, reasoning settings, instruction and
  tool-schema hashes, seed policy, and commit shape/selection policy;
- per-node and whole-run budgets, retry policy, maximum runs, controls, stopping
  rules, exclusions, and interpretation criteria.

Samplers in `examples/sampling/` are starting points with provenance, not
universal optima. Keep sampling fixed within a comparison and document
unavoidable cross-model differences. Provider seeds do not reproduce multi-turn
histories; pair by identical config except the intervention, and never mix
incompatible instruction/schema hashes across `--resume`.

## Report honestly

Report per node and dataset, and distinguish:

- protocol completion versus linguistic quality;
- model failures, infrastructure interruptions, missing data, and identity fallbacks;
- quality conditional on a model commit versus end-to-end outcomes on the
  intended evaluation set (labelling fallbacks and missing outputs separately);
- ordinary exact/NED, graded/forward diagnostics, and outside-selection exact hits;
- development cases used to guide edits versus held-out evaluation cases.

Do not drop copying commits to inflate scores, count absent outputs as correct,
or silently change denominators. Preserve all gold alternatives and label proxy
gold. Treat runs/concepts as repeated or nested observations; standard deviation
is not a confidence interval. Store raw artifacts in ignored `runs/`, compact
conclusions in tracked `docs/research/`, and minimal redacted fixtures in tests.
Never overwrite recorded experiments or rescore them without preserving the
original evaluator version and measurement.
