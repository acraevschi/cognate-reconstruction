# Current state

## Post-review qualification — 2026-10-08

The independent assessment completed on 2026-10-07 and is local-only at
`prompts/review-after-tasks01-06-report.md`. Its fresh verification reproduced
364 historical score records and eleven committed beams/reports; 167 focused
tests passed. Those are review observations, not tests rerun during this prompt
preparation. The review also reproduced four gaps: token-conditioned JSON/handle
commit failure, abrupt first-node resource-history reset, missing same-set
condition-overlap diagnostics, and dropped analysis in `best_lexicon` export.
Current traversal/normal evaluation use the analysis-preserving beam path; the
export defect does not negate those propagation controls.

No fixes or new inference have been performed by the follow-up prompt preparation.
Task05 therefore has an additional offline contract gap as well as unproven live
usability; Task06's delivered graceful recovery does not establish safe cumulative
caps over every hard-interruption window. Preserve their historical test results.

The owner requested an early stronger-model comparison on the repaired harness
before substantial redesign/pivot. R01 repairs, R02 prepares instruments/manifests,
and R03 separates supplied-hypothesis usability from linguistic judgment for a
local baseline and one stronger candidate. Local success is not a prerequisite to
the stronger arm. Most software tests are deterministic; older hosted Gemini
commit success and recent local Gemma failures are not a controlled model comparison.
See the shared handoff and research plan for the current R01–R07 sequence. Sections
below retain their dated historical task numbering/status and implemented evidence.

Updated 2026-10-05 with task 06 offline provider recovery and interruption accounting.
Task05's single local smoke failed; substantive live usability remains unresolved.
Task 04 units-v2 and task 03 final smoke accounting
is in [evidence results](research/evidence_results.md).
Prompt numbering was updated on 2026-10-04; this entry document uses the current
01–08 sequence. Dated research reports and conversations retain their original
numbering; the shared handoff contains the translation.
The September baseline was
read from the checkout, Claude conversation ending 2026-09-02, and saved experiments.
The audit changes no reconstruction behavior. Task 02 adds report-only binding
annotations and evaluation views; it changes no target forms, selection or traversal.
Last pre-reset commit: `50c4db0` (2026-09-02). The last session reported 535
passing tests; that count was not rerun for the reset. Fresh task 02 checks are below.

## R01 contract repairs — verified 2026-10-23

[R01](research/post_review_contract_repairs.md) reproduced and repaired all four
review findings offline at starting HEAD `63af18d`, committed on branch `r01-contract-repairs`. There was no
inference, model operation, paid call or dependency change.

1. **Token-conditioned claims.** These now preview, commit, persist to JSONL and
   checkpoints, re-preview immutably and reach parent nodes in both native
   profiles. Strict validation is retained.
2. **Abrupt loss.** New checkpointed runs journal each counted turn, request and
   tool call before it happens. Turn and tool caps count lost effort. Cost and
   elapsed time stay unknown and conservatively refuse their caps.
   `history_complete` stays false. A legacy checkpoint without a summary is not
   certified complete.
3. **Overlapping conditioned choices.** Overlapping choices on one set are
   reported by choice identity, with additive fields, and the emitted values are
   unchanged.
4. **`best_lexicon`.** It carries the top candidate's analysis.

Model-visible instruction, schema and node-note digests are unchanged; the
assembly preview's result carries the new ambiguity fields. An independent
review on 2026-10-25 found three journal defects (a graceful failure read as
abrupt loss, a torn tail breaking a later resume, an unwritable journal
producing fallbacks); all three are fixed, see section 6 of the R01 report.
Portable suite: 750 passed, 41 deselected. JSON dumps of boundary-token sets are now
sorted, so stored-handle digests no longer depend on the hash seed. The banked replay still agrees on 364/364
scores and 11/11 beams and reports. These fixes establish interface and
accounting behaviour only, not live usability or reconstruction quality.
Task05's offline protocol claim now includes token-conditioned JSON. Task06's
cumulative caps hold for journaled abrupt loss, not for effort lost with its
journal. R02 is ready to start.

## R02 diagnostic instruments — prepared 2026-10-25

[R02](research/model_diagnostic_design.md) prepared offline, on branch
`r01-contract-repairs`, everything R03 needs; no model was called.

- **Stage A** (`r02-stage-a-v1`, `r02-usability-v1`): one node with a supplied
  nonempty token-conditioned shared claim, a source-unit decision (a pooled
  `[m, m]` pattern versus the suffix unit's own sets), one specified revision
  and a handle commit. The scripted operator succeeds in both profiles through
  `cli infer` and the real LiteLLM adapter; scripted deviations are classified.
- **Stage B** (`r02-stage-b-v1`, `r02-decisions-v1`): 16 synthetic etyma at node
  `x` of `((a,b)x,c)r`, 18 identified retain/absent opportunities in the correct
  cognate unit, 2 unresolved items and 6 matched counterevidence pairs. Copying,
  uniform and no-outgroup cue policies score 8–12/18 and 0–3/6 pairs; the
  deployable outgroup-witness rule is the identification rule and scores 18/18.
  (Corrected 2026-10-25 from an earlier draft's 14/16/5 counts.)
- **Harness changes:** `--price-table` (versioned explicit prices; upper-bound
  cost; digest-joined only when used); Gemini 3+ thinking level sent explicitly,
  because LiteLLM 1.81.16 turned `medium` into `high` (or refused it) for
  `gemini-3.8-flash`; whole-batch ledger and serial launcher; `inspect_run`
  shows the abrupt-loss usage keys.
- **Candidate manifests** under `runs/experiments/r02-model-diagnostic-20261025/`
  bound Gemini 3.8 Flash at a worst case of US$4.70 within the owner's US$5 /
  60-minute ceiling, and the local arm within two hours. The required read-only
  manifest review, launch preflight and the launch itself belong to R03.

## R03 stronger-model diagnostic — measured 2026-10-25

[R03](research/model_capability_diagnostic.md) ran R02's Stage A/B once per
model, serially, on the same code, evidence, profile, instructions and tools.

- **Pre-launch repair.** The required read-only review found that LiteLLM
  1.81.16's Gemini schema mapping keeps only a top-level `anyOf`, so
  `test_proto_assembly` reached Gemini with none of its 12 arguments. The
  published `anyOf` is removed. The validator still refuses an omitted claim
  collection, and a wire test now covers every tool in both profiles. The
  stored-hypothesis tool-schema digest is `628f0f32…` (was `dd58d427…`).
- **Gemini 3.8 Flash** (medium thinking, temperature 1.0):
  - Stage A `success`: supplied conditioned hypothesis, revision, handle commit, readback.
  - Stage B node `x`: 18/18 model-committed correct and 6/6 matched pairs, all by explicit claims, in the correct units; both unresolved items committed at confidence 0.5. That equals the panel's deployable identification rule: necessary-condition evidence use on synthetic development material, not discovery.
- **Gemma 4 26B A4B** (LM Studio, MLX 6-bit, temperature 0.1): Stage A
  `no_commit`. Seven of eleven calls were invalid submissions (invented fields
  or IDs, stale IDs after a re-survey), ending in `ProtocolStallError`. There is
  no local judgment outcome.
- **Resources.** Gemini US$2.4754 upper bound (no unknown-cost or retried
  request; about US$0.81 using the cached-token counts Gemini reported) and
  690.5 s, within US$5 and 3,600 s; local 283.9 s. The external console check is
  pending.
- One trial per arm: feasibility, not reliability or a model ranking. The
  current harness is usable by this Gemini configuration and was not usable by
  this local one. Interface redesign is deferred; R04 is narrowed to a judgment
  panel that the outgroup-witness rule does not solve.
- **R03b follow-up** (separate experiment): the same local Stage A, with
  Gemma's published sampler sent explicitly (temperature 1.0, top_k 64, top_p
  0.95, repeat_penalty 1.0, min_p 0), again ended `no_commit` with the same
  error classes. A harness gap was found: `unit_orders` naming an unknown
  concept was accepted as a no-op that renamed every set ID.
- **R03c follow-up** (separate experiment, same code as R03b): Qwen3.6
  35B-A3B (MLX 4-bit) at its card's precise thinking sampler (temperature 0.6,
  top_k 20, top_p 0.95, min_p 0, presence 0) passed Stage A with 0 rejected
  calls. On Stage B it committed `retain` everywhere: 10/18, 0/6 pairs,
  baseline-level; it read outgroup witnesses correctly but treated outgroup
  absence as a tie. So Gemma's Stage A failure is not general to local models
  with this interface; the local judgment gap remains.
- **`unit_orders` fix** (after R03c; no run uses it yet): `evidence_map` now
  refuses a `unit_orders` entry whose concept has no form at the node, with
  the valid concept IDs (`alignment-failed`). Supersets of a concept's units
  stay accepted; a concept present in only one child is still not refused.
- **R03d follow-up** (Gemma on the fixed code, R03b's sampler): Stage A
  `no_commit` again, 7/9 rejected, all claim-structure errors (invented fields,
  pattern IDs as choices, missing `support`, a set both in `choices` and a shared
  claim). Gemma sent no `unit_orders`, so the fix was not exercised. Its
  reasoning fell to 1 token per turn from the first preview, as in R03/R03b.
  Offline diagnosis (report §17a): the harness does not send `reasoning_content`
  back, and Gemma's template renders the tool loop as one model turn with no
  thinking cue. So Gemma imitates its own visible thoughtless calls; thinking
  returns whenever a new model turn starts. Gemma's failures are therefore
  "as deployed by this harness"; carrying reasoning back is tested in R03e.
  Qwen's template forces `<think>` each step, so it was unaffected.
- **R03e follow-up** (Gemma, reasoning resent within the tool loop, new
  `--reasoning-history keep`, 16k budget + 200-token heads; default stays
  `drop`): thinking was sustained on every step and Stage A **succeeded** (6
  calls, 1 rejected), Gemma's first. Stage B did not commit: three
  16,384-token thinking-only responses at node x (non-converging analysis, no
  outgroup use); peak prompt 39k. Report §18 also records per-node context
  measurements (real-data Gemma median peaks 54k–90k, tool results up to 129k)
  and context-budget design options; none of those are implemented.
- **`--reasoning-history auto`** (2026-10-28): decides `keep`/`drop` per model
  from its chat template (keep only when resent reasoning is rendered and the
  template continues one model turn through tool results), with a live server
  probe. Resolves Gemma 4 → keep, Qwen3.6/3.8 → drop, Gemini → drop. `auto`
  is the default; only `keep` enters the digest (dropping runs hash as
  before), and every decision is written to `run_summary.json`. When nothing
  can be inferred the default falls back to drop with a warning (report §20).
- **Creation-time tool-result slimming (Option 1a, R03f).** Implemented:
  `exceptions` no longer list `target_absent` forms; `get_alignments`
  `detail="summary"` omits pairwise views; `search_forms` hits and cascade
  `final_forms` show forms without provenance (memberships only when the
  `cognate_set_id` shorthand does not cover them). Tool schemas stay `628f0f32…`.
  Offline replay of 327 recorded sessions: 14.4 MB less tool output; Qwen
  Polynesian peaks p90 110k → 93k (none over 100k), Gemma Polynesian median 54k
  → 46k, Burmish Gemma 90k → 64k. Live Qwen (R03f): Stage A identical to R03c;
  Stage B `x` no commit after three 16k thinking-only responses, with no slimmed
  content in its prompt (so not attributable to 1a). Report §19 has the
  next-option analysis (supersession with a repeat guard, watermark trigger,
  versioned schema diet). Committed in `7e6d637`.

## R04 focused study — completed 2026-10-30

[R04](research/focused_interface_study.md) tested R03's narrowed question:
does Gemini 3.8 Flash decide by the stated criterion where R02's deployable
outgroup-witness rule is not the answer? Interface redesign (dossier,
selection surface, reduced IDs) is deferred: no Gemini navigation or
transcription failure has been observed, and the local blockers lie elsewhere.

- **Stage C** (`r04-stage-c-v1`): node x with three outgroups at the root,
  other-unit forms, missing forms and four tied items. 19 decided
  opportunities, 5 matched pairs. The criterion block lets the model recognize
  regularly corresponding outgroup reflexes from the tip forms without naming
  specific reflex tokens, and explicitly overrides earlier packaged instructions
  as well as tool-result notes. Frozen scripted baselines: the R02 rule
  13/19 (0 of its own 6 errors), unanimity 15, majority of three 14, spelling
  majority 14; the stated criterion 19/19 and 4/4 ties marked (the ceiling by
  construction). The key is re-derived from observed forms in a test.
- **Scorer** `r04-judgment-v1` adds deciding-claim confidence, warranted
  uncertainty (ties ≤ 0.5), false confident claims, per-rule error sets, a
  navigation reading (covering `search_forms`, `get_alignments` and `polarize`)
  and descriptive labels (`no commit` and `uniform (regularity) reading` gated
  before rule labels).
- **`infer --stop-after-node NODE`** scores one node without running later
  ones (`failure_kind: planned_stop`).
- **Repaired before any live use:** a Gemini reply cut off at the output cap
  with no text and no call crashed the node and went unpriced. It is now an
  empty turn: the truncation recovery runs, the response is priced, and Gemini
  receives the turn without content. The local route is unchanged.
- **Live result (`runs/experiments/r04-stage-c-20261029-v2/`, 2026-10-30):**
  Gemini 3.8 Flash (`--preset gemini --reasoning-effort medium`, `max_tokens`
  32,768, `--stop-after-node x`) scored **19/19** decided opportunities
  (`explicit_claim` on all 19), **5/5** matched pairs, **6/6** on R02's
  outgroup-witness errors, **4/4** on unanimity, **5/5** on majority-of-three,
  **5/5** on spelling-majority, **4/4** ties marked at confidence `0.5`, **0**
  false confident claims, and **19/19** concepts with every outgroup form seen
  (labels: `criterion-sensitive on this panel` / `warranted uncertainty`).
  Resources: 10 requests (1 rejected call on Turn 4, repaired on Turn 5),
  840,870 input tokens (619,092 cached, 73.6%), 34,573 output tokens (28,651
  thinking; peak response 16,718 tokens on Request 9, validating the 32,768
  cap), US$0.7603 upper-bound table cost (≈US$0.3424 with reported cached
  tokens), 0 unknown-cost requests, 283.9 s wall time. AI Studio balance check
  pending (≥ 24 h after 13:24 UTC).
- **Local tier-2 follow-up (`runs/experiments/r04b-local-qwen38-27b-20261030/`,
  2026-10-30):** Dense local `qwen3.8-27b-splash` (LM Studio, 128k context,
  `max_tokens` 32,768, Qwen thinking sampler, `--reasoning-history drop`,
  `--stop-after-node x`) also scored **19/19** decided opportunities, **5/5**
  matched pairs, **6/6** on R02's outgroup-witness errors, **4/4** ties marked
  at `0.5`, **0** false confident claims, and **19/19** concepts' outgroup forms
  seen (`criterion-sensitive on this panel` / `warranted uncertainty`), with
  **0** rejected calls across 9 requests (12 tool calls, 416,502 input / 63,347
  output tokens, 56,479 thinking, peak response **23,668** tokens on Request 7
  and **16,748** on Request 6—both above R03's 16,384 cap, confirming that the
  32,768 output cap resolves the local thinking-convergence bottleneck—peak
  prompt 80,200 tokens, 1,577.5 s wall time, US$0.00 paid cost).
- **Local tier-3 follow-up (`runs/experiments/r04c-local-qwen36-35b-20261030/`,
  2026-10-30):** MoE local `qwen3.6-35b-a3b-splash` (35B total / 3B active,
  LM Studio, 128k context, `max_tokens` 32,768, Qwen thinking sampler,
  `--reasoning-history drop`, `--stop-after-node x`) ended **`no commit`**
  (`ProtocolStallError` after three 32,768-token thinking-only responses on
  Requests 3, 5 and 8; 8 requests, 6 tool calls, 1 rejected call, 277,395 input
  / 115,379 output tokens, 112,038 reasoning, 666.0 s wall time). Unlike the
  27B dense model, the 3B-active MoE model never called `search_forms`,
  `get_alignments` or `polarize` (`outgroup_forms_seen: []`, 0 forms seen;
  `concepts_with_every_outgroup_form_seen: 1/19` only because `y08` has no
  outgroup forms) and previewed only 13 of the 57 local `csu-*` sets (one per
  reflex pair) with `residue_policy: "drop"` on the other 44 (assembling only
  10/19 concepts, which would have scored 4/19 even if committed). This cleanly
  separates the 16k output-cap bottleneck (resolved at 32k for dense 27B) from
  genuine active-parameter capacity limits on multi-outgroup reasoning.

## R05 propagation and robustness study — completed 2026-10-30

[R05](research/propagation_robustness_study.md) (`two-level-propagation-v1`, offline,
0 live model calls; probe [`tools/propagation_robustness_probe.py`](../tools/propagation_robustness_probe.py))
tested how one-way post-order traversal propagates
intermediate decisions and low-confidence ties from node `x` to root `r` on a
two-level synthetic family `((a,b)x,(c,d)y)r;` and replayed the banked live
commits from R03 (`b-gemini`) and R04 (`c-gemini-r04`, `c-local-qwen38-27b-r04`).

- **One-way propagation asymmetry (`a1` vs `a2`):** Over-retaining daughter `a`'s
  innovated `-k` at `x` (`a2`, `4/8` at `x`) is still discountable at `r` via
  `⟨x k : y Ø⟩ → null` (`8/8` primary, `10/10` validated exact at `r`, while
  `x` stays unrevised at `4/8`). Conversely, collapsing a `1–1` leaf-outgroup
  tie at `x` to `null` (`a1`, `4/8` at `x`) erases `-k` from `x`'s beam before
  `r` compares `x` with sister clade `y` (`*p i g, *t e g, *p a g, *t u g`),
  dropping `r` to `4/8` primary (`6/10` validated exact).
- **Segments vs. `FormAnalysis` provenance (`b1` vs `b2`, operator controls):**
  Supplying privileged generator-truth segments at `x` with `whole:unknown`
  analysis (`b2`) yields `10/10` raw whole-word exact at `r`, but collapses
  `task04-units-v1` `cognate_unit_exact` from `10/10` to `0/10` and
  `r02-decisions-v1` from `8/8` to `0/8` (`8 unit_missing`), proving that
  explicit unit-analysis provenance is load-bearing across intermediate nodes.
  On `L1` (`c011`, parallel `w > l / #_` on `x` and `y`), even full oracle truth
  at `x` (`b1`) scores `0/1` raw exact (`*l o` vs `*w o`).
- **Tied-alternative beam retention (`c1`, `tied_confidence_threshold=0.5`) vs.
  raw leaf witnesses at `r` (`c2`):** Adding opt-in
  `tied_confidence_threshold: float | None = None` to `ProtoInventoryAssembler`
  (default `None`, bit-for-bit unchanged) expands `confidence <= 0.5` columns on
  disagreeing child reflexes into both competing proto-segments at equal mass.
  With the exact same `x` and `y` commitments as `a1`, `c1` rescues `r` from
  `4/8` to `8/8` primary (`10/10` validated exact, `10/10` `cognate_unit_exact`,
  `19` tuples / `104` projected columns vs `12` / `56`) AND preserves both
  `*k o` and `*k o t` in `r`'s beam on `L2` (`c012`), whereas raw leaf witness
  lookup at `r` (`c2`) rescues `R1`–`R4` (`⟨x Ø : y g⟩ → *k`) but is
  mechanically blocked from restoring `-t` on `L2`
  (`restoration-without-outgroup`).
- **Tree rotation vs. serialization order (`d1`):** Rotating `((a,b)x,(c,d)y)r;`
  to `((c,d)y,(a,b)x)r;` changes real information availability (`y` reconstructs
  first and enters `x`'s `OUTGROUP` evidence, raising `x` and `r` from `4/8` to
  `8/8`), whereas commitment order reversal, active-child swap `(b,a)` vs
  `(a,b)`, and single-form source duplication leave reconstructed forms
  invariant.
- **Banked live-model replays (`b-gemini`, `c-gemini-r04`,
  `c-local-qwen38-27b-r04`):** `tied_confidence_threshold=None` reproduces all
  three banked `output_beam`s at `x` bit-for-bit; `tied_confidence_threshold=0.5`
  expands only the `confidence <= 0.5` tied concepts (`w13, w08` in Stage B;
  `y05, y03, y09, y08` in Stage C) into `0.5 / 0.5` candidate pairs (`0`
  non-tied concepts changed, `+0` tuples at `r` in Stage B and `+3` tuples at
  `r` in Stage C).
  (3B-active MoE).

## R06 forward-prediction feasibility — completed 2026-10-30

[R06](research/forward_prediction_feasibility.md) (`r06-forward-v1`,
`r06-etymon-split-v1`, offline, 0 live model calls; evaluator
[`cognate_reconstruction/evaluation/forward.py`](../cognate_reconstruction/evaluation/forward.py),
fixture [`benchmarks/diagnostic/forward-prediction-v1.json`](../benchmarks/diagnostic/forward-prediction-v1.json),
probe [`tools/forward_prediction_probe.py`](../tools/forward_prediction_probe.py))
evaluated explicit parent-to-child cascades under the **inferred-ancestor
(masked-daughter reflex prediction)** regime, keeping the model-facing tool
surface (`628f0f32…`) unchanged.

- **Etymon-cluster splitting and withholding (`r06-etymon-split-v1`):**
  Partitions 17 concepts across 16 independent etyma into 8 development etyma
  (`d01`–`d08`) and 8 held-out test etyma (`t01`–`t08` validated, with `t07`
  and `t08` sharing `etym_t07` / `forward_prediction_v1:etym_t07`, plus `u01`
  underdetermined pan-sister merger control), deterministically refusing splits
  that separate shared non-affix cognate units across `dev` and `test`. Target
  daughter `a`'s held-out forms and all `historical_form_bindings` / answer-key
  rules are physically absent from `masked_payload` and all tool views (`ok = True`).
- **Observational equivalence vs. arbitrary labels (`h1` vs `h2` vs `h2b`):**
  Reconstructing `*r` from non-masked sisters `(b, c)` via `ProtoInventoryAssembler`
  with `*q` (`h1`) vs `*ɢ` (`h2`) for `⟨b ɢ : c ʔ⟩` yields `5/8` (`0.625`) raw
  proto-form exactness for `h2` against the generator's `*q`, but `1.000`
  corpus-wide aligned B-Cubed (`is_bijective_relabelling = True`) and **`8/8`
  (`1.000`, `0.0000` NED)** held-out reflex prediction on daughter `a` (recovering
  5 sister-unattested ancestor inputs and 6 sister-unattested reflexes).
  Conversely, held-out forward prediction cannot distinguish `*q` from `*ɢ` or
  one-step `q > x` from two-step `q > χ > x` (`h2b`, `8/8`) without an attested
  intermediate anchor.
- **Rejection of overfit, bleeding-order, and direct-sister baselines (`h3`–`h8`):**
  Memorized development hypotheses (`h4` with 2 lexical overrides; `h4b` with 0
  overrides and 6 single-etymon context rules) score `8/8` (`1.000`) in-sample on
  `dev` but collapse to **`1/8` (`0.125`)** on held-out `test`. Reversed bleeding
  order (`h3`, `i > e / _#` before `k > tʃ / _i`) and optimal single-sister
  cascades (`h7` `b -> a`, `h8` `c -> a`) score at most **`5/8` (`0.625`)** on
  held-out `test`.
- **Inferred vs. circular in-sample vs. given-ancestor oracle (`u01`):** On pan-sister
  merger `u01` (`*w a l a`, where both `b` and `c` merged `w > l / #_` while `a`
  shifted `w > v / #_`), `inferred_ancestor` (`a` masked) scores `0/1`, whereas
  unmasking `a` (`in_sample_circular_unmasked_check`) and supplying generator
  truth (`h10_privileged_given_ancestor_oracle`, `deployable_baseline = False`)
  score `1/1`.
- **Decision:** Retain the offline `r06-forward-v1` evaluator, residual context
  autopsy (`build_residual_autopsy`), and before/after cascade comparator
  (`compare_forward_hypotheses`); defer adding a model-facing forward-rule
  proposal tool or running live forward sweeps.

## R07 source-linked hypothesis critic — completed 2026-11-10

[R07](research/hypothesis_criticism_feasibility.md) (`r07-critic-v1`,
`r07-critic-corpus-v1`; evaluator
[`cognate_reconstruction/evaluation/critic.py`](../cognate_reconstruction/evaluation/critic.py),
corpus [`benchmarks/diagnostic/r07-hypothesis-critic-v1.json`](../benchmarks/diagnostic/r07-hypothesis-critic-v1.json),
probe [`tools/hypothesis_critic_probe.py`](../tools/hypothesis_critic_probe.py),
banked experiment [`runs/experiments/r07-hypothesis-critic-20261110/`](../runs/experiments/r07-hypothesis-critic-20261110/))
investigated source-linked claim-evidence and provenance discrepancy criticism
across the concrete failure modes demonstrated in R03–R06, separating a
deterministic trace/execution detector from a fallible LLM critic (`submit_hypothesis_critique`).

- **Balanced paired corpus & independent derivations (`18` packets):**
  6 `development` packets (`3` matched pairs `DP1`–`DP3`), 10 `held_out_evaluation`
  packets (`5` matched pairs `EP1`–`EP5`, randomized order `P04, P02, P01, P10, P09, P07, P06, P08, P03, P05`),
  and 2 `offline_held_out_scorer_only` boundary guards (`G01`–`G02`, mechanically
  refused by `to_model_visible_packet`). All 11 ground-truth checks are
  independently verified (`verify_independent_ground_truth`: `ok = True`) from
  Stage C Fitch parsimony, R05 log-mass arithmetic (`0.5063` vs `0.4937`), and
  R06 `RuleEngine` execution (`repaired = ['d01', 'd02']`, `newly_broken = ['d03']`)
  plus B-Cubed contrast equivalence (`*ɢ` vs `*q`).
- **Held-out evaluation comparison (`10` packets = `5` matched pairs `EP1`–`EP5`):**
  - `existing_residue_ambiguity_baseline`: `1/5` TP, `0/5` false objections, `1/5` pairs (`0.200`).
  - `fixed_evidence_checklist_baseline`: `1/5` TP, `3/5` false objections (`C02, C03, C05`), `0/5` pairs (`0.000`).
  - `deterministic_mechanical_detector` (Stratum A mechanical/navigation/provenance/execution only): `3/5` TP (`E02, E04, E05`), `0/5` false objections, `3/5` pairs (`0.600`).
  - `deterministic_full_trace_detector` (Stratum A + cross-node tie-confidence & unit-scoped outgroup witness rules): **`5/5` TP, `0/5` false objections, `5/5` pairs (`1.000`)** at `$0` cost and `< 0.01 s`.
  - `FakeCriticProvider` controls (`$0`): `accurate` (`5/5` TP, `0/5` FO, `5/5` pairs), `over_objecting` (`5/5` TP, `4/5` FO, `1/5` pairs), `verbose_relabeller` (`1/5` TP, `0/5` FO, `1/5` pairs), `hallucinated_pointers` (`0/5` actionable TP, `0.000` pointer validity).
  - **Single live `gemini/gemini-3.8-flash` (`medium` thinking) serial pass** (`runs/r07-gemini-r07-critic/`, launched after independent read-only review [`review.md`](../runs/experiments/r07-hypothesis-critic-20261110/review.md)): **`5/5` actionable TP (`100%` recall, `1.000` pointer validity, `1.000` defect pointer completeness), `1/5` false objection (`eval_c01_legitimate_parent_majority` `P06`), `4/5` matched pairs (`0.800`), `0.833` actionable precision**. Resources: `10` requests, `31,209` input tokens (`0` cached), `43,280` output tokens (`38,309` reasoning), **`US$0.185707`** certified table cost (vs `US$1.50` ceiling), **`344.5 s`** launcher wall time (vs `1,200.0 s` ceiling).
- **Decision (adopted in code):** `run_deterministic_full_detector` (`5/5` pairs at `$0`) is
  adopted and wired as the default offline post-run audit report
  (`DEFAULT_CRITIC_MODE = "deterministic_full"` in `run_default_hypothesis_critic`,
  `run_default_critic_report`, and `tools/hypothesis_critic_probe.py audit`);
  `submit_hypothesis_critique` is kept strictly as an optional, read-only
  human-facing narrative aid filtered by `filter_llm_assessment_with_deterministic_guard`
  (`apply_deterministic_guard=True` by default), and no LLM critic is wired into
  an autonomous repair loop.

## B01 pre-benchmark harness prep — completed 2026-11-11

`B01` (`prompts/01-real-family-harness-prep.md`, strictly offline, `$0` spend,
`0` live model calls; driver [`tools/real_family_benchmark_probe.py`](../tools/real_family_benchmark_probe.py),
tests [`tests/workbench/test_real_family_harness_prep.py`](../tests/workbench/test_real_family_harness_prep.py),
independent review [`runs/experiments/b02-burmish-gemini-benchmark/review.md`](../runs/experiments/b02-burmish-gemini-benchmark/review.md))
integrated the post-review `R05`–`R07` and `R03` §19.4 runtime/audit capabilities
into the live CLI and froze the staged `B02` Burmish benchmark bundle:

- **Tied-confidence beam retention wired end-to-end (`R05`):** `cli.py infer`
  exposes `--tied-confidence-threshold FLOAT` (`[0.0, 1.0)`, default `None`;
  joined into `configuration_sha256` only when `not None`, preserving historical
  digests bit-for-bit) and threads it into both `proto_assembly.py:assemble_node`
  and `AgenticNodeReconstructor` so preview and committed multi-level beams never
  diverge.
- **Alignment-safe run-directory critic bridge (`R07`):** `audit_run_directory`
  in [`cognate_reconstruction/evaluation/critic.py`](../cognate_reconstruction/evaluation/critic.py)
  and `python tools/hypothesis_critic_probe.py audit-run` audit completed runs,
  `--stop-after-node` checkpoints, and incomplete/stalled runs across five exact
  provenance/trace invariants (`silent_residue_drop_truncation`,
  `uninspected_outgroup_citation`, `unit_provenance_loss`,
  `identity_confidence_length_bias`, `upstream_tie_collapse_majority`) with zero
  synthetic Stage-B/C false positives on 2-child root nodes (`proto_burmish`,
  `proto_polynesian`) or sound-shifted outgroups. Offline verification: `0`
  defects on `c-gemini-r04`, `14` on `c-local-qwen36-35b-r04`, and `12`, `7`,
  `16`, `6` across the four banked pre-R01 Burmish seeds (`0` root outgroup false
  positives; full-form tone-preserving `R06` `corpus_bcubed_f1` baseline at
  `proto_burmish`: `0.4339 ± 0.0481`, `0/4` bijective).
- **Watermark-gated preview compaction (`R03` §19.4):** `cli.py infer` exposes
  `--compaction-watermark-tokens INT` (`>= 8192`, default `None`; `256000` for
  Gemini, `96000` for `128k`-window local Qwen; digest-joined only when `not None`).
  Below the watermark `_MessageLog.prompt` is untouched (100% prefix-cache reuse);
  at `>= watermark` older accepted superseded `test_proto_assembly`,
  `test_rule_cascade`, and `test_sound_law` previews are stubbed in
  `_MessageLog.prompt` while preserving `validation_id`/`inventory_id` handles,
  keeping `ok=false` rejections and newest previews verbatim, enforcing an
  `argument_sha256` repeat-call guard, and keeping `trajectories.jsonl`
  (`_MessageLog.audit`) completely uncompacted.
- **Frozen `B02` candidate bundle (`runs/experiments/b02-burmish-gemini-benchmark/`):**
  Supports single-checkpoint `--stop-after-node maruic` (`$3.50` cap, `1,500 s`)
  -> `$0` `gate-stage1` -> `--resume` (`$8.50` cumulative cap, `3,600 s`, worst-case
  uncached upper bound `US$8.50 + US$0.909312 = US$9.409312 <= US$10.00`; tones
  100% intact).

## B02 live Burmish Stage 1 gate, forensics, and bounded runtime bugfixes — completed 2026-11-11

[B02](research/real_family_benchmark_burmish.md)
([machine results](research/real_family_benchmark_burmish_results.json);
banked artifacts and post-run independent review in
`runs/experiments/b02-burmish-gemini-benchmark/`) ran the pre-registered Stage 1
gate (`--stop-after-node maruic --max-total-cost-usd 3.50 --max-run-seconds 1500
--compaction-watermark-tokens 256000 --tied-confidence-threshold 0.5`) on
`benchmarks/burmish.json` (`tones_preserved = true`) with
`gemini/gemini-3.8-flash` (`medium` thinking, `max_tokens = 32768`,
`stored-hypothesis`, `configuration_sha256 = 89a490658839…`):

- **Clean Stage 1 gate halt (`US$1.2368` actual cached spend; `US$0.00` downstream waste):**
  Across `22` requests (`22` turns, `20` executed tool calls, `2` rejected calls,
  `1` truncated response at `32,764` output tokens, `4,434,603` input tokens with
  `3,588,670` cached [`80.92%`], `88,855` output tokens [`36,099` reasoning],
  `696.13 s` wall time), Turn 22 (`input_tokens = 483,849`) returned a
  `14,873`-output-token repair call that pushed cumulative uncached table cost
  from `US$3.2405` to **`US$3.6592 >= US$3.50`** (`US$1.2368` cached-adjusted),
  raising `RunBudgetExceeded` pre-dispatch (`history_certified = True`, `0`
  unknown-cost requests). `gate-stage1` marked `usable = False`, halting cleanly
  before `burmic` and `proto_burmish` with no automatic rerun.
- **Root-cause diagnosis across three strata:**
  1. **Four concrete runtime bugs (repaired offline in `B02` at `$0`):**
     `proto_assembly.py:assembly_result` retained full `source_positions` on
     `unmatched_columns` under `detail="summary"` (`245,995 B` compact = `92.1%`
     of Turn 17's `267,149 B` preview); `orchestrator.py:_supersedes` compared
     un-normalized raw arguments and required exact `limit` equality (`+68,897 B`
     / `+38,226` tokens on Turn 16 vs Turn 2); `_compact_watermark_previews`
     rewrote `805 B` empty identity probes into `873 B` stubs (`+68 B`), busting
     Gemini's prefix cache on Turn 19 (`246,893 -> 15,135` cached tokens,
     `US$0.3274` single-turn spend); and pre-dispatch `RunBudgetExceeded` left
     `compaction_summary.peak_prompt_tokens` (`468,811`) behind
     `max_request_input_tokens` (`483,849`) and omitted Turn 22's paid message
     from `trajectories.jsonl`. All four are fixed with zero behavioural or
     `configuration_sha256` digest change (`15 passed` in
     `test_real_family_harness_prep.py`; **`887 passed, 41 deselected`** across
     the portable suite; Wave 2 independent review verdict: `PASS`, `0` defects).
  2. **`units-v2` 738-set scaling & linguistic forensics (deferred to `B03`):**
      Gemini preserved 100% of surface tone contours across Turn 21's `55`
     `shared_claims` (`0` tone stripping) and polarized stop-coda debuccalization
     (`*-k > -ʔ`), while missing Maruic creaky-register reflexes of `*ˀm/*ˀŋ`
     because `40/42` (`95.2%`) creaky-vowel (`V̱`) `csp-*` patterns have
     `support == 1` (`0` multi-daughter `V̱` patterns at `support >= 2`) whereas
     `67/113` (`59.3%`) `support >= 2` patterns are 1-daughter compound/affix
     singletons. `$0` deduplicated replay of Turn 21 (`394/738` sets,
     `unaccounted_column_rate = 0.4431`) shows `inventory_contrast_reductions`
     flags `346/394` (`87.8%`) sets for `missing-directionality-rationale`
     (`commit_ready = False`), and Turn-22 prompt attribution (`299,041` tokens
     [`61.8%`] in uncompacted read-only pages; `458,599` non-signature tokens,
     crossing `116,626` on Turn 4) proves `96,000`-watermark / `128k`-context
     local `qwen3.8-27b-splash` cannot run `units-v2` `burmish.json` prior to
     `B03`.
  3. **Uncached-vs-cached cap calibration:** `pricing.py`'s deliberate uncached
     table check turned `--max-total-cost-usd 3.50` into a `US$1.18` real-cash
     cap at `80.92%` cache hit (two of the four pre-R01 `maruic` seeds also
     exceeded `US$3.50` uncached: `US$4.1120` and `US$3.9012`).

## B03 offline units-v2 scaling, cached pricing, and 48k Flash prep — completed 2026-11-12

`B03` (strictly offline, `US$0.00` spend, `0` live model calls; tests
[`tests/workbench/test_b03_protocol_scaling.py`](../tests/workbench/test_b03_protocol_scaling.py),
[`tests/workbench/test_b03_context_and_survey.py`](../tests/workbench/test_b03_context_and_survey.py),
[`tests/workbench/test_price_table.py`](../tests/workbench/test_price_table.py);
independent review `runs/experiments/b04-burmish-gemini-b03-benchmark/review.md`)
resolved all three `B02` scaling and cost-accounting bottlenecks while keeping
every historical `stored-hypothesis` v1 digest (`b1f459e7…`, `0b9d91cf…`,
`1ddfc0fc…`, `628f0f32…`), `c-gemini-r04` (`339adb13…`), and `b02-burmish-gemini`
(`89a49065…`) bit-for-bit invariant:

- **Incremental patching via `--inventory-protocol stored-hypothesis-v2`:**
  [`stored_hypothesis.py`](../cognate_reconstruction/agent/tools/stored_hypothesis.py)
  adds `StoredAssemblyV2Args` (`base_hypothesis_id`, `drop_set_ids`,
  `drop_pattern_ids`), inheriting prior overlays/orders/residue/claims,
  automatically superseding earlier smoke-test local `choices` when promoted
  into `shared_claims`, and allowing 1-set local `choices` exception carving out
  of `shared_claims` (`132 B` for a 2-set drop vs `21,276 B` monolithic JSON on
  `B02` Turn 21, `-99.38%`; `2,321 B` for a `commit_ready=True` rationale patch,
  `-89.09%`; `0` dropped properties through LiteLLM's Gemini tool converter).
- **True within-child merger scoping (`inventory_contrast_reductions`):**
  [`assembler.py`](../cognate_reconstruction/traversal/assembler.py) requires
  `directionality_rationale` on unconditioned sets sharing a `proto_segment`
  only for genuine within-child segmental/tonal mergers (`>= 2` distinct
  non-`None` reflexes in an active child) or non-co-attested disjoint mergers
  (plus deletions), eliminating false-positive blocks on partial-attestation
  `cog:*` compound columns (`346 -> 35` sets [`-89.88%`] on `B02` Turn 21,
  confined to `*k`, `*²¹`, `*⁵⁵`).
- **Multi-daughter survey filtering & watermark read-only compaction:**
  `SummarizeCorrespondencesV2Args` adds `min_attested_children` (`>= 1`),
  reducing `maruic` `support >= 2` recurrence patterns from `113 -> 46`
  (`-59.29%`, dropping all `67` 1-daughter compound/affix singletons) and
  surfacing all `24` `support == 1` multi-daughter creaky-vowel (`V̱`)
  correspondences under `min_support=1, min_attested_children=2`. Above
  `compaction_watermark_tokens`, `_compact_watermark_read_only` in
  [`orchestrator.py`](../cognate_reconstruction/agent/orchestrator.py) stubs
  older `summarize_correspondences`, `get_alignments`, and `search_forms` pages
  (`>= 1,024 B` savings, keeping the `2` newest results per tool verbatim and
  allowing clean re-recall without `repeat_guard` blocking).
- **Certified cached-input `priced_cost`, `48k` (`49,152`) Flash output cap, & `B04` freeze:**
  [`pricing.py`](../cognate_reconstruction/agent/providers/pricing.py) and
  [`litellm_provider.py`](../cognate_reconstruction/agent/providers/litellm_provider.py)
  discount certified `cached_input_tokens` at `cached_input_usd_per_million`
  (`US$1.236806` across `B02` Stage 1's 22 turns vs `US$3.6591585`
  `priced_uncached_cost`, corroborated against `1.18 CHF` actual November
  billing) while recording both figures in `batch_ledger.json`. `B04` candidate
  bundles (`max_tokens = 49152` [`48k`], `US$0.970752` `0%`-cache 1-response
  headroom) are frozen for both `burmish.json` (`US$2.50 -> US$6.50` cap,
  `US$7.470752 <= US$10.00` ceiling) and `polynesian.json` (`US$2.00 -> US$6.00`
  cap, `US$6.970752 <= US$10.00` ceiling). Portable suite: **`903 passed, 41
  deselected`** (`PASS`, `0` defects).

## B04 live Burmish full-tree benchmark under stored-hypothesis-v2 — completed 2026-11-12

[B04](research/real_family_benchmark_b04_burmish.md)
([machine results](research/real_family_benchmark_b04_burmish_results.json);
banked artifacts and independent post-run verification in
`runs/experiments/b04-burmish-gemini-b03-benchmark/`) executed the frozen
two-stage single-checkpoint benchmark on `benchmarks/burmish.json`
(`tones_preserved = true`) with `gemini/gemini-3.8-flash` (`medium` thinking,
`max_tokens = 49152`, `stored-hypothesis-v2`, `--tied-confidence-threshold 0.5`,
`--compaction-watermark-tokens 256000`,
`configuration_sha256 = 582b910aee74…`):

- **Full `3/3` node completion without fallback or truncation (`US$3.8010` cached spend):**
  Stage 1 (`--stop-after-node maruic --max-total-cost-usd 2.50`) committed
  `maruic` cleanly on Turn 22 (`US$1.6531` cached-adjusted / `US$3.3741`
  uncached, `441.97 s` wall; `gate_stage1.json` `usable = True`). Stage 2
  (`--resume --max-total-cost-usd 6.50 --max-run-seconds 3600`) resumed the same
  checkpoint and committed `burmic` (`20` turns, `US$0.7658` cached / `US$2.4060`
  uncached, `201.34 s`) and `proto_burmish` (`20` turns, `US$1.3821` cached /
  `US$3.5244` uncached, `299.46 s`). Certified 3-node cumulative ledger:
  `62` requests / `62` turns / `62` tool calls (`4` rejected, all repaired on
  the next turn; `0` truncations; `0` unknown-cost requests), `11,978,782` input
  tokens (`8,153,319` cached [`68.06%`]), `85,438` output tokens (`51,587`
  reasoning), **`US$3.800989` cached-adjusted spend** (`<= US$6.50` cap) vs
  **`US$9.304479` uncached table cost** (`<= US$10.00` hard ceiling; `US$5.503490`
  [`59.15%`] saved via prefix caching), `944.29 s` launcher wall time.
- **Empirical validation of `B03` scaling vs `B02` Stage 1:**
  Peak prompt tokens fell **`483,849 -> 336,297` (`-30.50%`)** and peak output
  fell **`32,764` (truncated) -> `18,210`** (`0` truncations). Across `5`
  `base_hypothesis_id` patch calls (`4` at `burmic`, `1` at `proto_burmish`),
  `proto_burmish` Turn 17 repaired `14` contrast-reduction sets in `1,388 B` vs
  `10,797 B` monolithic v1 (`-87.14%`) and `1,553` vs `18,210` output tokens
  (`-91.47%`), while `burmic` Turn 19 automatically superseded an inherited
  smoke choice (`*⁵⁵ -> *²²`) without `invalid-shared-claim` failure. At
  `maruic`, Turn 15 flagged only `3` sets for `missing-directionality-rationale`
  (down from `346` in `B02`), and `10` watermark triggers left all `7` empty
  `790–805 B` baseline probes untouched while reclaiming `1,479,595 B` across
  `10` read-only page stubs (`repeat_guard_hits = 0`, including a clean Turn-19
  re-read at `proto_burmish`) plus `99,055 B` via immediate normalized
  `_supersedes` containment on `burmic` Turn 13.
- **Linguistic quality, `R07` critic audit, `$0` replay, & next-step gate:**
  With `100%` tone preservation across all `187` beam forms and `404` committed
  sets (`0` tone stripping), `proto_burmish` (`n=54` `validated_target`) scored
  `0/54` full-form exact (`3/54` segment-only diagnostic exact on `1350` MONKEY,
  `81` FATHOM, `156` RED, reflecting surface Chao contours `*³¹/*⁵¹` vs abstract
  category numerals `¹–⁴` plus `77` singleton `*+` boundary retentions at
  `maruic`), `mean_ned = 0.768140`, per-word `bcubed_f1 = 0.862556`, `0/53`
  `cognate_unit_exact` (`35/54` exact `cog:*` unit-ID sequences), and **`R06`
  `corpus_bcubed_f1 = 0.425184`** (`P = 0.456635`, `R = 0.397786`,
  `bijective = False`); `burmic` (`n=37` Old Burmese `provisional_proxy`) scored
  `0/37` full-form exact (`1/37` segment-only diagnostic exact on `1382` NEEDLE),
  `mean_ned = 0.750054`, per-word `bcubed_f1 = 0.965559`, and **`R06`
  `corpus_bcubed_f1 = 0.416361`**. `audit-run` recorded `97` defects (`85`
  `maruic` + `11` `burmic` `uninspected_outgroup_citation`, exempting `239`
  FLOWER via `polarize`, + `1` `proto_burmish` `identity_confidence_length_bias`
  at `0.95 < 1.0`), with **`0` root outgroup false positives** and **`0`
  `unit_provenance_loss`** (vs `7` in pre-R01). Counterfactual replay (`None` vs
  `0.5`) yielded `0.000000` delta (`0` committed sets had `confidence <= 0.5`).

## B04 live Polynesian companion benchmark under stored-hypothesis-v2 — completed 2026-11-13

[B04 Polynesian](research/real_family_benchmark_b04_polynesian.md)
([machine results](research/real_family_benchmark_b04_polynesian_results.json);
banked artifacts and independent post-run verification in
`runs/experiments/b04-polynesian-gemini-b03-benchmark/`) executed the frozen
companion two-stage single-checkpoint benchmark on `benchmarks/polynesian.json`
(`10` daughter varieties, `7` internal nodes across `5` phylogenetic levels,
`46` root concepts / `131` total concepts) with `gemini/gemini-3.8-flash`
(`medium` thinking, `max_tokens = 49152`, `stored-hypothesis-v2`,
`--tied-confidence-threshold 0.5`, `--compaction-watermark-tokens 256000`,
`configuration_sha256 = d9de11ba3340…`):

- **Clean Stage 1 pass + Stage 2 `RunBudgetExceeded` stop (`US$6.0715` Polynesian / `US$9.8725 <= US$12.00` combined):**
  Stage 1 (`--stop-after-node tongic --max-total-cost-usd 2.00`) committed
  `tongic` cleanly in `21` turns (`US$0.894254` cached-adjusted / `US$3.173744`
  uncached, `83.11%` cache hit, `74.04%` [`174/235`] explicit column coverage,
  `317.79 s` wall; `gate_stage1.json` `usable = True`). Stage 2 (`--resume
  --max-total-cost-usd 6.00 --max-run-seconds 3600`) committed `futunic` (`23`
  turns, `US$1.332312` cached / `US$3.432722` uncached, `81.12%` [`159/196`]
  coverage) and `marquesic` (`20` turns, `US$2.045983` cached / `US$4.025276`
  uncached, `82.93%` [`170/205`] coverage), and halted cleanly pre-dispatch on
  `tahitic` Turn 19 (`US$1.798912` cached / `US$3.715788` uncached) when
  cumulative Polynesian spend reached **`US$6.071462 >= US$6.00`** (`US$14.347529`
  uncached, `66.11%` cache hit, `1,225.98 s` wall; combined `B04` session spend
  `US$3.800989 + US$6.071462 = US$9.872450 <= US$12.00`). Across `83` turns /
  `84` journaled requests (`1` `$0.00` HTTP `429` retry on `tahitic` T14) / `82`
  executed tool calls, Gemini recorded **`0` rejected calls**, **`0` output
  truncations**, and `7` `base_hypothesis_id` delta patches (`-12.16%` to
  `-98.42%` bytes vs v1).
- **Three cross-family engineering & protocol findings surfaced for `B05` (`$0` offline):**
  1. **`256,000`-token watermark cache thrashing (`19` triggers, `31` compactions):**
     Once `2` retained `summarize_correspondences` pages held `marquesic`'s
     steady-state prompt at `327k–358k > 256k`, watermark compaction fired on
     `5` consecutive turns (`T15–T19`), mutating mid-history messages and
     resetting cached input tokens to `~16,020` (`4.5%–4.9%`) at **`US$1.2604`
     across `5` turns (`61.6%` of `marquesic` spend; `$0.2160` re-prefill
     penalty vs `$0.00075/10k` cached retention = `288×`)**.
  2. **`summarize_correspondences` `517,098`-char (`517,345` UTF-8 B) outgroup-witness bloat & `128k` Qwen correction:**
     On `tahitic` Turn 13 (`limit=100` -> `494,693` peak input tokens), all `100`
     `sets` rows occupied only `60,006` UTF-8 B (`11.6%`), while
     `outgroup_reflexes[*].witnesses` (`599` `LocalOutgroupWitness` objects /
     `1,668` `PieceSource` provenance dicts across `10` outgroup nodes) consumed
     **`408,022` UTF-8 B (`78.9%` of the payload)** vs `28,072` B (`5.4%`) for
     the compact `OutgroupReflex` tally—explaining why `units-v2` Polynesian
     (`257.8k–494.7k` peaks) exceeded R03f's `46k–93k` legacy whole-word replay
     and showing that stripping `SetOutgroupProfile.witnesses` + capping
     `limit <= 40` restores `< 96k` local `qwen3.8-27b-splash` feasibility on
     both families.
  3. **`R07` `audit-run` (`34` defects: `2` `silent_residue_drop_truncation`, `32` `uninspected_outgroup_citation`, `0` provenance loss):**
     `futunic` (`37/196` cols = `18.88%`, `15` concepts, `2` dropped completely)
     and `marquesic` (`35/205` cols = `17.07%`, `13` concepts, after Turn 19
     started a fresh payload without `base_hypothesis_id` and reverted from Turn
     18's `retain_from_witness="walworthpolynesian:Hawaiian"` to default `drop`)
     exposed the need for a `commit_ready = False` coverage-loss guard on
     `residue_policy == "drop"` before propagating intermediate beams to
     `central_eastern -> nuclear_polynesian -> proto_polynesian`.

## B05 offline cross-family scaling, prefix-cache hysteresis, & residue-drop guard — completed 2026-11-14

Committed in four atomic commits (`1868dc8`–`1102a2f`; `$0` offline, verified by
independent open-ended `self` subagent review and `956 passed` offline tests while
preserving `100%` of `v1` instruction/schema digests):

1. **`v2` survey slimming & singleton-boundary filtering (`1868dc8`):**
   `SummarizeCorrespondencesV2Args` defaults `limit = 25` (`le = 50`), strips
   `SetOutgroupProfile.witnesses` (`()`) while retaining `witness_count` and
   `OutgroupReflex(segment, node_ids, columns)` (`517,345 B -> ~64 KB` at
   `limit=50`), and defaults `exclude_singleton_boundaries = True` (filtering
   1-daughter `+`/`-` compound noise while keeping segment-vs-gap rows such as
   Proto-Tongic `('ʔ', None)`).
2. **Prefix-cache-friendly watermark hysteresis & zero-lag post-append projection (`1dfdbcf`):**
   Defers `_compact_superseded_results` below `compaction_watermark_tokens`,
   projects post-append prompt tokens at the end of each turn (`raw_bpt <= 12.0`),
   escalates read-only stubbing (`keep_live = 2 -> 1` on `>= 16 KB` pages) down
   to `0.65 * watermark`, and peels tiny leading micro-candidates / defers
   `< 32 KB` batches above `128k` prompt tokens.
3. **Residue-drop erasure guard & unanimous retention rationale exemption (`63afa36`):**
   `stored-hypothesis-v2` marks `residue_policy == "drop"` previews
   `commit_ready = False` (`excessive-unaccounted-residue-drop`, overridable via
   `allow_high_drop_residue=True`) whenever `> 5%` columns are unaccounted or any
   attested concept loses all reconstructed segments, warns on accidental
   reversion from `retain_from_witness` to `drop`, and exempts strict unanimous
   identity retentions (`[x, x, ...] -> *x`) from `missing-directionality-rationale`.
4. **Survey-outgroup critic provenance & `B06` benchmark profile (`1102a2f`):**
   `audit_run_directory` tracks `summarize_correspondences.outgroup_reflexes`
   alongside `polarize`/`search_forms`/`get_alignments` (`32 -> 1` on `B04`
   Polynesian, `96 -> 27` on `B04` Burmish), updates `_STORED_HYPOTHESIS_V2_ADDENDUM`,
   and adds the `B06` profile to `real_family_benchmark_probe.py` plus
   `tests/workbench/test_b05_polynesian_burmish_fixes.py`.

## B06b full-tree Polynesian live benchmark under B05 — completed 2026-11-14

[B06b Polynesian](research/real_family_benchmark_b06b_polynesian.md)
([machine results](research/real_family_benchmark_b06b_polynesian_results.json);
banked run in `runs/experiments/b06b-polynesian-gemini-b05-benchmark/`) executed
all `7/7` Polynesian internal nodes (`tongic -> futunic -> marquesic -> tahitic ->
central_eastern -> nuclear_polynesian -> proto_polynesian`) with
`gemini/gemini-3.8-flash` (`medium` thinking, `max_tokens = 49152`,
`stored-hypothesis-v2`, `--compaction-watermark-tokens 256000`,
`--tied-confidence-threshold 0.5`) at `HEAD = 1102a2f`:

- **All `7/7` nodes committed cleanly for `US$4.5230` (`86.69%` cache hit, `-60.06%` spend on Nodes 1–4 vs `B04`):**
  Stage 1 (`tongic`) passed `gate_stage1.json` with **`0` critic defects**,
  `93.67%` cache hit, and `US$0.5594` spend (`-37.45%` vs `B04`). Stage 2
  (`--resume`) completed all remaining `6` nodes (`159` total turns, `156/159`
  successful tool calls, `0` truncations, `1,918.86 s` wall, `US$4.5230` cached /
  `US$18.0830` uncached). On the first `4` nodes (`tongic`, `futunic`,
  `marquesic`, `tahitic`), spend dropped from `US$6.0715` (`3/4` committed in
  `B04`) to **`US$2.4250` (`4/4` committed, `-60.06%`)**, peak prompt tokens fell
  from `494,693` to **`256,170` (`-48.22%`, clamped within `+0.066%` of `256k`)**,
  and `R07` critic defects fell from **`34` (in 3 nodes) to `1` across all `7`
  nodes (`-97.06%`; `0` `silent_residue_drop_truncation`, `0`
  `identity_confidence_length_bias`, `0` `unit_provenance_loss`)**.
- **Root `proto_polynesian` accuracy (`n = 46` held-out Swadesh concepts):**
  `top_exact = 30/46` (**`65.22%`**, exceeding the deterministic gold-assisted
  `context_free` rule oracle's `27/46 = 58.70%` and reaching `30/38 = 78.95%` of
  `oracle_reachable_concepts` and `30/33 = 90.91%` of the `contextual` DSL
  oracle), median edit distance **`0.0`**, `mean_top_ned = 0.1673`
  (`beam_best_ned = 0.1625`), `mean_top_bcubed_f1 = 0.9384`, and `R06`
  `corpus_bcubed_f1 = 0.7550`. At the root, Gemini separated Proto-Polynesian
  `*s`, `*h`, and `*ʔ` cleanly from its own bottom-up `tongic` and
  `nuclear_polynesian` beams; of the `16` non-exact forms, `4` reflect `*v/*w`
  orthography or the unobservable `*r/*l` merger (`*vaʔe`, `*maːva+va`, `*lefu`,
  `*loŋo`), `9` reconstruct the exact root with optional affix/compound
  extensions, and only `3` (`6.52%`) involve genuine doublet/compound blending.

## Authority and reading order

This file summarizes implemented behavior and accepted decisions.
The session handoff (`docs/session_handoff.md`, a local, untracked file) carries
live task status, unfinished steps and amendments for later sessions; where it
exists, read it when starting or resuming work.
[Research plan](research_plan.md) defines the work packages and dependencies;
[experiment policy](experiment_policy.md) governs testing and expenditure.
The local `prompts/` files implement that plan. CLI/schema behavior is ultimately
verified in code. `proto_inventory_design.md` is a historical notebook: its
original approvals, stop conditions, and “not implemented” labels are dated
claims, not fresh instructions. Do not read its 6,000+ lines before every task.

The September plan supersedes old prompt numbers 01–14, instructions to delete
rule cascades, mandatory five-seed sweeps after every change, demands that the
test count always increase, and “non-overlapping spread” as a universal verdict.

## Project contract and implemented capabilities

Every internal node gets a model session using its direct child lexicons/beams.
Typed tools expose alignments, correspondence patterns, outgroup witnesses,
previous hypotheses, segmentation/realignment overlays, and hypothesis previews.
The model commits either child-to-parent rules or a proto-inventory; deterministic
execution creates parent beams. Both paths are supported, with strict validation,
versioned trajectories (new 5.0, with 2.0/3.0/4.0 readable), reports, and completed-node resume.
No mid-node resume or training backend exists.

Ingestion supports supplied Newick trees, native polytomies, historical targets
versus anchors, and partial cognacy. Benchmarks include Polynesian, Romance,
Burmish, and three synthetic definitions. Offline probes and graded scoring exist.
Sibling evidence is now included by default for disagreeing surveyed sets; its
causal benefit has not been isolated in a controlled comparison.

## The last experiment

Gemini Flash's Burmish sessions often exhausted the default 24 turns. Raising the
cap to 36 produced 11 commitments out of 12 node attempts over four valid runs;
the final two runs committed all nodes. One earlier node stalled on the protocol.
The turn cap was a real limitation but removing it did not establish quality.

| Target node | Four valid 36-turn runs | Interpretation |
| --- | --- | --- |
| `burmic` | 1 exact match / 148 repeated concept evaluations | One NEEDLE hit in one run, scored against a provisional Old Burmese target |
| `proto_burmish` | 0 / 216 repeated concept evaluations; beam exact also zero | No exact root target occurred in the saved beams |

These are 37 and 54 concepts repeated four times, not independent samples of
148 and 216 words. The run-level cost ceilings differed between the two pairs
and neither was reached; do not claim identical configuration hashes.

Artifacts (local only):

- `runs/sweeps/burmish-gemini-t36-r2/seed-{00,01}/result.json`
- `runs/sweeps/burmish-gemini-t36-r3/seed-{00,01}/result.json`
- `runs/sweeps/burmish-gemini-t36/` and `burmish-gemini-t36b/` are **void**
  provider-failure experiments. Do not count their aggregates as linguistic results.

NEEDLE at `burmic` combined `a p` from Achang/Xiandao with Rangoon's `⁴`, yielding
`a p ⁴`. No daughter attests that whole form. At the root in that same run the
output was `a p ⁵⁵`, against targets `ˀŋ a p ⁴` or `ʔ a p ⁴`.
The success demonstrates a useful combination, not the historical validity of the
intermediate binding or a capability exclusive to inventories.

During the September review, stripping tokens composed solely of superscript
digits from both prediction and target raised root exact matches to 5, 4, 3, 4
of 54 in r2/00, r2/01, r3/00, r3/01 respectively. This is an exploratory diagnostic,
not the official metric. Tone alone does not explain the zero.

Historical detail: [§7.29](proto_inventory_design.md#729-the-turn-budget-was-binding-and-the-first-form-no-daughter-attests).

## Task 01 findings, verified 2026-10-02

Failure audit (`docs/research/failure_audit.md`, local only) fixes a 12-concept panel and provides
source/column traces (`docs/research/failure_audit_traces.md`, local only). The new read-only
`tools/failure_audit.py` accepts supplied result paths, checks scores with the
existing all-alternative metric and optionally replays deterministic assembly.
All four saved inputs match their checkpoints; all 364 scored-concept flags and
top edit distances/NED agree. Eleven committed beams and reports replay exactly.
Original run artifacts are unchanged; no inference, downloads or paid calls ran.

The root zero has several causes. All 216 root top predictions disagree with
gold's tone-token sequences, but superscript-only token removal fixes just 16
top comparisons (seven distinct concepts). Source-backed category/contour mapping
is still needed; token disagreement does not prove historical tone error.
CRAWL and FLOWER demonstrate changed morpheme pairing between survey and assembly,
and every intermediate lexicon lacks inherited memberships. Simple controls and
SNOT also expose independent tone/phonological choices. NEEDLE's support-1 Maruic
initial is actually discarded by an Atsi-witness gap, while its exact Burmic
candidate reaches root unchanged and the root explicitly reassigns its tone.

No exact root gold was generated before final beam pruning; all retained input
tuples were enumerated at every committed node. Final pruning is not a demonstrated
cause here. r2/00's Maruic protocol fallback must be disclosed in root provenance;
three fully committed runs still give zero root hits. Old Burmese remains a
provisional proxy. Saved proxy gold already normalizes grapheme/phoneme slash
tokens, so the older unnormalized-source warning does not explain these scores.

Next priorities are 02's evaluation/notation contract, a bounded 03 repair for
traced unit/provenance defects, and 05's explicit sparse/polarity instructions.
These are proposals, not implemented improvements. No largest whole-benchmark
causal effect is established. Read the handoff amendments before downstream work.

## Task 02 evaluation, verified 2026-10-02

Evaluator `task02-v1` is implemented. Read the
[contract](research/evaluation_contract.md), [results](research/evaluation_results.md)
and [migration/commands](research/evaluation_migration.md). Raw exact/NED,
all alternatives and per-word B-Cubed retain their definitions. All 364 saved
Burmish concept score records reproduce unchanged; root remains 0/216, proxy
1/148, with 16/216 segment-only diagnostic hits. Original result/event hashes
are unchanged. Outside-selection IDs/counts and eligible concepts are visible;
the best-daughter selector is labelled gold-assisted oracle. Copying commits
remain commitments. No historical source mapping or model improvement is claimed.

Old Burmese at `burmic` has an explicit provisional-proxy annotation; its raw
score remains while validated-target summaries exclude it. Missing legacy
annotations remain unknown except the documented exact-identity proxy migration.
New family results and sweep views distinguish quality at committed nodes from
end-to-end planned-set coverage, direct fallback, unknown commitment and missing
outputs. Ancestors consuming fallbacks name those descendants; r2/00 root now
reports `maruic`. Abandoned runs can salvage completed stored steps faithfully.
Legacy provider causes stay unknown/unspecified. `inspect-run` text/HTML also
surface proxy and dependency labels for banked artifacts.

Superscript-token diagnostics retain task01-v1 and make ambiguous notation,
unmarked tones, unknown output memberships and OLD MAN scope visible. No tone
category/contour or phonation equivalence is licensed. Morphemes use a separate
complete-piece comparator with independently supplied IDs; real output analysis
awaits task 03. Corpus mapping consistency is deferred; per-word B-Cubed tests
repetition only and can be perfect despite contradictions across words.

Six new diagnostic cases cover complementary retention, conditioning, unequal/
reordered morphology, two-level propagation, identity and unrecoverable contrast.
They state restricted identifiability assumptions, preserve separate keys, and
exclude unrecoverable contrast and morphology order from unique-answer summaries.
Identity scores 0/6 on complementary retention and 3/18 across propagation nodes;
perfect/wrong controls are score fixtures, not live-model performance.
Old synthetic definitions are untouched. Focused checks: 106 passed; portable
suite: 571 passed, 41 deselected, one run. Zero live/paid calls or downloads.

Task 03 is ready under this contract; 05/06 have independent work, and 07 awaits
those interventions before a frozen comparison. See tracked handoff amendments.

## Task 03 evidence, verified 2026-10-03

Task 03 is delivered: [results](research/evidence_results.md) and
[migration](research/evidence_migration.md). units-v1 shares typed pieces and exact
column bindings through parent evidence, with unknown analyses explicit. Final
portable checks: 588 passed/41 deselected; a final provenance guard received 41
focused checks. All eleven old beams/reports replay exactly. Source-unit controls
repair CRAWL/FLOWER pairing but do not increase three-concept proxy exact (1/3).
Exactly one local Gemma smoke had two accepted previews and no valid commit,
ending on ProtocolStallError after 597.3 s. No broad quality improvement is claimed.
Partial scopes can lower support/pooling and increase tool costs; compare these
readings explicitly in 07. Task 05 has concrete malformed-call examples to repair.

## Task 04 evidence repair, verified 2026-10-04

[Evidence repair](research/evidence_repair.md) and
[machine results](research/evidence_repair_results.json) reproduce all review
counterexamples and repair independent-support counts, false mergers, local witnesses
and normal morphology scoring. Exact local scopes remain; default descriptive
recurrence rows support explicit `shared_claims` collections, with local exceptions
and competing conditioned values. No tuple silently assigns cognacy.

Count semantics are `independent-etyma-v1`: supplied etyma, unresolved concept/unit
opportunities, concepts, positioned source combinations and alternative execution
occurrences are distinct. Whole/full-span simplex annotation geometry is equivalent.
Burmic/Maruic retain 543/738 local sets and expose 210/320 patterns. Default filters
cover all 54 concepts but only 437/567 and 1033/1340 alternative occurrences. Sparse
material remains inspectable/committable; these counts are not a quality estimate.

The normal scorer receives hidden target layouts and actual approved parent pieces
through JSONL; correct/wrong/extra/missing/reordered scripted controls pass. Raw
scores and underdetermined order/lost contrast are retained. Trajectories/checkpoints
write 5.0/3.0; old records remain readable, but old checkpoints and units-v1
execution are explicitly refused under current semantics. Both commit shapes and
legacy replay remain. Final portable suite: 607 passed/41 deselected. All 364 banked
scores, eleven beams/reports and four result/event hash pairs reproduce unchanged.
No live inference/provider/model operations occurred. Task 05 owns the next live
smoke and broader protocol/guidance. 07 needs final usability, instrument/cap/manifest
checks and another independent review after 04/05 and relevant 06 work.

## Task 06 recovery, verified 2026-10-05

[Provider recovery](research/provider_recovery.md) and
[results/hashes](research/provider_recovery_results.json) deliver structured conservative
causes, bounded attempts/elapsed time, Retry-After, cancellation during backoff and
no automatic replay of uncertain transport responses. SDK retries are disabled.
Exhaustion/auth/quota stop the tree; protocol identity fallback remains labelled.
No linguistic hypotheses or score definitions changed, and no inference ran.

Completed nodes survive interruption. Exact matching finalized JSONL receipts can
close the checkpoint-write crash window; ancestor receipt chronology prevents
laundering earlier fallback use. Resume does not repeat completed node calls/output
or completion events. New 3.0 checkpoints declare operational-retry-v1 and log changed
retry controls; unmarked 3.0 keeps strict retry hashes, and 1.0/2.0 remains unsafe.
Instructions, schemas, node notes, evidence/backend/version, inputs, sampler/model
and model-visible budgets remain strict. Truncation token overrides are semantic.

Atomic run_summary.json reports incomplete status, structured reason, attempted/
completed/unattempted nodes, cost coverage and full planned-set missing evaluations.
Current trajectory IDs prevent stale fallback-dependent ancestor salvage after a
resumed interruption. Sweeps separate interruption, direct fallback, ancestor
provenance and conditional versus end-to-end task02-v1 views. VOID-marked t36/t36b
quality is excluded even with a root commit; raw audit data remains readable.
Caps are cumulative per seed across recorded resumes, not experiment-wide; missing
cost/history cannot silently restart a capped seed's spend at zero. One synchronous
request still needs timeout support and one-response cost headroom.

Validation: 206 focused passes; one portable run, 680 passed/41 deselected.
No provider/API calls, model operations or downloads. Task05's final interface
hashes remain unchanged; its live usability gate and task07's final review remain.

## How to interpret earlier Polynesian results

Copying the best single daughter scored 27/46 (58.7%). An oracle selecting the
closest attested form per concept scored 38/46 (82.6%). The latter uses the
answer key and is a diagnostic, not a deployable baseline.

Gemini's three recorded runs scored 0.630 ± 0.022 (sample SD), exceeding the
single-daughter baseline. Their exact hits were all already daughter-attested.
This measures agreement with gold, but does not establish performance beyond
literal selection. It also does not prove that the model merely copied.

The named oracle probes are answer-key-assisted constructions, not live model
scores or universal proofs of representational limits. State the oracle mode,
node, input, width and alignment reading whenever quoting them.

## Accepted decisions and remaining limitations

1. **Keep both commit shapes.** Stage 4 was cancelled on 2026-08-30. The historical
   approval in §11 is superseded. No new deletion decision is pending.
2. **Keep the selection-overlap diagnostic, narrow its claim.** A correct form
   absent from every daughter exceeds literal selection. Matching a conservative
   daughter can be correct reconstruction; an unattested exact hit can still
   reflect memorization. Neither outcome alone proves the model's reasoning.
3. **Old Burmese at `burmic` is a provisional proxy.** The benchmark explicitly
   says it is not the ancestor of all that node's descendants. Preserve old
   scores for provenance, but do not treat this as validated intermediate gold.
4. **New inventories share units-v2 evidence and execution.** Source/model-approved
   pieces and exact column bindings survive into parent beams. Unknown analysis
   stays unknown; compatible claims merge provenance and incompatible claims stay
   separate. Legacy artifacts keep their whole-string interpretation. See the
   [contract](research/evidence_contract.md) and [migration](research/evidence_migration.md).
5. **The runtime prompt now corrects the representational claim.** Rules can emit
   new literal tokens/sequences; empty targets remain forbidden. Task05 qualifies
   sparse/outgroup/morphology judgments and changes instruction/schema/checklist
   hashes separately from task04's evidence repair. Scientific benefit is untested.
6. **Provider interruption is separate from model protocol failure.** Task06 stops
   provider exhaustion/auth/quota/cancellation without walking identity fallbacks.
   Completed-node-only resume preserves semantic hashes; new checkpoints permit
   recorded retry-only changes. Old cause metadata stays unknown/unspecified.
7. **Statistics are exploratory.** Small, nested samples and multiple changed
   settings do not establish causal effects of model or commit shape. Failure
   exclusions can bias comparisons. Task02-v1 reports conditional quality and
   end-to-end outcomes with explicit denominators; sampling/causal limits remain.
8. **B-Cubed is currently per word.** It measures aligned repetition structure;
   high scores are not evidence of consistent phoneme mappings across a lexicon.
9. **Shared-innovation reports remain deferred.** The specific proposal in
   `shared_innovation_note.md` is not implemented; existing cross-node reports
   are not equivalent to it. A derived inverse rule is not by itself proof of
   a historically shared innovation.

## What is next

All historical `Task01`–`Task06` and post-review `R01`–`R07` work packages are
complete on `main`. Because both `gemini/gemini-3.8-flash` (`medium` thinking)
and local dense `qwen3.8-27b-splash` achieved `100%` (`18/18` on Stage B and
`19/19` on Stage C) on the synthetic diagnostic panels, the next phase
(`B01`–`B02` in `prompts/`) moves to **real multi-level language family
benchmarking**:

1. **`B01` (`prompts/01-real-family-harness-prep.md`, offline — completed 2026-11-11):**
   Wired `--tied-confidence-threshold` across both `proto_assembly.py` and
   `reconstructor.py`, added `audit_run_directory` and
   `hypothesis_critic_probe.py audit-run`, added watermark-gated preview
   compaction (`--compaction-watermark-tokens`) in `AgentOrchestrator`, and froze
   `runs/experiments/b02-burmish-gemini-benchmark/` (`<= US$10.00` upper-bound
   ceiling, verified by independent read-only review).
2. **`B02` (`prompts/02-real-family-live-benchmark.md`, live Stage 1 gate & bounded fixes — completed 2026-11-11):**
   Executed Stage 1 (`maruic`) on `benchmarks/burmish.json` (`US$1.2368` cached /
   `US$3.6592` uncached spent; `US$0.00` wasted downstream), repaired the four
   runtime bugs exposed on `maruic` (`proto_assembly.py` summary
   `unmatched_columns` slimming, `_supersedes` default-normalized pagination
   containment, `MIN_PREVIEW_COMPACTION_SAVINGS_BYTES = 256` prefix-cache guard,
   and pre-dispatch `RunBudgetExceeded` peak-token/audit flush; `887 passed, 41
   deselected`), and published [B02 report](research/real_family_benchmark_burmish.md).
3. **`B03` (offline `units-v2` scaling, cached pricing, & `48k` Flash prep — completed 2026-11-12):**
   Implemented `--inventory-protocol stored-hypothesis-v2` (`base_hypothesis_id`
   incremental patching, `min_attested_children`), true-merger scoping in
   `inventory_contrast_reductions` (`346 -> 35` sets on `maruic`), watermark
   read-only page compaction, cached-aware `priced_cost`, `max_tokens = 49152`
   (`48k`), and frozen `B04` candidate bundles (`903 passed, 41 deselected`).
4. **`B04` (`prompts/03-real-family-b04-live-benchmark.md`, live Burmish + Polynesian companion — completed 2026-11-12..13):**
   Completed full `3/3`-node Burmish ([report](research/real_family_benchmark_b04_burmish.md),
   `US$3.8010` cached, `proto_burmish` `0/54 = 0.00%` full exact match,
   `3/54 = 5.56%` `task01-v1` diagnostic segment-only exact, `mean_top_ned = 0.7681`,
   `R06` `corpus_bcubed_f1 = 0.4252` with tones intact; `burmic` proxy `0/37` full
   exact, `1/37 = 2.70%` segment-only exact, `R06` `corpus_bcubed_f1 = 0.4164`,
   reflecting the abstract tone category `¹ ² ³ ⁴` vs leaf Chao contour mismatch
   under the non-bijective tonal contract) and `3/7`-node Polynesian companion ([report](research/real_family_benchmark_b04_polynesian.md),
   `US$6.0715` cached, halted cleanly at `US$6.00` cap on `tahitic` Turn 19).
5. **`B05` (offline cross-family scaling, prefix-cache hysteresis, & `drop` erasure guard — completed 2026-11-14):**
   Implemented `v2` survey witness slimming + singleton-boundary filtering,
   prefix-cache-friendly watermark hysteresis + zero-lag post-append token
   projection, `excessive-unaccounted-residue-drop` commit guard, unanimous
   identity-retention rationale exemption, and survey-outgroup critic tracking
   (`956 passed`).
6. **`B06b` (full-tree `7/7`-node Polynesian live benchmark on `gemini/gemini-3.8-flash` — completed 2026-11-14):**
   Completed all `7/7` Polynesian internal nodes ([report](research/real_family_benchmark_b06b_polynesian.md),
   `US$4.5230` cached, `86.69%` cache hit, `1` total critic defect across `7`
   nodes, `30/46 = 65.22%` root `proto_polynesian` exact match beating the
   deterministic `context_free` oracle's `27/46 = 58.70%`, `R06`
   `corpus_bcubed_f1 = 0.7550`).
7. **Optional `B06a` (local dense `qwen3.8-27b-splash` transfer on Polynesian under `B05`):**
   Pending owner decision (`$0` API cost; `--compaction-watermark-tokens 80000`,
   `max_tokens = 32768` within `131,072`-token context window, starting with an
   optional `tongic` Stage 1 local gate to benchmark local throughput before a
   full 7-node overnight run).
8. **Phase B — In-place 13-tool documentation, `search_forms` expressiveness, `filter_note`, & `v2` summary preview slimming (offline — completed 2026-11-20):**
   Completed 100% top-level and `$defs` schema documentation across `full-payload`,
   `stored-hypothesis`, and `stored-hypothesis-v2`; upgraded `SearchFormsArgs` /
   `search_forms` in place (`token_match="exact"|"contains"` with NFC/NFD
   diacritic matching, `"*"` single-token wildcards, auto-boundaries, auto-scope,
   and pre-pagination summary handles `total_match_count`, `match_counts_by_node`,
   `matched_concept_ids`, `matched_concept_ids_truncated`); added batched
   outgroup `search_forms` guidance in `v2` instructions and `filter_note` on
   `summarize_correspondences` when `matched_set_count == 0` with
   `suppressed_below_min_support > 0`; and added `TestProtoAssemblyPreview`
   `detail="summary"` preview slimming (`-69.7%` on `B04 Burmish`, `-55.4%` on
   `B06b Polynesian`, preserving `ConceptAssemblyReport`, `ColumnResolution`,
   and full commit handles). Updated digests: `v1` `tool_schema_sha256`
   `947d7bb1577eec2fc5c795dcc874bf592e5fc859c8b6f53b674c86b565aa7ce2` (`v1`
   `instruction_sha256` unchanged at `0b9d91cf…`), `v2` `tool_schema_sha256`
   `068ddc84bebee95265fbcb0c20fabfc45a183fbbf5242e3433ba71decb3f4dbb`, `v2`
   `instruction_sha256`
   `c22613ddb5abd7e5f9a0563488e1d47444d9865e86af2cb70f838c0fca07eaea`.
9. **Phase C — Prompt markdown extraction & `stored-hypothesis` protocol consolidation (offline — completed 2026-11-20):**
   Extracted the three runtime prompt texts into packaged markdown files
   ([`cognate_reconstruction/agent/prompts/system_prompt.md`](../cognate_reconstruction/agent/prompts/system_prompt.md),
   [`cognate_reconstruction/agent/prompts/stored_hypothesis.md`](../cognate_reconstruction/agent/prompts/stored_hypothesis.md),
   [`cognate_reconstruction/evaluation/prompts/critic_system.md`](../cognate_reconstruction/evaluation/prompts/critic_system.md))
   via `pyproject.toml` `**/prompts/*.md` package data, removed legacy
   `cognate_reconstruction/agent/system_prompt.md` and inline
   `_STORED_HYPOTHESIS_V2_ADDENDUM`, and collapsed `stored-hypothesis-v2` into the
   canonical `stored-hypothesis` protocol (`INVENTORY_PROTOCOLS = ("stored-hypothesis", "full-payload")`,
   un-subclassed `SummarizeCorrespondencesArgs` and `StoredAssemblyArgs` with
   `SummarizeCorrespondencesV2Args` / `StoredAssemblyV2Args` aliases, while
   preserving `"stored-hypothesis-v2"` everywhere via `normalize_inventory_protocol()`
   as a backwards-compatible alias). Updated canonical digests:
   - `stored-hypothesis` (and alias `stored-hypothesis-v2`): `instruction_sha256`
     `5d6b7593a649a81d74a260cf050ae35bd1ec4b88cf20870ce2fc2cbe0f97cc07`,
     `tool_schema_sha256` (`cli._hash_json`)
     `4cd54b3f2606cd6e56ddf4e13456080f1f82af352659fff1a470ae6d3f4eeed8`,
     `r04` baseline `configuration_sha256`
     `b1953fc03ca6000cc141b2ba1e9b686322af4142837b05726963f4c7dc4202cc`,
     `b02` baseline `configuration_sha256`
     `61004a12a4c073c6cb3f095857255b79bbe98886f284140c3fe372f7fba534d3`.
   - `full-payload`: `instruction_sha256`
     `0b9d91cf5f5fd469fea1f5ec277ab436b7a412d4d2a87b94a766ff37166dc46d`,
     `tool_schema_sha256` (`cli._hash_json`)
     `809b6dfc76d334f00bcb4620cd03004d50e70636d605d8eedd2c663f9ac0ad74`.
10. **`B07` — Full-tree live Burmish & Polynesian benchmarks on `gemini/gemini-3.8-flash` under `stored-hypothesis` + `assembly_provenance` / `context_association` (completed 2026-11-21):**
    Driver commit `df8fbde` (`tools/real_family_benchmark_probe.py`,
    `tests/workbench/test_b07_benchmark_driver.py`) added the `B07` benchmark
    stage profile enabling `--report-extension assembly_provenance` and
    `--report-extension context_association` with `--tied-confidence-threshold 0.5`
    and no P3 beam flags (`configuration_sha256 = 8adfcaf0eeb3b862948880b78ddfb39a7c6931b01806fa4c46b2bc282f4424ca`).
    Both full-tree live runs committed cleanly with `0` fallbacks and `0` total
    `R07` critic defects:
    - **`B07` Burmish (`runs/experiments/b07-burmish-gemini-benchmark`, [report](research/real_family_benchmark_b07_burmish.md), [results](research/real_family_benchmark_b07_burmish_results.json)):**
      Committed `3/3` nodes (`75` turns, `1` failed tool call vs `4`, `100%` tones
      preserved) at **`US$3.0436` cached** (`-19.9%` vs `B04`'s `$3.8010`),
      `81.52%` cache hit (`68.06%`), `257,258` peak prompt (`336,297`), **`97 -> 0`
      critic defects**, `search_forms` `0 -> 5`, unaccounted columns `maruic`
      `64.35% -> 37.31%` / `burmic` `88.45% -> 71.88%` / `proto_burmish`
      `77.67% -> 72.36%`, `approved_shared_claims` `89 -> 220` (with `0` explicit
      `environment` splits). Live `proto_burmish` (`N=54`): `0/54` exact,
      `mean_top_ned` `0.7681 -> 0.7544`, `seg_only_ned` `0.6962 -> 0.6649`,
      `R06` `corpus_bcubed_f1` `0.4252 -> 0.4069`; `$0` `p3_norm_soft_res` replay
      reaches `burmic` `1/37` full exact (`beam_ned = 0.6663`) and `proto_burmish`
      `8/54` segment-only beam exact (`beam_ned = 0.6740`, `R06 F1 = 0.4177`).
    - **`B07` Polynesian (`runs/experiments/b07-polynesian-gemini-benchmark`, [report](research/real_family_benchmark_b07_polynesian.md), [results](research/real_family_benchmark_b07_polynesian_results.json)):**
      Committed `7/7` nodes (`180` turns / `181` requests, `US$5.3034` cached vs
      `$4.5230`, `87.47%` cache hit, `1 -> 0` critic defects, `tongic`
      `search_forms` `17 -> 1`, `unknown-node` errors `3 -> 0`), cutting root
      unaccounted columns `40.94% -> 37.40%` and improving `proto_polynesian`
      (`N=46`) to **`31/46` (`67.39%`) top & beam exact** (`30/46` in `B06b`),
      **`mean_top_ned = 0.1392`** (`-16.8%` from `0.1673`), and **`R06 F1 = 0.7903`**
      (`0.7550`). Root fixed all `5` `nuclear_polynesian`/doublet misses (`*ʔuha`,
      `*au`, `*poː`, `*hui`, `*miti`) while `tongic` witness retention introduced
      `4` prefix/reduplication grafts (`*ʔone+ʔone`, `*loː+loa`, `*ʔi+fe`,
      `*ʔi+lalo`) flagged at `100.0%` precision (`73.3%` recall) by
      `assembly_provenance.peripheral_single_witness`; `$0` `p3_norm_soft_res`
      replay reaches `33/46` (`71.74%`) top / `36/46` (`78.26%`) beam (`R06 F1 = 0.8353`).
11. **`B08` — Live multi-level `P3` (`p3_norm_soft_res`) Burmish completion & `4/7`-node Polynesian compaction-immunity halt on `gemini/gemini-3.8-flash` (completed 2026-11-21):**
    Driver commit `33be484` (`tools/real_family_benchmark_probe.py`,
    `tests/workbench/test_b07_benchmark_driver.py`) promoted `p3_norm_soft_res`
    (`--normalize-column-outcomes --soft-unequal-alternatives --expand-single-unit-residue-ties`,
    `tied_confidence_threshold = None`, `--report-extension assembly_provenance
    --report-extension context_association`, `configuration_sha256 =
    ed1f079640a5a68205dc3d0f0a5b6f577e359bde3b1598c0adb89cdbc4e1da4e`) into live
    multi-level execution:
    - **`B08` Burmish (`runs/experiments/b08-burmish-gemini-benchmark`, [report](research/real_family_benchmark_b08_burmish.md), [results](research/real_family_benchmark_b08_burmish_results.json)):**
      Committed `3/3` nodes (`76` turns, `2` failed tool calls, `100%` tones
      preserved, `0` critic defects [`0/0/0`], `live_beam_matches_p3_replay == True`
      on all `3` nodes with `41/48/51` multi-candidate concepts) at **`US$2.5897`
      cached** (`-31.9%` vs `B04`'s `$3.8010`, `-14.9%` vs `B07`'s `$3.0436`;
      `$9.4266` uncached), **`84.03%` cache hit**, and `1,135.50 s` wall.
      Live `proto_burmish` (`N=54`) beats post-hoc `$0` `P3` replay (`B04 -> B07
      Live -> B07 $0 P3 Replay -> B08 Live`): `mean_top_ned` `0.7681 -> 0.7544 ->
      0.7436 -> 0.7371`, `mean_beam_ned` `0.7681 -> 0.7544 -> 0.6740 -> 0.6613`,
      `segment_only_top_exact` `3/54 -> 2/54 -> 4/54 -> 6/54` (`11.11%`: `1309`,
      `1350`, `1392`, `1442`, `759`, `81`), `segment_only_beam_exact` `3/54 -> 2/54
      -> 8/54 -> 10/54` (`18.52%`, `seg_beam_ned = 0.5604`), and `R06 F1 =
      0.4060`, because `proto_burmish` actively surveyed `789` candidate tuples
      (`8,225` projected columns) across the 5-candidate child beams vs `76` in
      `B07`; `burmic` proxy (`N=37`) reached `1/37` full-symbol beam exact (`254`
      `*kap⁴`), `mean_beam_ned = 0.6556`, and `R06 F1 = 0.3913`.
    - **`B08` Polynesian (`runs/experiments/b08-polynesian-gemini-benchmark`, [report](research/real_family_benchmark_b08_polynesian.md), [results](research/real_family_benchmark_b08_polynesian_results.json)):**
      Cleanly committed `4/4` leaf-parent nodes (`tongic`, `futunic`,
      `marquesic`, `tahitic`: `105` turns, `$2.5541` cached, `0` failed tool
      calls, `0` critic defects, `28/21/35/35` multi-candidate concepts) before
      Stage 2a (`33be484`) halted cleanly on `central_eastern` at `36/36` turns
      (`AgentLoopLimitError`, `141` turns / `147` requests, `$4.868709` cached,
      `491,530` peak input tokens). Stage 2a forensics traced that plateau to
      `orchestrator.py` per-tool compaction immunity (`T6 search_forms`
      `166,862 B`, `T9 get_alignments` `295,913 B`, `T18 test_rule_cascade`
      `326,495 B` = `789,270 B` UTF-8 pinned verbatim).
12. **`B08` Compaction Fix (`342e3db`) & Polynesian Stage 2b Resume Isolation (completed 2026-11-21):**
    Landed Tier-3 single-call read-only compaction escalation atomically on `main`
    in `342e3db` (`cognate_reconstruction/agent/orchestrator.py`,
    `tests/workbench/test_watermark_compaction.py`: `5 passed`) and resumed
    `runs/experiments/b08-polynesian-gemini-benchmark` from its `4/7` checkpoint:
    - **Tier-3 read-only escalation verified live:** `T18 search_forms`
      (`441,100 B` UTF-8 `LLMMessage.content`) compacted at `T22`
      (`saved_bytes = 440,287` at `observed_prompt_tokens = 598,973`), cutting
      prompt tokens **`585,531 -> 364,735`** on `T23` (`22` total compactions:
      `21` read-only + `1` `test_sound_law` preview, `0` deferred).
    - **Creation-time `test_rule_cascade` blocker isolated on `T20–T36`:** `T20
      test_rule_cascade` (`462,494 B` UTF-8 `LLMMessage.content`; `260`
      `final_forms` = `450,545 B`) occurred *after* `T16 test_proto_assembly`
      and had no subsequent accepted preview during `T21–T35` (`T36
      test_proto_assembly` failed `unknown-correspondence-set`), pinning
      `357,420–372,434` input tokens above the `256k` watermark (`T32–T36`
      prefix-cache collapse to `22,916–22,919` cached tokens, `$0.26–$0.29/turn`)
      until `AgentLoopLimitError` at `36/36` turns (**`$2.945478` incremental
      cached** / `$7.232021` uncached, `491.88 s` wall).
    - **Certified cumulative ledger & stop (`$0` `evaluate`):** `177` turns
      (`187` requests), `81.41%` cache hit, `2,304.17 s` wall, **`US$7.814186`
      cached** / `US$27.519271` uncached, `0` critic defects, `4/7` checkpoint
      intact, and **`$0.6858` remaining** under `$8.50` Stage 2 cap (`$2.1858`
      under `$10.00`). No further paid calls run until Wave 1 adds
      creation-time `test_rule_cascade` `final_forms` summary slimming on `K=5`
      child beams.
13. **Wave 1 — Post-B08 structural harness upgrades (P4a + P0 + P1), creation-time cascade/alignment slimming, & B09 readiness (offline — completed 2026-11-24):**
    Landed three atomic reviewed commits on `main` (`5587ba4` `P4a`, `dfdb5fc`
    `P0`, `8704691` `P1`; `$0` live spend; independent `gemini-4-carbon-medium`
    reviews `PASS` with `0` defects; `1,062` passing tests across the full
    suite [`1,058` excluding local `test_failure_audit.py`], including `30` new
    Wave 1 tests in
    [`test_wave1_p4a.py`](../tests/workbench/test_wave1_p4a.py),
    [`test_wave1_p0_components.py`](../tests/workbench/test_wave1_p0_components.py),
    and
    [`test_wave1_p1_beam_and_slimming.py`](../tests/workbench/test_wave1_p1_beam_and_slimming.py)):
    - **`P4a` (`5587ba4`, `SharedCorrespondenceClaim` auto-expansion & carving):**
      Made `SharedCorrespondenceClaim.member_set_ids=None` auto-expand to all
      current sorted local `csu-*` members of `pattern_id`, added
      `exclude_set_ids` with mutual-exclusion/disjointness checks, implemented
      `_carve_shared_claim` for `base_hypothesis_id` patching (`drop_set_ids`,
      incoming `shared_claims` supersession, and `choices`/`commitments`
      exception carving), materialized concrete `member_set_ids` onto
      `CommittedProtoInventory.approved_shared_claims` (preserving
      `exclude_set_ids` for provenance while keeping legacy `hypothesis_digest`
      bit-for-bit invariant), and surfaced actionable per-ID diffs
      (`invalid_ids` / `invalid_exclude_set_ids` + `valid_member_set_ids`) on
      `unknown-correspondence-set`.
    - **`P0` (`dfdb5fc`, co-occurrence components & split-cognate ergonomics):**
      Added `concept_unit_components` in
      [`units.py`](../cognate_reconstruction/alignment/units.py) (with a
      conservative `whole:unknown` matrix; multi-component `evidence_revision`
      tagged `["p0_components_v1", ...]`, single-component `evidence_revision`
      bit-for-bit invariant), extracted clade-weighted competing etymon
      assembly in `ProtoInventoryAssembler._assemble_component` (`delta_m =
      -max_base_m + log(M_m) + evidence_quality_m + witness_tie_break_m`,
      eliminating cross-etymon concatenation chimeras), exposed neutral
      `split_cognate_concepts` / `split_cognate_concept_count` diagnostics,
      added `effective_cognate_set_ids` + `GetAlignmentsArgs.cognate_set_ids`
      (fixing `beam_to_lexicon` cognate filtering), and documented the 3-step
      `segment_morphemes` unification workflow (`unit_id="cog:<target>"` +
      `cognate_set_id="<target>"`, with `kind="boundary"` on boundary-only
      pieces).
    - **`P1` (`8704691`, `k=3` survey cap, `g <= 1` pruning, payload slimming, & `B09`):**
      Added 1-indexed `LexicalForm.beam_rank` (plus `beam_log_score` and
      `prior_probability`, omitted when `None` so observed leaf synonyms stay
      uncapped and byte-identical), wired `--survey-child-beam-top-k 3` and
      `--max-group-deviations auto` (`1` when expansion flags are active) into
      `cli.py`, `AgenticNodeReconstructor`, and `_behavioural_input_digests`
      (`"the child beam survey cap"` when `compatibility_policy != "strict-v1"`),
      added `CorrespondenceSet.top1_support`, enforced
      `BeamPolicy.max_group_deviations=1` in `_expand_tied_outcomes` (preserving
      `Δg=0` exact ties within `TIE_BREAK_EPSILON` while pruning `g>=2`
      multi-flip chimeras), made `test_rule_cascade(detail="summary")` omit
      `final_forms` (`final_forms_truncated=True`, bounded samples, and
      `AgentOrchestrator` cascade superseding older `test_sound_law` previews),
      added `get_alignments(candidate_mode="top1")` (`form_ids` bypass,
      leaf-synonym preservation, `filtered_candidate_count`), added the `B09`
      stage profile (`B09_DEFAULT_BEAM_POLICY` with `k=3, g=1`), and kept a
      clean `BeamPolicy` / `ConceptBeam` seam for a future post-Wave-2
      Jev-style end-of-node reranker.
    - **Canonical post-Wave-1 SHA-256 digests:** `stored-hypothesis` (and alias
      `stored-hypothesis-v2`) `instruction_sha256`
      `7acaad722c4778c081b11587e93a2c002a2d5b8e0281653f6d149de98372a0bc`,
      `tool_schema_sha256`
      `695060fe056f80f6e437a31caab3d0d1d8433b1cd0c2a897710fc4b623032b9c`;
      `full-payload` `instruction_sha256`
      `7df9096be95e65ab331ed615b7c9cf7b3cf1207e73497de9f05c67bdf819dbe8`,
      `tool_schema_sha256`
      `48e43e6183bffbfd9d2c154db7ad14e5a7919fc58f233c3f2e9dbec8a2e8f294`;
      unchanged contracts `the evidence/assembly contract` (`b1f459e7…`) &
      `the node commit requirements` (`1ddfc0fc…`); baseline
      `configuration_sha256` `r04`
      `a6299726bdca2b2a0bc32cf629bcc5d430e066019b1619266eff2d9d3972ef79`,
      `b02` `59aec30e31c1acde604e5b1b4b37df73a85485bdc43b3fa4b3fd1d3f570bcba1`,
      `b08` `cbb76c5343ace0e7594c41108cbef672b4d28042d3bcef32b7a9dfa3f6a38fe9`.
    - **`$0` counterfactual replay on banked `B08` checkpoints:** Eliminated `8/8`
      target double-root chimeras (`0` chimeras; `52/54` Burmish concepts
      double-tone clean, remaining `2/54` are single-component compounds; `100%`
      commitment rebinding across all `7` nodes); preserved `911/911` (`100.0%`)
      `g=1` uncertainty alternatives and `4/4` `0.50–0.50` exact ties while
      eliminating `1,758` pre-prune (`102` top-5) `g>=2` flips; cut
      `proto_burmish` survey tuples `774 -> 373` (`-51.8%`; `1/54` full-symbol
      beam exact under `B09`) and `central_eastern` tuples `371 -> 220`
      (`-40.7%`), shrinking `T20 test_rule_cascade` `462,494 B -> 16,898 B`
      (`-96.35%`) on `K=5` banked beams / `16,455 B` (`-96.44%`) on `B09`
      replayed beams and `T9 get_alignments` `295,913 B -> 27,406 B`
      (`-90.74%`); and improved `burmic` `R06 F1` `0.3913 -> 0.4231`.
14. **Wave 2 — Post-B08 comparative-method upgrades (P3 + P2-Slim + --phoneme-class-mode), PhonemeClassReviewHook seam, & banked replays (offline — completed 2026-11-24):**
    - **Landed Wave 2 atomic commits (`$0` live spend, independent `gemini-4-carbon-medium` reviews `PASS` with `0` open defects; `1,105` passing tests across the full suite [`1,101` excluding local `test_failure_audit.py`], including `43` new Wave 2 tests):**
      - `85867f7` (`P3`): fixed all 3 peripheral single-witness span tie bugs in
        [`assembler.py`](../cognate_reconstruction/traversal/assembler.py) &
        [`assembly_provenance.py`](../cognate_reconstruction/traversal/assembly_provenance.py)
        — multi-unit `+`-bounded outer span expansion, atomic
        `peripheral_residue_policy="cladistic_tie"` `log(1/d)/L` vs
        `log((d-1)/d)/L` scoring with `Δg = 0` at `d = 2` under
        `max_group_deviations=1`, and atomic enclosing `+`/`-` boundary lock-step
        toggles; incremental key-based `residue_dispositions` +
        `span_dispositions` patching across `base_hypothesis_id` with
        `drop_residue_disposition_keys` / `drop_span_disposition_ids`;
        summary-visible `pspan-*` `peripheral_spans` + factual
        `outgroup_lexicons` attestation metadata;
        `--peripheral-residue-policy {witness_default,cladistic_tie}`; `20`
        tests in
        [`test_wave2_p3_peripheral_spans.py`](../tests/workbench/test_wave2_p3_peripheral_spans.py).
      - `218c2ed` (`P2-Slim`): single canonical `ContextExpression.slots:
        tuple[tuple[NonEmptyStr, ...], ...]` IR in `RuleEnvironment` preserving
        100% `stage-a-usability-v1` JSON compatibility; compact
        `NonEmptyStr | None` `conditioning` on `LocalCorrespondenceChoice` &
        `SharedCorrespondenceClaim` with zero 3-way `anyOf` unions; `{a, b}`
        disjunctions + `!` negation removal across
        [`rules/parser.py`](../cognate_reconstruction/rules/parser.py),
        [`rules/engine.py`](../cognate_reconstruction/rules/engine.py),
        [`alignment/environments.py`](../cognate_reconstruction/alignment/environments.py),
        and `_child_environment` slot projection; bounded $O(W^2)$ crisp
        monotone fixed-point `resolve_columns` preserving lower-confidence
        `UNDECIDED` rivals + deterministic cycle-breaker + `_check_one_split`
        `resolved_by == "conditioned_set"` sync + outlier elsewhere protection;
        survey-to-assembly neighbor bridge with
        `ContextAssociationPair.contributing_node_ids` + `top_neighbor_tuples`,
        `attested_inventories` / `union_attested_segments`, and
        `conditioned_claim_diagnostics`; unlocked `+3` genuine unattested
        proto-forms `'1028'`, `'1217'`, `'1239'` outside the selection bar in
        the Polynesian deterministic `assembly` oracle, raising ceiling
        `39/46 -> 42/46` = `91.30%`, `NED` `0.031 -> 0.021`; `13` tests in
        [`test_wave2_p2_conditioned_laws.py`](../tests/workbench/test_wave2_p2_conditioned_laws.py).
      - `434a519` (`Phoneme classes & prompts`): `PhonemeClassDefinition`,
        `PhonemeClassFileSpec` JSON/YAML class-first & phoneme-first loader,
        `PhonemeClassRegistry`, `--phoneme-class-mode off|model|file` +
        `--phoneme-classes-file PATH` hashed into
        `_behavioural_input_digests["the phoneme class configuration"]`,
        deterministic `$CLASS_ID` desugaring into canonical `RuleEnvironment`
        slots across `test_proto_assembly`, `commit_reconstruction`,
        `test_sound_law`, and `test_rule_cascade`, extensible
        `PhonemeClassReviewHook` protocol +
        `<node_id>_proposed_phoneme_classes.json` serialization seam in
        `AgenticNodeReconstructor` for a future interactive
        `--phoneme-class-mode model-review` pause/approve flow, and Wave 2
        prompt updates in
        [`system_prompt.md`](../cognate_reconstruction/agent/prompts/system_prompt.md)
        &
        [`stored_hypothesis.md`](../cognate_reconstruction/agent/prompts/stored_hypothesis.md);
        `10` tests in
        [`test_wave2_phoneme_classes.py`](../tests/workbench/test_wave2_phoneme_classes.py).
    - **Canonical post-Wave-2 SHA-256 digests:**
      - `stored-hypothesis` (and alias `stored-hypothesis-v2`):
        `instruction_sha256` =
        `162b0b4683160b32d99bc63599a1b8dd9a28efa11287a8752f6f5f0c5d0f8dd9`,
        `tool_schema_sha256` =
        `a254a1d923be2927208a58b8be07f42c20b19ddf5603d5eb437999cdb0a7fade`
      - `full-payload`: `instruction_sha256` =
        `822881d32e318c1b499150c2570ed1a3722588d2d3fd16ca25ab63eaf6015d47`,
        `tool_schema_sha256` =
        `e4cc1617a73a941f06786d143bbe926c29a088ca5d22a96341f6c5dab5bd6eae`
      - Unchanged contracts: `the evidence/assembly contract` (`b1f459e7…`) &
        `the node commit requirements` (`1ddfc0fc…`)
      - Baseline `configuration_sha256`: `r04` =
        `7bacfa6a00e80d066153ba4c4b2cb9943234d9b3ba0f25fc26207d7993842571`,
        `b02` =
        `2c38d6db28647a1355dc4f895aff5aba299f5d73c589fd7b773b2a6a00c3b7cb`,
        `b08` =
        `94dc2ee89c543e0f70444252c1846c7b884b2c42ea5d8cafe370e4aa67ea9e95`.
    - **`$0` counterfactual replay on banked checkpoints (`h-banked-replay`):**
      - **Polynesian (`B07` `7/7` & `B06b` `7/7`, `N=46`):** Under
        `b09_cladistic_tie` (`k=3, g=1, peripheral_residue_policy="cladistic_tie"`),
        `B07` `proto_polynesian` reaches **`32/46` (`69.57%`) top exact /
        `37/46` (`80.43%`) beam exact** (`mean_top_ned = 0.1214`,
        `mean_beam_ned = 0.0599`, `R06 F1 = 0.8228`, cutting root survey tuples
        `494 -> 236` = `-52.2%`; `B06b` reaches `34/46 = 73.91%` top /
        `37/46 = 80.43%` beam, `R06 F1 = 0.8436`), resolving all `4` `B07`
        `tongic` witness-graft regressions (`1203` `*loa` Top-1 `0.6809`, `671`
        `*ʔone` Top-1 `0.2842`, `1485` `*lalo` Top-1 `0.4617`, `1237` `*fea`
        Beam #2) while retaining `658` `*ʔuha`, `1209` `*au`, `1233` `*poː`, and
        `1920` `*miti`.
      - **Burmish (`B08` `3/3` & `B07` `3/3`):** On `B08`, `p3_cladistic_tie`
        lifts `proto_burmish` (`N=54`) to `6/54` (`11.11%`) segment-only top /
        **`12/54` (`22.22%`) segment-only beam exact** (`beam_ned = 0.6086`,
        `R06 F1 = 0.4962`) and `burmic` (`N=37`) to `2/37` full exact /
        **`R06 F1 = 0.4472`**, while `b09_cladistic_tie` (`k=3, g=1`) achieves
        the first `1/54` full-symbol beam exact match at `proto_burmish` while
        cutting root survey tuples `1,160 -> 444` (`-61.7%`). On `burmic`,
        `ContextAssociationPair.top_neighbor_tuples` exposes `('ʔ','ʔ','ʔ'): 6`
        and `('p','p','ʔ'): 2` on `['⁵⁵','⁵⁵','⁴']`, previewing `"ʔ _"`
        immediately reports `matched 6/8; missed_proto_neighbors: [{side: "left",
        proto_token: "p", count: 2}]`, and switching to `"$STOP_CODA _"`
        (`phoneme_class_mode="model"`, keeping checked `*⁴` vs smooth `*²²`
        distinct) matches `8/8` (`100%`) and `5/5` (`100%`), lifting `burmic`
        `R06 F1` to `0.4201` (`+0.0288` vs live `B08`).
15. **`B09` — Full-tree live Burmish & Polynesian benchmarks on `gemini/gemini-3.8-flash` under Wave 1 + Wave 2 (`cladistic_tie` + `--phoneme-class-mode model`) (completed 2026-11-25):**
    Driver commit `0eca878` (`tools/real_family_benchmark_probe.py`,
    `tests/workbench/test_b07_benchmark_driver.py`) enabled
    `peripheral_residue_policy="cladistic_tie"` and `phoneme_class_mode="model"`
    on the `B09` stage profile alongside Wave 1 (`P4a`, `P0`, `P1`
    `survey_child_beam_top_k=3`, `max_group_deviations=1`) under tight cached
    spend caps (`$1.75 -> $4.50` Burmish, `$1.75 -> $6.50` Polynesian;
    `configuration_sha256 = 00cefefef769380711c076e6ea1a0767747d72a3d9df8e8da7e7073bd897e0a0`).
    Both full-tree serial staged runs (`Stage 1 -> $0 gate-stage1 -> Stage 2
    --resume`) committed **`10/10` internal nodes (`3/3` Burmish + `7/7`
    Polynesian) without fallback, truncation, or unknown-cost requests** at a
    combined certified spend of **`US$6.863502` (`$6.8635`) cached** (`$26.1890`
    uncached), with `live_beam_matches_b09_cladistic_tie_replay == True`
    (`rebound_nodes == {}`) across all `10/10` nodes:
    - **`B09` Burmish (`runs/experiments/b09-burmish-gemini-benchmark`, [report](research/real_family_benchmark_b09_burmish.md), [results](research/real_family_benchmark_b09_burmish_results.json)):**
      Committed `3/3` nodes (`75` turns / `75` requests, `1` self-repaired
      validation error, `0` HTTP retries, `100%` tones preserved, **`0` `R07`
      critic defects [`0/0/0`]**, `53/54/54` multi-candidate concepts) at
      **`US$3.018263` (`$3.0183`) cached** (`$0.5030` Stage 1 `maruic` in `11`
      turns committing `355` sets via `P4a` auto-expansion, cutting `maruic`
      unaccounted columns `79.97% -> 40.31%`; `79.45%` cache hit, `271,237` peak
      input tokens, `1,136.71 s` wall; `proto_burmish` survey tuples cut `789 ->
      432` [`-45.2%`] under `k=3`). Achieved the **first full-symbol exact hits
      in the benchmark series on `proto_burmish` (`2/54 = 3.70%` beam exact:
      `1350` `*mjuk⁴`, `1442` `*jap⁴`) and first top-1 full-symbol exact hit on
      `burmic` (`1/37 = 2.70%` `1382` `*ap⁴`; `2/37 = 5.41%` beam exact)**,
      improving `proto_burmish` `mean_top_ned` `0.7371 -> 0.6971`,
      `mean_beam_ned` `0.6613 -> 0.6067`, `segment_only_top_exact` `6/54 -> 8/54`
      (`14.81%`), `segment_only_beam_exact` `10/54 -> 11/54` (`20.37%`), and
      jumping **`R06` `corpus_bcubed_f1` `+13.4 pp` at `proto_burmish` (`0.4060
      -> 0.5401`) and `+12.5 pp` at `burmic` (`0.3913 -> 0.5162`)** (`3`
      `span_dispositions` committed live; `0` conditioned claims / `0`
      `phoneme_classes` authored live, confirming via 5-regime `$0` replay that
      `P4a` coverage + `P3` multi-candidate beam propagation + `cladistic_tie`
      drove the contrast leap while `P2-Slim` conditioned splits remain untapped
      headroom).
    - **`B09` Polynesian (`runs/experiments/b09-polynesian-gemini-benchmark`, [report](research/real_family_benchmark_b09_polynesian.md), [results](research/real_family_benchmark_b09_polynesian_results.json)):**
      Committed **`7/7` nodes** (`160` turns / `160` requests, `8` self-repaired
      validation errors, **`0` HTTP 429 retries** vs `10` in `B08`, `2` mild
      `R07` critic defects) at a record-low **`US$3.845238` (`$3.8452`) cached**
      (`-15.0%` vs `B06b`'s `$4.5230`, `-27.5%` vs `B07`'s `$5.3034`, `-50.8%` vs
      `B08`'s `4/7` `$7.8142` halt; **`89.79%` cache hit**, `2,391.02 s` wall).
      `P1` (`k=3`, `g<=1`, `get_alignments(candidate_mode="top1")` `<= 27,776 B`
      vs `295,913 B` in `B08`) clamped peak prompt tokens to **`257,479`** (vs
      `585,531` in `B08`, only `3` watermark triggers total) and resolved
      `central_eastern` in **`19` turns (`$0.4394`, `0` compactions, `6.03%`
      unaccounted columns)** vs `2x 36/36`-turn stalls in `B08`. At
      `proto_polynesian` (`N=46`), live `beam_exact` rose **`+10.87 pp` to
      `36/46` (`78.26%`, `mean_beam_ned = 0.0745` [`-46.5%` vs `B07`'s
      `0.1392`])**, with `30/46` (`65.22%`) top exact (`mean_top_ned = 0.1580`),
      `R06 F1 = 0.7691`, root unaccounted columns cut `37.40% -> 27.80%`, and
      `peripheral_single_witness` root misses collapsed **`11 -> 1`** (`66`
      `pspan-*` surfaced, `26` `span_dispositions` and `2`
      `residue_dispositions` committed via `base_hypothesis_id` merging on `6/7`
      nodes, fixing `671` `*ʔone` and `1203` `*loa`; `0` conditioned claims /
      `0` `phoneme_classes` authored live).
16. **Part 1 Audit Stabilization — Stage 1 hardening & Stage 2 methodological reforms (`fix/part1-audit-stabilization`, strictly offline, `$0` live spend — completed 2026-11-27):**
    Resolved all Part 1 codebase audit findings across two waves without modifying
    `runs/` or `data/`:
    - **Stage 1 hardening (zero-defect stabilization):** Repaired provider wire
      schema & retry/unknown-cost handling, UTF-8-safe torn-tail journaling &
      post-overlay `--resume` integrity, `LingPyAligner` / `units.py` /
      `RuleEngine` / parser edge cases (`variant_0` empty guard, `remap_analysis`
      boundary preservation, best-first `MAX_UNIT_TUPLES` truncation, override
      anchors/polarize), `tolerant_legacy_deserialization()` + structural
      boundary-token guards (blocking literal `+`/`-`/`null` proto-segments on new
      commits), overlay-aware `get_alignments`/`search_forms`/`local_witnesses`,
      `R07` critic length-bias false-positive elimination, and oracle topo-edge
      scoping + cycle telemetry.
    - **Stage 2 reforms (`0a3cc8a`, `e02239e`, `5208772`, `7eb6d67`, `596e0cf`, `9c54ac2`):**
      - *Beam math (`0a3cc8a`):* Normalized `beam.normalize_and_prune`
        `log_score = min(0.0, score - normalizer)` (`ln(p) <= 0.0`, eliminating
        `log_score > 0`); tracked pre-normalization `raw_log_mass` for
        `evidence_quality_m`; renormalized `survey_child_beam_top_k` capped
        distributions; added `SINGLETON_COMPONENT_CLADISTIC_MARGIN = ln(2)` cap;
        replaced `1e-6` witness penalty with conservative ~60/40
        `RESIDUE_WITNESS_SECONDARY_PENALTY = ln(0.60 / 0.40)`; added stem-first
        `STEM_FIRST_TIE_BREAK_EPSILON = 1e-4` at `d=2` and `Δg`-exempt
        `cladistic_tie` peripheral spans; verified Strict Elsewhere Condition.
      - *Alignment, boundaries, & rules (`e02239e`, `596e0cf`):* Stripped
        `+`/`-` before LingPy SCA and deterministically re-inserted them at their
        phonetic seam (synced into `tools/assembly_ceiling.py`, with opt-in
        `legacy_boundary_blocks=True` reserved strictly for persisted
        `contract_version == "legacy"` replay so all `364/364` historical scores
        and `11/11` legacy Burmish reports & beam segments/probabilities remain
        unchanged); made rule/correspondence environments boundary-transparent
        unless `+`/`-` is named; preserved `FormAnalysis` through
        `RuleBasedReconstructor` when pieces remain intact; added
        occurrence-indexed reduplication (`cog:<id>`, `cog:<id>#2`) and canonical
        `boundary:{left}:{right}` IDs; enforced strict epistemic separation of
        `whole:unknown` vs `cog:*`.
      - *Context association & natural classes (`5208772`):* Relaxed
        `DEFAULT_CONTEXT_ASSOCIATION_ALPHA` to `0.05`, ranked truncation by
        exact Fisher `p`-value, stepped across `+`/`-` boundary columns, and
        added model-controlled natural-class testing (`context_test_mode`,
        inline `context_classes` > active `phoneme_classes` > `19` built-in IPA
        natural classes) with zero `{"type": "null"}` Gemini wire nodes.
      - *Evaluation, tiered `R07` critic, & oracle (`7eb6d67`):* Added additive
        2-pass relabelling-invariant `R06` (`relabel_invariant_corpus_bcubed_f1`)
        and beam-best `R06` in `evaluation/forward.py`, additive
        `suprasegmental_stripped` (`suprasegmental-stripped-v1`) diagnostic in
        `evaluation/diagnostics.py` (leaving `task01-v1` untouched), tiered
        `R07` `audit_run_directory` checks (`invalid_proto_symbol_commitment` +
        `unanimous_outgroup_contradiction` hard defects and non-blocking
        `advisory_warnings`: `unaddressed_strong_context_split`,
        `commitment_sliced_peripheral_span`), and additive `--units-v2` /
        `--strict-internal` modes on `tools/oracle_ceiling.py`.
    - **Canonical post-Stage-2 SHA-256 digests:**
      - `stored-hypothesis` (and alias `stored-hypothesis-v2`):
        `instruction_sha256` =
        `8cb7fd072b66af8cb5be3966b296358c772c7ce64af9a0f077a49b8408086326`,
        `tool_schema_sha256` =
        `5803626df825a4e5c00882796ab31b0696b756d29f2b1b768a225ca7eaa5b0bf`
      - `full-payload`: `instruction_sha256` =
        `a97c77f3358fd0b2e3bb96589b5209a1f1f31807328c78380b94e3d4f79f4791`,
        `tool_schema_sha256` =
        `e173a9abca74813cb22cd95f20f9e9a02ec333177bfe5bf3272f5412af59ab90`
      - Unchanged contracts: `the evidence/assembly contract` (`b1f459e7…`) &
        `the node commit requirements` (`1ddfc0fc…`)
      - Baseline `configuration_sha256`: `r04` =
        `2f5ca89ab9826370db10d408c216440327da892dfba0a38e2cb32f7d31fb7920`,
        `b02` =
        `6fe3424da73641de80d95b1dc3e3e0b53dfdc316cc6062b3c27731b90bea3edd`,
        `b08` =
        `ebe28f8e602726a0653a654a5cc701766c84e6dd8250821c5618e511693e8de2`.
    - **`$0` offline banked counterfactual verification (`B07`–`B09`, read-only):**
      - **Zero positive log-scores:** `0` candidates with `log_score > 0.0`
        across all `5,361` replayed beam candidates (`max_log_score = 0.000000`).
      - **`B09` Burmish (`b09_cladistic_tie` replay):** `proto_burmish` (`N=54`)
        `0/54` top / `2/54` (`3.70%`) beam exact, `top_ned = 0.7025`,
        `beam_ned = 0.6131`, `R06` legacy F1 `0.4931` vs 2-pass
        `relabel_invariant_corpus_bcubed_f1 = 0.5246` (`+0.0315`),
        `suprasegmental_stripped` `7/54` (`12.96%`, `NED 0.5972`) top /
        `14/54` (`25.93%`, `NED 0.4591`) beam; `burmic` proxy (`N=37`) `1/37`
        top / `2/37` beam, `R06` legacy `0.4984` / relabel-invariant `0.5115`,
        `suprasegmental_stripped` `2/37` top / `3/37` beam. (`B07` Burmish:
        `0/54` top/beam, `top_ned 0.7164`, `R06` relabel-inv `0.5134`, supra
        `4/54` top / `13/54` beam; `B08` Burmish: `0/54` top / `1/54` beam,
        `top_ned 0.7243`, `R06` relabel-inv `0.4772`, supra `7/54` top / `14/54`
        beam.)
      - **`B09` Polynesian (`b09_cladistic_tie` replay):** `proto_polynesian`
        (`N=46`) `30/46` (`65.22%`) top / `34/46` (`73.91%`) beam exact,
        `top_ned = 0.1627`, `beam_ned = 0.1052`, `R06` legacy `0.7159` /
        relabel-invariant `0.7174` / beam relabel-invariant `0.8200`,
        `suprasegmental_stripped` `30/46` top (`0.1491`) / `34/46` beam
        (`0.0958`); concept `1394` (`*hui`) recovers to **Top-1 exact**
        (`p = 0.3528`, beating `*null u i` at `0.2247`), `1443` (`*saʔele`)
        stays beam-exact (rank #2 `0.3485` behind banked glottal-drop `*saele`),
        and `2105` (`*fa+fine`) remains `*fi+fine` under banked vowel claims.
        (`B07` Polynesian: `31/46` top / `35/46` beam, `R06` beam relabel-inv
        `0.8633`; `B08` Polynesian: `33/46` top / `37/46` beam, `beam_ned
        0.0512`, `R06` beam relabel-inv `0.8905`.)
      - **Tiered `R07` critic on banked `B09`:** `B09` Burmish surfaces `8` hard
        defects (`4` `invalid_proto_symbol_commitment` catching committed `*+` &
        `3` orphaned spans, `4` `unanimous_outgroup_contradiction`) + `4`
        non-blocking `advisory_warnings` (`3` `unaddressed_strong_context_split`,
        `1` `commitment_sliced_peripheral_span`); `B09` Polynesian surfaces `23`
        hard defects (`1` `uninspected_outgroup_citation`, `11`
        `invalid_proto_symbol_commitment` catching literal `*null`, committed
        `*+`, and orphaned spans, `11` `unanimous_outgroup_contradiction`, `0`
        `identity_confidence_length_bias`) + `8` non-blocking
        `advisory_warnings` (`6` `unaddressed_strong_context_split`, `2`
        `commitment_sliced_peripheral_span`).
    - **Full post-review test verification:** `1,417 passed, 0 failed, 0 skipped`
      across the full local + portable pytest suite
      (`--ignore=tests/workbench/test_failure_audit.py`), incorporating all
      post-Stage-2 review fixes (width-changing override outgroup/anchor
      preservation, empty `variant_0` rescue & `cladistic_tie` non-empty
      `base_outcomes` preservation, retry-backoff budget-check accounting,
      tiered `R07` critic conditioned-claim / `polarize` gap / `legacy_span_id`
      fixes, cooperative oracle edge resolution, `()`-vs-`()` forward-eval
      fix, and Burmish `oracle_assembly` ceiling sync `49/54` & `27/37`), with
      `364/364` historical Burmish scores and `11/11` legacy beams/reports
      verified unchanged.
