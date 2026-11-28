# Model Diagnostics & Harness Calibration (`R01`–`R04`)

This summary consolidates the post-review diagnostic sequence (`R01` through `R04c`,
October 2026), which repaired four foundational harness contract defects, built controlled
synthetic usability and judgment diagnostics, diagnosed local-model tool-loop failures,
and established where frontier and local models succeed or stall on multi-outgroup
comparative reasoning.

---

## 1. `R01`: Post-Review Contract Repairs (Offline)

Before running live capability diagnostics, `R01` reproduced and repaired four interface
and accounting defects offline, followed by an independent read-only review that caught
three additional edge cases in the request journal:

1. **Token-Conditioned Native JSON Round-Trip (`CorrespondenceCommitment`):**
   - *Cause:* `CorrespondenceCommitment.accept_gap_spellings` ran as a model-level
     `mode="before"` validator, causing Pydantic to validate nested `conditioning` JSON
     arrays in strict Python mode against `tuple`/`frozenset` fields. Token-conditioned
     claims (`{"right": {"tokens": ["i"]}}`) therefore failed at preview or commit across
     both native profiles.
   - *Repair:* Scoping the validator to `@field_validator("reflexes", mode="before")`
     preserved strict validation while making token-conditioned claims preview, commit,
     persist, and propagate cleanly. Verification also caught hash-seed-dependent JSON
     serialization order on `morphological_boundary_tokens` `frozenset`s (`["+","-"]` vs
     `["-","+"]`), which caused intermittent `hypothesis-stale` refusals; JSON-mode
     serializers now emit sorted boundary token sets canonically.
2. **Abrupt-Loss Accounting (`request-journal-v1` / `abrupt-loss-v1`):**
   - *Cause:* An abrupt crash (`SIGKILL` / `BaseException`) left an empty checkpoint whose
     resume re-spent the full turn cap while reporting `history_complete=true`.
   - *Repair:* Checkpointed runs now append and `os.fsync` every counted turn, provider
     attempt (`request_start`/`request_end`), and tool call to
     `<checkpoint>.requests.jsonl` *before* dispatching, plus `usage_recorded` markers
     after each saved run summary. On resume, known turn and tool-call counts are restored
     against caps (`effort_counts_known=true`), while unpriced/in-flight cost and active
     elapsed time stay conservatively unknown (`history_complete=false`) and refuse
     `--max-total-cost-usd` / `--max-run-seconds`. Legacy checkpoints without a summary
     are no longer certified complete.
   - *Independent review fixes:* Graceful post-commit failures are excluded from abrupt
     loss via the `usage_recorded` marker; torn final journal lines are truncated before
     appending; unwritable journals raise `RequestJournalError` instead of silent node
     fallbacks; mid-request `KeyboardInterrupt` counts in `responses_without_cost`; and
     fresh runs refuse stale journals.
3. **Same-Set Overlapping Conditioned Choice Ambiguity:**
   - *Cause:* `resolve_columns` previously tracked competitors only across distinct
     `set_id`s (`item.set_id != best.set_id`), silently discarding overlapping conditioned
     choices on the same local set.
   - *Repair:* `ColumnResolution` and `ReconstructionDiagnostics` gained additive
     `competing_choices` (keyed by `(set_id, conditioning, proto_segment)`) and
     `decided_by_equal_confidence` (set only when an equal-confidence rival proposes a
     different segment), while preserving the resolution order `(-confidence,
     proto_segment, set_id)` and the historical `columns_decided_by_tie_break` count.
4. **Analysis-Preserving `best_lexicon` Export:**
   - *Repair:* `agent/service.py::_best_lexicon` now copies
     `distribution.candidates[0].analysis` verbatim instead of emitting `analysis=None`
     when projecting top beam candidates.

All four repairs preserved model-visible instruction, node-commit, and evidence-contract
digests as well as bit-for-bit replay parity on banked runs (`364/364` scores, `11/11`
beams/reports).

---

## 2. `R02`: Diagnostic Design & Experimental Instrumentation

`R02` isolated **protocol execution** from **evidence-sensitive linguistic judgment** on
two disjoint synthetic panels (`benchmarks/diagnostic/r02-stage-a-v1.json` and
`r02-stage-b-v1.json`) with zero shared concepts, unit IDs, or decision types, verified
to leak no operator-only targets into provider requests:

| Dimension | Stage A (`r02-stage-a-v1`) | Stage B (`r02-stage-b-v1`) |
| --- | --- | --- |
| **Role & Scorer** | Supplied-hypothesis protocol usability (`r02-usability-v1`, gate for Stage B) | Evidence-sensitive retention in the correct unit (`r02-decisions-v1` + `task02-v1`) |
| **Tree / Scored Node** | `(a,b)r;` / `r` (6 concepts, shared suffix unit `u07`) | `((a,b)x,c)r;` / `x` (16 etyma; root `r` descriptive only) |
| **Task Structure** | Execute a supplied token-conditioned `[p, f] -> *p / _i` shared claim, `[+, +]` null, local `cog:u07` nulls (not pooled `[m, m]`), witness `b` residue, one confidence revision (`0.8 -> 0.9`), and handle commit | Decide 18 primary retain/absent opportunities (10 retain, 8 absent), 2 unresolved ties (`U1`/`U2`, no `c` form), and 6 matched counterevidence pairs identical in every daughter-visible feature and differing only in outgroup `c` (`g` corresponding to `k`) |
| **Frozen Baselines** | Reference execution of supplied claims | Identity/union/daughter/no-outgroup cues score `8–12/18` (`0–3/6` pairs); the deployable outgroup-witness rule is the panel ceiling (`18/18`, `6/6` pairs) |

Because the default local survey already labels whether outgroup `c` witnesses each
one-sided column, Stage B is a **necessary-condition test** of moving from pooled
recurrence to per-etymon, per-unit decisions under a stated parsimony criterion, not a
test of autonomous discovery.

`R02` also introduced three permanent instrumentation upgrades:
- **Explicit Versioned Pricing (`--price-table`):** `price-table-v1` JSON pins model
  rates, tier, and validity window (refusing to start past expiry) to enforce upper-bound
  spend caps independently of LiteLLM's internal cost map, while retaining
  `provider_reported_cost_usd` alongside.
- **Explicit Gemini 3+ Thinking Transport (`gemini-thinking-level-v1`):** LiteLLM 1.81.16
  either refused `reasoning_effort` for unmapped `gemini-3.8-flash` or silently promoted
  `medium` to `high`. The CLI now sends
  `thinkingConfig: {"thinkingLevel": <effort>, "includeThoughts": true}` directly on
  Gemini 3+ routes.
- **Whole-Batch Ledger & Serial Launcher (`tools/experiment_batch.py`, `benchmarks/ledger.py`):**
  Launches trials serially in clean run directories, reconciles `run_summary.json` with
  `checkpoint.requests.jsonl` (keeping unknown costs null rather than `$0`), enforces
  Stage A→B gating and whole-batch cost/time ceilings with one-response headroom, and
  writes append-only `batch_events.jsonl` plus atomic `batch_ledger.json`.

---

## 3. `R03`–`R03f`: Model Capability Findings & Local-Model Diagnostics

Pre-launch review of the frozen `R03` manifests caught one critical wire blocker: LiteLLM
1.81.16's Gemini schema conversion dropped all 12 properties of `test_proto_assembly`
whenever a top-level `anyOf` was published. Removing the published `anyOf` (while keeping
server-side validation and adding a wire regression test across every tool) restored full
schema parity across both hosted and local arms.

Across `R03` and five follow-ups (`R03b`–`R03f`, each frozen under separate identities in
`runs/experiments/r03*-*`), three models were tested under a `16,384`-token output cap:

| Arm / Run | Model & Settings | Stage A (`r02-usability-v1`) | Stage B Node `x` (`r02-decisions-v1`) | Key Mechanism / Resource Notes |
| --- | --- | --- | --- | --- |
| `R03` Cloud | `gemini/gemini-3.8-flash` (`medium`, temp `1.0`, `16k` cap) | **`success`** (5 turns, 1 omitted-null error fixed) | **`18/18` (`6/6` pairs)**, all explicit claims, `U1`/`U2` tied at `0.5` | `$2.4754` upper-bound table (`~$0.81` cached-adjusted), `0` retries; unscored root `r` consumed ~58% of Stage B spend before hitting the `$2.25` trial cap |
| `R03` / `R03b` / `R03d` Local | `gemma-4-26b-a4b` (MLX 6-bit, temp `0.1` -> vendor sampler -> `unit_orders` fix; reasoning dropped) | **`no_commit`** (`ProtocolStallError`, `7/9`–`7/11` rejected) | *Not run* (gated on Stage A) | Invented fields/IDs, stale overlay IDs; reasoning collapsed to `1` token/turn (`"\n"`) from turn 3 onward across all three runs |
| `R03e` Local | `gemma-4-26b-a4b` + **`--reasoning-history keep`** (`16k` budget / `200`-tok heads) | **`success`** (6 calls, 1 rejected, sustained thinking) | **`no_commit`** (`ProtocolStallError`, 3×`16,384` thinking-only replies) | Resending `reasoning_content` inside the tool loop rescued Stage A completely; Stage B failed to converge within `16k` output tokens (`39k` prompt) |
| `R03c` Local | `qwen3.6-35b-a3b` (MLX 4-bit, precise coding sampler temp `0.6`) | **`success`** (4 turns, `0` rejected) | **`10/18` (`0/6` pairs)** — baseline-level uniform `retain` | Clean protocol execution; read positive outgroup witnesses correctly but treated outgroup absence as "no evidence / tie", retaining every column at `0.5` |
| `R03f` Local | `qwen3.6-35b-a3b` + Option 1a tool-result slimming | **`success`** (identical to `R03c`) | **`no_commit`** (`ProtocolStallError`, 3×`16,384` thinking-only replies) | No slimmed content reached the prompt (`detail="full"` used); confirmed `16k` thinking-convergence failure across both local models |

### Diagnosing Gemma's 1-Token Thinking Collapse & `--reasoning-history auto`
Offline rendering of LM Studio logs and Gemma 4's `chat_template.jinja` (`R03` §17a)
explained why Gemma's reasoning dropped to `1` token (`"\n"`) on turns 3–8 across `R03`,
`R03b`, and `R03d`, then rebounded to `2k–6.5k` tokens immediately after a harness
correction:
- The harness previously discarded `reasoning_content` on OpenAI-compatible routes.
- Gemma's template renders an entire tool loop inside a single `<|turn>model` without
  reopening a thinking cue after tool responses. Seeing its own prior bare calls behind
  empty thought channels, Gemma imitated thoughtless output until a new user turn (the
  harness correction) opened a fresh model turn. Qwen's template opens
  `<|im_start|>assistant\n<think>\n` on every step and was unaffected.
- Adding **`--reasoning-history keep`** (resending intra-loop `reasoning_content` within
  a `16k`-token budget plus `200`-token heads) sustained Gemma's reasoning on every step
  and produced its first Stage A `success` (`R03e`).
- **`--reasoning-history auto`** then became the harness default: it renders a synthetic
  one-step tool loop against the model's chat template (checked via a live two-request
  server probe), resolving `keep` for Gemma 4 and `drop` for Qwen3.6/3.8 and Gemini while
  hashing only `keep` into configuration digests.

### Creation-Time Tool-Result Slimming (Option 1a) & `unit_orders` Guard
To shrink prompts without invalidating KV-cache prefixes, `R03f` implemented creation-time
slimming (`7e6d637`) with zero tool-schema digest change: omitting `target_absent` forms
from `RuleApplicationReport.exceptions`, dropping `pairwise_correspondences` from
`get_alignments(detail="summary")`, and stripping redundant form/membership provenance
from `search_forms` and `test_rule_cascade.final_forms`. Offline replay over `327`
recorded sessions saved **`14.4 MB`** of tool output, kept every recorded Qwen Polynesian
session under `100k` tokens (`p90` `110k -> 93k`, `6 -> 0` over `100k`), reduced Gemma
peaks (`54k -> 46k` Polynesian, `90k -> 64k` Burmish), and cut Gemini cumulative input by
`25–27%`. Separately, a `R03b` defect—where `unit_orders` naming a nonexistent concept
acted as a silent no-op that renamed every set ID—was fixed to return `alignment-failed`.

---

## 4. `R04`–`R04c`: Multi-Outgroup Stage C Judgment Study

Because `R03`'s Gemini arm used the existing interface cleanly (one omitted-null slip per
stage) and local blockers stemmed from dropped reasoning and the `16k` output cap rather
than interface design, `R04` deferred interface redesign and built **Stage C
(`benchmarks/diagnostic/r04-stage-c-v1.json`, scorer `r04-judgment-v1`)**: a panel where
`R02`'s shallow outgroup-witness rule fails.

### Panel Design, Baselines, & Pre-Launch Harness Fixes
Stage C uses tree `((a,b)x,c,d,f)r;` with **19 concepts, 19 decided retain/absent
opportunities, 5 matched pairs, and 4 genuine ties** (`T1`–`T4`), combining three
outgroups with phonetically shifted final velar reflexes (`c` `g`, `d` `k`, `f` `kʰ` —
none named in the criterion block), missing outgroup forms (`no_observation`), and
other-unit or suffix look-alikes (`wrong_scope`). Every shallow rule fails a distinct
component:
- `R02` outgroup-witness rule: **`13/19`** (`0/6` on its own error set, `1/5` pairs,
  `0/4` ties marked);
- Unanimity (best shallow rule): **`15/19`** (`3/5` pairs, `0/4` ties);
- Majority-of-three (`no form = lacking`) & spelling-majority (units ignored): **`14/19`**
  each (`3/5` pairs, `0/4` ties);
- Union (`10/19`), identity (`9/19`), intersection (`9/19`): `0/5` pairs.

Two targeted runtime fixes landed before launch:
1. **`--stop-after-node NODE`:** Halts traversal cleanly after scoring `x`
   (`failure_kind: planned_stop`, exit code `0`), eliminating the unscored root session
   that consumed ~58% of `R03` Stage B spend.
2. **Gemini Empty-Turn Truncation Recovery:** Rehearsal exposed that when Gemini hits
   `max_tokens` mid-thinking (`finishReason: MAX_TOKENS`, no text, no tool call),
   `LLMMessage` validation crashed the node with unknown cost. The adapter now converts
   such replies into empty turns, pricing them and running standard forced-tool recovery.

### Live Three-Tier Comparison (`32,768` Output Cap)
Frozen under `runs/experiments/r04-stage-c-20261029-v2/`,
`runs/experiments/r04b-local-qwen38-27b-20261030/`, and
`runs/experiments/r04c-local-qwen36-35b-20261030/`, three model tiers ran the identical
Stage C panel with `max_tokens: 32,768` and `--stop-after-node x`:

| Tier & Run | Model | Active Params | Decided / 19 | Pairs / 5 | `R02`-Rule Errors / 6 | Ties (`≤ 0.5`) / 4 | False Confident Claims | Outgroup Forms Seen | Requests (Rej.) | Peak Output | Spend / Wall |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Tier 1 Cloud (`R04`) | `gemini/gemini-3.8-flash` (`medium`) | Frontier | **`19/19`** | **`5/5`** | **`6/6`** | **`4/4`** (`0.5`) | **`0`** | **`19/19`** | `10` (`1`) | `16,718` | `$0.7603` table (`~$0.3424` cached) / `283.9 s` |
| Tier 2 Local Dense (`R04b`) | `qwen3.8-27b-splash` (4-bit, `128k`) | `27B` dense | **`19/19`** | **`5/5`** | **`6/6`** | **`4/4`** (`0.5`) | **`0`** | **`19/19`** | `9` (**`0`**) | `23,668` | `$0.00` / `1,577.5 s` |
| Tier 3 Local MoE (`R04c`) | `qwen3.6-35b-a3b-splash` (4-bit, `128k`) | `3B` (of `35B`) | **`0/19`** *(preview: `4/19`)* | `0/5` | `0/6` | `0/4` | — | `0` forms *(1/19 vacuous)* | `8` (`1` + 3×`32k`) | **`32,768` (×3)** | `$0.00` / `666.0 s` |

**Headline Findings:**
- **Dense Local `27B` Matches Flash on Focused Multi-Outgroup Judgment:** Both
  `gemini-3.8-flash` and local `qwen3.8-27b-splash` scored **`19/19` (`100%` explicit
  claims), `5/5` matched pairs, `6/6` on `R02`'s errors, `4/4` ties at `0.5`, and `0`
  false confident claims** (`criterion-sensitive on this panel` / `warranted
  uncertainty`). Without a reflex cheat-sheet, both inferred `c`'s `g`, `d`'s `k`, and
  `f`'s `kʰ` as regular velar reflexes, rejected wrong-unit/suffix look-alikes, and
  treated missing forms as no observation (`qwen3.8-27b` graded confidence cleanly: `0.85`
  for 3/3, `0.70` for 1/1, `0.65` for 2/3, `0.50` for ties).
- **Why the `32,768` Output Cap Mattered:** Both winning runs exceeded `R03`'s `16,384`
  cap—Gemini peaked at `16,718` tokens on its 57-choice preview, and `qwen3.8-27b` peaked
  at `16,748` and `23,668` tokens across two reasoning turns—converging cleanly inside
  `32,768` tokens with zero truncations.
- **Active-Parameter Capacity Floor (`3B`-Active MoE):** At the same `32,768` cap,
  `qwen3.6-35b-a3b-splash` stalled (`no commit`, `ProtocolStallError`) with three
  `32,768`-token thinking-only responses and never called `search_forms`,
  `get_alignments`, or `polarize`. Its sole preview committed only `13` of `57` local
  `csu-*` sets (one per reflex pair, dropping `44`), assembling only `10/19` concepts
  (`4/19` if committed)—cleanly separating output-cap convergence from active-parameter
  capacity limits.

---

## 5. Key Takeaways Carried Forward

- **Production Harness Contracts Established:** Token-conditioned native JSON, canonical
  boundary serialization, `request-journal-v1` abrupt-loss accounting, `--price-table`,
  `--stop-after-node`, Gemini `thinkingConfig` + empty-turn truncation recovery, and
  `--reasoning-history auto` are permanently integrated (see
  [evidence_contract.md](evidence_contract.md),
  [evaluation_contract.md](evaluation_contract.md),
  [provider_recovery.md](provider_recovery.md), and
  [../running_inference.md](../running_inference.md)).
- **Model Tier & Output-Cap Sizing:** Focused multi-outgroup reasoning requires frontier
  cloud or dense local `27B+` capacity *plus* generous output headroom (`>= 32k`, raised
  to `48k` on real phylogenies); `3B`-active MoE models fail even at `32k`.
- **Self-Reported Confidence Is Ordinal, Not Calibrated:** Across `R03`–`R04`, scalar
  `confidence` acted as a coarse determined-vs-tie flag (`0.9`/`1.0` vs `0.5`) rather than
  calibrated probability, motivating downstream beam-scoring reforms.
- **Transition to Real-Family Benchmarks:** Because `R04` showed `gemini-3.8-flash` hits
  the synthetic stated-criterion ceiling without interface redesign, subsequent empirical
  work moved directly to full-tree Burmish and Polynesian phylogenies
  ([real_family_benchmarks.md](real_family_benchmarks.md)).
