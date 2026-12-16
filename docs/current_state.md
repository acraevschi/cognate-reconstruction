# Current State

**Status (2026-12-04 — Post-Part-1 Stabilization & `B10b` Live Validation):**
All foundation and scaling work packages (`Task01`–`Task06`, `R01`–`R07`, `B01`–`B10b`, Wave 1
`P4a`/`P0`/`P1`, Wave 2 `P3`/`P2-Slim`/phoneme classes, and Part 1 Audit Stabilization Stage 1
hardening + Stage 2 methodological reforms) are complete and validated live on Burmish and
Polynesian (`B10b`: `10/10` internal nodes committed without fallback).

- **Test verification:** `1,421 passed / 0 failed / 0 skipped` across the full local + portable
  pytest suite (`--ignore=tests/workbench/test_failure_audit.py`).
- **Historical regression invariance:** `364/364` historical Burmish score records and `11/11`
  legacy Burmish beams and reports reproduce unchanged.
- **Normalized beam invariant:** `0` candidates with `log_score > 0.0` across all `1,803` live
  `B10b` candidates (`779` Burmish + `1,024` Polynesian) and `5,361` replayed `B07`–`B09`
  candidates (`max_log_score <= 0.000000`).

---

## 1. Authority & Reading Guide

This file summarizes currently implemented behavior, active contracts, canonical digests, latest
empirical results, and standing design decisions. CLI and schema behavior is ultimately verified
in code. Where a local `docs/session_handoff.md` exists, consult it for active in-session
operational status. [Proto-Inventory Design](proto_inventory_design.md) is a **frozen historical
archive**: its original approvals, stop conditions, and "not implemented" notes are dated
claims, not active instructions. The September 2026 research plan supersedes legacy prompt
numbering (`01`–`14`), rule-cascade deletion, mandatory 5-seed sweeps, monotonic test-count
rules, and universal non-overlapping-spread verdicts.

| Document | Scope |
| --- | --- |
| [README.md](../README.md) | Project overview, installation, and quickstart |
| [CHANGELOG.md](../CHANGELOG.md) | Release and milestone changelog |
| [running_inference.md](running_inference.md) | CLI usage, provider presets, checkpointing, and resume workflow |
| [benchmarks.md](benchmarks.md) | Benchmark families (Polynesian, Burmish, Romance, synthetic) and targets |
| [analysis_tools.md](analysis_tools.md) | Offline probes, inspection utilities, and oracle ceiling scripts |
| [experiment_policy.md](experiment_policy.md) | Testing discipline, spend ceilings, and serial paid-run rules |
| [research_plan.md](research_plan.md) | Active work packages, gates, and research dependencies |
| [report_reject_or_score.md](report_reject_or_score.md) | Criteria for rejecting vs. scoring malformed or partial runs |
| [proto_inventory_design.md](proto_inventory_design.md) | **Frozen archive** — original proto-inventory design notebook |
| [research/README.md](research/README.md) | Index of tracked research contracts and consolidated reports |
| [research/evaluation_contract.md](research/evaluation_contract.md) | `task02-v1` scoring contract, proxy annotations, and sweep views |
| [research/evidence_contract.md](research/evidence_contract.md) | `units-v2` morpheme/alignment contract and `independent-etyma-v1` counts |
| [research/protocol_revision.md](research/protocol_revision.md) | Protocol design, `stored-hypothesis` handles, and schema evolution |
| [research/provider_recovery.md](research/provider_recovery.md) | `operational-retry-v1` error taxonomy, journaling, and safe resume |
| [research/model_diagnostics_r01_r04.md](research/model_diagnostics_r01_r04.md) | Consolidated `R01`–`R04` contract repairs and Stage A/B/C diagnostics |
| [research/propagation_robustness_study.md](research/propagation_robustness_study.md) | `R05` two-level propagation, tie retention, and provenance study |
| [research/forward_prediction_feasibility.md](research/forward_prediction_feasibility.md) | `R06` masked-daughter forward prediction and corpus B-Cubed |
| [research/hypothesis_criticism_feasibility.md](research/hypothesis_criticism_feasibility.md) | `R07` source-linked deterministic and LLM hypothesis critic study |
| [research/real_family_benchmarks.md](research/real_family_benchmarks.md) | Consolidated `B01`–`B10b` live Burmish/Polynesian benchmarks & replays |
| [history/shared_innovation_note.md](history/shared_innovation_note.md) | Deferred design note on cross-node shared-innovation evidence |
| [history/migration_from_llm_cognate_reflexes.md](history/migration_from_llm_cognate_reflexes.md) | Historical migration record from `llm_cognate_reflexes` |

---

## 2. System Architecture & Implemented Capabilities

### Traversal, Dual Commit Paths, & Packaged Prompts

- **Bottom-up internal-node traversal:** Each internal node runs an isolated model session from
  its direct child lexicons or beams (supporting supplied Newick trees, native polytomies,
  historical targets vs. anchors, and partial cognacy; no mid-node resume or training backend).
  Typed tools expose alignments, correspondence patterns, sibling/outgroup witnesses, prior
  hypotheses, morpheme segmentation/realignment overlays, and deterministic hypothesis previews.
- **Canonical `stored-hypothesis` protocol:** Default commit path (`stored-hypothesis-v2`
  accepted everywhere as a backwards-compatible alias). Uses compact local choices,
  `shared_claims` with `P4a` auto-expansion (`member_set_ids=None`) and `exclude_set_ids`
  carving, immutable preview handles, and `base_hypothesis_id` incremental delta patching
  (`drop_set_ids`, `drop_pattern_ids`, key-based `residue_dispositions` / `span_dispositions`).
- **Legacy `full-payload` & rule cascades:** Full inventory payloads and child-to-parent rule
  cascades (`RuleBasedReconstructor`) remain supported; `RuleBasedReconstructor` now preserves
  `FormAnalysis` provenance whenever morpheme pieces remain intact.
- **Packaged markdown prompts:** System and critic instructions are packaged as package data in
  `cognate_reconstruction/agent/prompts/system_prompt.md`,
  `cognate_reconstruction/agent/prompts/stored_hypothesis.md`, and
  `cognate_reconstruction/evaluation/prompts/critic_system.md`.

### Evidence, Alignment, & Morpheme Units (`units-v2`)

- **Count semantics (`independent-etyma-v1`):** Separates supplied etyma, unresolved
  concept/unit opportunities, concepts, positioned source combinations, and alternative
  occurrences; no tuple silently assigns cognacy.
- **Co-occurrence components (`P0`):** `concept_unit_components` partitions multi-etymon concepts
  into clade-weighted competing components (`_assemble_component`), eliminating cross-etymon
  concatenation chimeras while preserving neutral `split_cognate_concepts` diagnostics.
- **Boundary-free LingPy SCA alignment (Stage 2):** Morpheme boundaries `+`/`-` are stripped
  before LingPy SCA alignment and deterministically re-inserted at their phonetic seam (synced
  into `tools/assembly_ceiling.py`). `legacy_boundary_blocks=True` is reserved strictly for
  persisted `contract_version == "legacy"` replay.
- **Boundaries, reduplication, & epistemic hygiene:** Rule and correspondence environments are
  boundary-transparent unless `+`/`-` is explicitly named. Reduplicated pieces use
  occurrence-indexed IDs (`cog:<id>`, `cog:<id>#2`) and canonical `boundary:{left}:{right}` IDs.
  Strict epistemic separation keeps `whole:unknown` distinct from `cog:*`.
  `tolerant_legacy_deserialization()` preserves legacy artifact reads while new commits reject
  literal `+`/`-`/`null` proto-segments.

### Beam Math, Peripheral Spans (`P3`), & Conditioned Laws (`P2-Slim`)

- **Survey cap & deviation pruning (`P1`):** `--survey-child-beam-top-k 3` caps reconstructed
  internal child-beam candidates (renormalizing capped distributions while leaving observed leaf
  synonyms uncapped). `--max-group-deviations auto` sets `g <= 1` when expansion flags are
  active, pruning `g >= 2` multi-flip chimeras while preserving exact `Δg = 0` ties.
- **Peripheral single-witness spans (`P3`):** `--peripheral-residue-policy cladistic_tie` treats
  outer `+`-bounded single-witness spans (`pspan-*`) atomically (`1/d` retention vs. `(d-1)/d`
  deletion across `d` stem-attested children, `Δg`-exempt, lock-step boundary toggles) with
  stem-first tie breaking at `d = 2`.
- **Conditioned laws & natural classes (`P2-Slim`):** Compiles rule and correspondence
  conditioning into canonical `ContextExpression.slots` (`{a, b}` disjunctions, `!` negation
  removal, bounded $O(W^2)$ monotone crisp fixed-point `resolve_columns`, Strict Elsewhere
  Condition). `--phoneme-class-mode off|model|file` supports deterministic `$CLASS_ID`
  desugaring; `context_association_pairs` ranks splits by exact Fisher `p`-value across inline
  `context_classes` > active `phoneme_classes` > `19` built-in IPA natural classes (stepping
  across `+`/`-` boundaries, zero Gemini `{"type": "null"}` wire nodes).
- **Stage 2 normalized log-scores & guardrails:** `beam.normalize_and_prune` enforces
  `log_score = min(0.0, score - normalizer)` (`ln(p) <= 0.0`), tracking pre-normalization
  `raw_log_mass` for `evidence_quality_m`. Key constants and commit guards:
  - `SINGLETON_COMPONENT_CLADISTIC_MARGIN = ln(2)` (caps singleton-component dominance).
  - `RESIDUE_WITNESS_SECONDARY_PENALTY = ln(0.60 / 0.40)` (conservative ~60/40 witness prior).
  - `STEM_FIRST_TIE_BREAK_EPSILON = 1e-4` (stem-first tie break at `d = 2`).
  - `DEFAULT_CONTEXT_ASSOCIATION_ALPHA = 0.05` (exact Fisher `p`-value threshold).
  - `excessive-unaccounted-residue-drop`: marks `residue_policy="drop"` previews
    `commit_ready = False` when `> 5%` columns are unaccounted or an attested concept is erased.

### Runtime Reliability, Compaction, & Evaluation/Auditing

- **Provider recovery & resume:** `operational-retry-v1` disables SDK retries, classifies
  auth/quota/transport/exhaustion errors, and halts traversal rather than walking identity
  fallbacks. `request-journal-v1` provides UTF-8-safe torn-tail journaling for abrupt-loss
  accounting; `--checkpoint` / `--resume` resumes completed nodes with post-overlay integrity.
  Two operational overrides preserve `configuration_sha256` and emit `resume_settings_changed`:
  `--unknown-cost-reserve-usd` (explicit worst-case per-request reserve for bounded cost-capped
  resume after unknown-state timeouts) and resume-only `--resume-max-turns` /
  `--resume-max-tool-calls` (`0` = unlimited per-node cap, relying on cost/time/stall caps).
- **Context & cost control:** `--reasoning-history auto` resolves `keep`/`drop` from the model's
  chat template (Gemma 4 → `keep`, Qwen/Gemini → `drop`). Above `--compaction-watermark-tokens`,
  watermark hysteresis + Tier-3 single-call read-only compaction and creation-time slimming
  (`test_rule_cascade(detail="summary")`, `get_alignments(candidate_mode="top1")`,
  `test_proto_assembly` summary view) bound prompt growth while preserving prefix caches.
  `--price-table` (`price-table-v1`) discounts certified `cached_input_tokens` alongside uncached
  upper bounds.
- **Evaluation & offline auditing:** Primary scoring uses `task02-v1` (nearest gold alternative,
  proxy separation, conditional vs. end-to-end sweep views), complemented by `task01-v1`
  (superscript-digit stripping), `suprasegmental-stripped-v1`, and `task04-units-v1`.
  `r06-forward-v1` (`r06-etymon-split-v1`) scores masked-daughter forward cascades plus
  corpus-wide and 2-pass `relabel_invariant_corpus_bcubed_f1` (top-1 and beam-best).
  `r07-critic-v1` (`audit-run`, `DEFAULT_CRITIC_MODE = "deterministic_full"`) reports hard trace,
  provenance, symbol, and outgroup defects plus non-blocking `advisory_warnings`
  (`unaddressed_strong_context_split`, `commitment_sliced_peripheral_span`).
  `tools/oracle_ceiling.py` supports `context_free`, `contextual`, `assembly`, and additive
  `--units-v2` / `--strict-internal` modes.
- **Native SynthPhylo v1 bundle ingestion:** `cognate_reconstruction.ingestion.synthphylo`
  (`load_synthphylo_bundle`, `verify_workbench_payload_parity`, CLI `prepare-synthphylo`, and
  directory input in `infer --input <bundle_dir>`) ingests on-disk SynthPhylo CLDF + v1 sidecars
  (`generation_manifest.json` with SHA-256 verification, `tree_dataset_scoped.nwk`/`tree.nwk`/
  `cldf/trees.csv`, `phoneme_classes.json`, `identifiability_oracle.json`, and
  `truth/proto_lexicons.json` with `GoldEvidenceKind.SYNTHETIC` and `TargetValidity` splits)
  without any runtime import of `conlang_cognate_generation`.

---

## 3. Active CLI Flags, Schema Versions, & Canonical Digests

### Active `infer` CLI Flags & Defaults

| Flag | Default | Purpose / Digest Behavior |
| --- | --- | --- |
| `--inventory-protocol` | `stored-hypothesis` | `stored-hypothesis` (`stored-hypothesis-v2` alias) or `full-payload` |
| `--beam-width` / `--max-turns` / `--max-tool-calls` | `5` / `24` / `64` | Beam cap and per-node turn/tool caps (`36` turns used in real families) |
| `--resume-max-turns` / `--resume-max-tool-calls` | `None` | Resume-only per-node overrides (`0` = unlimited; keeps `configuration_sha256`) |
| `--reasoning-effort` / `--reasoning-history` | `None` / `auto` | Thinking level; `auto` reads chat template (`keep` joins digest) |
| `--survey-child-beam-top-k` / `--max-group-deviations` | `3` / `auto` | Survey child beam cap (`k=3`); `auto` → `1` under beam expansion |
| `--tied-confidence-threshold` | `None` | Optional `[0.0, 1.0)` tie-retention threshold (joins digest if set) |
| `--normalize-column-outcomes` | `False` | Opt-in column mass normalization (eliminates length bias; digest-joined) |
| `--soft-unequal-alternatives` | `False` | Opt-in soft expansion for `confidence < 1.0` columns (digest-joined) |
| `--expand-single-unit-residue-ties` | `False` | Opt-in multi-reflex residue expansion on single-unit concepts |
| `--peripheral-residue-policy` | `witness_default` | `witness_default` or `cladistic_tie` (atomic outer single-witness spans) |
| `--phoneme-class-mode` / `--phoneme-classes-file` | `off` / `None` | `off`, `model`, or `file` (`$CLASS_ID` conditioning; hashed into digest) |
| `--report-extension` | `None` | Repeatable opt-in extensions: `assembly_provenance`, `context_association` |
| `--compaction-watermark-tokens` | `None` | Prompt-token compaction threshold (`>= 8192`; `256k` Gemini, `80k–96k` Qwen) |
| `--stop-after-node` / `--checkpoint` / `--resume` | `None` / `None` / `False` | Single-node stage gate and atomic completed-node resume |
| `--price-table` / `--max-total-cost-usd` / `--max-run-seconds` | `None` | Explicit `price-table-v1` cached/uncached pricing & cumulative seed caps |
| `--unknown-cost-reserve-usd` | `None` | Opt-in positive worst-case USD reserve per unknown-cost request (keeps digest) |
| `--max-failed-nodes` / `--fail-fast` | `3` / `False` | Fallback limit (`0` = `--fail-fast`); provider errors always stop |

### Active Schema & Contract Versions

| Component | Active Version | Compatibility Notes |
| --- | --- | --- |
| Trajectories / Checkpoints | `5.0` / `3.0` (`operational-retry-v1`) | Trajectories `2.0`–`4.0` readable; checkpoints `1.0`/`2.0` refused for resume |
| Evidence / Count Semantics | `units-v2` / `independent-etyma-v1` | `units-v1` execution refused; legacy replay preserved under `contract_version == "legacy"` |
| Runtime Journals / Pricing | `request-journal-v1` / `price-table-v1` | UTF-8-safe torn-tail journaling; date-bounded cached-aware pricing |
| Evaluation & Auditing | `task02-v1`, `task01-v1`, `suprasegmental-stripped-v1`, `task04-units-v1`, `r06-forward-v1`, `r07-critic-v1` | Additive diagnostic views leave `task02-v1` primary scores unchanged |

### Canonical Post-Part-1 SHA-256 Digests

| Digest Key | Canonical SHA-256 |
| --- | --- |
| `stored-hypothesis` (`stored-hypothesis-v2`) `instruction_sha256` | `8cb7fd072b66af8cb5be3966b296358c772c7ce64af9a0f077a49b8408086326` |
| `stored-hypothesis` (`stored-hypothesis-v2`) `tool_schema_sha256` | `5803626df825a4e5c00882796ab31b0696b756d29f2b1b768a225ca7eaa5b0bf` |
| `full-payload` `instruction_sha256` | `a97c77f3358fd0b2e3bb96589b5209a1f1f31807328c78380b94e3d4f79f4791` |
| `full-payload` `tool_schema_sha256` | `e173a9abca74813cb22cd95f20f9e9a02ec333177bfe5bf3272f5412af59ab90` |
| `the evidence/assembly contract` *(unchanged)* | `b1f459e783712306fab58d8a350a304ad52ba5b8db660d2444afc33a77e19ec7` |
| `the node commit requirements` *(unchanged)* | `1ddfc0fcf882c4d425b1bb09aeb0cd74f05c5e18d52e4d5c8e51282cd03c1e4c` |
| Baseline `r04` `configuration_sha256` | `2f5ca89ab9826370db10d408c216440327da892dfba0a38e2cb32f7d31fb7920` |
| Baseline `b02` `configuration_sha256` | `6fe3424da73641de80d95b1dc3e3e0b53dfdc316cc6062b3c27731b90bea3edd` |
| Baseline `b08` `configuration_sha256` | `ebe28f8e602726a0653a654a5cc701766c84e6dd8250821c5618e511693e8de2` |

---

## 4. Latest Empirical Results

Full chronological benchmark and diagnostic results live in
[real_family_benchmarks.md](research/real_family_benchmarks.md) (`B01`–`B10b`) and
[model_diagnostics_r01_r04.md](research/model_diagnostics_r01_r04.md) (`R01`–`R04`).

### `B10b` Live Post-Part-1 Benchmarks vs. `B09` (`gemini/gemini-3.8-flash`)

Both serial staged `B10b` runs committed `10/10` internal nodes without fallback (`0/1,803`
positive `log_score`s, `0` `invalid_proto_symbol_commitment` hard defects, `0` conditioned claims
and `0` phoneme classes authored live; `10/10` nodes bit-for-bit parity on `$0` replay).

| Run & Target | Nodes · Turns · Cached Spend | Full-Symbol Top / Beam (NED) | `task01-v1` / `supra-v1` (Top / Beam) | `R06` F1 (Legacy / 2-Pass / Beam) | Root Unacc. · Ties · `R07` Hard |
| --- | --- | --- | --- | --- | --- |
| **`B10b` Burmish** `proto_burmish` (`N=54`) | `3/3` · `93` · `$2.98` (`85.7%` cache) | `0/54` (`0.6362`) / `2/54` (`0.5708`) | `9/54` / `12/54` · **`11/54` / `17/54`** | **`0.5841` / `0.5987`** / `0.5835` | **`36.1%`** · **`1/54`** · **`3`** (`0` inv.) |
| `B09` Burmish `proto_burmish` (`N=54`) | `3/3` · `75` · `$3.02` (`79.5%` cache) | `0/54` (`0.6971`) / `2/54` (`0.6067`) | `8/54` / `11/54` · `8/54` / `14/54` | `0.5401` / `0.5587` / `0.5237` | `65.0%` · `12/54` · `8` (`4` inv.) |
| **`B10b` Burmish** `burmic` *(proxy, `N=37`)* | *(same run)* | `1/37` (`0.7033`) / `1/37` (`0.5784`) | `1/37` / `3/37` · `1/37` / `3/37` | `0.4532` / `0.4983` / `0.5375` | — *(vs `B09` `1/37` / `2/37`, `R06 0.5162`)* |
| **`B10b` Polynesian** `proto_polynesian` (`N=46`) | `7/7` · `193` *(`264` tot., 2 res.)* · `$7.12` *(+1 unk., `88.9%`)* | `30/46` (`0.1535`) / `34/46` (`0.0832`) | *(same)* · top NED **`0.1400`** | **`0.7828` / `0.7820`** / `0.8645` | **`16.6%`** · **`0/46`** (`30.0` exp.) · **`11`** (`0` inv.) |
| `B09` Polynesian `proto_polynesian` (`N=46`) | `7/7` · `160` · `$3.85` (`89.8%` cache) | `30/46` (`0.1580`) / **`36/46`** (`0.0745`) | *(same)* · top NED `0.1468` | `0.7691` / `0.7745` / **`0.8735`** | `27.8%` · `4/46` (`29.5` exp.) · `23` (`11` inv.) |

*`B10b` operational notes:* `B10b` Polynesian validated both recovery overrides live (`tahitic`
read timeout resumed under `--unknown-cost-reserve-usd 0.5`; `central_eastern` 36-turn halt and
`nuclear_polynesian`'s `43`-turn commit completed under `--resume-max-turns 0 --resume-max-tool-calls 0`).
Tiered `R07` hard defects in `B10b` are purely `unanimous_outgroup_contradiction` (`3` Burmish;
`7` Polynesian) plus `4` `uninspected_outgroup_citation` (Polynesian `marquesic`), with `4`
(Burmish) and `7` (Polynesian) non-blocking advisory warnings.

### Post-Part-1 `$0` Banked Counterfactual Replays (`B07`–`B09`, `0` Positive `log_score`s Across `5,361` Candidates)

| Banked Run Replayed (Post-Part-1 Code) | Full-Symbol Top / Beam | Top / Beam NED | `R06` Relabel-Inv F1 (Top / Beam) | `suprasegmental_stripped` Top / Beam |
| --- | --- | --- | --- | --- |
| `B09` Burmish `proto_burmish` (`N=54`) | `0/54` / `2/54` (`3.70%`) | `0.7025` / `0.6131` | `0.5246` *(legacy `0.4931`)* / — | `7/54` (`13.0%`) / `14/54` (`25.9%`) |
| `B09` Burmish `burmic` *(proxy, `N=37`)* | `1/37` / `2/37` | — | `0.5115` *(legacy `0.4984`)* / — | `2/37` / `3/37` |
| `B07` / `B08` Burmish `proto_burmish` (`N=54`) | `0/54` / `0/54` · `0/54` / `1/54` | `0.7164` · `0.7243` | `0.5134` · `0.4772` | `4/54` / `13/54` · `7/54` / `14/54` |
| `B09` Polynesian `proto_polynesian` (`N=46`) | `30/46` (`65.2%`) / `34/46` (`73.9%`) | `0.1627` / `0.1052` | `0.7174` *(legacy `0.7159`)* / `0.8200` | `30/46` (`0.1491`) / `34/46` (`0.0958`) |
| `B07` / `B08` Polynesian `proto_polynesian` (`N=46`) | `31/46` / `35/46` · `33/46` / `37/46` | — / `0.0512` (`B08`) | — / `0.8633` · **`0.8905`** | — |

### Oracle Ceilings & Baselines *(Gold-Assisted Diagnostic Bounds — Not Deployable Baselines)*

Named oracle probes use withheld gold to bound specific deterministic architectures, not live
model performance; always state oracle mode, node, beam width, and alignment reading when
quoting them.

| Benchmark & Mode (Beam Width 5) | Top / Beam Exact | Notes & Selection Bar |
| --- | --- | --- |
| Polynesian best single daughter (East Futuna, `N=46`) | `27/46` (`58.70%`) | Deployable literal-copy baseline |
| Polynesian selection-reachable bar (`N=46`) | `38/46` (`82.61%`) | Gold-assisted closest daughter per concept |
| Polynesian `context_free` cascade oracle | `27/46` / `40/46` | `1` concept outside selection bar (`2098`) |
| Polynesian `contextual` cascade oracle | `32/46` / `41/46` | `2` concepts outside selection bar (`2098`, `646`) |
| Polynesian `assembly` oracle *(pinned regression)* | **`41/46` (`89.13%`)** / `41/46` | Flat `41/41` across widths `1–10`; `NED 0.0275`; `3` outside bar (`1028`, `1239`, `1439`). Wave 2 `P2-Slim` briefly raised `assembly` `39 -> 42/46` (`NED 0.021`), before Part 1 Stage 1 (`5e0a3a2`, blocking literal `*+` commits) and Stage 2 (`b22355f`, boundary-free SCA seam re-insertion) pinned the current regression ceiling at `41/46` |
| Burmish `oracle_assembly` *(Part 1 synced)* | `49/54` (`proto_burmish`) · `27/37` (`burmic`) | Gold-assisted assembly ceiling under post-Stage-2 alignment |

### `R03`/`R04` Synthetic Model-Capability Summary

- `gemini/gemini-3.8-flash` (`medium` thinking, `temperature 1.0`, `32k` cap): passed Stage A,
  scored `18/18` (`6/6` pairs) on Stage B and `19/19` (`5/5` pairs, `4/4` ties at `0.5`, `0`
  false confident claims) on Stage C (`r04-stage-c-v1`).
- Local dense `qwen3.8-27b-splash` (`128k` context, `32k` cap, `--reasoning-history drop`):
  matched Gemini on Stage C at `19/19` (`5/5` pairs, `4/4` ties, `0` rejected calls; peak output
  `23,668` tokens, showing `32k` resolves the `16k` thinking-convergence cap).
- Local MoE `qwen3.6-35b-a3b-splash` (`3B` active): passed Stage A (`0` rejected), scored
  baseline `10/18` (`0/6` pairs) on Stage B, and ended `no commit` (`ProtocolStallError`) on
  Stage C without inspecting outgroups.
- Local `Gemma 4 26B A4B`: passed Stage A only with `--reasoning-history keep` (now selected
  automatically by `--reasoning-history auto`) and stalled `no commit` on Stage B (`16k`
  thinking-only turns).

---

## 5. Standing Design Decisions & Methodological Limitations

1. **Keep both commit shapes.** `stored-hypothesis` is the canonical default while
   `full-payload` and rule cascades remain supported; Stage 4 cascade deletion was cancelled.
2. **Keep the selection-overlap diagnostic, narrow its claim.** An exact proto-form absent from
   all daughters exceeds literal selection, but neither an unattested hit (possible
   memorization) nor matching a conservative daughter alone proves the model's reasoning.
3. **Old Burmese at `burmic` is a provisional proxy.** The benchmark states it is not the
   ancestor of all `burmic` descendants; raw scores stay preserved for provenance while
   validated-target summaries exclude it.
4. **`units-v2` evidence & non-bijective tone contract.** Source- and model-approved pieces and
   column bindings propagate into parent beams with strict `whole:unknown` vs. `cog:*`
   separation. No category-to-contour tone equivalence is licensed; `task01-v1` and
   `suprasegmental-stripped-v1` remain diagnostic views alongside primary full-symbol metrics.
5. **Packaged prompts & digest-governed protocol evolution.** Runtime prompts live in packaged
   markdown files, accurately document literal rule emission (empty targets remain forbidden)
   and `stored-hypothesis` / `P4a`–`P3` / `P2-Slim` / phoneme-class workflows, and bind every
   prompt or behavioral update to immutable SHA-256 digests.
6. **Provider interruption is separate from protocol failure.** Exhaustion, auth, quota, and
   cancellation stop traversal without walking identity fallbacks; completed-node resume
   preserves semantic hashes under `operational-retry-v1`; VOID provider-failure sweeps
   (`t36`/`t36b`) are excluded from linguistic aggregates.
7. **Statistics are exploratory.** Small, nested family samples and evolving harness
   configurations do not establish causal model or commit-shape rankings; `task02-v1` separates
   conditional committed quality from end-to-end outcomes with explicit denominators.
8. **Per-word vs. corpus-wide B-Cubed.** Per-word B-Cubed in `task02-v1` measures intra-word
   repetition only and can score high despite cross-word contradictions; cross-lexicon contrast
   consistency up to symbol relabelling is measured by the implemented `R06` corpus-wide aligned
   B-Cubed and Stage 2 2-pass `relabel_invariant_corpus_bcubed_f1` (top-1 and beam-best).
9. **Deferred shared-innovation reports & read-only critic.** The cross-node proposal in
   [shared_innovation_note.md](history/shared_innovation_note.md) remains unimplemented (an
   inverse rule alone does not establish a historically shared innovation). Offline
   `r07-critic-v1` defaults to `deterministic_full`; the optional LLM critic stays strictly
   read-only and is never wired into an autonomous repair loop.

---

## 6. Open Work & Next Steps

1. **Unlock live conditioned laws (`P2-Slim`), phoneme classes, & outgroup hygiene:**
   `B10b` validated Part 1 stabilization live (`0/1,803` positive `log_score`s, `0` invalid
   proto-symbols, Burmish `R06` `0.5841` / 2-pass `0.5987`, root unaccounted `36.1%` / `16.6%`),
   but both families still authored `0` conditioned claims and `0` `phoneme_classes` live and
   left `3` (Burmish) / `7` (Polynesian) `unanimous_outgroup_contradiction` defects. Next work
   targets conditioned-law / class ergonomics, calibrated ranking, and un-prefiltered / synthetic
   benchmarks.
2. **Optional local dense transfer (`B06a`, `qwen3.8-27b-splash` on Polynesian):** Pending owner
   decision (`$0` API spend, `--compaction-watermark-tokens 80000`, `max_tokens = 32768`,
   starting with an optional `tongic` Stage 1 gate before a full 7-node run).
3. **Deferred architecture seams:** Interactive `--phoneme-class-mode model-review`
   pause/approve workflow on the implemented `PhonemeClassReviewHook` seam; an optional
   end-of-node beam reranker on the `BeamPolicy` / `ConceptBeam` seam; and a model-facing
   forward-rule proposal tool (`r06-forward-v1` remains offline).
