# Session B07 — Full-Tree Live Burmish Benchmark (`gemini/gemini-3.8-flash` under `stored-hypothesis` + `assembly_provenance` / `context_association`)

- **Date:** 2026-11-21
- **Stage:** `B07`
- **Experiment ID:** `b07-burmish-gemini-benchmark`
- **Experiment Directory:** `runs/experiments/b07-burmish-gemini-benchmark/`
- **Run Directory & ID:** `runs/experiments/b07-burmish-gemini-benchmark/runs/burmish-gemini/` (`b07-burmish-gemini`; `maruic`: `trajectory-725408f6-58da-4949-9f26-e17587cff14c`, `burmic`: `trajectory-c66dab0c-5756-47b5-87cc-95a955c38517`, `proto_burmish`: `trajectory-3fb3a470-f323-4386-bb55-d112f70efd43`)
- **Machine Results:** [`real_family_benchmark_b07_burmish_results.json`](real_family_benchmark_b07_burmish_results.json) (prior `B04` baseline: [`real_family_benchmark_b04_burmish.md`](real_family_benchmark_b04_burmish.md), [`real_family_benchmark_b04_burmish_results.json`](real_family_benchmark_b04_burmish_results.json))
- **Git Provenance (`HEAD`):** `df8fbdea7c7c78b31ff883381d07348b72d2882e` on `main` (`dirty_paths = []`, `tracked_diff_sha256 = e3b0c44298fc1c14…`, `source_manifest_sha256 = 1260b3835af57f39…`, `manifest_sha256 = 73e9464df4f84c73…`, `configuration_sha256 = 8adfcaf0eeb3b862…`)
- **Model & Protocol:** `gemini/gemini-3.8-flash` (`--preset gemini --reasoning-effort medium`, `temperature = 1.0`, `max_tokens = 49152`, `--inventory-protocol stored-hypothesis`, `--compaction-watermark-tokens 256000` [`effective_low_watermark_tokens = 166400`], `--tied-confidence-threshold 0.5`, `--report-extension assembly_provenance --report-extension context_association`, **no P3 beam flags**)

---

## 1. Executive Summary (`B04` vs `B07` Burmish)

`B07` re-ran the full 3-node Burmish phylogeny (`maruic -> burmic -> proto_burmish`; `54` validated `proto_burmish` root concepts, `37` Old Burmese `provisional_proxy` concepts, `units-v2` partial cognacy, `tones_preserved = true`) on clean `HEAD` (`df8fbde`) to measure the live impact of Phase B (13-tool schema documentation, `search_forms` upgrades, `filter_note`, summary preview slimming), Phase C (`stored-hypothesis` consolidation and packaged prompt markdown), and `B07` report extensions (`assembly_provenance`, `context_association`) with no P3 beam flags.

1. **Full `3/3` Completion at `-19.9%` Lower Certified Cached Cost (`$3.8010 -> $3.0436`):**
   - **Stage 1 (`maruic` gate):** Committed cleanly in `17` turns (`451.08 s` launcher wall) at **`$0.816841` cached-adjusted** (`$1.925260` uncached; down `-50.6%` from `B04`'s `$1.653072`), `0` failed tool calls, `0` critic defects (`usable = True`).
   - **Full 3-Node Run (`Stage 1 + Stage 2 --resume`):** Committed all `3/3` nodes without fallback (`0` truncations, `100%` of `178` beam candidates carry Chao tone superscripts) across `75` turns (`62` in `B04`) and `1,409.89 s` wall (`1,408.13 s` journal elapsed) for **`US$3.043586` cached-adjusted spend (`-19.93%` vs `B04`'s `US$3.800989`)** and `US$9.737179` uncached table (`$9.304479` in `B04`).
   - **Cache Hit & Bounded Context:** Prompt-cache hit rate rose **`+13.46 pp` (`68.06% -> 81.52%`)**, while peak input tokens dropped **`-23.50%` (`336,297 -> 257,258`)** (`deferred_compaction_count = 0`, `repeat_guard_hits = 0`, `7` watermark triggers compacting `35` tool results: `8` previews + `27` read-only pages). Failed tool calls fell from `4 -> 1` (`proto_burmish` Turn 14 `unknown-correspondence-set` from passing `csp-*` in `choices`, repaired immediately).
2. **`100%` Elimination of `R07` Critic Defects (`97 -> 0`) & Unaccounted-Column Reduction:**
   - Total `R07` critic defects plunged from **`97` in `B04` (`maruic` `85`, `burmic` `11`, `proto_burmish` `1`) to `0` across all `3` nodes in `B07` (`-100%`)**: `uninspected_outgroup_citation = 96 -> 0`, `identity_confidence_length_bias = 1 -> 0`, `silent_residue_drop_truncation = 0`, `unit_provenance_loss = 0`, `upstream_tie_collapse_majority = 0`.
   - `search_forms` rose from **`0` calls (`B04`) to `5` targeted calls (`B07`)**, and `unaccounted_column_rate` dropped substantially at every node: **`maruic` `64.35% -> 37.31%` (`222/595`)**, **`burmic` `88.45% -> 71.88%` (`386/537`)**, and **`proto_burmish` `77.67% -> 72.36%` (`453/626`)** (with root witness switching from `maruic` to `burmic`).
3. **Diagnostic Finding — Massive Unconditioned Coverage Expansion (`89 -> 220` Shared Claims) with `0` Explicit Environment Splits:**
   - Joining `events.jsonl` against `committed_reconstruction.approved_shared_claims` confirms the model heavily acted on both `B07` report extensions: **`context_association_pairs`** surfaced `13` unique `csp-*` patterns at `maruic` (`13/13` committed), `5` `csp-*` at `burmic` (`4/5` committed), and `6` at `proto_burmish` (`3/6` committed), while **`assembly_provenance.uncommitted_patterns`** surfaced `41` / `25` / `23` patterns (`21/41`, `10/25`, `8/23` subsequently committed), expanding total `approved_shared_claims` from **`89` (`B04`) to `220` (`B07`, `+147.2%`)** (`404 -> 761` committed sets).
   - Crucially, **zero (`0`) explicit `environment` / `context_rules` splits were written** (`explicit_environment_claim_count = 0`, `conditioned_derived_rule_count = 0` across all `3` nodes). Instead of writing conditioned rules (`*³¹ > ⁵⁵ / ...`), the model used `context_association_pairs` and `assembly_provenance` to commit unconditioned correspondences (e.g., collapsing `burmic` checked-tone split `['⁵⁵','⁵⁵','²²']` and `['⁵⁵','⁵⁵','⁴']` both to `*⁵⁵` and `proto_burmish` `['³¹','⁵⁵']` to `*⁵⁵`).
4. **Live Target Metrics (`tones_preserved = true`) & `$0` `p3_norm_soft_res` Counterfactual Replay:**
   - **Live `proto_burmish` (`N = 54`):** `top_exact = 0/54`, `beam_exact = 0/54`, `mean_top_ned` improved **`0.7681 -> 0.7544`** (`-0.0138`), `segment_only_top_exact = 3/54 -> 2/54` (`759` `*ŋui⁵⁵` vs `*ŋui¹`, `81` `*lam⁵⁵` vs `*lam¹`), `mean_segment_only_top_ned` improved **`0.6962 -> 0.6649`** (`-0.0314`), while `R06` `corpus_bcubed_f1` dipped **`0.4252 -> 0.4069`** (`-0.0182`, driven by unconditioned tonal mergers and `26/54` `single_clade_passthrough` from the `burmic` root witness). Live `burmic` (`N = 37` proxy): `top/beam_exact = 0/37`, `mean_top_ned = 0.7501 -> 0.7541`, `seg_only_exact = 1/37 -> 0/37`, `seg_only_ned = 0.6431 -> 0.6488`, `R06 F1 = 0.4164 -> 0.3801`.
   - **`$0` Counterfactual Replay:** `single_winner_none` and `tied_beam_0_5` are identical (`0` ties; `min_confidence = 0.90 > 0.50`). Under **`p3_norm_soft_res`**, `burmic` achieves **`1/37` (`2.70%`) full exact beam match** (`3/37` segment-only beam exact, `mean_beam_ned = 0.6663`), and `proto_burmish` achieves **`4/54` (`7.41%`) segment-only top exact**, **`8/54` (`14.81%`) segment-only beam exact**, **`mean_beam_ned = 0.6740`** (`seg_beam_ned = 0.5778`), and **`R06 F1 = 0.4177`**.

---

## 2. Head-to-Head Operational, Cost, & Hygiene Comparison (`B04` vs `B07`)

| Metric | `B04` `maruic` | `B07` `maruic` | `B04` `burmic` | `B07` `burmic` | `B04` `proto_burmish` | `B07` `proto_burmish` | **`B04` Total** | **`B07` Total** | **Delta (`B07 - B04`)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Turns / Tool calls** | 22 / 22 | 17 / 17 | 20 / 20 | 31 / 31 | 20 / 20 | 27 / 27 | **62 / 62** | **75 / 75** | `+13 / +13` |
| **Failed tool calls** | 1 | 0 | 1 | 0 | 2 | 1 | **4** | **1** | **`-3`** |
| **Watermark triggers** | 5 | 2 | 1 | 2 | 4 | 3 | **10** | **7** | `-3` |
| **Compacted results (prev / RO)** | 9 (4 / 5) | 10 (4 / 6) | 6 (3 / 3) | 12 (2 / 10) | 5 (2 / 3) | 13 (2 / 11) | **20 (9 / 11)** | **35 (8 / 27)** | `+15` |
| **Peak input tokens** | 336,297 | **253,157** | 272,547 | **242,460** | 305,646 | **257,258** | **336,297** | **257,258** | **`-79,039 (-23.5%)`** |
| **Total input tokens** | 4,283,186 | 2,258,468 | 3,136,907 | 4,960,528 | 4,558,689 | 4,945,239 | **11,978,782** | **12,164,235** | `+185,453 (+1.5%)` |
| **Cached input tokens** | 2,549,716 | 1,642,102 | 2,429,866 | 4,269,801 | 3,173,737 | 4,004,531 | **8,153,319** | **9,916,434** | `+1,763,115` |
| **Cache hit rate** | 59.53% | **72.71%** | 77.46% | **86.08%** | 69.62% | **80.98%** | **68.06%** | **81.52%** | **`+13.46 pp`** |
| **Output tokens (reasoning)** | 43,131 (21,484) | 61,709 (34,176) | 14,216 (9,880) | 61,157 (41,101) | 28,091 (20,223) | 40,868 (27,106) | **85,438** (51,587) | **163,734** (102,383) | `+78,296 (+91.6%)` |
| **Node span / elapsed (s)** | 441.02 | 449.23 | 201.34 | 545.44 | 299.46 | 411.06 | **942.24** (wall 944.29) | **1,408.13** (wall 1,409.89) | `+465.89 s` |
| **Uncached table USD** | $3.374131 | $1.925260 | $2.405990 | $3.949735 | $3.524358 | $3.862184 | **$9.304479** | **$9.737179** | `+$0.432700` |
| **Cached-adjusted USD** | $1.653072 | **$0.816841** | $0.765831 | $1.067619 | $1.382086 | **$1.159126** | **$3.800989** | **$3.043586** | **`-$0.757403 (-19.9%)`** |

---

## 3. Tool Discipline, Report Extension Utilization, & Critic / Inventory Audit

### 3.1 Tool Usage & `search_forms` Adoption (`0 -> 5`)

| Tool | `B04` Total | `B07` `maruic` | `B07` `burmic` | `B07` `proto_burmish` | `B07` Total |
|---|---:|---:|---:|---:|---:|
| `list_available_nodes` | 3 | 1 | 1 | 1 | **3** |
| `get_node_reconstruction` | 0 | 0 | 1 | 2 | **3** |
| `summarize_correspondences` | 21 | 7 | 16 | 14 | **37** |
| `get_alignments` | 6 | 1 | 1 | 1 | **3** |
| `search_forms` | **0** | **1** | **3** | **1** | **5** |
| `test_proto_assembly` | 22 (2 err) | 6 | 6 | 6 (1 err) | **18 (1 err)** |
| `polarize` | 5 (1 err) | 0 | 2 | 0 | **2** |
| `test_sound_law` | 2 (1 err) | 0 | 0 | 1 | **1** |
| `commit_reconstruction` | 3 | 1 | 1 | 1 | **3** |

- `maruic` Turn 16 called `search_forms(concept_ids=["2905", "hillburmish:1254_wearabracelet"], scope="available_tree", limit=20)` prior to committing.
- `burmic` called `search_forms` on Turn 13 (`node_ids=["hillburmish:Rangoon"]`), Turn 15 (`node_ids=["hillburmish:AchangLongchuan"]`, immediately preceding switching witness from `Rangoon` to `AchangLongchuan`), and Turn 30 (`node_ids=["hillburmish:AchangLongchuan", "hillburmish:Xiandao", "hillburmish:Rangoon"]`, checking residual concepts).
- `proto_burmish` Turn 5 called `search_forms(node_ids=["maruic", "burmic"], limit=50)` to inspect committed daughter beams.

### 3.2 `context_association_pairs` & `assembly_provenance` Action Without Conditioning Splits

| Node | `context_association` Calls (`Pairs`) | `ctx_csp` Surfaced -> Committed | `assembly_provenance` Calls | `ap_csp` Surfaced -> Committed | `B04 -> B07` `approved_shared_claims` | `B04 -> B07` `committed_sets` | Explicit `environment` / `context_rules` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `maruic` | 7 (`60`) | `13 -> 13` (`100%`) | 6 | `41 -> 21` (`51.2%`) | `50 -> 102` | `230 -> 439` | **`0`** |
| `burmic` | 16 (`35`) | `5 -> 4` (`80%`) | 6 | `25 -> 10` (`40.0%`) | `10 -> 50` | `62 -> 151` | **`0`** |
| `proto_burmish` | 14 (`17`) | `6 -> 3` (`50%`) | 5 | `23 -> 8` (`34.8%`) | `29 -> 68` | `112 -> 171` | **`0`** |
| **Total** | **37 (`112`)** | **`24 -> 20`** | **17** | **`89 -> 39`** | **`89 -> 220`** | **`404 -> 761`** | **`0`** |

- Both report extensions were actively emitted and acted upon across all `3` nodes (`approved_shared_claims` more than doubled from `89 -> 220`, and `committed_sets` jumped `404 -> 761`), driving sharp reductions in `unaccounted_column_rate`.
- **Key diagnostic limitation:** Across all `220` committed `approved_shared_claims` and `304` `derived_rules` (`117` + `89` + `98`), **zero (`0`) carried explicit `environment` or `context_rules` conditioning**. Even when `context_association_pairs` surfaced conditioned tonal splits (such as `burmic` checked-tone `['⁵⁵','⁵⁵','²²']` vs `['⁵⁵','⁵⁵','⁴']` after `'ʔ'`, and `proto_burmish` `['³¹', None]` vs `['³¹','⁵⁵']` before `'#'`), the model committed them as unconditioned mergers (`*⁵⁵`).

### 3.3 `R07` Critic Audit (`97 -> 0` Defects) & Unaccounted Columns

| Node | `B04 -> B07` Critic Defects | `B04 -> B07` Residue Policy / Witness | `B04` Unaccounted Cols | `B07` Unaccounted Cols | `B04 -> B07` Proto Phonemes |
|---|---:|---|---:|---:|---:|
| `maruic` | `85 -> 0` | `retain_from_witness` (`Maru` -> `Maru`) | `379/589` (`64.35%`) | **`222/595` (`37.31%`)** | `20 -> 29` |
| `burmic` | `11 -> 0` | `retain_from_witness` (`AchangLongchuan` -> `AchangLongchuan`) | `475/537` (`88.45%`) | **`386/537` (`71.88%`)** | `9 -> 23` |
| `proto_burmish` | `1 -> 0` | `retain_from_witness` (`maruic` -> `burmic`) | `393/506` (`77.67%`) | **`453/626` (`72.36%`)** | `20 -> 37` |
| **Total** | **`97 -> 0`** | `0` silent drops, `0` outgroup FPs, `0` len bias | `1,247/1,632` (`76.41%`) | **`1,061/1,758` (`60.35%`)** | — |

---

## 4. Target Accuracy (`task02-v1`, `R06`), `assembly_provenance_target_join`, & `$0` Replay

### 4.1 Live `B04` vs `B07` Target Evaluation (`tones_preserved = true`)

| Metric | `proto_burmish` (`N=54`) `B04` | `proto_burmish` (`N=54`) `B07` | `burmic` (`N=37` proxy) `B04` | `burmic` (`N=37` proxy) `B07` |
|---|---:|---:|---:|---:|
| `top_exact` / `beam_exact` | `0/54` (`0.00%`) | `0/54` (`0.00%`) | `0/37` (`0.00%`) | `0/37` (`0.00%`) |
| `mean_top_ned` / `mean_beam_ned` | `0.768140` | **`0.754355`** (`-0.0138`) | `0.750054` | `0.754128` (`+0.0041`) |
| `mean_top_bcubed_f1` (per-word) | `0.862556` | `0.839228` | `0.965559` | `0.912109` |
| `segment_only_top_exact` (`task01-v1`) | `3/54` (`5.56%`) | `2/54` (`3.70%`: `759` `*ŋui⁵⁵`, `81` `*lam⁵⁵`) | `1/37` (`2.70%`) | `0/37` (`0.00%`) |
| `mean_segment_only_top_ned` | `0.696244` | **`0.664852`** (`-0.0314`) | `0.643050` | `0.648788` |
| `R06 corpus_bcubed_f1` (`P` / `R`) | **`0.425184`** (`0.4566` / `0.3978`) | `0.406940` (`0.4265` / `0.3891`) | **`0.416361`** (`0.4531` / `0.3851`) | `0.380118` (`0.4133` / `0.3519`) |
| `is_bijective_relabelling` | `false` | `false` | `false` | `false` |
| `tie_diagnostics` (`ties-v1`) | `0` tied (`0.0` exp.) | `0` tied (`0.0` exp.) | `0` tied (`0.0` exp.) | `0` tied (`0.0` exp.) |

### 4.2 `assembly_provenance_target_join` (`B07` Live Miss Attribution)

Across all `54` misses at `proto_burmish` and `37` misses at `burmic`, `assembly_provenance_target_join` achieved **`1.0` miss precision** (`0` false flags):
- **`proto_burmish` (`N = 54`):** `provenance_flagged_any = 31/54` (`57.41%` miss recall), `structural_locus_any = 31/54` (`57.41%`), **`single_clade_passthrough = 26/54` (`48.15%`)** (reflecting the `burmic` witness passthrough at root), `peripheral_single_witness = 1/54` (`1.85%`, concept `1223`), `multi_witness_uncommitted_mix = 6/54` (`11.11%`), `uncommitted_multi_witness_core = 4/54` (`7.41%`).
- **`burmic` (`N = 37`):** `provenance_flagged_any = 32/37` (`86.49%` miss recall), `structural_locus_any = 31/37` (`83.78%`), `single_clade_passthrough = 15/37` (`40.54%`), `peripheral_single_witness = 0/37`, `multi_witness_uncommitted_mix = 15/37` (`40.54%`), `uncommitted_multi_witness_core = 21/37` (`56.76%`).

### 4.3 `$0` Counterfactual Tied-Beam Replay (`B07`, All 3 Regimes)

| Regime | `rebound_nodes` | Multi-Cand (`maruic` / `burmic` / `proto_burmish`) | `proto_burmish` `top` / `beam` (`N=54`) | `proto_burmish` `top_ned` / `beam_ned` | `proto_burmish` `seg_top` / `seg_beam` (`beam_ned`) | `proto_burmish` `R06 F1` | `burmic` `top` / `beam` (`N=37`) | `burmic` `top_ned` / `beam_ned` | `burmic` `seg_top` / `seg_beam` (`beam_ned`) | `burmic` `R06 F1` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `single_winner_none` | `{}` | `3 / 2 / 2` | `0/54` / `0/54` | `0.7544` / `0.7544` | `2/54` / `2/54` (`0.6649`) | `0.4069` | `0/37` / `0/37` | `0.7541` / `0.7541` | `0/37` / `0/37` (`0.6488`) | `0.3801` |
| `tied_beam_0_5` | `{}` | `3 / 2 / 2` | `0/54` / `0/54` | `0.7544` / `0.7544` | `2/54` / `2/54` (`0.6649`) | `0.4069` | `0/37` / `0/37` | `0.7541` / `0.7541` | `0/37` / `0/37` (`0.6488`) | `0.3801` |
| **`p3_norm_soft_res`** | `{"proto_burmish"}` | **`44 / 49 / 54`** | `0/54` / `0/54` | **`0.7436`** / **`0.6740`** | **`4/54` / `8/54`** (**`0.5778`**) | **`0.4177`** | `0/37` / **`1/37`** | `0.7541` / **`0.6663`** | `0/37` / **`3/37`** (**`0.5752`**) | `0.3801` |

- `single_winner_none` and `tied_beam_0_5` match identically (`live_beam_matches_tied_0_5_replay = true` on all `3` nodes; `min_confidence = 0.90 > 0.50`).
- Offline **`p3_norm_soft_res`** (`$0`) unlocks **`1/37` (`2.70%`) full exact beam match on `burmic`**, **`8/54` (`14.81%`) segment-only beam exact on `proto_burmish`**, **`-0.080` to `-0.088` beam NED** drops (`0.7544 -> 0.6740` on `proto_burmish`, `0.7541 -> 0.6663` on `burmic`), and lifts `proto_burmish` `R06 F1` to **`0.4177`**.
