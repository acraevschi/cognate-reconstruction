# Session B09 — Full-Tree Live Burmish Benchmark (`gemini/gemini-3.8-flash` under Wave 1 + Wave 2 `cladistic_tie` + `--phoneme-class-mode model`)

- **Date:** 2026-11-25
- **Stage:** `B09`
- **Experiment ID:** `b09-burmish-gemini-benchmark`
- **Experiment Directory:** `runs/experiments/b09-burmish-gemini-benchmark/`
- **Run Directory & ID:** `runs/experiments/b09-burmish-gemini-benchmark/runs/burmish-gemini/` (`b09-burmish-gemini`; `maruic`: `trajectory-2f640119-da63-432d-aa00-e23a39cf14d3`, `burmic`: `trajectory-e99a1557-6e1b-4470-9da0-78e7aed35b3b`, `proto_burmish`: `trajectory-bbf95d49-6745-43a2-bdb3-74fc8cb6d8db`)
- **Machine Results:** [`real_family_benchmark_b09_burmish_results.json`](real_family_benchmark_b09_burmish_results.json) (prior baselines: [`real_family_benchmark_b08_burmish.md`](real_family_benchmark_b08_burmish.md), [`real_family_benchmark_b08_burmish_results.json`](real_family_benchmark_b08_burmish_results.json), [`real_family_benchmark_b07_burmish.md`](real_family_benchmark_b07_burmish.md), [`real_family_benchmark_b07_burmish_results.json`](real_family_benchmark_b07_burmish_results.json), [`real_family_benchmark_b04_burmish.md`](real_family_benchmark_b04_burmish.md))
- **Git Provenance (`HEAD`):** `0eca878e31484f6cfe868d5bd0db39277faa27b8` on `main` (`dirty_paths = []`, `tracked_diff_sha256 = e3b0c44298fc1c14…`, `source_manifest_sha256 = da04d5988af3bdf3…`, `manifest_sha256 = d7ed9c563737d37c…`, `configuration_sha256 = 00cefefef7693807…`)
- **Model & Protocol:** `gemini/gemini-3.8-flash` (`--preset gemini --reasoning-effort medium`, `temperature = 1.0`, `max_tokens = 49152`, `--inventory-protocol stored-hypothesis`, `--compaction-watermark-tokens 256000` [`effective_low_watermark_tokens = 166400`], `tied_confidence_threshold = None`, `--normalize-column-outcomes --soft-unequal-alternatives --expand-single-unit-residue-ties --survey-child-beam-top-k 3 --max-group-deviations 1 --peripheral-residue-policy cladistic_tie`, `--phoneme-class-mode model`, `--report-extension assembly_provenance --report-extension context_association`)

---

## 1. Executive Summary (`B04` -> `B07` -> `B08` -> `B09` Burmish)

`B09` evaluated the combined **Wave 1** (`P4a` `SharedCorrespondenceClaim` auto-expansion, `P0` split-cognate surfacing, `P1` `survey_child_beam_top_k=3` and `max_group_deviations=1`) and **Wave 2** (`P2-Slim` conditioned sound laws + `--phoneme-class-mode model`, `P3` `peripheral_residue_policy="cladistic_tie"` + `peripheral_spans` / `span_dispositions` + `base_hypothesis_id` incremental patching) upgrades in a full-tree live run across the 3-node Burmish phylogeny (`maruic -> burmic -> proto_burmish`; `54` validated `proto_burmish` root concepts, `37` Old Burmese `provisional_proxy` concepts, `units-v2` partial cognacy, `tones_preserved = true`) on clean `HEAD` (`0eca878`).

1. **Clean `3/3` Completion (`$3.0183` Cached, `75` Turns, `0` Retries, `0` Truncations):**
   - **Stage 1 (`maruic` gate):** Committed in **`11` turns** (`50.0%` fewer turns than `B08`'s `22` turns; `336.83 s` launcher wall / `336.02 s` node span) at **`$0.502973` (`$0.5030`) cached-adjusted** (`$1.110034` uncached table; `69.18%` [`69.1832%`] cache hit), `0` failed tool calls, and **`0` critic defects** (`usable = True`), while committing **`355` sets** (`2.98×` `B08`'s `119` sets) via `P4a` auto-expansion.
   - **Full 3-Node Run (`Stage 1 + Stage 2 --resume`):** Committed all `3/3` nodes without fallback, HTTP retries (`0`), output truncations (`0`), or unknown-cost requests (`0`): **`75` turns / `75` provider requests / `75` tool calls across `1,136.71 s` launcher wall** (`336.83 s` Stage 1 + `799.88 s` Stage 2; `1,134.91 s` journal elapsed) for **`US$3.018263` (`$3.0183`) cached-adjusted spend** (`-20.59%` vs `B04`'s `$3.8010`, `-0.83%` vs `B07`'s `$3.0436`, `+16.55%` vs `B08`'s `$2.5897`) and **`$9.650680` uncached table cost**.
   - **Cache Hit & Compaction:** Prompt-cache hit rate was **`79.45%` (`79.4485%`, `9,825,803 / 12,367,509` input tokens)**; peak input tokens remained bounded at **`271,237`** (`maruic`), with `7` watermark triggers compacting `42` tool results (`12` previews + `30` read-only pages, `deferred_compaction_count = 0`, `repeat_guard_hits = 0`).
2. **Zero `R07` Critic Defects (`0/0/0`) & Bit-for-Bit Live-to-`b09_cladistic_tie` Replay Match:**
   - Total `R07` critic defects remained **`0` across all `3` nodes** (`0/0/0` across all 5 defect categories).
   - In the 5-regime `$0` `counterfactual_tied_beam_replay`, **`live_beam_matches_b09_cladistic_tie_replay == True` on all `3` nodes** (`rebound_nodes = {}`; `maruic = 53`, `burmic = 54`, `proto_burmish = 54` multi-candidate concepts out of `54`).
3. **Breakthrough Accuracy & `R06` Contrast Jump (`B08 -> B09`):**
   - **`proto_burmish` (`N = 54` validated target):**
     - **Full-symbol `beam_exact`:** **`0/54 -> 0/54 -> 0/54 -> 2/54` (`3.70%`)** — the first non-zero full-symbol exact matches on `proto_burmish` in the benchmark series (`1350` `*mjuk⁴` and `1442` `*jap⁴`, both at beam rank `4`!).
     - `mean_top_ned`: **`0.7681 -> 0.7544 -> 0.7371 -> 0.6971`** (`0.697068`, `-0.0401` vs `B08`).
     - `mean_beam_ned`: **`0.7681 -> 0.7544 -> 0.6613 -> 0.6067`** (`0.606738`, `-0.0545` vs `B08`).
     - `segment_only_top_exact`: **`3/54 -> 2/54 -> 6/54 -> 8/54` (`14.81%`)** (`mean_segment_only_top_ned`: `0.6383 -> 0.5924`).
     - `segment_only_beam_exact`: **`3/54 -> 2/54 -> 10/54 -> 11/54` (`20.37%`)** (`mean_segment_only_beam_ned`: `0.5604 -> 0.4977`).
     - **`R06 corpus_bcubed_f1` (`P` / `R`):** **`0.4252 -> 0.4069 -> 0.4060 -> 0.5401`** (`0.540084`, `P = 0.6053`, `R = 0.4875`, **`+0.1340` / `+33.0%` relative vs `B08`**!).
   - **`burmic` (`N = 37` Old Burmese `provisional_proxy`):**
     - **Full-symbol `top_exact` / `beam_exact`:** **`0/37 / 1/37 -> 1/37 (2.70%) / 2/37 (5.41%)`** (`1382` `*ap⁴` at rank 1 `p = 0.8261`; `254` `*kap⁴` at rank 4 `p = 0.0169`).
     - `mean_top_ned` / `mean_beam_ned`: **`0.7422 / 0.6556 -> 0.6618 / 0.5876`**.
     - **`R06 corpus_bcubed_f1` (`P` / `R`):** **`0.3913 -> 0.5162`** (`0.516238`, `P = 0.6070`, `R = 0.4491`, **`+0.1250` / `+31.9%` relative vs `B08`**!).
4. **Key Scientific Finding — Wave 1 (`P4a` + `P1`) + Wave 2 (`P3` `cladistic_tie`) Drove the Jump While `P2-Slim` Conditioned Claims Stayed Unadopted (`0/0/0`):**
   - Although `--phoneme-class-mode model` was enabled and `context_association_pairs` surfaced `63` pair entries across the 3 nodes, the model wrote **`0` conditioned claims (`conditioning != None`), `0` `merges_with_set_id` splits, `0` `phoneme_classes` definitions (`0` `*_proposed_phoneme_classes.json` artifacts), `0` `test_sound_law` calls, and `0` `test_rule_cascade` calls**.
   - Instead, the 5-regime `$0` counterfactual replay proves the `+0.1340` `proto_burmish` and `+0.1250` `burmic` `R06` contrast gains came from: (i) **`P4a` coverage expansion** at `maruic` (`355` sets in `11` turns) and `burmic` (`70` claims / `148` sets / `188` rules, lifting `burmic` `single_winner_none` `R06` alone from `0.3913` to `0.4929`), (ii) **`P3` beam propagation (`p3_norm_soft_res`)** across `53 -> 54 -> 54` multi-candidate beams (`+0.1193` `R06` at `proto_burmish`), and (iii) **`cladistic_tie` (`p3_cladistic_tie` + `b09_cladistic_tie`)** (`+0.0358` additional `R06` at `proto_burmish`, `+0.0214` at `burmic`), cleanly stripping prefix/suffix contamination on key roots like `272` (`*hȵap³¹`), `3424` (`*ẽ⁵¹`), and `1223` (`*n̥a⁵³`).

---

## 2. Head-to-Head Operational, Cost, & Hygiene Comparison (`B04` vs `B07` vs `B08` vs `B09`)

| Metric | `B09` `maruic` | `B09` `burmic` | `B09` `proto_burmish` | **`B04` Total** | **`B07` Total** | **`B08` Total** | **`B09` Total** | **Delta (`B09 - B08`)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Turns / Tool calls** | 11 / 11 | 29 / 29 | 35 / 35 | 62 / 62 | 75 / 75 | 76 / 76 | **75 / 75** | `-1 / -1` |
| **Failed tool calls** | 0 | 0 | 1 | 4 | 1 | 2 | **1** | `-1` |
| **Watermark triggers** | 1 | 3 | 3 | 10 | 7 | 6 | **7** | `+1` |
| **Compacted results (prev / RO)** | 5 (3 / 2) | 16 (4 / 12) | 21 (5 / 16) | 20 (9 / 11) | 35 (8 / 27) | 28 (6 / 22) | **42 (12 / 30)** | `+14` |
| **Peak input tokens** | **271,237** | 261,680 | 254,946 | 336,297 | 257,258 | 271,570 | **271,237** | `-333 (-0.1%)` |
| **Total input tokens** | 1,299,955 | 4,910,474 | 6,157,080 | 11,978,782 | 12,164,235 | 12,053,436 | **12,367,509** | `+314,073 (+2.6%)` |
| **Cached input tokens** | 899,350 | 4,035,421 | 4,891,032 | 8,153,319 | 9,916,434 | 10,128,746 | **9,825,803** | `-302,943` |
| **Cache hit rate** | 69.18% | **82.18%** | 79.44% | 68.06% | 81.52% | 84.03% | **79.45%** | `-4.58 pp` |
| **Output tokens (reasoning)** | 36,018 (22,316) | 37,969 (29,691) | 26,026 (19,937) | 85,438 (51,587) | 163,734 (102,383) | 103,068 (73,204) | **100,013** (71,944) | `-3,055 (-3.0%)` |
| **Node span / elapsed (s)** | 336.02 | 429.08 | 369.45 | 942.24 (wall 944.29) | 1,408.13 (wall 1,409.89) | 1,133.61 (wall 1,135.50) | **1,134.91** (wall **1,136.71**) | `+1.30 s (+1.21 s wall)` |
| **Uncached table USD** | $1.110034 | $3.825239 | $4.715408 | $9.304479 | $9.737179 | $9.426582 | **$9.650680** | `+$0.224098` |
| **Cached-adjusted USD** | **$0.502973** | **$1.101330** | **$1.413961** | $3.800989 | $3.043586 | $2.589678 | **$3.018263** | `+$0.428585 (+16.6%)` |

- **Operational hygiene:** `0` HTTP retries (`provider_retries = 0`), `0` truncated responses (`truncated_responses = 0`), `0` unknown-cost requests (`unknown_cost_requests = 0`), `0` unrecorded requests, `0` deferred compactions, and `0` repeat-guard hits.
- **Stage 1 -> Stage 2 cost shift:** `maruic` dropped `-24.57%` in cached cost vs `B08` (`$0.6668 -> $0.5030`, cutting turns `22 -> 11`), while `burmic` (`19 -> 29` turns, `$0.9137 -> $1.1013`) and `proto_burmish` (`35 -> 35` turns, `$1.0092 -> $1.4140`) accounted for the `+16.55%` total cost difference vs `B08` (`$2.5897 -> $3.0183`, still `-20.59%` below `B04` and within the `[2.0, 4.0]` expected cached range and well under the `$4.50` Stage 2 cumulative cap).

---

## 3. Tool Discipline, Wave 1 + Wave 2 Live Feature Telemetry, & Critic Audit

### 3.1 Tool Usage Table (`B04` vs `B07` vs `B08` vs `B09`)

| Tool | `B04` Total | `B07` Total | `B08` Total | `B09` `maruic` | `B09` `burmic` | `B09` `proto_burmish` | **`B09` Total** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `list_available_nodes` | 3 | 3 | 3 | 1 | 1 | 1 | **3** |
| `get_node_reconstruction` | 0 | 3 | 3 | 0 | 1 | 2 | **3** |
| `summarize_correspondences` | 21 | 37 | 36 | 3 | 9 | 14 | **26** |
| `get_alignments` | 6 | 3 | 5 | 0 | 1 | 4 | **5** |
| `search_forms` | 0 | 5 | 4 | 2 | 8 | 4 | **14** |
| `test_proto_assembly` | 22 (2 err) | 18 (1 err) | 19 (1 err) | 4 | 6 | 8 (1 err) | **18 (1 err)** |
| `polarize` | 5 (1 err) | 2 | 0 | 0 | 2 | 0 | **2** |
| `test_sound_law` | 2 (1 err) | 1 | 2 (1 err) | 0 | 0 | 0 | **0** |
| `test_rule_cascade` | 0 | 0 | 0 | 0 | 0 | 0 | **0** |
| `list_concepts` | 0 | 0 | 1 | 0 | 0 | 1 | **1** |
| `commit_reconstruction` | 3 | 3 | 3 | 1 | 1 | 1 | **3** |

- `maruic` needed only `3` `summarize_correspondences` calls and `4` `test_proto_assembly` calls (`0` errors) before committing `355` sets in turn `11`.
- `burmic` ramped up lexical verification (`8` `search_forms` calls, `2` `polarize` calls on final tones `['⁵⁵','⁵⁵','²²']` and `['³¹','³¹','⁵⁵']`, `1` `get_alignments`, `0` errors).
- `proto_burmish` had the run's sole failed tool call (`#12` `test_proto_assembly`, `schema:<root>=value_error` when passing `concept_ids=['1223', '1248']` without explicit `choices`, `commitments`, or `shared_claims`), recovering immediately on the next call.

### 3.2 Wave 2 Conditioned Sound Laws (`P2-Slim`) & `--phoneme-class-mode model` Telemetry

| Telemetry Item | `maruic` | `burmic` | `proto_burmish` | `B09` Total |
|---|---:|---:|---:|---:|
| Previewed conditioned claims (`conditioning != None`) | 0 | 0 | 0 | **0** |
| Previewed conditioned choices / `merges_with_set_id` splits | 0 / 0 | 0 / 0 | 0 / 0 | **0 / 0** |
| Committed conditioned claims / conditioned derived rules | 0 / 0 | 0 / 0 | 0 / 0 | **0 / 0** |
| Proposed / committed `phoneme_classes` (`$CLASS_ID`) | 0 / 0 | 0 / 0 | 0 / 0 | **0 / 0** |
| `*_proposed_phoneme_classes.json` artifacts written | 0 | 0 | 0 | **0** |
| `conditioned_claim_diagnostics` entries surfaced | 0 | 0 | 0 | **0** |
| `context_association_pairs` calls (entries / unique `csp-*` -> committed) | 3 (30 / 13 -> 13) | 9 [8 non-empty] (20 / 5 -> 4) | 14 [3 non-empty] (13 / 11 -> 6) | **26 [14 non-empty] (63 / 29 -> 23)** |
| `assembly_provenance` calls (`uncommitted_patterns` -> committed) | 3 (34 -> 19) | 5 (26 -> 11) | 4 (31 -> 9) | **12 (91 -> 39)** |

- **`context_association_pairs` Telemetry:** `context_association_pairs` surfaced `63` entries (`29` unique `csp-*` patterns, `23` of which were committed):
  - `maruic` (`contributing_node_ids`: `hillburmish:Atsi`, `hillburmish:Bola`, `hillburmish:Lashi`, `hillburmish:Maru`): e.g. call `#2` flagged left-context `ʔ` distinguishing `csp-c1e3a568abcdb5993c52fa08` (`[null, "⁵⁵", null, null]`, support `10`, `0/8` with `ʔ`, top left neighbors `["⁵¹", "ŋ", "³³", "⁵⁵"]` ×3) from `csp-8a5bed630828f93b935e450f` (`["⁵⁵", "⁵⁵", "⁵⁵", "⁵⁵"]`, support `7`, `6/8` with `ʔ`, top left neighbors `["p", "ʔ", "p", "ʔ"]` ×3).
  - `burmic` (`contributing_node_ids`: `hillburmish:AchangLongchuan`, `hillburmish:Rangoon`, `hillburmish:Xiandao`): e.g. call `#3` flagged left-context `ʔ` separating `csp-81716147b3c55f9f12f0a27c` (`["⁵⁵", "⁵⁵", "²²"]`, support `10`, `0/16` with `ʔ`) from `csp-c8133ab7f0b3db070f9d56eb` (`["⁵⁵", "⁵⁵", "⁴"]`, support `8`, `8/16` with `ʔ`, top left neighbors `["ʔ", "ʔ", "ʔ", "ʔ"]` ×6, `["p", "p", "ʔ"]` ×2).
  - `proto_burmish` (`contributing_node_ids`: `maruic`, `burmic`): e.g. call `#4` flagged right-context `#` separating `csp-d5d25aa24477f6a1ec365bfc` (`["⁵⁵", null]`, support `23`, `5/27` with `#`) from `csp-d178eacbe37012c1302be3d2` (`["⁵⁵", "⁴"]`, support `8`, `7/27` with `#`) and `csp-1c8fba989f7686477c56e144` / `csp-cf6c919ce39bbafc88ce1f67` (`right` token `⁴`).
- **What Actually Drove the `R06` Contrast Jump (`proto_burmish` `0.4060 -> 0.5401`, `burmic` `0.3913 -> 0.5162`):**
  Because `0` conditioned claims (`conditioning != None`) and `0` `phoneme_classes` were written in `B09` Burmish, the `R06` contrast leap cannot be attributed to `P2-Slim` conditioned splits. Instead, the 5-regime `$0` counterfactual replay isolates the exact drivers:
  1. **`burmic` (`0.3913 -> 0.5162`, `+0.1250`):** Under `single_winner_none` (`0.4929`, already `+0.1017` over `B08`'s `0.3913`), `burmic`'s `P4a` coverage (`70` claims / `148` sets / `188` rules vs `B08`'s `48` / `127` / `156`; `29` proto-phonemes vs `25`, restoring tone `*⁴` and distinct aspirated/voiceless stops and nasals) eliminated cross-phoneme mergers (`P: 0.4286 -> 0.5868`, `R: 0.3599 -> 0.4250`). Switching to `cladistic_tie` (`p3_cladistic_tie` `0.5170`, `b09_cladistic_tie` `0.5162`) added another **`+0.0214`** over `p3_norm_soft_res` (`0.4949`).
  2. **`proto_burmish` (`0.4060 -> 0.5401`, `+0.1340`):** Under `single_winner_none`, `proto_burmish` starts at `0.3850` (`P=0.4745`, `R=0.3239`). Propagating `maruic` (`53/54`) and `burmic` (`54/54`) beams via `p3_norm_soft_res` jumps `R06 F1` by **`+0.1193`** to `0.5043` (`P=0.5622`, `R=0.4572`). Enabling `peripheral_residue_policy="cladistic_tie"` (`p3_cladistic_tie`) adds **`+0.0287`** (`0.5043 -> 0.5330`), and `b09_cladistic_tie` (`k=3` survey + `g<=1` + live assembly) adds **`+0.0071`** to reach **`0.5401`** (`P=0.6053`, `R=0.4875`).
  3. **Remaining `P2-Slim` headroom:** The `oracle_context_free` (`0.4896` NED) -> `oracle_contextual` (`0.2926` NED) gap remains completely untapped in live Burmish because the agent continued to supply `directionality_rationale` on unconditioned claims rather than authoring conditioned splits or `$CLASS_ID` natural classes.

### 3.3 Wave 2 Peripheral Spans & Dispositions (`P3`)

- **Policy & `base_hypothesis_id` Incremental Patching:** All 3 nodes used `residue_policy="retain_from_witness"` (harness runtime `peripheral_residue_policy="cladistic_tie"`), and all 3 actively used `base_hypothesis_id` incremental patching in `test_proto_assembly` (`maruic`: `1` call; `burmic`: `4` calls; `proto_burmish`: `2` calls).
- **`peripheral_spans` (`pspan-*`) Surfaced:**
  - `maruic`: `48 -> 42 -> 42` `pspan-*` entries surfaced in `assembly_provenance.concepts`, with `outgroup_available=True` and `5` outgroup-attested spans (`863` `pspan-321b85e5b78d` Bola `a³¹+`, `pspan-1af2be0e6dc9` Maru `a³¹+`; `1583` `pspan-02b79b021be2` Lashi `+nuʔ³¹`; `3549` `pspan-7ee3b28afb44` Atsi `+sut⁵⁵`; `406` `pspan-b75bdd67b27b` Atsi `+pʰo⁵⁵`).
  - `burmic`: `39` `pspan-*` entries surfaced across all `5` post-empty `test_proto_assembly` calls (`outgroup_available=True`, `7` outgroup-attested spans across `406`, `3549`, `863`, `1583`).
  - `proto_burmish`: `26 -> 28 -> 28` `pspan-*` entries surfaced (`outgroup_available=False` at root).
- **`span_dispositions` & `cladistic_tie` Impact:** `proto_burmish` committed **`3` explicit `span_dispositions`** (`action="drop"` on `272` `pspan-15cd83a2968d` [`a-m-⁵⁵-m-i-⁵⁵-+`], `3424` `pspan-90fad016de51` [`m-ʃ-ɛ̃-³¹-+`], `1223` `pspan-7c9659136492` [`n-k-⁵⁵-n-a̱-k-⁵⁵-+`]) and `0` `residue_dispositions`. Notably, those 3 `pspan-*` IDs came from preview `#20` (`currently_emitted=True`), whereas preview `#31` simultaneously added `14` `shared_claims` (`134 -> 181` covered sets), shifting those spans to `currently_emitted=False` under `cladistic_tie` with updated span hashes (`pspan-230973819f9a`, `pspan-dd64df14187e`, `pspan-39e974258bfc`). Even so, `cladistic_tie` cleanly demoted those prefix/suffix spans below the bare root at rank 1 on all three concepts compared to `B08`:
  - `272`: `B08` `tam⁵⁵+ȵap⁵⁵ap³¹` (`0.8703`) -> `B09` **`hȵap³¹`** (`0.2274`, `am⁵⁵mi⁵⁵+hȵap³¹` demoted to rank 3 `0.2272`).
  - `3424`: `B08` `mʐau³¹+pʰak³⁵` (`0.9500`) -> `B09` **`ẽ⁵¹`** (`0.2865`, `mʃɛ̃³¹+ẽ⁵¹` demoted to rank 2 `0.2854`).
  - `1223`: `B08` `ȵ̥a⁵⁵+lum³¹` (`1.0000`) -> `B09` **`n̥a⁵³`** (`0.2363`, `nk⁵⁵na̱k⁵⁵+n̥a⁵³` and `+lum³¹` demoted to ranks 2–4).

### 3.4 Wave 1 (`P4a`, `P0`, `P1`) Live Telemetry

- **`P4a` (`SharedCorrespondenceClaim` Auto-Expansion):** All 3 nodes relied heavily on `member_set_ids=None` auto-expansion (`163` preview claims at `maruic`, `73` at `burmic`, `48` at `proto_burmish`; `0` `exclude_set_ids` used). At `maruic`, `88` `approved_shared_claims` auto-expanded to **`355` committed sets** (`827` column bindings, `126` derived rules) in just **`11` turns**, cutting `unaccounted_column_rate` nearly in half from `79.97%` (`B08`) to **`40.31%`** (`210/521`).
- **`P0` (`split_cognate_concepts`):** Surfaced automatically in `summarize_correspondences` (`11` split concepts at `maruic`, `10` at `burmic`, `10` at `proto_burmish`); `0` explicit `split_cognate_concepts`, `segment_morphemes`, or `realign` tool calls were issued (`alignment_overlay_id = None`, `segmentation_overlay_id = None`).
- **`P1` (`survey_child_beam_top_k=3`, `max_group_deviations=1`):** At `proto_burmish`, capping child beam survey expansion at `top_k=3` reduced survey candidate tuples by **`-45.2%`** from `789` (`8,225` projected columns) in `B08` to **`432` tuples (`6,198` projected columns across `804` local `csu-*` sets and `262` `csp-*` patterns)**. `test_rule_cascade` was not called (`0` calls), while `get_alignments` was called `5` times (`1` at `burmic`: `30,407` bytes; `4` at `proto_burmish`: `5,481`, `20,232`, `2,976`, `2,989` bytes; `candidate_mode` left unset/default).

### 3.5 Multi-Level Beam Structure & `R07` Critic Audit (`0` Defects)

| Node | `B09` Critic Defects | `B09` Witness (`retain_from_witness`) | Multi-Cand Concepts (`>1` / 54) | Total Beam Cands | Survey Tuples (`B08 -> B09`) | `B09` Unaccounted Cols | `B09` `shared_claims` / `sets` / `rules` | Explicit `conditioning` |
|---|---:|---|---:|---:|---:|---:|---|---:|
| `maruic` | **0** | `hillburmish:Maru` | **53** (`231` cands) | `231` | `91 -> 67` (`1,618` cols) | `210/521` (`40.31%`) | `88` / `355` / `126` (`25` phonemes) | `0` |
| `burmic` | **0** | `hillburmish:Rangoon` | **54** (`259` cands) | `259` | `57 -> 57` (`872` cols) | `342/489` (`69.94%`) | `70` / `148` / `188` (`29` phonemes) | `0` |
| `proto_burmish` | **0** | `burmic` | **54** (`269` cands) | `269` | **`789 -> 432`** (`6,198` cols) | `277/426` (`65.02%`) | `45` / `187` / `80` (`26` phonemes) | `0` |
| **Total** | **`0`** | `0` silent drops, `0` outgroup FPs | — | **`759`** | — | `829/1,436` (`57.73%`) | **`203` / `690` / `394`** | **`0`** |

---

## 4. 5-Way Accuracy Progression (`B04` -> `B07` -> `B08` -> `B09`) & `$0` Replay

### 4.1 5-Way Evaluation Table (`tones_preserved = true`)

| Target & Metric | `B04` Live | `B07` Live | `B07` `$0` `P3` Replay | `B08` Live (`P3`) | **`B09` Live (`W1+W2`)** | Deterministic `context_free` / `contextual` Oracle |
|---|---:|---:|---:|---:|---:|---:|
| **`proto_burmish` (`N = 54` validated)** | | | | | | |
| Full `top_exact` / `beam_exact` | `0/54` / `0/54` | `0/54` / `0/54` | `0/54` / `0/54` | `0/54` / `0/54` | `0/54` / **`2/54` (`3.70%`)** | `7/54` / `15/54` · `16/54` / `26/54` |
| `mean_top_ned` | `0.7681` | `0.7544` | `0.7436` | `0.7371` | **`0.6971` (`0.697068`)** | `0.4896` · `0.2926` |
| `mean_beam_ned` | `0.7681` | `0.7544` | `0.6740` | `0.6613` | **`0.6067` (`0.606738`)** | `0.2958` · `0.1784` |
| `segment_only_top_exact` (`task01-v1`) | `3/54` (`5.56%`) | `2/54` (`3.70%`) | `4/54` (`7.41%`) | `6/54` (`11.11%`) | **`8/54` (`14.81%`)** | — |
| `segment_only_beam_exact` (`task01-v1`) | `3/54` (`5.56%`) | `2/54` (`3.70%`) | `8/54` (`14.81%`) | `10/54` (`18.52%`) | **`11/54` (`20.37%`)** | — |
| `mean_segment_only_top_ned` / `beam_ned` | `0.6962` / `0.6962` | `0.6649` / `0.6649` | `0.6494` / `0.5778` | `0.6383` / `0.5604` | **`0.5924` / `0.4977`** | — |
| `R06 corpus_bcubed_f1` (`P` / `R`) | `0.4252` (`0.4566` / `0.3978`) | `0.4069` | `0.4177` | `0.4060` (`0.4262` / `0.3877`) | **`0.5401` (`0.6053` / `0.4875`)** | — |
| `cognate_unit_exact` | `0/53` | `0/54` | — | `0/54` | `0/54` | — |
| **`burmic` (`N = 37` Old Burmese proxy)** | | | | | | |
| Full `top_exact` / `beam_exact` | `0/37` / `0/37` | `0/37` / `0/37` | `0/37` / `1/37` (`2.70%`) | `0/37` / `1/37` (`2.70%`) | **`1/37` (`2.70%`) / `2/37` (`5.41%`)** | `11/37` / `15/37` · `10/37` / `17/37` |
| `mean_top_ned` / `mean_beam_ned` | `0.7501` / `0.7501` | `0.7541` / `0.7541` | `0.7541` / `0.6663` | `0.7422` / `0.6556` | **`0.6618` / `0.5876`** | `0.3710` / `0.200` · `0.3125` / `0.1968` |
| `segment_only_top_exact` / `beam_exact` | `1/37` / `1/37` | `0/37` / `0/37` | `0/37` / **`3/37`** | `0/37` / `2/37` (`5.41%`) | **`2/37` (`5.41%`) / `3/37` (`8.11%`)** | — |
| `mean_segment_only_top_ned` / `beam_ned` | `0.6431` / `0.6431` | `0.6488` / `0.6488` | `0.6488` / `0.5752` | `0.6257` / `0.5649` | `0.6394` / **`0.5421`** | — |
| `R06 corpus_bcubed_f1` (`P` / `R`) | `0.4164` (`0.4531` / `0.3851`) | `0.3801` | `0.3801` | `0.3913` (`0.4286` / `0.3599`) | **`0.5162` (`0.6070` / `0.4491`)** | — |
| `cognate_unit_exact` | `0/37` | `0/37` | — | `0/37` | `0/37` | — |

- *(Note on `cognate_unit_exact` on `burmic 1382`: `burmic 1382` achieved an exact full-symbol top-1 match `*ap⁴` vs gold `ap⁴`, yet `cognate_unit_exact = False` because `burmic` carries cognate unit `hillburmish:930` whereas the Old Burmese proxy target carries `hillburmish:932`.)*
- **Deterministic ceilings (`oracle_assembly`):** `proto_burmish` `42/54 = 77.78%` (`NED 0.0704`), `burmic` `25/37 = 67.57%` (`NED 0.0900`), `selection_bar_exact = 0` (`outside_selection_beam_hits = 2` on `proto_burmish`: `1350`, `1442`).

### 4.2 Exact Full-Symbol & Segment-Only Hit Roster (`B09` Live)

- **`proto_burmish` Full-Symbol Beam-5 Exact Hits (`2/54 = 3.70%` — first in series!):**
  1. `1350`: `*mjuk⁴` (`rank 4`, `p = 0.0315`; rank 1 `*mjuk³¹` `0.7745`) vs gold `mjuk⁴` (`outside_selection_beam_hit`)
  2. `1442`: `*jap⁴` (`rank 4`, `p = 0.0373`; rank 1 `*jap³¹` `0.7174`) vs gold `jap⁴` (`outside_selection_beam_hit`)
- **`proto_burmish` Segment-Only Top-1 Exact Hits (`8/54 = 14.81%`, `+2` vs `B08`):**
  1. `1309`: `*mi⁵⁵` (`p = 0.3017`) vs gold `ne²` / `mi²`
  2. `1350`: `*mjuk³¹` (`p = 0.7745`; full exact `*mjuk⁴` rank 4) vs gold `mjuk⁴`
  3. `1392`: `*ʃan³⁵` (`p = 0.4586`) vs gold `ˀsan²` / `ʃan²`
  4. `1401`: `*ʃuk⁵⁵` (`p = 0.4000`, **new vs `B08`** `ʂoʔ⁵⁵ʔ⁵⁵`) vs gold `ˀsuk⁴` / `ʃuk⁴` / `ʃok⁴`
  5. `1441`: `*jaŋ⁵¹` (`p = 0.2990`, **new vs `B08`** `ʈʂam⁵⁵³¹`) vs gold `ˀjaŋ¹` / `jaŋ¹` / `daŋ²` / `dʒam¹`
  6. `1442`: `*jap³¹` (`p = 0.7174`; full exact `*jap⁴` rank 4) vs gold `jap⁴`
  7. `749`: `*waŋ⁵¹` (`p = 0.8208`, **new vs `B08`** `vɔŋ³¹`) vs gold `waŋ¹`
  8. `81`: `*lam⁵¹` (`p = 0.9612`) vs gold `lam¹`
- **`proto_burmish` Additional Segment-Only Beam-5 Exact Hits (`+3` -> `11/54 = 20.37%`):**
  9. `1209`: `*ŋa⁵¹` (`rank 2`, `p = 0.3835`) vs gold `ŋa¹`
  10. `156`: `*nɛ⁵¹` (`rank 3`, `p = 0.1667`), `*ne⁵¹` (`rank 4`, `p = 0.1667`) vs gold `ne¹` / `nɛ¹`
  11. `hillburmish:1485_cry`: `*ŋu⁵¹` (`rank 4`, `p = 0.0696`) vs gold `ŋu¹`
  - *(Lost from `B08` seg-beam: `1225` shifted `ni³¹ -> na⁵³`, `759` shifted `ŋui³¹ -> ŋwe⁵¹`.)*
- **`burmic` Proxy Exact Hits (`1/37` full top-1, `2/37` full beam-5, `2/37` seg-top, `3/37` seg-beam):**
  - Full top-1 & beam exact: `1382` `*ap⁴` (`rank 1`, `p = 0.8261` vs `B08` `ap⁵⁵ap⁵⁵`; gold `ap⁴`), `254` `*kap⁴` (`rank 4`, `p = 0.0169`; gold `kap⁴`).
  - Additional segment-only top-1 exact: `156` `*ni⁵¹` (`rank 1`, `p = 0.4872`, also `*ni²²` rank 3, `*ni⁵⁵` rank 4 vs gold `ni`).

### 4.3 `assembly_provenance_target_join` & 5-Regime `$0` Counterfactual Replay

- **`assembly_provenance_target_join` (`1.0` miss precision on both targets):**
  - `proto_burmish` (`54` top misses / `0` top hits): `provenance_flagged_any = 35/54` (`64.81%` miss recall), `structural_locus_any = 29/54` (`53.70%`), `single_clade_passthrough = 2/54` (`3.70%`: `1055`, `1710`), `peripheral_single_witness = 0/54`, `multi_witness_uncommitted_mix = 14/54` (`25.93%`), `uncommitted_multi_witness_core = 26/54` (`48.15%`).
  - `burmic` (`36` top misses / `1` top hit `1382`, `hit_flag_rate = 0.0`): `provenance_flagged_any = 25/36` (`69.44%` miss recall), `structural_locus_any = 24/36` (`66.67%`), `single_clade_passthrough = 2/36` (`5.56%`: `1710`, `2106`), `peripheral_single_witness = 2/36` (`5.56%`: `1710`, `2106`), `multi_witness_uncommitted_mix = 21/36` (`58.33%`), `uncommitted_multi_witness_core = 20/36` (`55.56%`).
- **5-Regime `$0` `counterfactual_tied_beam_replay` on `B09`:**

| Replay Regime | `rebound_nodes` | Multi-Cand (`m`/`b`/`p`) | `proto_burmish` Full (`top`/`beam`) | `proto_burmish` NED (`top`/`beam`) | `proto_burmish` Seg (`top`/`beam`) | `proto_burmish` `R06 F1` (`P`/`R`) | `burmic` Full (`top`/`beam`) | `burmic` `R06 F1` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `single_winner_none` | `proto_burmish` (`187` sets) | `12 / 11 / 17` | `0/54` / `0/54` | `0.7508` / `0.7304` | `6/54` / `6/54` | `0.3850` (`0.4745` / `0.3239`) | `1/37` / `1/37` | `0.4929` |
| `tied_beam_0_5` | `proto_burmish` (`187` sets) | `12 / 11 / 17` | `0/54` / `0/54` | `0.7508` / `0.7304` | `6/54` / `6/54` | `0.3850` (`0.4745` / `0.3239`) | `1/37` / `1/37` | `0.4929` |
| `p3_norm_soft_res` | `proto_burmish` (`187` sets) | `53 / 54 / 54` | `0/54` / `2/54` | `0.7017` / `0.6105` | `7/54` / `11/54` | `0.5043` (`0.5622` / `0.4572`) | `1/37` / `2/37` | `0.4949` |
| `p3_cladistic_tie` | `proto_burmish` (`187` sets) | `53 / 54 / 54` | `0/54` / `2/54` | `0.7017` / `0.6092` | `7/54` / `11/54` | `0.5330` (`0.5901` / `0.4859`) | `1/37` / `2/37` | **`0.5170`** |
| **`b09_cladistic_tie` (live)** | **`{}` (none)** | **`53 / 54 / 54`** | `0/54` / **`2/54`** | **`0.6971` / `0.6067`** | **`8/54` / `11/54`** | **`0.5401`** (`0.6053` / `0.4875`) | **`1/37` / `2/37`** | `0.5162` |

- `live_beam_matches_b09_cladistic_tie_replay == True` across `maruic`, `burmic`, and `proto_burmish` (`rebound_nodes == {}`), confirming exact bit-for-bit parity between live `B09` execution and the offline `$0` `b09_cladistic_tie` replay.
