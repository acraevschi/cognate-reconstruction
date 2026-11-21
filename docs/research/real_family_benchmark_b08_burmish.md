# Session B08 — Full-Tree Live Burmish Benchmark (`gemini/gemini-3.8-flash` under `stored-hypothesis` + Live Multi-Level `P3` Beam Policy)

- **Date:** 2026-11-21
- **Stage:** `B08`
- **Experiment ID:** `b08-burmish-gemini-benchmark`
- **Experiment Directory:** `runs/experiments/b08-burmish-gemini-benchmark/`
- **Run Directory & ID:** `runs/experiments/b08-burmish-gemini-benchmark/runs/burmish-gemini/` (`b08-burmish-gemini`; `maruic`: `trajectory-a60070dd-fb8e-4fe6-a190-e52247147e30`, `burmic`: `trajectory-9bd49827-3e94-4cee-a037-98dc6280524d`, `proto_burmish`: `trajectory-4cf3c570-5cb0-4403-8f5e-ae7ddad4123a`)
- **Machine Results:** [`real_family_benchmark_b08_burmish_results.json`](real_family_benchmark_b08_burmish_results.json) (prior baselines: [`real_family_benchmark_b07_burmish.md`](real_family_benchmark_b07_burmish.md), [`real_family_benchmark_b07_burmish_results.json`](real_family_benchmark_b07_burmish_results.json), [`real_family_benchmark_b04_burmish.md`](real_family_benchmark_b04_burmish.md))
- **Git Provenance (`HEAD`):** `33be48463c6fd1e874ee112bf032bc4b4ddeb824` on `main` (`dirty_paths = []`, `tracked_diff_sha256 = e3b0c44298fc1c14…`, `source_manifest_sha256 = 09980163ed94eef3…`, `manifest_sha256 = ae1b7aaba32e1513…`, `configuration_sha256 = ed1f079640a5a682…`)
- **Model & Protocol:** `gemini/gemini-3.8-flash` (`--preset gemini --reasoning-effort medium`, `temperature = 1.0`, `max_tokens = 49152`, `--inventory-protocol stored-hypothesis`, `--compaction-watermark-tokens 256000` [`effective_low_watermark_tokens = 166400`], `tied_confidence_threshold = None`, `--normalize-column-outcomes --soft-unequal-alternatives --expand-single-unit-residue-ties` [`p3_norm_soft_res` live], `--report-extension assembly_provenance --report-extension context_association`)

---

## 1. Executive Summary (`B04` -> `B07` -> `B08` Burmish)

`B08` promoted the `p3_norm_soft_res` beam policy (`--normalize-column-outcomes`, `--soft-unequal-alternatives`, `--expand-single-unit-residue-ties`, with `tied_confidence_threshold = None`) from offline `$0` replay in `B07` into **live multi-level post-order execution** across the 3-node Burmish phylogeny (`maruic -> burmic -> proto_burmish`; `54` validated `proto_burmish` root concepts, `37` Old Burmese `provisional_proxy` concepts, `units-v2` partial cognacy, `tones_preserved = true`) on clean `HEAD` (`33be484`).

1. **Full `3/3` Completion at `-31.9%` Lower Cost vs `B04` and `-14.9%` vs `B07` (`$2.5897` Cached):**
   - **Stage 1 (`maruic` gate):** Committed cleanly in `22` turns (`350.86 s` launcher wall / `349.99 s` node span) at **`$0.666764` cached-adjusted** (`$2.405480` uncached table; `84.70%` [`84.6952%`] cache hit), `1` failed tool call (`no-op-rule` on `test_sound_law(dsl="k > k")`), and **`0` critic defects** (`usable = True`).
   - **Full 3-Node Run (`Stage 1 + Stage 2 --resume`):** Committed all `3/3` nodes without fallback or output truncation (`76` turns / `76` provider requests / `76` tool calls across `1,135.50 s` launcher wall [`1,133.61 s` journal elapsed]) for **`US$2.589678` (`$2.5897`) cached-adjusted spend** (`-31.87%` vs `B04`'s `$3.8010`, `-14.91%` vs `B07`'s `$3.0436`) and `$9.426582` uncached table cost.
   - **Cache Hit & Bounded Compaction:** Prompt-cache hit rate climbed to **`84.03%` (`84.0320%`, `10,128,746 / 12,053,436` input tokens)**—up `+15.97 pp` vs `B04` (`68.06%`) and `+2.51 pp` vs `B07` (`81.52%`). Peak prompt size stayed bounded at **`271,570` tokens** (`burmic`), with `6` watermark triggers compacting `28` tool results (`6` previews + `22` read-only pages, `deferred_compaction_count = 0`, `repeat_guard_hits = 0`).
2. **Zero `R07` Critic Defects (`0/0/0`) & Exact Live-to-P3 Beam Match Across All `3` Nodes:**
   - Total `R07` critic defects remained **`0` across all `3` nodes** (`0/0/0`: `0` `uninspected_outgroup_citation`, `0` `silent_residue_drop_truncation`, `0` `unit_provenance_loss`, `0` `identity_confidence_length_bias`, `0` `upstream_tie_collapse_majority`).
   - In `B08`'s `$0` `counterfactual_tied_beam_replay`, **`live_beam_matches_p3_replay == True` on all `3` nodes** (`maruic = 41`, `burmic = 48`, `proto_burmish = 51` multi-candidate concepts out of `54`), confirming live execution and offline `p3_norm_soft_res` assembly agree bit-for-bit across all 3 nodes.
3. **4-Way Accuracy Progression (`B04` -> `B07 Live` -> `B07 $0 P3 Replay` -> `B08 Live`):**
   - **`proto_burmish` (`N = 54` validated target):**
     - `mean_top_ned`: **`0.7681 -> 0.7544 -> 0.7436 -> 0.7371`** (`0.737125`)
     - `mean_beam_ned`: **`0.7681 -> 0.7544 -> 0.6740 -> 0.6613`** (`0.661280`)
     - `segment_only_top_exact` (`task01-v1`): **`3/54 -> 2/54 -> 4/54 -> 6/54` (`11.11%`)** (`1309` `*mi³⁵`, `1350` `*mjuk³¹`, `1392` `*ʃan³⁵`, `1442` `*jap³¹`, `759` `*ŋui³¹`, `81` `*lam³¹`)
     - `segment_only_beam_exact` (`task01-v1`): **`3/54 -> 2/54 -> 8/54 -> 10/54` (`18.52%`)**, with **`mean_segment_only_beam_ned = 0.5604`** (`0.560354`)
     - `R06 corpus_bcubed_f1`: **`0.4252 -> 0.4069 -> 0.4177 -> 0.4060`** (`0.406048`)
   - **`burmic` (`N = 37` Old Burmese `provisional_proxy`):**
     - Full-symbol `beam_exact`: **`0/37 -> 0/37 -> 1/37 -> 1/37` (`2.70%`)** (`254` `*kap⁴` at rank 5 vs gold `kap⁴`)
     - `mean_beam_ned`: **`0.7501 -> 0.7541 -> 0.6663 -> 0.6556`** (`0.655609`); `R06 F1`: **`0.4164 -> 0.3801 -> 0.3801 -> 0.3913`** (`0.391265`).
4. **Key Scientific Finding — Live Multi-Level `P3` Beam Propagation Beats Post-Hoc `$0` `P3` Replay:**
   - Live `B08` outperforms `B07`'s post-hoc `$0` `p3_norm_soft_res` replay on every segmental and NED metric at the root (`6/54` vs `4/54` seg-top exact, `10/54` vs `8/54` seg-beam exact, `0.7371` vs `0.7436` top NED, `0.6613` vs `0.6740` beam NED, `0.5604` vs `0.5778` seg-beam NED).
   - **Mechanism:** Because `maruic` (`41` multi-candidate concepts) and `burmic` (`48` multi-candidate concepts) emitted 5-candidate beams **before** `proto_burmish` ran, `proto_burmish` actively surveyed and aligned **`789` candidate tuples (`8,225` projected columns across `832` `csu-*` sets / `254` `csp-*` patterns)** vs only **`76` tuples (`1,436` projected columns across `691` sets / `154` patterns)** in `B07` (`10.4×` more cross-clade tuple alignments).

---

## 2. Head-to-Head Operational, Cost, & Hygiene Comparison (`B04` vs `B07` vs `B08`)

| Metric | `B08` `maruic` | `B08` `burmic` | `B08` `proto_burmish` | **`B04` Total** | **`B07` Total** | **`B08` Total** | **Delta (`B08 - B07`)** | **Delta (`B08 - B04`)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Turns / Tool calls** | 22 / 22 | 19 / 19 | 35 / 35 | 62 / 62 | 75 / 75 | **76 / 76** | `+1 / +1` | `+14 / +14` |
| **Failed tool calls** | 1 | 0 | 1 | 4 | 1 | **2** | `+1` | `-2` |
| **Watermark triggers** | 1 | 3 | 2 | 10 | 7 | **6** | `-1` | `-4` |
| **Compacted results (prev / RO)** | 7 (2 / 5) | 9 (2 / 7) | 12 (2 / 10) | 20 (9 / 11) | 35 (8 / 27) | **28 (6 / 22)** | `-7` | `+8` |
| **Peak input tokens** | 239,927 | **271,570** | 244,528 | 336,297 | 257,258 | **271,570** | `+14,312 (+5.6%)` | `-64,727 (-19.2%)` |
| **Total input tokens** | 3,041,346 | 3,172,515 | 5,839,575 | 11,978,782 | 12,164,235 | **12,053,436** | `-110,799 (-0.9%)` | `+74,654 (+0.6%)` |
| **Cached input tokens** | 2,575,875 | 2,392,236 | 5,160,635 | 8,153,319 | 9,916,434 | **10,128,746** | `+212,312` | `+1,975,427` |
| **Cache hit rate** | 84.70% | 75.41% | **88.37%** | 68.06% | 81.52% | **84.03%** | **`+2.51 pp`** | **`+15.97 pp`** |
| **Output tokens (reasoning)** | 33,192 (22,496) | 39,744 (29,138) | 30,132 (21,570) | 85,438 (51,587) | 163,734 (102,383) | **103,068** (73,204) | `-60,666 (-37.1%)` | `+17,630 (+20.6%)` |
| **Node span / elapsed (s)** | 349.99 | 396.05 | 387.21 | 942.24 (wall 944.29) | 1,408.13 (wall 1,409.89) | **1,133.61** (wall **1,135.50**) | **`-274.52 s`** | `+191.37 s` |
| **Uncached table USD** | $2.405480 | $2.528426 | $4.492676 | $9.304479 | $9.737179 | **$9.426582** | `-$0.310597` | `+$0.122103` |
| **Cached-adjusted USD** | **$0.666764** | **$0.913667** | **$1.009248** | $3.800989 | $3.043586 | **$2.589678** | **`-$0.453908 (-14.9%)`** | **`-$1.211311 (-31.9%)`** |

---

## 3. Tool Discipline, Multi-Level `P3` Beam Propagation, & Critic / Inventory Audit

### 3.1 Tool Usage & `search_forms` Adoption

| Tool | `B04` Total | `B07` Total | `B08` `maruic` | `B08` `burmic` | `B08` `proto_burmish` | `B08` Total |
|---|---:|---:|---:|---:|---:|---:|
| `list_available_nodes` | 3 | 3 | 1 | 1 | 1 | **3** |
| `get_node_reconstruction` | 0 | 3 | 0 | 1 | 2 | **3** |
| `summarize_correspondences` | 21 | 37 | 7 | 8 | 21 | **36** |
| `get_alignments` | 6 | 3 | 3 | 1 | 1 | **5** |
| `search_forms` | 0 | 5 | 1 | 2 | 1 | **4** |
| `test_proto_assembly` | 22 (2 err) | 18 (1 err) | 7 | 5 | 7 (1 err) | **19 (1 err)** |
| `polarize` | 5 (1 err) | 2 | 0 | 0 | 0 | **0** |
| `test_sound_law` | 2 (1 err) | 1 | 2 (1 err) | 0 | 0 | **2 (1 err)** |
| `list_concepts` | 0 | 0 | 0 | 0 | 1 | **1** |
| `commit_reconstruction` | 3 | 3 | 1 | 1 | 1 | **3** |

- `maruic` called `search_forms(concept_ids=["1007", "2774", "2905", "3549"], scope="available_tree", limit=100)` and `test_sound_law` twice (recovering immediately after a `no-op-rule` rejection on `k > k`, then testing `ɔ̃ > a ŋ` on `Bola`).
- `burmic` called `search_forms` twice (12 concepts `scope="available_tree"` `limit=200`, and `3549`/`1007` `scope="active_children"` `limit=50`).
- `proto_burmish` called `search_forms(node_ids=["maruic", "burmic"], concept_ids=["1209", "1221", "1007"])`, `list_concepts(scope="active_children")`, and repaired a single `unknown-correspondence-set` preview error immediately.

### 3.2 Multi-Level `P3` Beam Structure, Report Extensions, & `R07` Critic Audit (`0` Defects)

| Node | `B08` Critic Defects | `B08` Witness (`retain_from_witness`) | Multi-Cand Concepts (`>1` / 54) | Total Beam Cands | Survey Tuples (`B07 -> B08`) | `B08` Unaccounted Cols | `B08` `shared_claims` / `sets` / `rules` | Explicit `environment` |
|---|---:|---|---:|---:|---:|---:|---|---:|
| `maruic` | **0** | `hillburmish:Maru` | **41** (`193` cands) | `193` | `91 -> 91` | `471/589` (`79.97%`) | `40` / `119` / `83` (`24` phonemes) | `0` |
| `burmic` | **0** | `hillburmish:AchangLongchuan` | **48** (`214` cands) | `214` | `57 -> 57` | `411/537` (`76.54%`) | `48` / `127` / `156` (`25` phonemes) | `0` |
| `proto_burmish` | **0** | `burmic` | **51** (`226` cands) | `226` | **`76 -> 789`** (`8,225` cols) | `325/444` (`73.20%`) | `28` / `154` / `30` (`26` phonemes) | `0` |
| **Total** | **`0`** | `0` silent drops, `0` outgroup FPs | — | **`633`** | — | `1,207/1,570` (`76.88%`) | **`116` / `400` / `269`** | **`0`** |

- Across `B08`, `context_association_pairs` fired on `36` calls (`35` + `14` + `30` = `79` pair entries; `13->8`, `5->4`, `9->1` unique `csp-*` patterns surfaced vs committed), and `assembly_provenance.uncommitted_patterns` fired on `18` `test_proto_assembly` calls (`33->9`, `18->3`, `24->8` `csp-*` patterns surfaced vs committed). Like `B07`, **zero (`0`) explicit `environment` / `context_rules` splits** were written across all `116` `approved_shared_claims` and `269` `derived_rules`.
- Unlike `B07` (`B07` committed `220` unconditioned claims / `761` sets that occasionally merged conditioned tonal splits), `B08` committed `116` high-confidence claims (`399` claim member sets + `1` direct choice = `400` committed sets) and relied on live `P3` normalization + soft unequal alternatives + single-unit residue expansion to propagate `41 -> 48 -> 51` multi-candidate concept beams upward without collapsing unresolved variation prematurely.

---

## 4. 4-Way Accuracy Progression (`B04` -> `B07 Live` -> `B07 $0 P3 Replay` -> `B08 Live`) & `$0` Replay

### 4.1 4-Way Evaluation Table (`tones_preserved = true`)

| Target & Metric | `B04` Live | `B07` Live | `B07` `$0` `P3` Replay | **`B08` Live (`P3`)** | Deterministic `context_free` Oracle |
|---|---:|---:|---:|---:|---:|
| **`proto_burmish` (`N = 54` validated)** | | | | | |
| Full `top_exact` / `beam_exact` | `0/54` / `0/54` | `0/54` / `0/54` | `0/54` / `0/54` | `0/54` / `0/54` | `7/54` / `15/54` |
| `mean_top_ned` | `0.7681` (`0.768140`) | `0.7544` (`0.754355`) | `0.7436` (`0.743553`) | **`0.7371` (`0.737125`)** | `0.4896` |
| `mean_beam_ned` | `0.7681` (`0.768140`) | `0.7544` (`0.754355`) | `0.6740` (`0.673990`) | **`0.6613` (`0.661280`)** | `0.2958` |
| `segment_only_top_exact` (`task01-v1`) | `3/54` (`5.56%`) | `2/54` (`3.70%`) | `4/54` (`7.41%`) | **`6/54` (`11.11%`)** | — |
| `segment_only_beam_exact` (`task01-v1`) | `3/54` (`5.56%`) | `2/54` (`3.70%`) | `8/54` (`14.81%`) | **`10/54` (`18.52%`)** | — |
| `mean_segment_only_top_ned` / `beam_ned` | `0.6962` / `0.6962` | `0.6649` / `0.6649` | `0.6494` / `0.5778` | **`0.6383` / `0.5604`** | — |
| `R06 corpus_bcubed_f1` (`P` / `R`) | **`0.4252`** | `0.4069` | `0.4177` | `0.4060` (`0.4262` / `0.3877`) | — |
| **`burmic` (`N = 37` Old Burmese proxy)** | | | | | |
| Full `top_exact` / `beam_exact` | `0/37` / `0/37` | `0/37` / `0/37` | `0/37` / **`1/37` (`2.70%`)** | `0/37` / **`1/37` (`2.70%`)** | `11/37` / `15/37` |
| `mean_top_ned` / `mean_beam_ned` | `0.7501` / `0.7501` | `0.7541` / `0.7541` | `0.7541` / `0.6663` | **`0.7422` / `0.6556`** | `0.3710` / `0.1997` |
| `segment_only_top_exact` / `beam_exact` | `1/37` / `1/37` | `0/37` / `0/37` | `0/37` / **`3/37`** | `0/37` / `2/37` (`5.41%`) | — |
| `mean_segment_only_top_ned` / `beam_ned` | `0.6431` / `0.6431` | `0.6488` / `0.6488` | `0.6488` / `0.5752` | **`0.6257` / `0.5649`** | — |
| `R06 corpus_bcubed_f1` (`P` / `R`) | **`0.4164`** | `0.3801` | `0.3801` | `0.3913` (`0.4286` / `0.3599`) | — |

### 4.2 Exact Segment-Only & Full-Symbol Hit Roster (`B08` Live)

- **`proto_burmish` Segment-Only Top-1 Exact Hits (`6/54 = 11.11%`):**
  1. `1309`: `*mi³⁵` vs gold `ne²` / `mi²`
  2. `1350`: `*mjuk³¹` vs gold `mjuk⁴`
  3. `1392`: `*ʃan³⁵` vs gold `ˀsan²` / `ʃan²`
  4. `1442`: `*jap³¹` vs gold `jap⁴`
  5. `759`: `*ŋui³¹` vs gold `ŋui¹`
  6. `81`: `*lam³¹` vs gold `lam¹`
- **`proto_burmish` Additional Segment-Only Beam-5 Exact Hits (`+4` -> `10/54 = 18.52%`):**
  7. `1209`: `*ŋa³¹` (`rank 2`, `p = 0.1250`) vs gold `ŋa¹`
  8. `1225`: `*ni³¹` (`rank 3`, `p = 0.2000`) vs gold `ni³` / `ŋji³`
  9. `156`: `*nɛ³¹` (`rank 3`, `p = 0.1696`), `*ne³¹` (`rank 4`, `p = 0.1652`) vs gold `ne¹` / `nɛ¹`
  10. `hillburmish:1485_cry`: `*ŋu³¹` (`rank 3`, `p = 0.1324`) vs gold `ŋu¹`
- **`burmic` Proxy Exact Beam Hits (`1/37` full, `2/37` segment-only):**
  - Full-symbol exact (`1/37`): `254` `*kap⁴` (`rank 5`, `p = 0.2000`, vs top `*tʰap³⁵` and gold `kap⁴`).
  - Segment-only beam exact (`2/37`): `254` (`*kap³⁵` rank 2, `*kap⁴` rank 5) and `156` (`*ni³¹` rank 2, `*ni²²` rank 5, vs gold `ni`).

### 4.3 `assembly_provenance_target_join` & `B08` `$0` Counterfactual Replay

- **`assembly_provenance_target_join` (`1.0` miss precision across all `54` `proto_burmish` and `37` `burmic` misses):**
  - `proto_burmish`: `provenance_flagged_any = 43/54` (`79.63%` miss recall), `structural_locus_any = 43/54` (`79.63%`), `single_clade_passthrough = 27/54` (`50.00%`), `peripheral_single_witness = 2/54` (`3.70%`: `1223`, `879`), `multi_witness_uncommitted_mix = 9/54` (`16.67%`), `uncommitted_multi_witness_core = 33/54` (`61.11%`).
  - `burmic`: `provenance_flagged_any = 27/37` (`72.97%`), `single_clade_passthrough = 16/37` (`43.24%`), `peripheral_single_witness = 0/37`, `multi_witness_uncommitted_mix = 19/37` (`51.35%`), `uncommitted_multi_witness_core = 17/37` (`45.95%`).
- **`$0` Counterfactual Replay on `B08` (`node_deltas`):**
  - `p3_norm_soft_res`: `rebound_nodes = {}`, **`live_beam_matches_p3_replay == True` on all `3` nodes** (`maruic = 41`, `burmic = 48`, `proto_burmish = 51`).
  - Counterfactual ablation back to `single_winner_none` / `tied_beam_0_5` (`rebound_nodes = {"proto_burmish"}`, multi-cand `3/2/2`) drops `proto_burmish` back to `4/54` seg-top / `4/54` seg-beam, raises `mean_top_ned` `0.7371 -> 0.7405` and `mean_beam_ned` `0.6613 -> 0.7405`, drops `R06 F1` `0.4060 -> 0.3945`, and erases `burmic`'s `1/37` full exact hit (`254` `*kap⁴`).
