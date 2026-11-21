# Session B07 — Full-Tree Live Polynesian Benchmark (`gemini/gemini-3.8-flash` under `stored-hypothesis` + `assembly_provenance` / `context_association`)

- **Date:** 2026-11-21
- **Stage:** `B07`
- **Experiment ID:** `b07-polynesian-gemini-benchmark`
- **Experiment Directory:** `runs/experiments/b07-polynesian-gemini-benchmark/`
- **Run Directory & ID:** `runs/experiments/b07-polynesian-gemini-benchmark/runs/polynesian-gemini/` (`b07-polynesian-gemini`)
- **Machine Results:** [`real_family_benchmark_b07_polynesian_results.json`](real_family_benchmark_b07_polynesian_results.json) (prior `B06b` baseline: [`real_family_benchmark_b06b_polynesian.md`](real_family_benchmark_b06b_polynesian.md), [`real_family_benchmark_b06b_polynesian_results.json`](real_family_benchmark_b06b_polynesian_results.json))
- **Git Provenance (`HEAD`):** `df8fbdea7c7c78b31ff883381d07348b72d2882e` on `main` (`dirty_paths = []`, `tracked_diff_sha256 = e3b0c44298fc1c14…`, `source_manifest_sha256 = 1260b3835af57f39…`, `manifest_sha256 = 8da5ac855e9c0af5…`, `configuration_sha256 = 8adfcaf0eeb3b862…`)
- **Model & Protocol:** `gemini/gemini-3.8-flash` (`--preset gemini --reasoning-effort medium`, `temperature = 1.0`, `max_tokens = 49152`, `--inventory-protocol stored-hypothesis`, `--compaction-watermark-tokens 256000` [`effective_low_watermark_tokens = 166400`], `--tied-confidence-threshold 0.5`, `--report-extension assembly_provenance --report-extension context_association`, **no P3 beam flags**)

---

## 1. Executive Summary (`B06b` vs `B07` Polynesian)

`B07` re-ran the full 5-level, 7-internal-node Polynesian phylogeny (`tongic -> futunic -> marquesic -> tahitic -> central_eastern -> nuclear_polynesian -> proto_polynesian`; `46` held-out root Swadesh concepts, `tones_preserved = false`) on clean `HEAD` (`df8fbde`) to measure the live impact of Phase B (`search_forms` auto-scope + segment wildcards, 13-tool schema docs, `filter_note`, summary preview slimming), Phase C (`stored-hypothesis` consolidation and packaged prompt markdown), and `B07` report extensions (`assembly_provenance`, `context_association`) with no P3 beam flags.

1. **Full `7/7` Completion, `0` Critic Defects (`1 -> 0`), & Elimination of `unknown-node` Errors (`3 -> 0`):**
   - **All `7/7` internal nodes committed cleanly without fallback** across `180` turns (`181` provider requests due to `1` transient retryable request error on `tongic`; `2,655.11 s` launcher wall / `2,653.50 s` journal elapsed) for **`US$5.303370` (`$5.3034`) cached-adjusted spend** (`US$21.298567` uncached table; vs `B06b`'s `$4.522958` cached / `$18.083028` uncached), staying within the `[US$3.50, US$5.50]` forecast and well under the `$8.50` cumulative cap.
   - Overall prompt-cache hit rate edged up **`86.69% -> 87.47%`** (`+0.78 pp`), with peak input tokens tightly clamped at **`259,213`** (`256,170` in `B06b`; `deferred_compaction_count = 0`, `repeat_guard_hits = 0`, `9` watermark triggers compacting `65` tool results).
   - **`R07` critic defects fell `1 -> 0`** across all `7` nodes (`central_eastern` `1 -> 0` `uninspected_outgroup_citation`).
   - Phase B's `search_forms` upgrades cut **`tongic` `search_forms` calls from `17 -> 1`** (using `{"segment_pattern": ["ʔ"]}`) and **eliminated `unknown-node` errors completely (`3 -> 0`)**. The `4` `B07` tool errors (`3 -> 4` total) were all `unknown-correspondence-set` (`1` `choice` with `csp-*` on `tahitic`, `3` stale/unrelated `shared_claim` member errors on `tongic`, `nuclear_polynesian`, `proto_polynesian`), each repaired immediately.
2. **Root `proto_polynesian` Accuracy & Contrast Gain (`30/46 -> 31/46`, NED `-16.8%`, `R06 F1 +0.0353`):**
   - **Top & Beam Exact Match (`N = 46`):** **`30/46` (`65.22%`) -> `31/46` (`67.39%`, `+2.17 pp`)**, extending the lead over the `context_free` oracle (`27/46 = 58.70%`).
   - **Mean Top NED:** **`0.1673 -> 0.1392` (`-16.8%`, `-0.0281`)**; `mean_beam_ned`: `0.1625 -> 0.1392`.
   - **`R06` Corpus B-Cubed F1:** **`0.7550 -> 0.7903`** (`precision = 0.7729`, `recall = 0.8084`, `+0.0352`).
   - **Root `unaccounted_column_rate`:** **`40.94% -> 37.40%`** (`104/254 -> 95/254`), with total `approved_shared_claims` rising `156 -> 196` and `committed_sets` rising `1,099 -> 1,184` (`0` explicit `environment` / `context_rules` splits).
3. **Exact Concept-Flip Mechanism — `nuclear_polynesian` Grafts Fixed (`+5`), `tongic` Witness Grafts Introduced (`-4`):**
   - `B07` fixed **all `5` classic `B06b` root misses (`+5` gains):** `658` RAIN `*ʔuha+ina -> *ʔuha`, `1209` I `*k+au -> *au`, `1233` NIGHT `*poː+ʔuli -> *poː`, `1394` BONE `*hivi -> *hui`, and `1920` DREAM `*moe+miti -> *miti`.
   - However, switching root `residue_witness_child_id` from `nuclear_polynesian` (`B06b`) to `tongic` (`B07`) retained `tongic` prefix/reduplication columns under `retain_from_witness`, causing **all `4` regressions (`-4` losses):** `671` SAND `*ʔone -> *ʔone+ʔone`, `1203` LONG `*loa -> *loː+loa`, `1237` WHERE `*fea -> *ʔi+fe`, and `1485` BELOW `*lalo -> *ʔi+lalo`.
   - **`assembly_provenance.peripheral_single_witness`** flagged **all `4` regressions and `11/15` total misses (`73.3%` miss recall) at `100.0%` miss precision (`0` false-positive hits)**, while `provenance_flagged_any` reached `93.3%` (`14/15`) miss recall.
4. **`$0` `p3_norm_soft_res` Counterfactual Replay (`71.74%` Top / `78.26%` Beam, `R06 F1 = 0.8353`):**
   - `single_winner_none` and `tied_beam_0_5` match live identically (`0` ties; `31/46 = 67.39%`).
   - Under **`$0` `p3_norm_soft_res` replay**, `proto_polynesian` climbs to **`33/46` (`71.74%`) top exact** (`mean_top_ned = 0.1153`), **`36/46` (`78.26%`) beam exact** (`mean_beam_ned = 0.0616`, approaching the `39/46 = 84.78%` deterministic assembly oracle ceiling), and **`R06 corpus_bcubed_f1 = 0.8353`**.

---

## 2. Head-to-Head Operational, Cost, & Inventory Comparison (`B06b` vs `B07`)

| Node | `B06b` / `B07` Turns (Fail) | `B06b` / `B07` Peak In | `B06b` / `B07` Cache Hit | `B06b` / `B07` Spend (USD) | `B06b` / `B07` `search_forms` | `B06b` / `B07` Witness | `B06b` / `B07` Unaccounted Cols | `B06b` / `B07` Defects |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| `tongic` | `29 (1)` / `29 (1)` | `210,011` / `250,948` | `93.67%` / `92.13%` | `$0.5594` / `$0.7261` | **`17` / `1`** | `Tongan` / `Tongan` | `27.7%` (`65/235`) / `27.7%` (`65/235`) | `0` / `0` |
| `futunic` | `21 (0)` / `19 (0)` | `218,578` / `253,666` | `90.74%` / `85.16%` | `$0.4446` / `$0.5534` | `5` / `5` | `EastFutuna` / `EastFutuna` | `25.1%` (`54/215`) / **`20.5%` (`44/215`)** | `0` / `0` |
| `marquesic` | `23 (1)` / `26 (0)` | `247,949` / `255,726` | `89.09%` / `88.71%` | `$0.6168` / `$0.7301` | `7` / `6` | `NorthMarquesan` / `Hawaiian` | `15.6%` (`32/205`) / **`14.2%` (`29/204`)** | `0` / `0` |
| `tahitic` | `22 (0)` / `29 (1)` | `242,727` / `254,059` | `82.49%` / `89.76%` | `$0.8042` / `$0.8620` | `1` / `4` | `Maori` / `Maori` | `35.9%` (`94/262`) / **`33.0%` (`86/261`)** | `0` / `0` |
| `central_eastern` | `24 (0)` / `24 (0)` | `256,170` / `241,488` | `89.21%` / `88.51%` | `$0.6657` / `$0.6375` | `6` / `6` | `tahitic` / `tahitic` | `18.3%` (`40/219`) / `19.4%` (`45/232`) | **`1` / `0`** |
| `nuclear_polynesian` | `19 (1)` / `26 (1)` | `255,702` / `250,786` | `84.05%` / `83.48%` | `$0.6367` / `$0.8714` | `6` / `3` | `futunic` / `futunic` | `47.9%` (`137/286`) / **`46.8%` (`133/284`)** | `0` / `0` |
| `proto_polynesian` | `21 (0)` / `27 (1)` | `254,012` / `259,213` | `76.80%` / `82.47%` | `$0.7956` / `$0.9229` | `1` / `4` | `nuclear_polynesian` / **`tongic`** | `40.9%` (`104/254`) / **`37.4%` (`95/254`)** | `0` / `0` |
| **Total** | **`159 (3)` / `180 (4)`** | **`256,170` / `259,213`** | **`86.69%` / `87.47%`** | **`$4.5230` / `$5.3034`** | **`43` / `29`** | — | `536/1,676` / **`497/1,685`** | **`1` / `0`** |

- **Token & Tool Hygiene Totals (`B06b -> B07`):** Input tokens `23,172,764` (`20,088,993` cached) `-> 27,091,389` (`23,696,588` cached); Output tokens `187,588` (`131,692` reasoning) `-> 261,340` (`175,162` reasoning). Total tool calls (`B07`): `summarize_correspondences` `53`, `get_alignments` `36`, `search_forms` `29`, `test_proto_assembly` `19`, `get_node_reconstruction` `12`, `polarize` `11`, `list_available_nodes` `7`, `commit_reconstruction` `7`, `list_concepts` `5`, `test_sound_law` `1` (`futunic` `h > s` on `EastUvea`).
- **Report Extension Utilization (`B07`):** `context_association_pairs` surfaced `39` unique `csp-*` patterns across nodes (`12` committed; `tongic` `4/8`, `marquesic` `2/6`, `tahitic` `1/15`, `central_eastern` `1/4`, `nuclear_polynesian` `1/2`, `proto_polynesian` `3/4`), and `assembly_provenance.uncommitted_patterns` surfaced `141` patterns (`34` subsequently committed, including `12/27` at `proto_polynesian` and `8/23` at `nuclear_polynesian`). Like Burmish, `0` explicit `environment` / `context_rules` splits were written across all `196` `approved_shared_claims` and `159` `derived_rules`.

---

## 3. Root `proto_polynesian` Evaluation (`N = 46`), `assembly_provenance_target_join`, & `$0` Replay

### 3.1 Live `B06b` vs `B07` vs Deterministic Oracles & `$0` Counterfactual Replay

| System / Regime | Gold Access | Top Exact (`N=46`) | Beam Exact (`k=5`) | Mean Top NED | Mean Beam NED | `R06` Corpus B-Cubed F1 (`P` / `R`) |
|---|---|---:|---:|---:|---:|---:|
| Deterministic `context_free` oracle | Yes (per-branch) | `27/46` (`58.70%`) | `40/46` (`86.96%`) | `0.1474` | `0.0296` | — |
| `B06b` Live (`single_winner_none` / `tied_beam_0_5`) | Zero | `30/46` (`65.22%`) | `30/46` (`65.22%`) | `0.1673` | `0.1625` | `0.7550` (`0.7593` / `0.7508`) |
| **`B07` Live (`single_winner_none` / `tied_beam_0_5`)** | **Zero** | **`31/46` (`67.39%`)** | **`31/46` (`67.39%`)** | **`0.1392`** | **`0.1392`** | **`0.7903`** (`0.7729` / `0.8084`) |
| `B06b` `$0` `p3_norm_soft_res` Replay | Zero | `33/46` (`71.74%`) | `35/46` (`76.09%`) | `0.1068` | — | — |
| **`B07` `$0` `p3_norm_soft_res` Replay** | **Zero** | **`33/46` (`71.74%`)** | **`36/46` (`78.26%`)** | **`0.1153`** | **`0.0616`** | **`0.8353`** (`0.8540` / `0.8174`) |
| Deterministic `contextual` DSL oracle | Yes (per-branch) | `33/46` (`71.74%`) | `40/46` (`86.96%`) | `0.0969` | `0.0236` | — |
| Deterministic `assembly` oracle (`579` commitments) | Yes (per-node) | `39/46` (`84.78%`) | `39/46` (`84.78%`) | `0.0313` | `0.0313` | — |

- **`tie_diagnostics` (`ties-v1`):** `0` tied-top or tie-saturated concepts in `B07` live (`expected_top_exact = 31.00 = 67.39%`; `min_confidence = 0.85 > 0.50` across all `7` nodes). Multi-candidate concepts under `p3_norm_soft_res` rose to `45/46` at `proto_polynesian` (rebounding `central_eastern`, `nuclear_polynesian`, `proto_polynesian`).

### 3.2 Concept-by-Concept Flips (`B06b -> B07`, `proto_polynesian`) & Provenance Join

| Flip Direction | Concept | Gloss | Gold | `B06b` Top (`NED`) | `B07` Top (`NED`) | Provenance Mechanism |
|---|---|---|---|---|---|---|
| **Gain (+1)** | `658` | RAIN | `ʔuha` | `ʔuha+ina` (`0.500`) | **`ʔuha`** (`0.000`) | Strips `nuclear_polynesian` (`*ʔua+ina`) suffix graft at root |
| **Gain (+1)** | `1209` | I | `au` | `k+au` (`0.500`) | **`au`** (`0.000`) | Strips `nuclear_polynesian` (`*k+au`) prefix graft at root |
| **Gain (+1)** | `1233` | NIGHT | `poː` | `poː+ʔuli` (`0.714`) | **`poː`** (`0.000`) | Strips `nuclear_polynesian` (`*poː+ʔuli`) compound graft at root |
| **Gain (+1)** | `1394` | BONE | `hui` | `hivi` (`0.500`) | **`hui`** (`0.000`) | Resolves `tongic` `*hui` vs `nuclear_polynesian` `*ivi` doublet blend |
| **Gain (+1)** | `1920` | DREAM | `mohe+miti` / `miti` | `moe+miti` (`0.111`) | **`miti`** (`0.000`) | Selects simplex `tongic` `*miti` alternative |
| **Loss (-1)** | `671` | SAND | `ʔone` | `ʔone` (`0.000`) | `ʔone+ʔone` (`0.556`) | `tongic` witness reduplication retained; flagged `peripheral_single_witness` |
| **Loss (-1)** | `1203` | LONG | `loa` | `loa` (`0.000`) | `loː+loa` (`0.500`) | `tongic` witness reduplication retained; flagged `peripheral_single_witness` |
| **Loss (-1)** | `1237` | WHERE | `fea` | `fea` (`0.000`) | `ʔi+fe` (`0.800`) | `tongic` witness locative prefix retained; flagged `peripheral_single_witness` |
| **Loss (-1)** | `1485` | BELOW | `lalo` | `lalo` (`0.000`) | `ʔi+lalo` (`0.429`) | `tongic` witness locative prefix retained; flagged `peripheral_single_witness` |

In addition, `10` concepts that missed in both runs changed top form, notably cutting NED substantially on `1212` WE (`*maː` `0.889 -> *ki+mau+tolu` `0.182`), `1439` SWIM (`*kau` `0.571 -> *ka+kau` `0.143`), `2105` FEMALE PERSON (`*fine` `0.429 -> *fe+fine` `0.143`), `778` SMOKE (`*aːu+siha` `0.875 -> *ʔahu` `0.500`), and `1217` FATHER (`*tama` `0.429 -> *tama+i` `0.286`).

| `assembly_provenance_target_join` Category (`proto_polynesian`, `N=46`) | `B06b` Flagged (`Miss/Hit`) | `B07` Flagged (`Miss/Hit`) | `B06b` Miss Recall / Precision | `B07` Miss Recall / Precision |
|---|---:|---:|---:|---:|
| `provenance_flagged_any` | `17` (`11/6`) | `21` (`14/7`) | `68.8%` / `64.7%` | **`93.3%` / `66.7%`** |
| `structural_locus_any` | `13` (`10/3`) | `17` (`14/3`) | `62.5%` / `76.9%` | **`93.3%` / `82.4%`** |
| `single_clade_passthrough` | `2` (`1/1`) | `2` (`0/2`) | `6.2%` / `50.0%` | `0.0%` / `0.0%` |
| **`peripheral_single_witness`** | `5` (`5/0`) | **`11` (`11/0`)** | `31.2%` / `100.0%` | **`73.3%` / `100.0%`** |
| `multi_witness_uncommitted_mix` | `5` (`5/0`) | `1` (`1/0`) | `31.2%` / `100.0%` | `6.7%` / `100.0%` |
| `uncommitted_multi_witness_core` | `9` (`7/2`) | `4` (`3/1`) | `43.8%` / `77.8%` | `20.0%` / `75.0%` |

**Takeaway:** `B07` proved that `assembly_provenance` and `context_association` drive clean critic discipline (`0` defects), lower root unaccounted columns (`37.4%`), and clear accuracy/contrast gains (`67.39%` exact, `0.1392` NED, `0.7903` `R06 F1`). The remaining live bottleneck is **peripheral single-witness residue retention (`11/15` misses, `100%` precision)** — which `$0` `p3_norm_soft_res` beam replay already mitigates to **`78.26%` beam exact** (`0.8353` `R06 F1`).
