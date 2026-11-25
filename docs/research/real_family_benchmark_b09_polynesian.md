# Session B09 — Full-Tree Live Polynesian Benchmark (`gemini/gemini-3.8-flash` under Wave 1 + Wave 2: `P4a` + `P0` + `P1` + `P2-Slim` + `P3` `cladistic_tie`)

- **Date:** 2026-11-25
- **Stage:** `B09`
- **Experiment ID:** `b09-polynesian-gemini-benchmark`
- **Experiment Directory:** `runs/experiments/b09-polynesian-gemini-benchmark/`
- **Run Directory & ID:** `runs/experiments/b09-polynesian-gemini-benchmark/runs/polynesian-gemini/` (`b09-polynesian-gemini`)
- **Trajectory IDs (7/7 Post-Order Nodes):**
  - `tongic`: `trajectory-47f58279-cee7-469b-82c6-5c26a3c7382d`
  - `futunic`: `trajectory-0bf26da8-60fa-4e32-9a95-34807cea0cdd`
  - `marquesic`: `trajectory-dd6739a8-0b99-40fa-ae51-3c4635b1d07d`
  - `tahitic`: `trajectory-6a7c4a62-ccc3-43cf-a5cb-ae1cd87ad04a`
  - `central_eastern`: `trajectory-f1198249-828c-465f-bd4b-37f89f8e7a22`
  - `nuclear_polynesian`: `trajectory-5c69b8cf-bc63-4cc7-9af9-fe44617a1c67`
  - `proto_polynesian`: `trajectory-7a5fcc3b-d3ec-471e-9828-a861fce232c5`
- **Machine Results:** [`real_family_benchmark_b09_polynesian_results.json`](real_family_benchmark_b09_polynesian_results.json) (prior baselines: [`real_family_benchmark_b04_polynesian.md`](real_family_benchmark_b04_polynesian.md), [`real_family_benchmark_b06b_polynesian.md`](real_family_benchmark_b06b_polynesian.md), [`real_family_benchmark_b07_polynesian.md`](real_family_benchmark_b07_polynesian.md), [`real_family_benchmark_b08_polynesian.md`](real_family_benchmark_b08_polynesian.md))
- **Git Provenance (`HEAD`):** `0eca878e31484f6cfe868d5bd0db39277faa27b8` on `main` (`dirty_paths = []`, `tracked_diff_sha256 = e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`, `source_manifest_sha256 = da04d5988af3bdf393dc59e75d5f818b0358310197d4ee3992c8e0348338f5ab`, `manifest_sha256 = 0cbd66bbcfb4dcbea6efb25f5c433e428a964372e4a4ee7b966c194f68003187`, `configuration_sha256 = 00cefefef769380711c076e6ea1a0767747d72a3d9df8e8da7e7073bd897e0a0`)
- **Model & Protocol:** `gemini/gemini-3.8-flash` (`--preset gemini --reasoning-effort medium`, `temperature = 1.0`, `max_tokens = 49152`, `--inventory-protocol stored-hypothesis`, `--compaction-watermark-tokens 256000` [`effective_low_watermark_tokens = 166400`], `tied_confidence_threshold = None`, `--normalize-column-outcomes --soft-unequal-alternatives --expand-single-unit-residue-ties --survey-child-beam-top-k 3 --max-group-deviations 1 --peripheral-residue-policy cladistic_tie`, `--phoneme-class-mode model`, `--report-extension assembly_provenance --report-extension context_association`)

---

## 1. Executive Summary (`B04 -> B06b -> B07 -> B08 -> B09` Polynesian)

`B09` executed the full 5-level, 7-internal-node CLDF Polynesian benchmark ([`benchmarks/polynesian.json`](../../benchmarks/polynesian.json): `10` daughter leaves, `7` post-order internal nodes, `46` held-out root Swadesh concepts, `tones_preserved = false`) under the full **Wave 1 (`P4a` + `P0` + `P1`) + Wave 2 (`P2-Slim` + `P3` `cladistic_tie` + `--phoneme-class-mode model`)** stack.

1. **Full `7/7` Completion at Record-Low Cost (`$3.845238` Cached, `-27.5%` vs `B07`) & Complete Resolution of `B08`'s `central_eastern` Stall:**
   - **Stage 1 (`tongic` gate):** Committed cleanly in **`19` turns** (`223.09 s` launcher wall) at **`$0.325377` (`$0.3254`) cached-adjusted** (`$1.527127` uncached; **`91.61%`** cache hit, `154,441` peak input tokens, `0` failed tool calls, `0` critic defects).
   - **Full `7/7` tree:** All `7/7` internal nodes committed cleanly without fallback across **`160` turns / `160` provider requests** (`0` `HTTP 429` retries, `0` response truncations, `0` unknown-cost requests) in **`2,391.02 s` (`39.85 min`)** launcher wall (`2,389.52 s` journal elapsed), consuming `20,942,912` input tokens (`18,804,586` cached = **`89.79%` [`89.7897%`] cache hit**) and `221,640` output tokens (`157,564` reasoning) for **`US$3.845238` (`$3.84523845` exact) cached-adjusted** (`US$16.538334` uncached table)—beating `B06b` (`$4.5230`), `B07` (`$5.3034`), and `B08`'s `4/7` partial halt (`$7.8142`), and well inside the `$6.50` Stage 2 cap.
   - **Scaling breakthrough on multi-level `P3` nodes:** Peak input tokens across the entire 7-node tree stayed tightly clamped at **`257,479`** (vs **`585,531`** in `B08` Stage 2b), with **`0` deferred compactions** and only **`3` watermark triggers** total (`marquesic`, `tahitic`, `nuclear_polynesian` compacting `34` tool results). **`central_eastern`—which twice hit `36/36` turn limits in `B08`—committed cleanly in `19` turns (`$0.439434`, `0` compactions, `248,026` peak tokens, `6.03%` unaccounted columns)!**
2. **Root `proto_polynesian` Accuracy (`30/46` Top, `36/46 = 78.26%` Live Beam Exact, `Beam NED = 0.0745`):**
   - **Live `proto_polynesian` (`N = 46`):** **`30/46` (`65.22%`) top exact** (`expected_top_exact = 29.50` under `4` exact top ties; `mean_top_ned = 0.1580`), **`36/46` (`78.26%`) live beam exact** (up **`+10.87 pp` / `+5` concepts** over `B07`'s `31/46 = 67.39%`, matching `B07`'s `$0` `p3_norm_soft_res` replay ceiling live!), **`mean_beam_ned = 0.0745`** (`-46.5%` vs `B07`'s `0.1392`), **`mean_top_bcubed_f1 = 0.9452`**, and **`R06 corpus_bcubed_f1 = 0.7691`** (`precision = 0.7729`, `recall = 0.7653`).
   - **Zero `outside_selection_bar` hits (`0/46`)** and **`46/46` `explicit_output_units_target_unknown`** (`0/0` unit-exact scored because Walworth's gold forms lack cognate-piece IDs).
   - **Root `unaccounted_column_rate` dropped sharply:** **`40.94%` (`B06b`) -> `37.40%` (`B07`) -> `27.80%` (`B09`, `67/241`)**, with `central_eastern` dropping to **`6.03%` (`12/199`)** and `nuclear_polynesian` dropping from **`46.83%` (`B07`) -> `12.10%` (`B09`, `30/248`)**.
3. **Wave 1 & Wave 2 Feature Adoption Summary:**
   - **Adopted heavily:** **`P4a` auto-expansion** (`100%` of `562` previewed / `232` committed `SharedCorrespondenceClaim` entries omitted `member_set_ids`), **`P3` `cladistic_tie` + `peripheral_spans` + `span_dispositions`** (`66` `pspan-*` surfaced in final `assembly_provenance` across the 7 nodes, `26` `span_dispositions` and `2` `residue_dispositions` committed, fixing classic `B07` `tongic` witness grafts `671` SAND `*ʔone` and `1203` LONG `*loa`), **`base_hypothesis_id` incremental disposition merging** (used on `6/7` nodes), **`P1` `k=3` / `g<=1` / `get_alignments(candidate_mode="top1")`** (keeping `central_eastern` `get_alignments` max payload at `27,776 B` vs `295,913 B` in `B08`), and **`P0` `split_cognate_concepts`** surfacing (`4–15` split concepts per node) + `realign` (`futunic` concept `778`).
   - **Unused live (`0` calls / `0` conditioned rules):** **`P2-Slim` conditioned sound laws (`conditioning != None`)**, **`--phoneme-class-mode model` (`phoneme_classes`)**, `P4a` `exclude_set_ids` carving, `test_sound_law`, `test_rule_cascade`, and `segment_morphemes` (`0` invocations across all `7` nodes), leaving an **8-percentage-point / 6-concept live ranking gap** (`30/46` top vs `36/46` beam, `0.0834` NED selection gap) and a `13.04 pp` gap below the post-Wave-2 deterministic `assembly` oracle (`42/46 = 91.30%`, `NED 0.0210`).
4. **`R07` Critic Audit (`2` Mild Defects):** `5/7` nodes had `0` defects; `2` mild defects appeared on `tahitic` (`uninspected_outgroup_citation` on concept `1217` FATHER) and `proto_polynesian` (`identity_confidence_length_bias` from committing `[h, h] -> *h` at `confidence = 0.95` instead of `1.0`).

---

## 2. Provenance & Cross-Run Operational Ledger (`B04 -> B06b -> B07 -> B08 -> B09`)

### 2.1 Exact `B09` Configuration & Contract Digests

| Artifact / Contract Field | Value |
|---|---|
| `git_head` / `branch` | `0eca878e31484f6cfe868d5bd0db39277faa27b8` / `main` (`dirty_paths = []`) |
| `source_manifest_sha256` | `da04d5988af3bdf393dc59e75d5f818b0358310197d4ee3992c8e0348338f5ab` |
| `manifest_sha256` | `0cbd66bbcfb4dcbea6efb25f5c433e428a964372e4a4ee7b966c194f68003187` |
| `configuration_sha256` | `00cefefef769380711c076e6ea1a0767747d72a3d9df8e8da7e7073bd897e0a0` |
| `the evidence/assembly contract` | `b1f459e783712306fab58d8a350a304ad52ba5b8db660d2444afc33a77e19ec7` |
| `the agent instructions` | `162b0b4683160b32d99bc63599a1b8dd9a28efa11287a8752f6f5f0c5d0f8dd9` |
| `the node commit requirements` | `1ddfc0fcf882c4d425b1bb09aeb0cd74f05c5e18d52e4d5c8e51282cd03c1e4c` |
| `the tool schemas` | `a254a1d923be2927208a58b8be07f42c20b19ddf5603d5eb437999cdb0a7fade` |
| `the child beam survey cap` | `65cca7e7daa45ece456fdf72f66c7110bb68703d188a1735d66131f9a6127fed` |
| `the peripheral residue policy` | `31243b3c2b6d7ec8d2df175a1f523476821fb1a91439d2a360c3c3ac5ac0cd91` |
| `the phoneme class configuration` | `e77165e140c2b9bd24ee5546db926a884e8f2765e3d035674a2c2fd6d805552c` |
| `tongic` prompt / tools SHA-256 | `418037ee29d07555ffc903833be883c94dbbdd6968e7ba717d9bd88de456b853` / `2b75d098e810f877968d81b32cce52a93b47f11f76bde0712931c1b7b6ed720d` |

### 2.2 Full Run-Level Progression (`B04 -> B06b -> B07 -> B08 -> B09`)

| Benchmark Stage | Nodes Done | Turns (Reqs) | Retries | Failed Calls | Peak In Tok | Cache Hit | Cached USD | Uncached USD | Wall (s) | Critic Defects | Top Exact | Beam Exact | Mean Top NED | Mean Beam NED | `R06` F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`B04`** (`stored-hypothesis` v1) | `3/7` *(halt T19)* | `83` (`84`) | `1` | `0` | `494,693` | `66.11%` | `$6.071462` | `$14.347529` | `1,225.98` | `34` | — | — | — | — | — |
| **`B06b`** (`B05` consolidation) | `7/7` | `159` (`159`) | `0` | `3` | `256,170` | `86.69%` | `$4.522958` | `$18.083028` | `1,918.86` | `1` | `30/46` (`65.2%`) | `30/46` (`65.2%`) | `0.1673` | `0.1625` | `0.7550` |
| **`B07`** (Phase B/C + ext.) | `7/7` | `180` (`181`) | `1` | `4` | `259,213` | `87.47%` | `$5.303370` | `$21.298567` | `2,655.11` | `0` | `31/46` (`67.4%`) | `31/46` (`67.4%`) | `0.1392` | `0.1392` | `0.7903` |
| **`B08`** (Live `P3` no cap) | `4/7` *(2x CE halt)* | `177` (`187`) | `10` | `1` | `585,531` | `81.41%` | `$7.814186` | `$27.519271` | `2,304.17` | `0` | — | — | — | — | — |
| **`B09`** (**Wave 1 + Wave 2**) | **`7/7`** | **`160` (`160`)** | **`0`** | `8` | **`257,479`** | **`89.79%`** | **`$3.845238`** | **`$16.538334`** | `2,391.02` | `2` | `30/46` (`65.2%`) | **`36/46` (`78.3%`)** | `0.1580` | **`0.0745`** | `0.7691` |

- **Ledger Certification:** `history_certified = True`, `history_complete = True`, `ledger_errors = []`, `unknown_cost_requests = 0`, `unrecorded_requests = 0`, `truncated_responses = 0`, `max_response_output_tokens = 11,868 << 49,152`.
- **Tool Totals (`160` calls across `7` nodes):** `summarize_correspondences` `42`, `get_alignments` `34`, `search_forms` `29`, `test_proto_assembly` `27`, `get_node_reconstruction` `10`, `list_available_nodes` `7`, `commit_reconstruction` `7`, `polarize` `2`, `realign` `1`, `list_concepts` `1` (`test_sound_law = 0`, `test_rule_cascade = 0`, `segment_morphemes = 0`, `split_cognate_concepts = 0`).
- **Tool Failure Breakdown (`8` non-fatal validation errors, all self-repaired):**
  - `futunic` (`2`): T23 `get_alignments` (`schema:alignment_overlay_id=extra_forbidden` when passing `alignment_overlay_id`), T24 `test_proto_assembly` (`schema:<root>=value_error`: `base_hypothesis_id` supplied without a patch/policy field).
  - `nuclear_polynesian` (`3`): T20 `test_proto_assembly` (`unknown-correspondence-set`: `csp-*` pattern ID passed inside `choices`), T23 & T24 `test_proto_assembly` (`invalid-shared-claim`: `choices` collided with auto-expanded `shared_claims`).
  - `proto_polynesian` (`3`): T14, T15, T17 `test_proto_assembly` (`correspondence-reflex-mismatch` on `csu-5c98ee0520ff7fe76824d18d`, `csu-9db9c58ed620140572339c89`, `csu-e5e68d32615242eccb65fae2`: model supplied `['h', None]` instead of `['h', 'null']` in `commitments`/`choices` before switching back to `shared_claims` on T18).

### 2.3 Per-Node Operational & Cost Comparison (`B06b` vs `B07` vs `B08` vs `B09`)

| Node | Turns (`B06b`/`B07`/`B08`/`B09`) | Fail (`B07`/`B08`/`B09`) | Peak In (`B07`/`B08`/`B09`) | `B09` Comp (`RO/Prev/Trig/Def`) | Cache Hit (`B07`/`B08`/`B09`) | Cached USD (`B06b`/`B07`/`B08`/`B09`) | `B09` Uncached USD | Multi-Cand (`B08`/`B09`) | Unacc Cols (`B07` -> `B09`) | Defects (`B07`/`B09`) |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| **`tongic`** | `29 / 29 / 26 / 19` | `1 / 0 / 0` | `250,948` / `201,097` / **`154,441`** | `0` (`0/0/0/0`) | `92.13%` / `92.96%` / `91.61%` | `$0.5594` / `$0.7261` / `$0.4599` / **`$0.3254`** | `$1.5271` | `28 / 29` | `27.7%` (`65/235`) -> `27.0%` (`61/226`) | `0 / 0` |
| **`futunic`** | `21 / 19 / 20 / 26` | `0 / 0 / 2` | `253,666` / `148,101` / `215,560` | `0` (`0/0/0/0`) | `85.16%` / `92.12%` / **`93.35%`** | `$0.4446` / `$0.5534` / `$0.3423` / `$0.5187` | `$2.6581` | `21 / 22` | `20.5%` (`44/215`) -> **`13.3%` (`27/203`)** | `0 / 0` |
| **`marquesic`** | `23 / 26 / 27 / 22` | `0 / 0 / 0` | `255,726` / `264,626` / **`246,480`** | `12` (`11/1/1/0`) | `88.71%` / `89.46%` / `84.98%` | `$0.6168` / `$0.7301` / `$0.7046` / **`$0.6365`** | `$2.2681` | `35 / 32` | `14.2%` (`29/204`) -> **`7.4%` (`15/204`)** | `0 / 0` |
| **`tahitic`** | `22 / 29 / 32 / 27` | `1 / 0 / 0` | `254,059` / `255,276` / **`252,465`** | `12` (`12/0/1/0`) | `89.76%` / `86.64%` / `89.48%` | `$0.8042` / `$0.8620` / `$1.0474` / **`$0.7036`** | `$3.1262` | `35 / 36` | `33.0%` (`86/261`) -> **`11.5%` (`30/262`)** | `0 / 1` |
| **`central_eastern`** | `24 / 24 / 36+36 / 19` | `0 / 0+1 / 0` | `241,488` / `491,530+585,531` / **`248,026`** | **`0` (`0/0/0/0`)** | `88.51%` / `83.34%+66.78%` / **`90.11%`** | `$0.6657` / `$0.6375` / `$2.31+$2.95` / **`$0.4394`** | `$1.9770` | `— / 42` | `19.4%` (`45/232`) -> **`6.0%` (`12/199`)** | `0 / 0` |
| **`nuclear_polynesian`** | `19 / 26 / — / 26` | `1 / — / 3` | `250,786` / `—` / `257,479` | `10` (`8/2/1/0`) | `83.48%` / `—` / **`88.00%`** | `$0.6367` / `$0.8714` / `—` / **`$0.7684`** | `$2.8689` | `— / 38` | `46.8%` (`133/284`) -> **`12.1%` (`30/248`)** | `0 / 0` |
| **`proto_polynesian`** | `21 / 27 / — / 21` | `1 / — / 3` | `259,213` / `—` / **`223,372`** | **`0` (`0/0/0/0`)** | `82.47%` / `—` / **`91.58%`** | `$0.7956` / `$0.9229` / `—` / **`$0.4532`** | `$2.1129` | `— / 40` | `37.4%` (`95/254`) -> **`27.8%` (`67/241`)** | `0 / 1` |
| **Total** | **`159 / 180 / 177 / 160`** | **`4 / 1 / 8`** | **`259,213 / 585,531 / 257,479`** | **`34` (`31/3/3/0`)** | `87.47%` / `81.41%` / **`89.79%`** | `$4.5230` / `$5.3034` / `$7.8142` / **`$3.8452`** | **`$16.5383`** | — | `497/1,685` -> **`242/1,583` (`15.3%`)** | `0 / 2` |

**Why `central_eastern`, `nuclear_polynesian`, and `proto_polynesian` scaled smoothly vs `B08`:**
In `B08`, `central_eastern` inherited `35/46` multi-candidate beams (`K<=5`) from both `marquesic` and `tahitic`, causing unbounded `get_alignments` (`295,913 B`) and `test_rule_cascade` (`326,495 B` in Stage 2a; `462,494 B` in Stage 2b) payloads that pinned prompt size at `357k–585k` tokens until `AgentLoopLimitError` (`36/36`). In `B09`, `P1` (`survey_child_beam_top_k = 3`, `max_group_deviations = 1`, `get_alignments(candidate_mode="top1")` default) plus `P4a` (`member_set_ids=None`) enabled `central_eastern` to finish in **`19` turns with `0` compactions, `248,026` peak input tokens, `90.11%` cache hit, and `$0.439434` spend**—a **`12.0x` cost reduction** vs `B08`'s `$5.2600` failed `central_eastern` attempts! Downstream, `nuclear_polynesian` (`26` turns, `$0.768410`, `257,479` peak) and `proto_polynesian` (`21` turns, `$0.453186`, `223,372` peak, `0` compactions) both committed below `B07` cost while preserving `38/46` and `40/46` multi-candidate beams.

---

## 3. Wave 1 + Wave 2 Live Feature Telemetry

### 3.1 `P3` Peripheral Spans, `cladistic_tie`, & `base_hypothesis_id` Disposition Merging

Across all `7` nodes, `assembly_provenance.concepts` surfaced **`66` `peripheral_spans` (`pspan-*`)** in the final accepted `test_proto_assembly` previews (`56` with `outgroup_available = True`, `16` with `outgroup_attested = True`, `30` `currently_emitted = True`), and the model committed **`26` `span_dispositions`** (`0` `tongic`, `1` `futunic`, `5` `marquesic`, `14` `tahitic`, `4` `central_eastern`, `0` `nuclear_polynesian`, `2` `proto_polynesian`) and **`2` `residue_dispositions`** (`marquesic` concepts `1235` `*v` and `778` `*a`):

- **`base_hypothesis_id` disposition merging:** Used on **`6/7` nodes** (`futunic` T25 `hyp-a54b7b36` +`1` span; `marquesic` T20 `hyp-2d0d517a` +`5` span / +`2` residue; `tahitic` T23 `hyp-3b811c8a` +`14` span and T25 `hyp-f7cf479b` +`1` span; `central_eastern` T16 `hyp-a28f5b89` +`4` span; `nuclear_polynesian` T19 `hyp-b87152fb` +`10` span [though discarded when T25 rebuilt from scratch after T20/T23/T24 errors]; `proto_polynesian` T20 `hyp-2fc2ddf3` +`2` span). Every node except `tongic` (`0` dispositions) successfully patched dispositions onto a cached hypothesis without re-sending `shared_claims`.
- **Per-node `pspan-*` & disposition counts:**

| Node | `pspan-*` (Final Preview) | `outgroup_available` | `outgroup_attested` | `currently_emitted` | Committed `span_dispositions` (`retain`/`drop`) | Committed `residue_dispositions` |
|---|---:|---:|---:|---:|---|---:|
| `tongic` | `14` | `14` | `3` | `10` | `0` (`0 / 0`) | `0` |
| `futunic` | `5` | `5` | `2` | `1` | `1` (`0 / 1`: `1239`) | `0` |
| `marquesic` | `7` | `7` | `3` | `2` | `5` (`3 / 2`: retain `1028,1741,2105`; drop `1237,1408`) | `2` (`1235`, `778`) |
| `tahitic` | `14` | `14` | `6` | `2` | `14` (`2 / 12`: retain `1485,1741`; drop `221,628,646×2,778,1217,1235,1336,1408,1443×2,1500`) | `0` |
| `central_eastern` | `4` | `4` | `1` | `1` | `4` (`1 / 3`: retain `1485`; drop `670,1439,2098`) | `0` |
| `nuclear_polynesian` | `12` | `12` | `1` | `12` | `0` *(T19's `10` dropped in T25 rebuild)* | `0` |
| `proto_polynesian` | `10` | `0` | `0` | `2` | `2` (`0 / 2`: drop `646`, `778`) | `0` |
| **Total** | **`66`** | **`56`** | **`16`** | **`30`** | **`26` (`6` retain / `20` drop)** | **`2`** |

#### Fate of the `4` `B07` `tongic` Witness-Graft Concepts & `5` `B06b` `nuclear_polynesian` Concepts

| Group & Concept | Gloss | Gold | `B06b` -> `B07` Top | `B09` `tongic` Beam (`pspan`) | `B09` `nuclear_polynesian` Beam (`pspan`) | `B09` `proto_polynesian` Top / Beam | Mechanism |
|---|---|---|---|---|---|---|---|
| `B07` **`671`** | SAND | `ʔone` | `ʔone` -> `ʔone+ʔone` | `*ʔone+ʔone` `0.452`, `*ʔʔone` `0.452`, `*ʔone` `0.048` (`pspan` unattested) | `*ʔoneoe` `0.462`, `*ʔoneone` `0.462` (`pspan` `Samoan +one`) | **`*ʔone`** (`0.292`) **[HIT]** | `cladistic_tie` kept `*ʔone` alive in `tongic`; `NPn` corroborated simplex |
| `B07` **`1203`** | LONG | `loa` | `loa` -> `loː+loa` | `*loa` `0.500`, `*loː+loa` `0.500` (`pspan` `loː+` unattested) | `*loloa` `0.941`, `*ʔumi` `0.059` (`pspan` `Samoan lo+`) | **`*loa`** (`0.37314`) **[HIT]** | `cladistic_tie` tied `*loa` = `*loː+loa` in `tongic`; root picks `*loa` |
| `B07` **`1237`** | WHERE | `fea` | `fea` -> `ʔi+fe` | `*ʔfeː` `0.475`, `*ʔi+feː` `0.475` (`pspan` `ʔi+` unattested) | `*ofea` `0.343`, `*ʔofea` `0.343`, `*+fea` `0.105` (`pspan` `Samoan ʔo+`) | `*ʔofeː` (`0.206`) / best `*ʔfeːa` (`0.500`) **[MISS]** | `NPn` did not drop `Samoan ʔo+` (T25 rebuild); `ʔo+` blended into root |
| `B07` **`1485`** | BELOW | `lalo` | `lalo` -> `ʔi+lalo` | `*ʔi+lalo` `0.475`, `*ʔlalo` `0.475` (`pspan` `ʔi+` unattested) | `*i+lalo` `0.853`, `*lalo` `0.147` *(retained in PCE)* | `*i+lalo` (`0.327`) / **`*lalo`** (`0.196`, #3) **[BEAM HIT]** | `tahitic`/`PCE` retained `i+` (`outgroup_attested=True` in Tongic/Samoan) |
| `B06b` **`658`** | RAIN | `ʔuha` | `ʔuha+ina` -> `ʔuha` | `*ʔuha` `0.950`, `*uha` `0.050` | `*ʔua` `0.681`, `*ʔua+ina` `0.057` (`futunic` `+ina` `0.5/0.5`) | **`*ʔuha`** (`0.458`) **[HIT]** | Preserved `B07` gain cleanly |
| `B06b` **`1209`** | I | `au` | `k+au` -> `au` | `*k+ou`/`*ou`/`*au`/`*k+au` (`0.242` each) | `*kau` `0.379`, `*k+au` `0.103` (`pspan` `futunic ko+`) | **`*au`** (`0.262`) **[HIT]** | Preserved `B07` gain cleanly |
| `B06b` **`1233`** | NIGHT | `poː` | `poː+ʔuli` -> `poː` | `*poː` `0.750`, `*poː+uli` `0.083` | `*poːʔ` `0.383`, `*poː+ʔuli` `0.180` | **`*poː`** (`0.487`) **[HIT]** | Preserved `B07` gain cleanly |
| `B06b` **`1394`** | BONE | `hui` | `hivi` -> `hui` | `*hui` `0.956`, `*hii` `0.015` | `*null+ivi` `0.774`, `*ivi` `0.051` | `*huvi` (`0.286`) / **`*hui`** (`0.270`, #2) **[BEAM HIT]** | `NPn` `0.774` `*null+ivi` pushed `*huvi` `0.016` ahead of `*hui` |
| `B06b` **`1920`** | DREAM | `miti` / `mohe+miti` | `moe+miti` -> `miti` | `*miti` `0.950`, `*misi` `0.050` | **`*miti`** `0.383`, `*moe+miti` `0.154` | **`*miti`** (`0.889`) **[HIT]** | Preserved `B07` gain cleanly |

### 3.2 Conditioned Sound Laws (`P2-Slim`) & `--phoneme-class-mode model` Telemetry

- **Conditioned claims & phoneme classes (`0` live invocations):** Although `--phoneme-class-mode model` was enabled and `summarize_correspondences` surfaced **`27` unique `csp-*` patterns** across **`70` `context_association_pairs` entries** (`tongic` `3/6` committed/unique, `marquesic` `2/6`, `tahitic` `1/7`, `central_eastern` `1/3`, `nuclear_polynesian` `3/3`, `proto_polynesian` `1/2`; `11` total committed), the agent emitted:
  - **`0` previewed and `0` committed conditioned `shared_claims` or `choices` (`conditioning != None`)**,
  - **`0` conditioned `derived_rules`**,
  - **`0` proposed and `0` committed `phoneme_classes`** (`0` `*_proposed_phoneme_classes.json` files written),
  - **`0` `conditioned_claim_diagnostics`**, and **`0` calls to `test_sound_law` or `test_rule_cascade`**.
- **Why?** Polynesian sound changes are predominantly unconditional mergers/debuccalizations (`*t>k`, `*k>ʔ`, `*f>h`, `*ŋ>n`, `*l>r`, `*h>∅`, `*s>h`), with only one minor conditioned change (`tongic` `*t > s / _ i` in `miti > misi`, which the agent handled via an unconditioned exception claim `csp-15a286aa -> *t`).
- **Updated post-Wave-2 deterministic `assembly` oracle ceiling (`$0`, `tools/oracle_ceiling.py`):** Under Wave 1 + Wave 2 (`ceiling-v1`), the gold-assisted `assembly` oracle reaches **`42/46` (`91.30%`) top & beam exact** (`mean_top_ned = 0.0210`, `mean_top_bcubed_f1 = 0.9937`, `commitments_written = 577`, `0` dropped cycles), up from `39/46` (`84.78%`, `NED 0.0313`) pre-Wave-2.

### 3.3 Wave 1 (`P4a`, `P0`, `P1`) Telemetry

- **`P4a` (`SharedCorrespondenceClaim` auto-expansion & exclusion):** **`100%` (`562/562` previewed; `232/232` committed)** of `shared_claims` used `member_set_ids = None` auto-expansion (`tongic` `22`, `futunic` `27`, `marquesic` `24`, `tahitic` `38`, `central_eastern` `29`, `nuclear_polynesian` `72`, `proto_polynesian` `20`). **`0` claims used `exclude_set_ids`**—when `nuclear_polynesian` T23 & T24 hit `invalid-shared-claim` due to `choices` overlapping auto-expanded patterns, the model removed the overlapping `choices` on T25 instead of carving `exclude_set_ids`.
- **`P0` (`split_cognate_concepts`, `realign`, `segment_morphemes`):**
  - `summarize_correspondences` surfaced split cognate sets on **`5` (`tongic`), `9` (`futunic`), `4` (`marquesic`), `9` (`tahitic`), `7` (`central_eastern`), `15` (`nuclear_polynesian`), and `11` (`proto_polynesian`)** concepts—notably flagging both components of double-root/chimera concepts `1209`, `1212`, `1920`, `646`, and `1443` (`3` components at root).
  - The agent called **`realign` `1` time** (`futunic` T22 on concept `778` SMOKE `cog:walworthpolynesian:527`, separating `EastFutuna` `aːu+sia` vs `EastUvea` `ʔahu`), **`segment_morphemes` `0` times**, and **`split_cognate_concepts` tool `0` times**.
- **`P1` (`k=3` survey cap, `g<=1` pruning, & payload slimming):**

| Node | Survey Cap (`k`) | `max_group_deviations` | `assembly_work` (`proj_col` / `cand_tup` / `aln_calls` / `pruned`) | `get_alignments` Calls (Max Bytes) | `get_alignments` Filtered Cands (`top1`) | `summarize_correspondences` Max Bytes | `test_proto_assembly` `detail="summary"` / Total |
|---|---:|---:|---|---:|---:|---:|---:|
| `tongic` | `3` | `1` | `494 / 56 / 52 / 35` | `4` (`18,311 B`) | `—` | `57,817 B` | `0 / 1` |
| `futunic` | `3` | `1` | `419 / 56 / 50 / 8` | `9` (`15,755 B`) | `—` | `51,013 B` | `0 / 4` |
| `marquesic` | `3` | `1` | `531 / 60 / 57 / 30` | `4` (`64,113 B`) | `—` | `59,078 B` | `2 / 2` |
| `tahitic` | `3` | `1` | `819 / 64 / 57 / 23` | `5` (`15,714 B`) | `—` | `63,376 B` | `1 / 4` |
| **`central_eastern`** | `3` | `1` | **`2,096 / 205 / 201 / 72`** | **`3` (`27,776 B`)** | **`63`** (`7+39+17`) | `68,128 B` | `0 / 3` |
| **`nuclear_polynesian`** | `3` | `1` | **`2,504 / 181 / 167 / 134`** | **`4` (`27,774 B`)** | **`42`** (`2+25+9+6`) | `67,880 B` | `6 / 7` |
| **`proto_polynesian`** | `3` | `1` | **`2,470 / 219 / 207 / 194`** | **`5` (`12,816 B`)** | **`69`** (`12+14+12+16+15`) | `76,588 B` | `0 / 6` |

- At `central_eastern`, `get_alignments` defaulted to `candidate_mode="top1"`, filtering `63` lower-rank child candidates across `3` calls and capping max `get_alignments` payload at **`27,776 B`** vs **`295,913 B`** in `B08` Stage 2a (`-90.6%`), while `test_rule_cascade` was never called (`0` calls vs `326,495 B` / `462,494 B` in `B08`).

---

## 4. Root `proto_polynesian` Evaluation (`N = 46`), Flips, Defects, & `$0` Replay

### 4.1 Live vs Deterministic Oracles & `$0` Counterfactual Replay

| System / Regime | Gold Access | Top Exact (`N=46`) | Beam Exact (`k=5`) | Mean Top NED | Mean Beam NED | Word F1 | `R06` Corpus F1 (`P` / `R`) |
|---|---|---:|---:|---:|---:|---:|---:|
| Deterministic `context_free` oracle | Yes (per-branch) | `27/46` (`58.70%`) | `40/46` (`86.96%`) | `0.1474` | `0.0296` | `0.9629` | — |
| `B06b` Live (`single_winner_none` / `tied_beam_0_5`) | Zero | `30/46` (`65.22%`) | `30/46` (`65.22%`) | `0.1673` | `0.1625` | `0.9384` | `0.7550` (`0.7593` / `0.7508`) |
| `B07` Live (`single_winner_none` / `tied_beam_0_5`) | Zero | `31/46` (`67.39%`) | `31/46` (`67.39%`) | `0.1392` | `0.1392` | `0.9382` | `0.7903` (`0.7729` / `0.8084`) |
| `B09` `$0` `single_winner_none` replay | Zero | `26/46` (`56.52%`) | `27/46` (`58.70%`) | `0.1807` | `0.1770` | — | `0.7369` (`0.7300` / `0.7439`) |
| `B09` `$0` `tied_beam_0_5` replay | Zero | `26/46` (`56.52%`) | `27/46` (`58.70%`) | `0.1807` | `0.1770` | — | `0.7369` (`0.7300` / `0.7439`) |
| `B09` `$0` `p3_norm_soft_res` replay | Zero | `29/46` (`63.04%`) | `36/46` (`78.26%`) | `0.1747` | `0.0823` | — | `0.7467` (`0.7474` / `0.7460`) |
| `B09` `$0` `p3_cladistic_tie` replay | Zero | `30/46` (`65.22%`) | `36/46` (`78.26%`) | `0.1737` | **`0.0694`** | — | `0.7332` (`0.7356` / `0.7309`) |
| **`B09` Live (`b09_cladistic_tie`)** | **Zero** | **`30/46` (`65.22%`)** | **`36/46` (`78.26%`)** | **`0.1580`** | **`0.0745`** | **`0.9452`** | **`0.7691`** (`0.7729` / `0.7653`) |
| Deterministic `contextual` DSL oracle | Yes (per-branch) | `33/46` (`71.74%`) | `40/46` (`86.96%`) | `0.0969` | `0.0236` | `0.9635` | — |
| Deterministic `assembly` oracle (`577` commitments) | Yes (per-node) | `42/46` (`91.30%`) | `42/46` (`91.30%`) | `0.0210` | `0.0210` | `0.9937` | — |

- **`tie_diagnostics` (`ties-v1`):** `4` exact tied-top concepts (`1239` HOW, `1741` ABOVE, `763` SKIN [1 of 2 exact], `778` SMOKE), `0` tie-saturated concepts, `expected_top_exact = 29.5` (`64.13%`). Note that `1203` LONG (`*loa` `0.3731405` vs `*loloa` `0.3731398`) is a non-tied top-1 win by `7.5e-7`.
- **Counterfactual Replay & `rebound_nodes`:** `live_beam_matches_b09_cladistic_tie_replay == True` on **all `7/7` nodes** (`rebound_nodes = {}`). On the other `4` counterfactual regimes (`single_winner_none`, `tied_beam_0_5`, `p3_norm_soft_res`, `p3_cladistic_tie`), multi-level nodes **`central_eastern` (`216` sets), `nuclear_polynesian` (`287` sets), and `proto_polynesian` (`180` sets)** rebound against the counterfactual child output beams (`rebound_merges_with_pairs = []`); notice `b09_cladistic_tie` improves over `p3_cladistic_tie` on both `mean_top_ned` (`0.1737 -> 0.1580`) and `R06 F1` (`0.7332 -> 0.7691`)!

### 4.2 Concept-by-Concept Flips (`B07 -> B09` and `B06b -> B09`) & Full Miss Taxonomy

#### `B07 -> B09` Top-1 Flips (`5` flips: `+2` gains / `-3` regressions; all `3` regressions stay `beam_exact = True`)

| Flip | Concept | Gloss | Gold | `B07` Top (`NED`) | `B09` Top (`NED`) | `B09` Beam Best (`NED`) | Mechanism |
|---|---|---|---|---|---|---|---|
| **Gain (+1)** | `671` | SAND | `ʔone` | `ʔone+ʔone` (`0.556`) | **`ʔone`** (`0.000`) | `ʔone` (`0.000`) | `P3` `cladistic_tie` at `tongic` prevented witness graft |
| **Gain (+1)** | `1203` | LONG | `loa` | `loː+loa` (`0.500`) | **`loa`** (`0.000`) | `loa` (`0.000`) | `P3` `cladistic_tie` at `tongic` tied `*loa` = `*loː+loa` |
| **Loss (-1)** | `937` | BIRD | `manu` | `manu` (`0.000`) | `manu+lele` (`0.556`) | **`manu`** (`0.000`, #2 `0.263`) | `futunic` `+lele` graft outranked simplex `manu` (`0.661` vs `0.263`) |
| **Loss (-1)** | `1394` | BONE | `hui` | `hui` (`0.000`) | `huvi` (`0.250`) | **`hui`** (`0.000`, #2 `0.270`) | `NPn` `*null+ivi` (`0.774`) blended `*v` into `huvi` (`0.286` vs `0.270`) |
| **Loss (-1)** | `1443` | WALK | `roː` / `ʔalu` / `saʔele` / `fano` | `ʔalu` (`0.000`) | `saele` (`0.167`) | **`saʔele`** (`0.000`, #2 `0.416`) | `NPn` `*ʔ` loss outranked `tongic` `*ʔ` (`0.504` vs `0.416`) |

- **Compared against `B06b` (`8` flips: `+4` / `-4`):** Gains on `658` (`*ʔuha`), `1209` (`*au`), `1233` (`*poː`), `1920` (`*miti`); losses on `937`, `1237`, `1443`, `1485` (of which `937`, `1443`, `1485` are `beam_exact = True`).

#### Complete `16` Miss Taxonomy (`6` Beam-Exact Ranking Misses + `10` Beam Misses)

1. **Beam-Exact Top-1 Ranking Misses (`6/16`, all `oracle_reachable = True`):**
   - `937` BIRD (`*manu+lele` `0.661` > **`*manu`** `0.263`), `1394` BONE (`*huvi` `0.286` > **`*hui`** `0.270`), `1443` WALK (`*saele` `0.504` > **`*saʔele`** `0.416`), `1485` BELOW (`*i+lalo` `0.327` > **`*lalo`** `0.196`), `1741` ABOVE (`*i+ʔʔluŋa` `0.234` tied with **`*i+luŋa`** `0.234`), `2105` FEMALE PERSON (`*fine` `0.348` > **`*fa+fine`** `0.290`).
2. **Oracle-Reachable Beam Misses (`3/16`):**
   - `1237` WHERE (top `*ʔofeː` `1.000`, best `*ʔfeːa` `0.500`, gold `*fea`): `NPn` `Samoan ʔo+` span + `tongic` `*ʔi+feː`.
   - `1408` HEAR (top/best `*noŋo` `0.250`, gold `*roŋo`): Tongic `n` assimilation (`fe+noŋo`/`faː+noŋo`) vs PNP `*loŋo`.
   - `1439` SWIM (top `*kau` `0.571`, best `*ka+kau` `0.143`, gold `*kau+kau`): partial vs full reduplication.
3. **Non-Oracle-Reachable Beam Misses (`7/16`, `oracle_reachable = False`):**
   - `*v` vs `*w` orthography (`2`): `2098` FOOT (`*vaʔe` `0.250` vs `*waʔe`), `1028` YAWN (`*ma+mao` `0.571`, best `*mava+mao` `0.375` vs `*mawa+wa`).
   - `*r` vs `*l` merger (`1`): `646` ASH (top `*efu+efu` `0.571`, best `*efu` `0.250` vs `*refu`).
   - Morphological / compound / suppletive targets (`4`): `1217` FATHER (`*tama` `0.429` vs `*tama+na`), `1239` HOW (`*fe+fe` `0.333` vs `*pe+fea`), `1212` WE (`*mau+tolu` `0.556`, best `*ki+tau+tolu` `0.273` vs `*ki+ma+tou`), `778` SMOKE (`*asu` `0.750`, best `*aːu+asu` `0.625` vs `*ʔahu+afi`).

### 4.3 `R07` Critic Defect Forensics (`2` Defects Across `7` Nodes)

1. **`tahitic` — `uninspected_outgroup_citation` (Concept `1217` FATHER, `csu-ddb2ce46e9081efe20ce1ca2`):** Claim `csp-37a82b5ce087890bc83a4bdc` (`['a', 'e', 'e'] -> *a`, `confidence = 0.95`) cited external outgroups `['walworthpolynesian:Niuean', 'walworthpolynesian:Samoan', 'walworthpolynesian:Tongan']` in `directionality_rationale` ("while Maori and all external Polynesian outgroups (Niuean, Samoan, Tongan) retain *matua"). Although T26 called `search_forms(concept_ids=['1217', ...])`, omitting `scope='available_tree'` restricted the query to `active_children` (`Maori`, `Tahitian`, `Rarotongan`), leaving outgroup forms for `1217` uninspected.
2. **`proto_polynesian` — `identity_confidence_length_bias` (Set `csu-dc58f2cb47db1961f7780aa8`):** Claim `csp-b39c8ff386bdc7c00623a465` (`['h', 'h'] -> *h`, `support = 1`, `rationale = "Tongic [h] corresponds to Nuclear Polynesian [h] in loanwords retaining *h."`) committed an unanimous identity correspondence at `confidence = 0.95 < 1.0` while `proto_polynesian` had `36` multi-candidate concepts of unequal segment length, introducing length-bias against longer candidates.

### 4.4 `assembly_provenance_target_join` (`B06b -> B07 -> B09`)

| Category (`proto_polynesian`, `N=46`) | `B06b` Flagged (`Miss/Hit`) | `B07` Flagged (`Miss/Hit`) | `B09` Flagged (`Miss/Hit`) | `B07` -> `B09` Miss Recall / Precision |
|---|---:|---:|---:|---:|
| `provenance_flagged_any` | `17` (`11/6`) | `21` (`14/7`) | `17` (`11/6`) | `93.3% / 66.7%` -> `68.8% / 64.7%` |
| `structural_locus_any` | `13` (`10/3`) | `17` (`14/3`) | `12` (`8/4`) | `93.3% / 82.4%` -> `50.0% / 66.7%` |
| `single_clade_passthrough` | `2` (`1/1`) | `2` (`0/2`) | `0` (`0/0`) | `0.0% / —` -> `0.0% / —` |
| `peripheral_single_witness` | `5` (`5/0`) | `11` (`11/0`) | **`1` (`1/0`: `1741`)** | `73.3% / 100.0%` -> **`6.3% / 100.0%`** |
| `multi_witness_uncommitted_mix` | `5` (`5/0`) | `1` (`1/0`) | `7` (`6/1`) | `6.7% / 100.0%` -> `37.5% / 85.7%` |
| `uncommitted_multi_witness_core` | `9` (`7/2`) | `4` (`3/1`) | `10` (`7/3`) | `20.0% / 75.0%` -> `43.8% / 70.0%` |

**Takeaway:** `B09` validates the Wave 1 + Wave 2 architecture end-to-end on Polynesian: `peripheral_single_witness` misses collapsed **`11 -> 1`**, `central_eastern` resolved cleanly in **`19` turns (`$0.4394`, `0` compactions)**, total spend dropped to **`$3.8452` cached** (`-27.5%` vs `B07`), and live `proto_polynesian` beam exact hit **`36/46` (`78.26%`, `NED 0.0745`)**—leaving top-1 beam selection (`30/46` vs `36/46`) and live `P2-Slim` / `phoneme_classes` utilization as the primary remaining headroom.
