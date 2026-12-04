# Real-Family Live Benchmarks: Burmish & Polynesian (`B02`–`B10b` & Post-Audit Replays)

This summary consolidates the full live benchmark progression (`B02` through `B09`,
November 2026), post-Part-1 Audit Stabilization `$0` offline counterfactual
verifications, and the post-Part-1 live validation runs (`B10b`, December 2026) across
two real CLDF language families:

- **Burmish (`benchmarks/burmish.json`):** 7 modern daughter varieties, **3 internal
  nodes** (`maruic -> burmic -> proto_burmish`), **`N = 54`** validated `proto_burmish`
  root targets (Hill & Gong / Huang), **`N = 37`** Old Burmese `burmic`
  `provisional_proxy` targets, `units-v2` partial cognacy, **`tones_preserved = true`**.
- **Polynesian (`benchmarks/polynesian.json`):** 10 modern daughter varieties, **7
  internal nodes** across 5 phylogenetic levels (`tongic -> futunic -> marquesic ->
  tahitic -> central_eastern -> nuclear_polynesian -> proto_polynesian`), **`N = 46`**
  validated `proto_polynesian` root targets (Walworth), `units-v2` partial cognacy,
  **`tones_preserved = false`**.

All live runs executed serially under pre-registered two-stage single-checkpoint gates
(`Stage 1 leaf-parent gate -> $0 audit -> Stage 2 --resume`), verified prefix-cache cost
caps, and full `request-journal-v1` certification (`history_certified = true`; `0`
unknown-cost requests across `B02`–`B09` and `B10b` Burmish, and `1` read-timeout request
on `B10b` Polynesian resumed safely under `--unknown-cost-reserve-usd 0.5`).

---

## 1. Executive Summary & Headline `B09` Results

Under `B09` (`gemini/gemini-3.8-flash`, `--preset gemini --reasoning-effort medium`,
`temperature = 1.0`, `48k` [`49,152`] output cap, `256k` compaction watermark, Wave 1
`P4a` + `P0` + `P1` and Wave 2 `P2-Slim` + `P3` `cladistic_tie` +
`--phoneme-class-mode model`), both families completed end-to-end with **`10/10` internal
nodes committed cleanly** and zero fallbacks, truncations, or HTTP retries:

| Family (`B09` Live) | Nodes | Turns / Reqs | Retries / Trunc / Fallbacks | Cached Spend (Uncached) | Cache Hit | Peak Input | Root Headline Accuracy | `R06` Corpus F1 | `R07` Defects (Pre-Audit) |
| --- | :---: | ---: | :---: | ---: | ---: | ---: | --- | ---: | ---: |
| **Burmish** (`N=54` root, `N=37` proxy) | **`3/3`** | `75 / 75` | `0 / 0 / 0` | **`$3.0183`** (`$9.6507`) | `79.45%` | `271,237` | `proto_burmish`: **`2/54` (`3.7%`) full beam exact** (`0/54` top), `NED 0.6971` / beam `0.6067`; `8/54` seg-top / `11/54` seg-beam; `burmic`: **`1/37` top / `2/37` beam** | `0.5401` (`pb`) / `0.5162` (`burmic`) | **`0`** (`0/0/0`) |
| **Polynesian** (`N=46` root) | **`7/7`** | `160 / 160` | `0 / 0 / 0` | **`$3.8452`** (`$16.5383`) | `89.79%` | `257,479` | `proto_polynesian`: **`30/46` (`65.22%`) top / `36/46` (`78.26%`) beam exact**, `NED 0.1580` / beam **`0.0745`**, peripheral misses **`11 -> 1`** | `0.7691` | `2` (mild) |
| **Combined `B09`** | **`10/10`** | `235 / 235` | **`0 / 0 / 0`** | **`$6.8635`** (`$26.1890`) | `85.94%` | `271,237` | `10/10` nodes bit-for-bit parity with `$0` `b09_cladistic_tie` replay (`rebound_nodes == {}`) | — | `2` |

Banked `B09` artifacts reside in ignored directories
`runs/experiments/b09-burmish-gemini-benchmark/` and
`runs/experiments/b09-polynesian-gemini-benchmark/`.

---

## 2. Burmish Live Progression (`B02 -> B04 -> B07 -> B08 -> B09 -> B10b`)

| Stage (Protocol / Regime) | Nodes | Turns | Cached USD | Cache Hit | Peak Prompt | `proto_burmish` Full (Top / Beam) | `proto_burmish` NED (Top / Beam) | `proto_burmish` Seg-Only (Top / Beam) | `burmic` Proxy Full (Top / Beam) | `R06` F1 (`pb` / `burmic`) | `R07` Defects |
| --- | :---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: | :---: | ---: |
| **`B02`** (`v1`, `32k` cap) | `0/3` *(maruic halt)* | `22` | `$1.2368` | `80.92%` | `483,849` | — | — | — | — | — | — |
| **`B04`** (`B03` `v2`, `48k` cap) | `3/3` | `62` | `$3.8010` | `68.06%` | `336,297` | `0/54` / `0/54` | `0.7681` / `0.7681` | `3/54` / `3/54` | `0/37` / `0/37` | `0.4252` / `0.4164` | `97` |
| **`B07`** (`B05` + report ext.) | `3/3` | `75` | `$3.0436` | `81.52%` | `257,258` | `0/54` / `0/54` | `0.7544` / `0.7544` | `2/54` / `2/54` | `0/37` / `0/37` | `0.4069` / `0.3801` | `0` *(pre-tier)* |
| **`B08`** (Live `P3` beam) | `3/3` | `76` | **`$2.5897`** | `84.03%` | `271,570` | `0/54` / `0/54` | `0.7371` / `0.6613` | `6/54` / `10/54` | `0/37` / `1/37` | `0.4060` / `0.3913` | `0` *(pre-tier)* |
| **`B09`** (Wave 1 + Wave 2) | `3/3` | `75` | `$3.0183` | `79.45%` | `271,237` | `0/54` / `2/54` (`3.7%`) | `0.6971` / `0.6067` | `8/54` / `11/54` | **`1/37` / `2/37`** | `0.5401` / **`0.5162`** | `8` *(tiered)* |
| **`B10b`** (**Post-Part-1**) | **`3/3`** | `93` | `$2.9782` | **`85.72%`** | `259,031` | `0/54` / **`2/54` (`3.7%`)** | **`0.6362` / `0.5708`** | **`9/54` / `12/54`** *(supra: **`11/54` / `17/54`**)* | `1/37` / `1/37` | **`0.5841`** *(2-pass **`0.5987`**)* / `0.4532` | **`3`** *(tiered, `0` inv. sym.)* |

*Note: Post-stabilization offline `$0` replay of `B09` under the new
`suprasegmental_stripped` diagnostic (`suprasegmental-stripped-v1`, stripping Chao bars,
creaky/breathy/glottal marks, and boundaries beyond `task01-v1`'s superscript digits)
reaches **`7/54` (`12.96%`) top / `14/54` (`25.93%`) beam** on `proto_burmish` (Section 4).*

### Key Inflections & Causal Attribution in Burmish
1. **`B02` `maruic` Halt -> `B03` Scaling Repairs:** Morpheme-sliced `units-v2` expanded
   `maruic` from `150` legacy sets to `738` local `csu-*` sets (`320` `csp-*` patterns).
   `B02` hit Turn 20 output truncation (`32,764` tokens), a `346/394`-set
   `missing-directionality-rationale` false-positive block on unanimous retentions and
   singleton boundaries, and an uncached `$3.50` cap at Turn 22 (`$1.24` actual cached
   spend), halting cleanly at Stage 1 with `$0` downstream waste. `B03` fixed
   summary-preview provenance bloat (`92%` of Turn 17's `267 KB` payload), normalized
   `_supersedes` pagination, added `base_hypothesis_id` incremental patching (`-87.1%`
   patch bytes / `-91.5%` output tokens in `B04`), fixed `inventory_contrast_reductions`
   (`346 -> 3` flagged sets at `maruic`), raised `max_tokens` to `48k`, and switched caps
   to verified cached-adjusted spend.
2. **`B04` `97` Critic Defects -> `B05` & `B07` Clean Hygiene (`97 -> 0`):** `B04`
   achieved the first full `3/3` `units-v2` Burmish completion (`100%` tone preservation
   across `187` beam forms; `3/54` segment-only exact), but surfaced **`97` `R07` critic
   defects** (`96` `uninspected_outgroup_citation`, `1` `identity_confidence_length_bias`).
   After `B05` (survey-outgroup provenance tracking, watermark hysteresis, witness
   slimming, and the residue-drop guard) plus Phase B/C prompt/tool consolidation, `B07`
   cut spend `-19.9%` (`$3.80 -> $3.04`), cut peak prompt `-23.5%` (`336k -> 257k`),
   expanded committed coverage (`404 -> 761` sets), and eliminated all critic defects
   (`97 -> 0`).
3. **`B08` Live Multi-Level `P3` Beam Propagation:** Promoting `p3_norm_soft_res` into
   live traversal lowered spend to `$2.5897` (`84.03%` cache hit) and **beat `B07`'s
   post-hoc `$0` `P3` replay** on every root NED and segmental metric (`6/54` vs `4/54`
   seg-top, `10/54` vs `8/54` seg-beam, `beam_ned 0.6613` vs `0.6740`). Emitting `41/54`
   (`maruic`) and `48/54` (`burmic`) multi-candidate beams *before* `proto_burmish` ran
   let the root survey `789` candidate tuples (`10.4x` `B07`'s `76`).
4. **`B09` First Full-Symbol Exact Hits & `+13.4 pp` `R06` Contrast Jump:**
   - **First full-symbol exact hits in the series:** `proto_burmish` achieved **`2/54`
     (`3.70%`) beam exact** (`1350` `*mjuk⁴`, `1442` `*jap⁴`, both outside the `0/54`
     daughter selection bar), and `burmic` achieved **`1/37` (`2.70%`) top-1 exact**
     (`1382` `*ap⁴`, `p = 0.8261`) and **`2/37` (`5.41%`) beam exact** (`254` `*kap⁴`),
     with `100%` tone preservation across all `759` beam candidates.
   - **Wave 1 + Wave 2 scaling:** `P4a` auto-expansion let `maruic` commit `355` sets
     (`2.98x` `B08`) in `11` turns (`$0.5030`, cutting unaccounted columns
     `79.97% -> 40.31%`), while `P1` (`k=3`, `g<=1`) reduced `proto_burmish` survey tuples
     `-45.2%` (`789 -> 432`).
   - **5-regime `$0` counterfactual attribution on `B09`:** Because `0` conditioned claims
     were authored live, the replay isolates what drove the `+0.1340` `proto_burmish` and
     `+0.1250` `burmic` `R06` F1 jump:

| `B09` Burmish `$0` Replay Regime | Multi-Cand (`m`/`b`/`p`) | `proto_burmish` Full (Top / Beam) | `proto_burmish` NED (Top / Beam) | `proto_burmish` Seg (Top / Beam) | `proto_burmish` `R06` F1 | `burmic` Full (Top / Beam) | `burmic` `R06` F1 |
| --- | :---: | :---: | :---: | :---: | ---: | :---: | ---: |
| `single_winner_none` / `tied_beam_0_5` | `12 / 11 / 17` | `0/54` / `0/54` | `0.7508` / `0.7304` | `6/54` / `6/54` | `0.3850` | `1/37` / `1/37` | `0.4929` |
| `p3_norm_soft_res` | `53 / 54 / 54` | `0/54` / `2/54` | `0.7017` / `0.6105` | `7/54` / `11/54` | `0.5043` (`+0.1193`) | `1/37` / `2/37` | `0.4949` |
| `p3_cladistic_tie` | `53 / 54 / 54` | `0/54` / `2/54` | `0.7017` / `0.6092` | `7/54` / `11/54` | `0.5330` (`+0.0287`) | `1/37` / `2/37` | **`0.5170`** |
| **`b09_cladistic_tie` (live parity)** | **`53 / 54 / 54`** | `0/54` / **`2/54`** | **`0.6971` / `0.6067`** | **`8/54` / `11/54`** | **`0.5401`** (`+0.0071`) | **`1/37` / `2/37`** | `0.5162` |

`P4a` coverage alone lifted `burmic` `single_winner_none` `R06` from `0.3913` (`B08`) to
`0.4929`, `P3` multi-candidate beam propagation added `+0.1193` `R06` at `proto_burmish`,
and `cladistic_tie` added `+0.0358` more while demoting prefix/suffix contamination on
`272` (`*hȵap³¹`), `3424` (`*ẽ⁵¹`), and `1223` (`*n̥a⁵³`).

---

## 3. Polynesian Live Progression (`B04 -> B06b -> B07 -> B08 -> B09 -> B10b`)

| Stage (Protocol / Regime) | Nodes | Turns (Reqs) | Cached USD | Cache Hit | Peak Prompt | `proto_polynesian` Top / Beam Exact (`N=46`) | NED (Top / Beam) | `R06` F1 | Root Unacc. Col % | Periph. Single-Wit. Misses | `R07` Defects |
| --- | :---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: |
| **`B04`** (`B03` `v2`) | `3/7` *(tahitic T19 halt)* | `83` (`84`) | `$6.0715` | `66.11%` | `494,693` | — | — | — | — | — | `34` |
| **`B06b`** (`B05` fixes) | `7/7` | `159` (`159`) | `$4.5230` | `86.69%` | `256,170` | `30/46` (`65.2%`) / `30/46` (`65.2%`) | `0.1673` / `0.1625` | `0.7550` | `40.94%` | `5` | `1` *(pre-tier)* |
| **`B07`** (Phase B/C + ext.) | `7/7` | `180` (`181`) | `$5.3034` | `87.47%` | `259,213` | **`31/46` (`67.4%`)** / `31/46` (`67.4%`) | **`0.1392`** / `0.1392` | **`0.7903`** | `37.40%` | `11` | `0` *(pre-tier)* |
| **`B08`** (Live `P3`, no `k` cap) | `4/7` *(2× CE 36t halt)* | `177` (`187`) | `$7.8142` | `81.41%` | `585,531` | — | — | — | — | — | `0` *(pre-tier)* |
| **`B09`** (Wave 1 + Wave 2) | `7/7` | `160` (`160`) | **`$3.8452`** | **`89.79%`** | `257,479` | `30/46` (`65.2%`) / **`36/46` (`78.3%`)** | `0.1580` / **`0.0745`** | `0.7691` | `27.80%` | **`1`** | `23` *(tiered)* |
| **`B10b`** (**Post-Part-1**) | **`7/7`** | `193` *(`264` total / `265` reqs)* | `$7.1217` *(+1 unk.)* | `88.89%` | **`257,433`** | `30/46` (`65.2%`) / `34/46` (`73.9%`) | `0.1535` / `0.0832` | `0.7828` *(2-pass `0.7820`)* | **`16.59%`** | `2` | **`11`** *(tiered, `0` inv. sym.)* |

### Key Inflections in Polynesian
1. **`B04` `tahitic` Budget Halt -> `B05` Consolidation -> `B06b` `-60%` Spend Drop:**
   `B04` halted cleanly pre-dispatch on `tahitic` Turn 19 (`$6.0715 >= $6.00` cap) due to
   two discoveries: (i) `SetOutgroupProfile.witnesses` (`599` witness objects / `1,668`
   `PieceSource` dicts) bloated `tahitic` Turn 13's survey to **`517 KB`** (`494,693`
   peak tokens), and (ii) a single-threshold `256k` watermark thrashed `marquesic`'s
   prefix cache for 5 straight turns (`$1.26` in 5 turns). `B04` also hit `34` critic
   defects, including `2` `silent_residue_drop_truncation` regressions (`futunic`,
   `marquesic`). `B05` stripped `SetOutgroupProfile.witnesses` (`517 KB -> ~64 KB`),
   added watermark hysteresis (`0.65x` low target + zero-lag post-append projection), and
   guarded `residue_policy="drop"` against `>5%` column erasure. In **`B06b`**, spend on
   Nodes 1–4 dropped **`-60.06%`** (`$6.0715 -> $2.4250`), all `7/7` nodes completed for
   `$4.5230` (`86.69%` cache hit, `1` critic defect), and `proto_polynesian` reached
   **`30/46` (`65.22%`) top exact**—beating the `27/46` `context_free` oracle while
   splitting the classic Proto-Polynesian laryngeal/sibilant triad (`*s` vs `*h` vs `*ʔ`)
   purely bottom-up.
2. **`B07` `0` Defects & Witness-Graft Isolation:** `B07` eliminated the final critic
   defect (`1 -> 0`) and `unknown-node` errors (`3 -> 0`), lifting root top exact to
   **`31/46` (`67.39%`, `NED 0.1392`, `R06 F1 0.7903`)** by fixing all 5 `B06b`
   `nuclear_polynesian` grafts (`658` `*ʔuha`, `1209` `*au`, `1233` `*poː`, `1394` `*hui`,
   `1920` `*miti`). Switching the root witness from `nuclear_polynesian` to `tongic`
   introduced 4 `tongic` witness grafts (`671` `*ʔone+ʔone`, `1203` `*loː+loa`, `1237`
   `*ʔi+fe`, `1485` `*ʔi+lalo`), driving `11` `peripheral_single_witness` misses flagged
   at `100%` precision by `assembly_provenance`.
3. **`B08` `central_eastern` Compaction Stall -> Tier-3 Compaction & Wave 1 `P1`:**
   In `B08`, all 4 leaf-parent clades committed cleanly (`$2.5541`, `0` defects, `21–35`
   multi-candidate concepts each), but `central_eastern` (consuming `K=5` beams from both
   children) twice hit `36/36` turns (`$7.8142`, `10` `HTTP 429` retries, `585,531` peak):
   first because single-call `search_forms` (`167 KB`), `get_alignments` (`296 KB`), and
   `test_rule_cascade` (`326 KB`) were immune to per-tool `keep_live = 2` compaction, and
   on Stage 2b resume (after Tier-3 escalation `342e3db` compacted a `441 KB`
   `search_forms` page, cutting prompt size `585k -> 365k`) because an unsuperseded
   `462 KB` `test_rule_cascade` (`260` `final_forms`) stayed pinned above `357k`.
4. **`B09` Record-Low Spend (`$3.8452`) & `36/46` (`78.26%`) Live Beam Exact:**
   - Wave 1 `P1` (`k=3`, `g<=1`, `get_alignments(candidate_mode="top1")` cutting
     `central_eastern` max alignment payload `-90.6%` to `27.8 KB`) plus `P4a` (`100%` of
     `232` committed `shared_claims` auto-expanded) solved **`central_eastern` in `19`
     turns (`$0.4394`, `0` compactions, `6.03%` unaccounted columns)**—a **`12.0x`** cost
     reduction vs `B08`'s failed `central_eastern` attempts.
   - Across all `7/7` nodes, spend dropped to **`$3.8452`** (`-27.5%` vs `B07`, `89.79%`
     cache hit, `0` retries, `257,479` peak). Root live beam exact jumped **`+10.87 pp`
     (`31/46 -> 36/46 = 78.26%`)**, `mean_beam_ned` dropped **`-46.5%`
     (`0.1392 -> 0.0745`)**, root unaccounted columns fell `37.40% -> 27.80%`
     (`nuclear_polynesian` `46.8% -> 12.1%`), and `cladistic_tie` + `26`
     `span_dispositions` (merged via `base_hypothesis_id` on `6/7` nodes) collapsed
     **`peripheral_single_witness` misses `11 -> 1`**, fixing `671` SAND (`*ʔone`) and
     `1203` LONG (`*loa`).
   - All `3` `B07 -> B09` top-1 regressions (`937` BIRD `*manu`, `1394` BONE `*hui`,
     `1443` WALK `*saʔele`) remained beam-exact at rank 2, leaving a 6-concept live
     top-1 ranking gap (`30/46` top vs `36/46` beam; `2` mild critic defects: `tahitic`
     uninspected outgroup on `1217`, `proto_polynesian` `[h, h]` at `0.95`).

---

## 4. Post-Part-1 Audit Stabilization: `$0` Counterfactual Replays & Tiered Critic Audit (2026-11-27)

Following `B09`, the Part 1 codebase audit ([codebase_audit_part1.md](codebase_audit_part1.md))
drove two strictly offline stabilization waves (`fix/part1-audit-stabilization`, `$0` live
spend):
- **Beam Math & Scoring:** Normalized `beam.normalize_and_prune` so
  `log_score = min(0.0, score - normalizer) <= 0.0` (eliminating positive log-scores),
  tracked pre-normalization `raw_log_mass` for `evidence_quality_m`, renormalized `k=3`
  capped distributions, replaced the `1e-6` witness penalty with ~60/40
  `RESIDUE_WITNESS_SECONDARY_PENALTY`, and added `STEM_FIRST_TIE_BREAK_EPSILON = 1e-4`
  plus `Δg`-exempt `cladistic_tie` spans.
- **Alignment, Structural Guards, & Context Screening:** Stripped `+`/`-` before LingPy
  SCA and deterministically re-inserted them at their phonetic seam (reserving
  `legacy_boundary_blocks=True` strictly for persisted legacy replay so all `364/364`
  historical scores and `11/11` legacy Burmish beams stay invariant); barred literal
  `*+`/`*-`/`*null` proto-segments on new commits; made rule environments
  boundary-transparent; and upgraded `context_association_pairs` (`alpha = 0.05`, exact
  Fisher `p`-ranking, model-controlled natural-class testing).
- **Evaluation & Tiered `R07` Critic:** Added 2-pass relabelling-invariant `R06`
  (`relabel_invariant_corpus_bcubed_f1`) + beam-best `R06`, additive
  `suprasegmental_stripped` (`suprasegmental-stripped-v1`), and tiered `R07` critic audits
  separating hard defects (`invalid_proto_symbol_commitment`,
  `unanimous_outgroup_contradiction`) from non-blocking `advisory_warnings`
  (`unaddressed_strong_context_split`, `commitment_sliced_peripheral_span`).

Offline `$0` counterfactual verification over banked `B07`–`B09` runs established:

| Banked Run (`b09_cladistic_tie` Post-Stage-2 Replay) | Target (`N`) | Full Exact (Top / Beam) | Full NED (Top / Beam) | `suprasegmental_stripped` (Top / Beam) | `R06` Legacy -> 2-Pass Relabel-Inv (Beam) | Key Replay Finding |
| --- | --- | :---: | :---: | :---: | :---: | --- |
| **`B09` Burmish** | `proto_burmish` (`54`) | `0/54` / `2/54` (`3.70%`) | `0.7025` / `0.6131` | **`7/54` (`12.96%`) / `14/54` (`25.93%`)** *(NED `0.5972` / `0.4591`)* | `0.4931` -> **`0.5246`** (`+0.0315`) | `0` positive `log_score`s; `burmic` (`N=37`): `1/37` / `2/37` full, `2/37` / `3/37` supra, `R06` `0.4984 -> 0.5115` |
| `B08` Burmish *(ref.)* | `proto_burmish` (`54`) | `0/54` / `1/54` | `0.7243` / — | `7/54` / `14/54` | `— -> 0.4772` | Confirms `B09`'s `+0.0474` relabel-invariant `R06` lead |
| `B07` Burmish *(ref.)* | `proto_burmish` (`54`) | `0/54` / `0/54` | `0.7164` / — | `4/54` / `13/54` | `— -> 0.5134` | Confirms `B09`'s `+2` full beam and `+3` supra top hits |
| **`B09` Polynesian** | `proto_polynesian` (`46`) | **`30/46` (`65.22%`)** / `34/46` (`73.91%`) | `0.1627` / `0.1052` | `30/46` (`0.1491`) / `34/46` (`0.0958`) | `0.7159` -> `0.7174` (**`0.8200`** beam) | **`1394` (`*hui`) recovers to Top-1 exact** (`p = 0.3528` vs `*null u i` `0.2247`); `1443` `*saʔele` stays rank #2 |
| `B08` Polynesian *(ref.)* | `proto_polynesian` (`46`) | **`33/46` (`71.74%`) / `37/46` (`80.43%`)** | `—` / **`0.0512`** | — | `—` (**`0.8905`** beam) | Highest banked Polynesian replay under stabilized beam math |
| `B07` Polynesian *(ref.)* | `proto_polynesian` (`46`) | `31/46` / `35/46` | — | — | `—` (`0.8633` beam) | Stable top-1, `+4` beam exact vs live `B07` |

- **Zero Positive Log-Scores:** **`0 / 5,361`** replayed candidates had `log_score > 0.0`
  (`max_log_score = 0.000000`).
- **Tiered `R07` Critic Audit on Pre-Stabilization `B09` Commits:** Retroactively
  auditing `B09`'s pre-stabilization commits surfaced the exact defects now prevented at
  commit time:
  - **`B09` Burmish:** **`8` hard defects** (`4` `invalid_proto_symbol_commitment`
    catching committed `*+` and `3` orphaned spans; `4`
    `unanimous_outgroup_contradiction`) + **`4` advisory warnings** (`3`
    `unaddressed_strong_context_split`, `1` `commitment_sliced_peripheral_span`).
  - **`B09` Polynesian:** **`23` hard defects** (`1` `uninspected_outgroup_citation`; `11`
    `invalid_proto_symbol_commitment` catching literal `*null`, committed `*+`, and
    orphaned spans; `11` `unanimous_outgroup_contradiction`; `0`
    `identity_confidence_length_bias`) + **`8` advisory warnings** (`6`
    `unaddressed_strong_context_split`, `2` `commitment_sliced_peripheral_span`).

---

## 5. `B10b` Live Post-Part-1 Validation (`B09` vs `B10b`, 2026-12-03/04)

Fresh serial live benchmarks (`gemini/gemini-3.8-flash`, same `B09` profile on the
stabilized `fix/part1-audit-stabilization` codebase) completed **`10/10` internal nodes
without fallback** (`runs/experiments/b10b-burmish-gemini-benchmark/` and
`runs/experiments/b10b-polynesian-gemini-benchmark/`, bit-for-bit parity on `$0`
`b09_cladistic_tie` replay with `rebound_nodes == {}`):

| Metric (`B09` Live -> `B10b` Live) | Burmish `proto_burmish` (`N=54`) | Polynesian `proto_polynesian` (`N=46`) |
| --- | --- | --- |
| **Nodes committed / turns** | `3/3` · `75 -> 93` turns (`0` retries/trunc.) | `7/7` · `160 -> 193` committed (`264` total / `265` reqs across 2 resumes) |
| **Cached spend (cache hit)** | `$3.02` (`79.5%`) -> **`$2.98`** (`$2.9782`, **`85.7%`** hit) | `$3.85` (`89.8%`) -> `$7.12` (`$7.1217` + 1 unk. timeout, `88.9%` hit) |
| **Full-symbol Top (exact / NED)** | `0/54` (`0.6971`) -> `0/54` (**`0.6362`**) | `30/46` (`65.22%`, `0.1580`) -> `30/46` (`65.22%`, **`0.1535`**) |
| **Full-symbol Beam (exact / NED)** | `2/54` (`0.6067`) -> `2/54` (**`0.5708`**) | `36/46` (`78.26%`, `0.0745`) -> `34/46` (`73.91%`, `0.0832`) |
| **`task01-v1` full-beam (Top / Beam)** | `8/54` (`0.5924`) / `11/54` (`0.4977`) -> **`9/54` (`16.67%`, `0.5126`) / `12/54` (`22.22%`, `0.4454`)** | Matches full-symbol (`tones_preserved = false`) |
| **`suprasegmental-stripped-v1` full-beam** | `8/54` (`0.5904`) / `14/54` (`0.4476`) -> **`11/54` (`20.37%`, `0.4663`) / `17/54` (`31.48%`, `0.3777`)** | Top NED `0.1468` -> **`0.1400`** (`30/46` / `34/46`, beam NED `0.0801`) |
| **`R06` F1 (Top legacy / 2-pass / Beam)** | `0.5401` / `0.5587` / `0.5237` -> **`0.5841` / `0.5987` / `0.5835`** | `0.7691` / `0.7745` / `0.8735` -> **`0.7828` / `0.7820`** / `0.8645` |
| **Root unaccounted column rate** | `65.0%` (`277/426`) -> **`36.1%`** (`88/244`) | `27.8%` (`67/241`) -> **`16.6%`** (`36/217`) |
| **Tied-top concepts (exp. top-exact)** | `12/54` (`0.0`) -> **`1/54`** (`0.0`) | `4/46` (`29.5`) -> **`0/46`** (**`30.0`**) |
| **Positive `log_score` candidates** | `47 / 759` -> **`0 / 779`** (`max = -0.1001`) | `72 / 950` -> **`0 / 1,024`** (`max = 0.0000`) |
| **Tiered `R07` hard defects (`inv. sym.`)** | `8` (`4`) -> **`3`** (**`0`** `invalid_proto_symbol_commitment`) + `4` adv. | `23` (`11`) -> **`11`** (**`0`** `invalid_proto_symbol_commitment`) + `7` adv. |

Key takeaways from `B10b`:
- **Burmish broad improvement:** Boundary-free alignment, normalized beam math, and
  commit-time guards cut `proto_burmish` unaccounted columns nearly in half (`65.0% ->
  36.1%`), collapsed top-1 ties (`12/54 -> 1/54`), cut tiered `R07` hard defects
  `8 -> 3` (`0` invalid-symbol defects; `3` `unanimous_outgroup_contradiction` on
  `maruic`), and lifted every graded root metric (`NED 0.6971 -> 0.6362`, `task01-v1`
  `8/54 -> 9/54` top and `11/54 -> 12/54` beam, `suprasegmental-stripped-v1` `8/54 ->
  11/54` top and `14/54 -> 17/54` beam, `R06` 2-pass `0.5587 -> 0.5987`) at slightly
  lower cached spend (`$2.98` vs `$3.02`). Provisional `burmic` proxy (`N=37`): full-symbol
  `1/37` (`2.70%`, NED `0.7033`) top / `1/37` (NED `0.5784`) beam, `task01-v1` and
  `suprasegmental-stripped-v1` `1/37` top / `3/37` beam, `R06` top `0.4532` legacy /
  `0.4983` 2-pass (beam `0.5375` / `0.5920`).
- **Polynesian cleaner hygiene & top-1 calibration:** Root unaccounted columns dropped
  `27.8% -> 16.6%`, tied-top concepts dropped `4/46 -> 0/46` (raising expected top-exact
  `29.5 -> 30.0`), `R06` top improved `0.7691 -> 0.7828`, `suprasegmental-stripped-v1`
  top NED improved `0.1468 -> 0.1400`, and tiered `R07` hard defects more than halved
  (`23 -> 11`, `0` invalid-symbol defects; `4` `uninspected_outgroup_citation` on
  `marquesic`, `7` `unanimous_outgroup_contradiction` on `nuclear_polynesian`), while
  live beam exact shifted slightly (`36/46 -> 34/46`, beam NED `0.0745 -> 0.0832`, beam
  `R06` `0.8735 -> 0.8645`).
- **Zero conditioned-law / class adoption & live recovery validation:** Both `B10b` runs
  still authored **`0` `phoneme_classes` and `0` conditioned claims** live. Two initial
  abandoned `B10` attempts (`b10-burmish` hit a host-sleep read timeout at Turn 10;
  `b10-polynesian` hit the `36`-turn cap on `tongic`) and `B10b` Polynesian's two
  mid-run resumes (`tahitic` read timeout resumed with `--unknown-cost-reserve-usd 0.5`;
  `central_eastern` 36-turn halt and `nuclear_polynesian`'s `43`-turn solve completed
  under `--resume-max-turns 0 --resume-max-tool-calls 0`) directly validated the two new
  recovery controls without discarding completed checkpoints.

---

## 6. Deterministic Oracle Ceilings & Remaining Linguistic Headroom

Deterministic gold-assisted ceilings (`beam_width = 5` — architectural bounds, never live
baselines) frame how much headroom remains on both families:

| Family & Target (`N`) | Daughter Copy / Selection Bar | `oracle_context_free` (Top / Beam) | `oracle_contextual` (Top / Beam) | `oracle_assembly` (Top & Beam) | Latest Live `B10b` / `B09` (Top / Beam) |
| --- | :---: | :---: | :---: | :---: | :---: |
| **Polynesian `proto_polynesian` (`46`)** | `27/46` single daughter (`38/46` closest-daughter selection bar) | `27/46` (`58.7%`) / `40/46` (`87.0%`) | **`32/46` (`69.6%`) / `41/46` (`89.1%`)** *(pre-stab.: `33/46` / `40/46`)* | **`41/46` (`89.1%`)** *(pre-stab. Wave 2: `42/46` [`91.3%`])* | `B10b`: `30/46` (`65.2%`) / `34/46` (`73.9%`) · `B09`: `30/46` / **`36/46` (`78.3%`)** |
| **Burmish `proto_burmish` (`54`, tones intact)** | `0/54` (`0.0%`) | `6/54` (`11.1%`) / `15/54` (`27.8%`) | `23/54` (`42.6%`) / `32/54` (`59.3%`) | **`49/54` (`90.7%`, `NED 0.0404`)** *(pre-stab.: `42/54`)* | `B10b`: `0/54` / **`2/54` (`3.7%`)** *(`11/54` top / **`17/54` [`31.5%`] supra beam**)* |
| **Burmish `burmic` proxy (`37`, tones intact)** | `0/37` (`0.0%`) | `10/37` (`27.0%`) / `16/37` (`43.2%`) | `13/37` (`35.1%`) / `19/37` (`51.4%`) | **`27/37` (`73.0%`, `NED 0.0779`)** *(pre-stab.: `25/37`)* | `B10b`: `1/37` / `1/37` *(`3/37` supra beam)* · `B09`: `1/37` / **`2/37`** |

*Polynesian `41/46` vs `42/46` distinction:* Wave 2's `P2-Slim` initially lifted the
Polynesian `assembly` oracle from `39/46` to `42/46` (`91.3%`), whereas Part 1
Stabilization's structural guard forbidding literal `proto_segment="+"` commitments (plus
attested rule-level topological ordering and SCC-scoped cycle dropping) establishes the
canonical post-stabilization Polynesian ceilings at **`32/46` (`41/46` beam)** for
`contextual` and **`41/46` (`89.1%`)** for `assembly`. On Burmish, syncing
`oracle_assembly` with post-stabilization boundary-free alignment lifted the ceilings to
**`49/54`** (`proto_burmish`) and **`27/37`** (`burmic`).

### Core Remaining Linguistic & Systems Headroom
1. **Zero Live Adoption of Conditioned Laws (`P2-Slim`) & Natural Classes (`phoneme_classes`):**
   Across all `20` live `B09` + `B10b` nodes (`428` committed turns), Gemini heavily
   adopted `P4a` auto-expansion, `base_hypothesis_id` patching, and `P3`
   `span_dispositions`, yet authored **`0` conditioned claims (`conditioning != None`),
   `0` `merges_with_set_id` splits, `0` `phoneme_classes`, and `0` `test_rule_cascade`
   calls** (`0` committed `test_sound_law` calls; `1` exploratory call on an interrupted
   `central_eastern` attempt)—leaving the entire Burmish `context_free -> contextual` jump
   (`6/54 -> 23/54`) untouched live. Closing this friction (within-pattern natural-class
   screening, `merges_with_set_id` on `SharedCorrespondenceClaim`, and live forward
   verification) is tracked in [capability_gap_analysis.md](capability_gap_analysis.md).
2. **Burmish Tone-Category vs. Chao-Contour Alignment:** While `B09` and `B10b`
   preserved `100%` of tone tokens and `B10b` raised `R06` 2-pass F1 to `0.5987`,
   reconstructing surface Chao contours (`*³¹`, `*⁵¹`, `*⁵⁵`) against abstract category
   numerals (`¹ ² ³ ⁴`) and aligning tones linearly beside segments explains the gap
   between `0/54` full top-1 and `17/54` (`31.48%`) `suprasegmental_stripped` beam exact.
3. **Polynesian Top-1 Beam Selection Gap & Outgroup Contradictions:** `B09` (`36/46`) and
   `B10b` (`34/46`, `0/46` ties) place most gold forms in the top-5 beam, leaving a
   `4`–`6`-concept top-1 ranking gap alongside remaining `unanimous_outgroup_contradiction`
   defects (`3` Burmish, `7` Polynesian). Closing this gap points to live parent-to-child
   forward verification ([forward_prediction_feasibility.md](forward_prediction_feasibility.md)),
   replacing uncalibrated scalar confidence with calibrated scoring, and pairing real
   benchmarks with un-prefiltered and synthetic phylogenies (see
   [codebase_audit_part1.md](codebase_audit_part1.md),
   [hypothesis_criticism_feasibility.md](hypothesis_criticism_feasibility.md),
   [model_diagnostics_r01_r04.md](model_diagnostics_r01_r04.md), and
   [../benchmarks.md](../benchmarks.md)).
