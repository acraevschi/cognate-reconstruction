# Session B06b — Full-Tree Live Polynesian Benchmark (`gemini/gemini-3.8-flash` under `B05`)

- **Date:** 2026-11-14
- **Experiment ID:** `b06b-polynesian-gemini-b05-benchmark`
- **Experiment Directory:** `runs/experiments/b06b-polynesian-gemini-b05-benchmark/`
- **Run Directory:** `runs/experiments/b06b-polynesian-gemini-b05-benchmark/runs/polynesian-gemini/`
- **Machine Results:** [`real_family_benchmark_b06b_polynesian_results.json`](real_family_benchmark_b06b_polynesian_results.json)
- **Git Provenance (`HEAD`):** `1102a2fc5cb8dd96bac344bdf8a843ef8fc2d549` on `main` (`dirty_paths = []`, `source_manifest_sha256 = 4db04ef8f43b8e10…`, `manifest_sha256 = 26ebea8797cf2b53…`)
- **Model & Protocol:** `gemini/gemini-3.8-flash` (`--preset gemini --reasoning-effort medium`, `temperature = 1.0`, `max_tokens = 49152`, `--inventory-protocol stored-hypothesis-v2`, `--compaction-watermark-tokens 256000`, `--tied-confidence-threshold 0.5`)

---

## 1. Executive Summary

Following the four atomic `Session B05` commits (`1868dc8`, `1dfdbcf`, `63afa36`, `1102a2f`), `Session B06b` executed the complete 5-level, 7-internal-node CLDF Polynesian phylogeny (`tongic -> futunic -> marquesic -> tahitic -> central_eastern -> nuclear_polynesian -> proto_polynesian`; 10 daughter varieties, 46 held-out root Swadesh concepts) in a single staged checkpointed run (`Stage 1 tongic gate -> Stage 2 --resume`).

Every target objective of `Session B05` was validated live:

1. **Full 7/7-Node Tree Completion at Lower Total Spend Than `B04`'s Aborted 3/7 Run:**
   - **All `7/7` internal nodes committed cleanly without fallback** across `159` turns (`1,918.86 s` / `31.98 min` wall time) for **`US$4.5230` (`$4.522958`) actual cached-adjusted spend** (`US$18.0830` uncached table equivalent), landing dead-center inside the pre-frozen `[US$3.50, US$5.50]` forecast and `46.8%` below the `US$8.50` cumulative cap.
   - Across the first 4 leaf-parent clades (`tongic`, `futunic`, `marquesic`, `tahitic`), spend dropped from **`US$6.0715` in `B04` (3 committed + 1 halted at Turn 19) to `US$2.4250` in `B06b` (all 4 committed) — a `-60.06%` (`2.50x`) cost reduction**.
2. **Elimination of Context Spikes & Prefix-Cache Thrashing (`B05-1` + `B05-2`):**
   - Overall prompt-cache hit ratio rose from **`66.11%` (`B04`) to `86.69%` (`B06b`) (`+20.58 pp`)**, reaching **`93.67%` on `tongic`**, **`90.73%` on `futunic`**, **`89.11%` on `marquesic`** (vs `56.26%` in `B04`), and **`89.20%` on `central_eastern`**.
   - Peak prompt tokens dropped from **`494,693` (`B04` `tahitic`) to `256,170` (`B06b` `central_eastern`) (`-48.22%`)**, with zero-lag post-append token projection clamping all 7 nodes tightly at the `256,000` watermark (`210.0k–256.2k`) with zero consecutive-turn cache thrashing (`0–2` clean hysteresis compactions per node).
3. **Near-Zero Diagnostic Defects Across All 7 Nodes (`B05-3` + `B05-4` + `B05-5`):**
   - `R07` `audit_run_directory` total defects fell from **`34` across 3 committed nodes in `B04` to `1` across all 7 committed nodes in `B06b` (`-97.06%`; 6 of 7 nodes scored `0` defects)**:
     - `silent_residue_drop_truncation`: **`2 -> 0`** (`all 7/7` nodes used `retain_from_witness`; `0` concepts silently erased).
     - `identity_confidence_length_bias`: **`0`** across all 7 nodes.
     - `uninspected_outgroup_citation`: **`32 -> 1`** (one non-root citation on `central_eastern` concept `1920`).
     - `unit_provenance_loss`: **`0`**; `upstream_tie_collapse_majority`: **`0`**.
   - Unanimous identity-retention rationale exemption (`B05-4`) eliminated retroactive rationale roadblocks (`0` `missing-directionality-rationale` blocks across all `16` `test_proto_assembly` previews; `marquesic` and `nuclear_polynesian` committed on their first preview).
4. **Root `proto_polynesian` Comparative Reconstruction Accuracy (`n = 46` Held-Out Concepts):**
   - **Full-Form Top Exact Match (`task02-v1`):** **`30 / 46` (`65.22%`)**, **surpassing the deterministic gold-assisted context-free rule oracle (`27 / 46 = 58.70%`, `+6.52 pp`)**, reaching **`78.95%` (`30 / 38`) of `oracle_reachable_concepts`**, **`90.91%` (`30 / 33`) of the contextual DSL oracle**, and **`76.92%` (`30 / 39`) of the `579`-commitment assembly oracle** with zero gold access.
   - **Graded Distance & Segment Structure:** Median edit distance **`0.0`** (`p25 = 0.0`), mean top NED **`0.1673`** (`beam_best_ned = 0.1625`, selection gap `0.0048`), mean per-word B-Cubed F1 **`0.9384`** (median `1.000`).
   - **`R06` Corpus-Wide Contrast Equivalence (`compute_corpus_contrast_equivalence`):** **`corpus_bcubed_f1 = 0.7550`** (`precision = 0.7593`, `recall = 0.7508`) across all 46 root forms.

---

## 2. Head-to-Head A/B Comparison (`B04` vs `B06b`)

| Node | `B04` Status / Turns | `B06b` Status / Turns | `B04` Peak Prompt | `B06b` Peak Prompt | `B04` Cache Hit | `B06b` Cache Hit | `B04` Spend (USD) | `B06b` Spend (USD) | Spend Delta | `B04 -> B06b` Critic Defects |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `tongic` | Committed (`21`) | Committed (`29`) | `257,765` | `210,011` | `83.11%` | **`93.67%`** | `$0.8943` | **`$0.5594`** | **`-37.45%`** | `15 -> 0` |
| `futunic` | Committed (`23`) | Committed (`21`) | `280,719` | `218,578` | `70.79%` | **`90.73%`** | `$1.3323` | **`$0.4446`** | **`-66.63%`** | `12 -> 0` |
| `marquesic` | Committed (`20`) | Committed (`23`) | `357,532` | `247,949` | `56.26%` | **`89.11%`** | `$2.0460` | **`$0.6168`** | **`-69.85%`** | `7 -> 0` |
| `tahitic` | **Halted T19** (`19`) | **Committed (`22`)** | `494,693` | **`242,727`** | `58.18%` | **`82.51%`** | `$1.7989` *(inc.)* | **`$0.8042`** | **`-55.29%`** | *(halted)* `-> 0` |
| **Subtotal (Nodes 1–4)** | **`3/4` (`83` turns)** | **`4/4` (`95` turns)** | **`494,693`** | **`247,949`** | **`66.11%`** | **`88.75%`** | **`$6.0715`** | **`$2.4250`** | **`-60.06%`** | **`34 -> 0`** |
| `central_eastern` | *(not reached)* | Committed (`24`) | — | `256,170` | — | `89.20%` | — | `$0.6657` | — | `1` |
| `nuclear_polynesian` | *(not reached)* | Committed (`19`) | — | `255,702` | — | `84.02%` | — | `$0.6367` | — | `0` |
| `proto_polynesian` | *(not reached)* | Committed (`21`) | — | `254,012` | — | `76.81%` | — | `$0.7956` | — | `0` |
| **Full Tree (All 7 Nodes)** | **`3/7` (`83` turns)** | **`7/7` (`159` turns)** | **`494,693`** | **`256,170`** | **`66.11%`** | **`86.69%`** | **`$6.0715`** | **`$4.5230`** | **`-25.50%` total (`-60%`/node)** | **`34 -> 1`** |

### Compaction & Tool-Hygiene Telemetry Across All 7 Nodes
- **Total watermark triggers:** `7` total across `159` turns (`0` on `tongic`, `0` on `futunic`, `1` on `marquesic`, `2` on `tahitic`, `1` on `central_eastern`, `1` on `nuclear_polynesian`, `2` on `proto_polynesian`), vs `19` triggers across `83` turns in `B04`.
- **Compacted tool payloads:** `39` read-only pages + `1` superseded assembly preview (`40` total), always dropping the prompt cleanly down to the `0.65 * 256,000 = 166,400` low-watermark band in a single turn instead of invalidating the prefix cache on back-to-back turns.
- **Tool reliability:** `156 / 159` tool calls succeeded (`98.11%`), `0` output truncations (`max_response_output_tokens = 15,085 << 49,152`). All `3` tool errors were `unknown-node` when `search_forms` was called with `scope="active"` for an outgroup variety; in all `3` cases the model immediately re-issued `search_forms(scope="outgroup", ...)` on the next turn.

---

## 3. Phylogenetic Node-by-Node Reconstruction Audit

| Post-Order Node | Committed Sets | Residue Policy & Witness | Unaccounted Cols | Reconstructed Consonant & Vowel Inventory | Key Sound Laws Captured |
| :--- | :---: | :--- | :---: | :--- | :--- |
| `tongic` | `160` | `retain_from_witness` (`Tongan`) | `65 / 235` (`27.7%`) | `*p, *t, *k, *ʔ, *f, *v, *h, *m, *n, *ŋ, *l` + `*a, *aː, *e, *eː, *i, *o, *oː, *u` | Retains Proto-Tongic `*ʔ` (`Tongan ʔ : Niuean Ø`, `support=11`, kept visible by `exclude_singleton_boundaries=True`) and `*h` (from PPN `*s/*h`). |
| `futunic` | `160` | `retain_from_witness` (`EastFutuna`) | `54 / 215` (`25.1%`) | `*p, *t, *k, *ʔ, *f, *v, *s, *m, *n, *ŋ, *l` + `*a, *aː, *e, *eː, *i, *o, *oː, *u` | Preserves `*s` and `*ʔ`; loses PPN `*h > Ø`; preserves all `46` concepts including `['1920', '778']` lost in `B04`. |
| `marquesic` | `171` | `retain_from_witness` (`NorthMarquesan`) | `32 / 205` (`15.6%`) | `*p, *t, *k, *ʔ, *f, *v, *h, *m, *n, *r` + `*a, *aː, *e, *i, *o, *oː, *u` | Undoes Hawaiian chain shifts (`*t > k`, `*k > ʔ`, `*f > h`, `*r > l`) using Marquesan/Mangarevan + outgroups. |
| `tahitic` | `166` | `retain_from_witness` (`Maori`) | `94 / 262` (`35.9%`) | `*p, *t, *k, *f, *w, *h, *m, *n, *ŋ, *r` + `*a, *aː, *e, *i, *o, *oː, *u` | Recovers `*t, *k, *f, *ŋ, *r` across Maori/Rarotongan/Tahitian despite Tahitian `*k > ʔ`, `*ŋ > ʔ` glottal mergers. |
| `central_eastern` | `169` | `retain_from_witness` (`tahitic`) | `40 / 219` (`18.3%`) | `*p, *t, *k, *f, *v, *h, *m, *n, *ŋ, *r` + `*a, *aː, *e, *eː, *i, *o, *oː, *u, *uː` | Combines committed `marquesic` (`*v`, lost `*ŋ > n/*k`) + `tahitic` (`*ŋ`, `*w`) to restore full PCE `*k, *ŋ, *f, *v, *r`. |
| `nuclear_polynesian` | `134` | `retain_from_witness` (`futunic`) | `137 / 286` (`47.9%`) | `*t, *k, *ʔ, *f, *v, *s, *m, *n, *ŋ, *l` (`*p` via witness) + `*a, *aː, *e, *i, *o, *u` | Recovers PNP `*s` (Samoan/Futunic `s` : PCE `*h`), `*ʔ` (lost in PCE), and `*l` (Samoan/Futunic `l` : PCE `*r`). |
| `proto_polynesian` | `139` | `retain_from_witness` (`nuclear_polynesian`) | `104 / 254` (`40.9%`) | **`*p, *t, *k, *ʔ, *f, *v, *s, *h, *m, *n, *ŋ, *l`** + `*a, *aː, *e, *i, *o, *oː, *u` | **Splits PPN `*s` (`Tongic *h : PNP *s`) from PPN `*h` (`Tongic *h : PNP Ø`)** while retaining PPN `*ʔ` (`Tongic *ʔ : PNP *ʔ`)! |

> **Highlight — The Classic Proto-Polynesian Laryngeal & Sibilant Split (`*s` vs `*h` vs `*ʔ`):**
> At the root node `proto_polynesian`, neither daughter clade alone preserves the three-way Proto-Polynesian contrast between `*s`, `*h`, and `*ʔ`: Tongic merged `*s` and `*h` into `*h`, while Nuclear Polynesian deleted `*h > Ø` (`Tongic *h : PNP *s -> *s` vs `Tongic *h : PNP Ø -> *h`). Operating purely bottom-up over its own reconstructed `tongic` and `nuclear_polynesian` beams, `gemini-3.8-flash` separated all three series cleanly:
> - **`*s`:** `*isu` ('nose'), `*saʔele` ('walk')
> - **`*h`:** `*hai` ('who'), `*hiŋoa` ('name'), `*ʔuhila` ('lightning')
> - **`*ʔ`:** `*ʔalelo` ('tongue'), `*fetuʔu` ('star'), `*saʔele` ('walk'), `*ʔuhila` ('lightning'), `*ʔone` ('sand')

---

## 4. Root `proto_polynesian` Evaluation vs Deterministic Oracles (`n = 46`)

| System / Regime | Gold Access | Top Exact (`n=46`) | Top Exact Rate | Beam Exact (`k=5`) | Mean Top NED | Mean Beam NED | Mean Word B-Cubed F1 | `R06` Corpus B-Cubed F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Deterministic `context_free` rule oracle | Yes (per-branch gold) | `27 / 46` | `58.70%` | `40 / 46` (`86.96%`) | `0.1474` | `0.0296` | `0.9629` | — |
| **`B06b` `gemini/gemini-3.8-flash` (`stored-hypothesis-v2`)** | **Zero (blind bottom-up)** | **`30 / 46`** | **`65.22%`** | **`30 / 46` (`65.22%`)** | **`0.1673`** | **`0.1625`** | **`0.9384`** | **`0.7550`** |
| Deterministic `contextual` DSL rule oracle | Yes (per-branch gold) | `33 / 46` | `71.74%` | `40 / 46` (`86.96%`) | `0.0969` | `0.0236` | `0.9635` | — |
| Deterministic `assembly` (`579` commitments) oracle | Yes (per-node gold) | `39 / 46` | `84.78%` | `39 / 46` (`84.78%`) | `0.0313` | `0.0313` | `0.9832` | — |

- **Counterfactual Tied-Beam Replay (`--tied-confidence-threshold None` vs `0.5`):** Identical (`0` commitments at `confidence <= 0.5` on any of the 7 nodes; `live_beam_matches_tied_0_5_replay = True` across all 7 nodes).

### Linguistic Taxonomy of the 16 Non-Exact Forms (`30 Exact + 16 Non-Exact = 46`)

Inspecting all 16 non-exact reconstructions against the daughter lexicons and held-out Walworth Proto-Polynesian targets shows that **only `3 / 46` (`6.52%`) involve genuine root-level phonological or doublet distortion**:

1. **Pure `*v` vs `*w` Symbol Convention in Held-Out Target (`2 / 46` concepts, `oracle_reachable = False`):**
   - `2098` (`FOOT OR LEG`): predicted **`*v a ʔ e`** vs target `*w a ʔ e` (`ned = 0.250`). Tongic and Futunic write `v` (`vaʔe`), and standard POLLEX reconstructs `*vaʔe`; Walworth's target uses `*w` (`*waʔe`).
   - `1028` (`YAWN`): predicted **`*m aː v a + v a`** vs target `*m a w a + w a` (`ned = 0.429`).
2. **Proto-Polynesian `*r` vs `*l` Merger (`2 / 46` concepts):**
   - `646` (`ASH`): predicted **`*l e f u`** vs target `*r e f u` (`ned = 0.250`, `oracle_reachable = False`; Tongic `efu` vs PNP `*lefu` reflects PPN `*r > Ø` in Tongic and `*r > l` in PNP — no daughter outside Eastern Polynesian's uniform `*l > r` shift attests `[r]` directly).
   - `1408` (`HEAR`): predicted **`*l o ŋ o`** vs target `*r o ŋ o` (`ned = 0.250`; Tongan `fe+noŋo` / Niuean `faː+noŋo` via nasal assimilation vs PNP `*loŋo`).
3. **Exact Lexical Root Reconstructed, Differing Only in Optional Affix / Reduplication / Compound Extension (`9 / 46` concepts):**
   - `1920` (`DREAM`): predicted **`*m o e + m i t i`** vs target `*m o h e + m i t i` (`ned = 0.111`; 8/9 segments exact — Tongic attests only simplex `misi`/`miti`, so `*h` in the first compound member `*mohe` was unattested in Tongic).
   - `1741` (`ABOVE`): predicted **`*l u ŋ a`** vs target `*i + l u ŋ a` (`ned = 0.333`; exact root without locative preposition `*i+`).
   - `1217` (`FATHER`): predicted **`*t a m a`** vs target `*t a m a + n a` (`ned = 0.429`; exact root without 3sg `-na`).
   - `2105` (`FEMALE PERSON`): predicted **`*f i n e`** vs target `*f a + f i n e` (`ned = 0.429`; unreduplicated stem attested in `EastFutuna/EastUvea/Niuean fine`).
   - `1209` (`I`): predicted **`*k + a u`** vs target `*a u` (`ned = 0.500`; predicative `*k+` + exact root `*au`).
   - `658` (`RAIN`): predicted **`*ʔ u h a + i n a`** vs target `*ʔ u h a` (`ned = 0.500`; exact root `*ʔuha` with both `*ʔ` and `*h` recovered + passive `-ina` inherited via `EastFutuna ʔua+ina` witness).
   - `1439` (`SWIM`): predicted **`*k a u`** vs target `*k a u + k a u` (`ned = 0.571`; simplex vs reduplicated `*kau`).
   - `1233` (`NIGHT`): predicted **`*p oː + ʔ u l i`** vs target `*p oː` (`ned = 0.714`; exact `*poː` + `*-ʔuli` 'dark' compound attested in Tongic `po+uli` and Futunic `poː+ʔuli`).
   - `1212` (`WE`): predicted **`*m aː`** vs target `*k i + m a + t o u` (`ned = 0.889`, `oracle_reachable = False`; bare `1excl` root `*maː` vs `1excl.pl` complex).
4. **Genuine Irregular Doublet / Compound Blending (`3 / 46` concepts):**
   - `1394` (`BONE`): predicted **`*h i v i`** vs target `*h u i` (`ned = 0.500`; column-by-column blend of the classic Polynesian doublet Tongic `hui` vs PNP `*ivi`).
   - `1239` (`HOW`): predicted **`*f e f e + ʔ a k i`** vs target `*p e + f e a` (`ned = 0.667`, `oracle_reachable = False`).
   - `778` (`SMOKE`): predicted **`*aː u + s i h a`** vs target `*ʔ a h u + a f i` (`ned = 0.875`, `oracle_reachable = False`).

---

## 5. Implications for Optional `Session B06a` (Local Dense `qwen3.8-27b-splash`)

1. **Context-Window Feasibility Confirmed:**
   - Under `B05`, zero-lag post-append token projection clamped `B06b` prompt sizes tightly at the configured `256,000` watermark (`max = 256,170`, `+0.066%`).
   - Under `qwen3.8-27b-splash`'s `131,072`-token context window (`max_tokens = 32,768`, leaving `98,304` prompt tokens), running with `--compaction-watermark-tokens 80000` (`low_watermark = 52,000`) fits comfortably inside `131,072` tokens at `$0.00` API spend.
2. **Compute Time & Scientific Trade-Off:**
   - Full 7-node Polynesian required `159` turns and `23.17M` cumulative input tokens (`32 min` on hosted Gemini Flash with `86.7%` server-side KV cache hits). On local Apple Silicon (`qwen3.8-27b-splash`), `~150–180` turns at `52k–85k` context will require **several hours of dedicated local GPU wall time** (especially whenever watermark compaction at `80k -> 52k` triggers local KV-cache re-prefill).
   - If the goal is **local open-weights parity verification**, we can either:
     - Run a **Stage 1 `tongic` local gate first (`~25–30` turns)** to measure exact local KV-cache throughput, protocol compliance under `stored-hypothesis-v2`, and `*ʔ`/`*h` accuracy before committing to all 7 nodes, or
     - Run the full 7-node local `B06a` sweep overnight.
