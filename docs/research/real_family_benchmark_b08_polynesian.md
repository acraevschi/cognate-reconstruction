# Session B08 — Partial Live Polynesian Benchmark (`gemini/gemini-3.8-flash` under `stored-hypothesis` + Live `P3` Beam Policy) & `central_eastern` Compaction-Immunity Forensics

- **Date:** 2026-11-21
- **Stage:** `B08`
- **Experiment ID:** `b08-polynesian-gemini-benchmark`
- **Experiment Directory:** `runs/experiments/b08-polynesian-gemini-benchmark/`
- **Run Directory & ID:** `runs/experiments/b08-polynesian-gemini-benchmark/runs/polynesian-gemini/` (`b08-polynesian-gemini`; `tongic`: `trajectory-f9074ef0-78b6-4bc4-9738-9a4182edb69b`, `futunic`: `trajectory-bb78ae30-d08f-4155-ada3-0d03d781f1ee`, `marquesic`: `trajectory-670ecb96-5e8f-46ee-9d0f-3484af675a63`, `tahitic`: `trajectory-6242aafa-8cd9-40aa-9585-8023264a2ec9`, `central_eastern`: `trajectory-2929e1a7-6f33-42aa-b4ab-3e4e8fc5c488`)
- **Machine Results:** [`real_family_benchmark_b08_polynesian_results.json`](real_family_benchmark_b08_polynesian_results.json) (prior baselines: [`real_family_benchmark_b04_polynesian.md`](real_family_benchmark_b04_polynesian.md), [`real_family_benchmark_b04_polynesian_results.json`](real_family_benchmark_b04_polynesian_results.json), [`real_family_benchmark_b07_polynesian.md`](real_family_benchmark_b07_polynesian.md))
- **Git Provenance (`HEAD`):** `33be48463c6fd1e874ee112bf032bc4b4ddeb824` on `main` (`dirty_paths = []`, `tracked_diff_sha256 = e3b0c44298fc1c14…`, `source_manifest_sha256 = 09980163ed94eef3…`, `manifest_sha256 = 460fa834a382e966…`, `configuration_sha256 = ed1f079640a5a682…`)
- **Model & Protocol:** `gemini/gemini-3.8-flash` (`--preset gemini --reasoning-effort medium`, `temperature = 1.0`, `max_tokens = 49152`, `--inventory-protocol stored-hypothesis`, `--compaction-watermark-tokens 256000` [`effective_low_watermark_tokens = 166400`], `tied_confidence_threshold = None`, `--normalize-column-outcomes --soft-unequal-alternatives --expand-single-unit-residue-ties` [`p3_norm_soft_res` live], `--report-extension assembly_provenance --report-extension context_association`)
- **Outcome (`4/7` Checkpointed, Clean Diagnostic Halt):** `stage_gate.usable = false` (`run_status = "interrupted"`, `TooManyNodeFailuresError: 1 nodes failed, more than the 0 this run tolerates: central_eastern (AgentLoopLimitError)` at `36/36` turns; `result.json` intentionally absent, `checkpoint.json` preserves `4/7` committed nodes).

---

## 1. Executive Summary (`4/4` Leaf-Parent Success & `central_eastern` Diagnostic Halt)

`B08` Polynesian tested live multi-level `p3_norm_soft_res` beam propagation on [`benchmarks/polynesian.json`](../../benchmarks/polynesian.json) (`10` leaves, `7` post-order internal nodes, `46` root concepts, `tones_preserved = false`). All `4/4` leaf-parent subgroups (`tongic`, `futunic`, `marquesic`, `tahitic`) committed cleanly with `0` critic defects and `0` failed tool calls, before the first multi-level internal node (`central_eastern`, consuming `K=5` child beams from both `marquesic` and `tahitic`) hit the `36`-turn limit due to a per-tool compaction-immunity bug in [`orchestrator.py`](../../cognate_reconstruction/agent/orchestrator.py).

1. **Stage 1 Gate Pass (`tongic`) & Clean `4/4` Leaf-Parent Completion (`$2.5541` Cached, `0` Defects):**
   - **Stage 1 (`tongic` gate):** Committed cleanly in `26` turns (`294.89 s` wall) at **`$0.459850` cached-adjusted** (`$2.360320` uncached; **`92.96%` [`92.9571%`] cache hit**), `0` failed tool calls, and `0` critic defects (`usable = True`).
   - **Stage 2a–2c (`futunic`, `marquesic`, `tahitic`):** Committed cleanly in `20 / 27 / 32` turns with `0` failed tool calls, `0` output truncations, and `0` critic defects (`retain_from_witness`: `Tongan`, `EastFutuna`, `NorthMarquesan`, `Maori`). Across all `4` leaf-parent nodes (`105` turns total), certified spend was **`$2.554154` (`$2.5541`) cached-adjusted** (`$11.145095` uncached)—beating `B07`'s `$2.8715` (`$2.871519` exact 6-dp sum of `B07`'s 4 leaf-parent nodes) across the same `4` nodes despite emitting full `P3` multi-candidate beams on **`28 / 21 / 35 / 35` of `46` concepts** (vs `2 / 8 / 7 / 2` in `B07` live).
   - **Offline `$0` Replay Agreement:** `live_beam_matches_p3_replay == True` on `tongic`, `futunic`, and `marquesic`; on `tahitic`, `1` `realign` overlay shifted columns/IDs on concept `1439`, so offline `$0` `p3_norm_soft_res` replay rebound against un-overlaid evidence (`evidence_revision` `4c4e23f59b10fe3f1052d710 -> 364f7aac0b2209c05b71c88d`), changing `1439`'s `output_beam` (`live_beam_matches_p3_replay == False`) while both live and replay still produced `35` multi-candidate concepts.
2. **Clean Halt at `central_eastern` (`36/36` Turns, `$2.3146` Cached, `491,530` Peak Tokens) & Budget Headroom (`$3.6313` Left):**
   - On `central_eastern` (where both children `marquesic` and `tahitic` supply `35/46` multi-candidate `K<=5` beams), prompt size spiked to **`491,530` input tokens** (`6` transient `HTTP 429` `RateLimitError` retries) and never committed within `36` turns (`AgentLoopLimitError` -> `TooManyNodeFailuresError`, halting cleanly before `nuclear_polynesian` and `proto_polynesian`, leaving `output_kind = "missing"` at root).
   - **Certified Full-Run Totals (`batch_ledger.json` & `evaluation.json`):** `147` provider requests (`6` retries), `141` turns, `141` executed tool calls (`0` failed, `0` truncated), `26,350,642` input tokens, `22,842,284` cached input tokens (**`86.69%` [`86.6859%`] cache hit**), `139,805` output tokens (`97,569` reasoning), `1,812.29 s` launcher wall (`294.89 s` Stage 1 + `1,517.39 s` Stage 2; `1,810.52 s` journal elapsed), **`US$4.868709` (`$4.86870855` exact) cached-adjusted spend** / **`US$20.287250` uncached table cost**, `history_certified = True`, `ledger_errors = []`, `critic_total_defects = 0`.
   - **Remaining Stage 2 Cap Headroom:** **`$8.50 - $4.868709 = $3.631291` (`$3.6313`) remaining** under the Stage 2 cumulative cap (`$5.1313` under the `$10.00` hard upper bound). Because `checkpoint.json` cleanly preserves all `4/7` completed steps (`tongic`, `futunic`, `marquesic`, `tahitic`), the run remains directly resumable for the final `3` internal nodes once `orchestrator.py` compaction is patched.

---

## 2. Per-Node Comparison (`B06b` vs `B07` vs `B08` Polynesian)

| Node | `B08` Status | Turns (`B06b`/`B07`/`B08`) | Fail (`B07`/`B08`) | Peak In (`B07`/`B08`) | `B08` Compactions (`RO`/`Prev`/`Trig`/`Def`) | Cache Hit (`B07`/`B08`) | Cached USD (`B07`/`B08`) | `B08` Uncached USD | Multi-Cand (`B07` Live / `B08`) | Unaccounted Cols (`B08`) | `B08` Defects |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| **`tongic`** | Stage 1 (`committed`) | `29 / 29 / 26` | `1 / 0` | `250,948` / **`201,097`** | `0` (`0/0/0/0`) | `92.13%` / **`92.96%`** | `$0.7261` / **`$0.459850`** | `$2.360320` | `2` / **`28`** | `60/235` (`25.53%`) | **0** |
| **`futunic`** | Stage 2a (`committed`) | `21 / 19 / 20` | `0 / 0` | `253,666` / **`148,101`** | `0` (`0/0/0/0`) | `85.16%` / **`92.12%`** | `$0.5534` / **`$0.342251`** | `$1.635074` | `8` / **`21`** | `56/215` (`26.05%`) | **0** |
| **`marquesic`** | Stage 2b (`committed`) | `23 / 26 / 27` | `0 / 0` | `255,726` / `264,626` | `13` (`12/1/1/0`) | `88.71%` / **`89.46%`** | `$0.7301` / **`$0.704604`** | `$3.004501` | `7` / **`35`** | `29/204` (`14.22%`) | **0** |
| **`tahitic`** | Stage 2c (`committed`) | `22 / 29 / 32` | `1 / 0` | `254,059` / `255,276` | `15` (`14/1/2/0`) | `89.76%` / `86.64%` | `$0.8620` / `$1.047448` | `$4.145200` | `2` / **`35`** | `93/262` (`35.50%`) | **0** |
| **4-Node Subtotal** | **`4/4` Committed** | `95 / 103 / 105` | `2 / 0` | `255,726` / `264,626` | `28` (`26/2/3/0`) | — | `$2.8715` / **`$2.554154`** | **`$11.145095`** | `2–8` / **`21–35`** | `238/916` (`25.98%`) | **0** |
| **`central_eastern`** | Stage 2d (`36/36` halt) | `24 / 24 / 36` | `0 / 0` | `241,488` / **`491,530`** | `21` (`21/0/18/2`) | `88.51%` / `83.34%` | `$0.6375` / `$2.314555` | `$9.142154` | `2` / `—` | `—` | **0** |
| `nuclear_polynesian` | `unattempted` | `19 / 26 / —` | — | — | — | — | — | — | — | — | — |
| `proto_polynesian` | `unattempted` | `21 / 27 / —` | — | — | — | — | — | — | — | — | — |
| **Run Total (`B08`)** | **`4/7` Checkpointed** | **`141` (`147` reqs)** | **`0`** | **`491,530`** | **`49` (`47/2/21/2`)** | **`86.69%`** | **`$4.868709`** | **`$20.287250`** | — | — | **0** |

- **Tool totals (`141` calls, `0` failed):** `summarize_correspondences` `48`, `search_forms` `39`, `get_alignments` `16`, `polarize` `9`, `test_proto_assembly` `9`, `get_node_reconstruction` `7`, `list_available_nodes` `5`, `commit_reconstruction` `4`, `list_concepts` `1`, `realign` `1` (`tahitic` concept `1439`), `test_sound_law` `1` (`central_eastern` `r > l` on `tahitic`), `test_rule_cascade` `1` (`central_eastern`).

---

## 3. Forensic Root-Cause Analysis: Multi-Level `K=5` Compaction Immunity on `central_eastern`

`central_eastern` is the first internal node in the Polynesian tree whose **both** direct children (`marquesic` and `tahitic`) carry `P3`-expanded multi-candidate beams (`35/46` concepts with up to `5` candidates each). That fan-out amplified single-call read-only and preview payloads, exposing a structural compaction-immunity bug in [`cognate_reconstruction/agent/orchestrator.py`](../../cognate_reconstruction/agent/orchestrator.py):

### 3.1 Three Single-Call Bulky Results Pinned `789,270 B` Verbatim (`LLMMessage.content` UTF-8 Bytes)

1. **Turn 6 `search_forms` (`call_1fffc3675fef4bd2b2d11f04e5f7`, `10` concepts, default `scope="available_tree"`):** **`166,862 B`** (`50` hits).
2. **Turn 9 `get_alignments` (`call_1eda91c4361a4d4f8be1965a00c7`, `10` concepts on `["marquesic", "tahitic"]`):** **`295,913 B`** (vs **`40,119 B`** for `7` concepts in `B07` when child beams were nearly single-winner).
3. **Turn 18 `test_rule_cascade` (`call_5410d3a5333641fdbb64b56ce538`, `rules=[{"source_child_ids": ["tahitic"], "dsl": "r > l"}]`, `260` `final_forms`):** **`326,495 B`**.

Together, those three responses pinned **`789,270 B`** (`LLMMessage.content` UTF-8 bytes, matching `orchestrator.py:1969` `saved_bytes`; `~420k–450k` prompt tokens) permanently in live context:

- **Read-only per-tool immunity (`orchestrator.py:223-232, 1928-1955`):** `_collect_watermark_read_only_candidates` groups live results **per tool name** (`by_tool.setdefault(record.name, []).append(record)`) using `WATERMARK_READ_ONLY_KEEP_LIVE_PER_TOOL = 2`: `older_call_ids` only collects `records[:-2]` when `len(records) > 2`, and `second_newest_records` (eligible for escalation to `keep_live = 1`) only collects `records[-2]` when `len(records) >= 2`. Because `search_forms` and `get_alignments` were each called **only once (`len == 1 < 2`)**, neither could ever be stubbed or escalated—even at `491,530` input tokens.
- **Preview per-tool immunity (`orchestrator.py:198-204, 1754-1766`, called at `1848` and `2093-2095`):** `PREVIEW_TOOL_NAMES` (`test_proto_assembly`, `test_rule_cascade`, `test_sound_law`) only stubs **superseded** previews of the **same tool name** (`_collect_preview_compaction_candidates` filters by `newest_by_tool[record.name].call_id != record.call_id`). Because `test_rule_cascade` was called **once** (while Turn 19 called `test_proto_assembly`), its `326,495 B` payload stayed pinned verbatim for the rest of the node.

### 3.2 Immediate `summarize_correspondences` Compaction-Thrash Loop (`T25–T30`)

With `789.3 KB` pinned, prompt size remained at **`470k–491.5k` tokens** (`T19–T36`), permanently above both `compaction_watermark_tokens = 256,000` and `effective_low_watermark_tokens = 166,400` (`WATERMARK_LOW_TARGET_RATIO = 0.65`, `orchestrator.py:238, 1000`). Because `est_post_tokens` could never drop below `166,400`, `escalate_to_low_watermark=True` (`orchestrator.py:2110`) forced `summarize_correspondences` to `keep_live = 1` on every turn:

- **Only `1` `summarize_correspondences` page could survive live at a time** (`21` immediate `watermark_read_only_compaction` events across `18` triggers, plus `2` micro-compaction deferrals triggered when `T31` [`1,664 B`] and `T32` [`2,818 B`] `< 4,096 B` micro-pages were peeled off on `T32` and `T33`, while `T31` compacted `T30`).
- **Pagination thrash (`T25–T30`):** When the model alternated `offset=0, limit=25` (`28,242 B`) and `offset=25, limit=25` (`19,647 B`), every `offset=25` call stubbed `offset=0` and every `offset=0` call stubbed `offset=25`, exhausting the `36`-turn limit (`T36` `polarize` at `488,525` input tokens; `$2.314555` cached spend on `central_eastern` alone, including `6` `HTTP 429` retries on `~478k–488k` prompts).

### 3.3 Selected `central_eastern` Turn Milestones (`T1–T36`)

| Turn | Tool | Key Arguments | Result B (UTF-8) | Input Tok | Cached Tok | Output (Reason) | Cost USD | Compaction / Event |
|---:|---|---|---:|---:|---:|---:|---:|---|
| T1 | `list_available_nodes` | `{}` | `3,014` | `23,698` | `0` | `74` (`62`) | `$0.01805` | — |
| **T6** | **`search_forms`** | **`10` concepts (default `available_tree`)** | **`166,862`** | `96,170` | `64,760` | `198` (`114`) | `$0.02916` | **Pinned (`len == 1 < 2`)** |
| **T9** | **`get_alignments`** | **`10` concepts (`marquesic`, `tahitic`)** | **`295,913`** | `225,972` | `201,902` | `905` (`804`) | `$0.03659` | **Pinned (`len == 1 < 2`); stubs 3 earlier surveys** |
| T10–T11 | `summarize_correspondences` | `min_sup=1, min_child=2` | `38,635` / `33,508` | `286,807` / `285,537` | `22,930` / `11,452` | `88` / `160` | `$0.19996` / `$0.20702` | `keep_live = 1` cache reset |
| **T18** | **`test_rule_cascade`** | **`tahitic: r > l` (`260` `final_forms`)** | **`326,495`** | `317,065` | `295,619` | `143` (`107`) | `$0.03879` | **Pinned (sole `test_rule_cascade`)** |
| T19 | `test_proto_assembly` | `choices=[]` (`retain_from_witness`) | `1,018` | `478,046` | `317,150` | `565` (`522`) | `$0.14658` | Prompt jumps `+161k` tokens |
| T26 | `summarize_correspondences` | `off=25, lim=25` | `19,647` | **`491,530`** | `473,231` | `65` (`14`) | `$0.04946` | Peak input tokens; stubs T24 & T25 |
| T27–T30 | `summarize_correspondences` | Re-fetch `off=0` / `off=25` loop | `28,242` / `19,647` | `477k–486k` | `241k–468k` | `64–72` | `$0.195` + `3×$0.049` | `keep_live = 1` alternating stubbing |
| T36 | `polarize` | `["k", "ʔ"]` | `21,323` | `488,525` | `485,038` | `328` (`286`) | `$0.04022` | `AgentLoopLimitError` (`36/36`) |

---

## 4. Resumability & Next Step

Because `tongic`, `futunic`, `marquesic`, and `tahitic` are cleanly committed in `runs/experiments/b08-polynesian-gemini-benchmark/runs/polynesian-gemini/checkpoint.json` with `0` critic defects, **`$3.6313` remains under the `$8.50` Stage 2 cumulative cap** (`$5.1313` under `$10.00`). Once `orchestrator.py` compaction enforces global read-only/preview byte retention (rather than `keep_live = 2` per tool name) and/or trims `test_rule_cascade` `final_forms` under `detail="summary"`, resuming this checkpoint requires only the remaining `3` internal nodes (`central_eastern`, `nuclear_polynesian`, `proto_polynesian`, which totaled `$2.4318` in `B07`).
