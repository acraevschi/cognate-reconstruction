# Research and implementation plan

Read [current state](current_state.md) for implemented architecture, latest
benchmark results, and digests, and [experiment policy](experiment_policy.md)
before any live run. Live session notes are kept in local untracked
`docs/session_handoff.md` when present.

## Objective

Develop a harness in which an LLM can infer defensible ancestral phonology and
words, explain daughter reflexes, and preserve uncertainty and provenance.
Improvement means better linguistic results under a valid evaluation, not just
more accepted commits, more tools, or more tests.

Keep the LLM responsible for linguistic judgments. Deterministic code carries
and verifies a model-approved analysis without inventing it. Both rule cascades
and proto-inventories remain supported. Model training is outside this plan.

## Completed phases

| Phase | Scope delivered | Reference |
| --- | --- | --- |
| **Task01–06** (2026-10) | Offline failure audit; `task02-v1` evaluation contract and synthetic diagnostic suite; `units-v2` provenance-aware evidence and `independent-etyma-v1` counts; `stored-hypothesis` immutable preview handles and corrected runtime prompts; structured provider recovery, `operational-retry-v1` checkpoints, and completed-node resume. | [Current state](current_state.md), [evaluation contract](research/evaluation_contract.md), [evidence contract](research/evidence_contract.md), [protocol revision](research/protocol_revision.md), [provider recovery](research/provider_recovery.md) |
| **R01–R07** (2026-10..11) | Post-review contract repairs (`R01`); Stage A/B/C usability and multi-outgroup judgment panels (`R02`–`R04`), where both `gemini/gemini-3.8-flash` and local dense `qwen3.8-27b` (`32k` cap) scored `19/19` on Stage C while 3B-active `qwen3.6-35b-a3b` stalled; template-driven `--reasoning-history auto`; two-level propagation study (`R05`); offline withheld-daughter forward prediction (`R06`); source-linked hypothesis critic (`R07`). | [Model diagnostics](research/model_diagnostics_r01_r04.md), [propagation study](research/propagation_robustness_study.md), [forward prediction](research/forward_prediction_feasibility.md), [hypothesis criticism](research/hypothesis_criticism_feasibility.md) |
| **B01–B09, Phases B/C, Waves 1–2** (2026-11) | Real-family Burmish & Polynesian benchmarks on `gemini/gemini-3.8-flash`; watermark compaction hysteresis, cached `--price-table` accounting, and `stored-hypothesis` consolidation (`base_hypothesis_id` patching, packaged markdown prompts); Wave 1 (`P4a` shared-claim auto-expansion, `P0` co-occurrence components, `P1` `k=3` / `g<=1` beam & payload slimming); Wave 2 (`P3` `cladistic_tie` peripheral spans, `P2-Slim` conditioned slot resolution & Strict Elsewhere Condition, `--phoneme-class-mode`). In `B09`, `10/10` nodes committed without fallback (`36/46` Polynesian beam exact, `2/54` root full-symbol Burmish beam exact, `R06` F1 `0.5401`). | [Real-family benchmarks](research/real_family_benchmarks.md), [current state](current_state.md) |
| **Part 1 Audit Stabilization** (2026-11-27) | Offline Stage 1 hardening (wire schemas, journaling/resume, structural `+`/`-`/`null` guards, overlay parity, critic/oracle fixes) and Stage 2 methodological reforms (normalized `ln(p) <= 0` beam math, boundary-free LingPy SCA + deterministic seam re-insertion with legacy replay preserved, p-value ranked natural-class `context_association_pairs`, 2-pass relabelling-invariant `R06`, `suprasegmental-stripped-v1`, tiered `R07` critic). Verified at `1,417` passing tests with `364/364` legacy scores unchanged. | [Current state](current_state.md) |

## Active / next phase

1. **Post-stabilization live validation (pending owner approval):**
   Run a bounded live benchmark check on `fix/part1-audit-stabilization`,
   starting with a Stage 1 `--stop-after-node` gate and `$0` offline
   `hypothesis_critic_probe.py audit-run` inspection before full-tree `--resume`.
   Key questions:
   - Do Stage 2's normalized `ln(p)` beam scoring, boundary-free alignment, and
     structural `+`/`-`/`null` guards eliminate the hard defects flagged on
     banked `B09` runs (`8` on Burmish, `23` on Polynesian)?
   - Does class-aware `context_association_pairs` (`alpha=0.05`, natural-class
     screening) prompt models to author conditioned splits and `$CLASS_ID`
     definitions live (`0` authored in `B09`, leaving known Burmish headroom)?
2. **Optional local dense 27B Polynesian transfer (`B06a`, pending owner decision):**
   Test whether local dense `qwen3.8-27b` (`$0` API spend, `32,768` output cap,
   watermark compaction within 128k context) transfers from synthetic Stage C
   (`19/19`) to real-family Polynesian, beginning with a single-node `tongic`
   throughput gate before any full 7-node run.
3. **Deferred architectural capabilities (only when evidence motivates them):**
   - Interactive `--phoneme-class-mode model-review` pause/approve flow using
     the existing `PhonemeClassReviewHook` seam;
   - End-of-node candidate reranking over `ConceptBeam` (clean seam preserved in
     `BeamPolicy`);
   - Cross-node shared-innovation reporting (see historical design note in
     [shared_innovation_note.md](history/shared_innovation_note.md)).

## Standing decision rules

- Isolate interventions where possible: do not bundle model switches, prompt
  rewrites, and assembly changes as a single unattributed repair.
- Gate multi-node paid benchmarks on single-node Stage 1 checks and offline
  counterfactual replays (`$0`) before scaling.
- Distinguish protocol completion from linguistic accuracy: keep linguistic
  metrics report-only unless an explicit owner decision changes their role (see
  [report_reject_or_score.md](report_reject_or_score.md)).

## Deliberately outside the immediate scope

Deleting a commit path, fine-tuning, large new real-language corpora, automatic
subgrouping/tree revision, a sound-change typology database, unrestricted tools,
and broad model leaderboards. These are not forbidden future research; they do
not resolve the current uncertainty cheaply enough to lead this plan.
