# Operational Contract — Provider Recovery and Interruption Accounting

This document defines the structured provider error taxonomy,
retry/timeout/budget scoping, completed-node checkpoint resume
(`operational-retry-v1`), and durable abrupt-loss effort accounting
(`request-journal-v1`). Operational recovery changes reliability and accounting
only; it never modifies linguistic hypotheses, score definitions, or
target/proxy validity.

## Structured Error Taxonomy

Adapter normalization reads explicit HTTP status codes, structured provider
error codes, and `Retry-After` / Google `RetryInfo` headers. It never classifies
provider prose or error-message substrings. Only recognized codes, HTTP status,
exception class, evidence source, response certainty, and retry delay are
retained; request bodies, URLs, header sets, request IDs, and credentials are
never persisted. Unrecognized codes are omitted, leaving an explicit unknown.

| `failure_kind` | Evidence | Decision |
| --- | --- | --- |
| `recoverable_rate_limit` | Explicit `rate_limit_exceeded` / `too_many_requests` code | Bounded retry of a rejected request |
| `exhausted_quota_billing` | Explicit insufficient-quota or billing-hard-limit/inactive code | Stop the run immediately |
| `capacity_unavailability` | 500/502/503/504 or explicit unavailable/overloaded code | Bounded retry; no tier/model-availability inference |
| `authentication_configuration` | 400/401/403/404/422 or explicit auth/configuration code | Stop the run immediately |
| `unknown_provider_failure` | Generic 429, `RESOURCE_EXHAUSTED`/`QUOTA_EXHAUSTED` without distinguishing detail, or insufficient metadata | Rejected 408/409/425/429 may retry; an uncertain/lost response cannot |

Generic quota exhaustion can represent a transient rate window and is never
diagnosed as billing exhaustion without distinguishing detail. Raw exception
classes alone do not distinguish quota from rate limits or identify a 503's root
cause. Existing trajectories without structured failure metadata retain
`null`/unknown readings and are never restamped. `ProviderTransientError`
remains an import-compatible adapter assertion of retryability with unknown
cause when no metadata is supplied.

## Retry Lifecycle, Timeouts, and Budget Scoping

A successful response continues the same model turn. A rejected request may be
retried without advancing model-visible turn or tool-call budgets. Defaults are
**6 retries** (at most 7 adapter calls), **10 s** initial backoff, **60 s**
maximum backoff delay, and a **300 s** per-request elapsed retry envelope (no
distributed limiter). Delay is `max(capped_backoff + jitter, Retry-After)`
supporting HTTP dates and numeric/structured durations; a retry hint leaving no
remaining envelope terminates immediately without sleeping or dispatching early.
Attempts, failed-request time, and backoff share the same elapsed bound.

- **No nested SDK retries:** The LiteLLM adapter disables SDK/LiteLLM retries;
  configured nested retries, retry policies, model fallback dictionaries, and
  nonzero global LiteLLM retry state are refused before dispatch.
- **No blind replay of uncertain responses:** A timeout or connection loss
  without an explicit provider rejection has unknown response state and is
  **not** automatically replayed. An explicit owner-invoked `--resume` restarts
  the unfinished node; there is no guarantee of idempotent provider generation
  or mid-node recovery.
- **Timeout shortening and cancellation:** Request timeouts shorten to remaining
  request/run patience. Requests remain synchronous (cancellation is observed at
  request boundaries or on keyboard interrupt); backoff polls cancellation and
  run caps every `0.25 s`. Clock, sleep, jitter, and cancellation are injectable
  for deterministic offline tests.

| Control | Scope |
| --- | --- |
| `--max-retries`, `--retry-backoff-seconds`, `--max-retry-seconds`, `--retry-max-delay-seconds` | One provider request and its retry sequence |
| `--timeout` | One adapter call; shortened by remaining patience/time |
| `--max-turns`, `--max-tool-calls` | One node session (hashed into `configuration_sha256`) |
| `--resume-max-turns`, `--resume-max-tool-calls` | Resume-only per-node override (`0` = unlimited, relying on cost/time/stall caps); requires `--resume`, preserves `configuration_sha256` |
| `--max-total-turns`, `--max-total-tool-calls`, `--max-run-seconds`, `--max-total-cost-usd` | One family/seed, including recorded effort across resumes |
| `--unknown-cost-reserve-usd` | Opt-in positive worst-case USD reserve charged per unknown-cost request against `--max-total-cost-usd`; preserves `configuration_sha256` |
| `run-benchmark --infer-arg=...` | Forwarded to each seed; **no experiment-wide cap** |

On `--resume`, cumulative turns, tool calls, active elapsed time, and reported
cost restore from JSONL, the latest `run_summary.json`, and the request journal
(taking the larger recorded totals; paused wall time between processes is
excluded). Missing effort history refuses further requests when cumulative caps
are configured. Missing cost metadata remains unknown; by default under
`--max-total-cost-usd`, the run stops after the first unpriced response or lost
request. When a cost-capped checkpoint needs to resume after an unknown-state
HTTP timeout or abrupt-exit request without discarding completed nodes, passing
`--unknown-cost-reserve-usd R` charges `responses_without_cost × R` against
`--max-total-cost-usd` (`reported_cost_usd + responses_without_cost × R <
max_total_cost_usd`, recorded in `usage_snapshot()`), bounding worst-case spend
while preserving the conservative default when omitted. Reported cost checks run
after receipt—reserve at least one worst-case response of headroom and bound
multi-seed spend separately.

Protocol stalls and loop-limit failures still permit labelled identity fallback
under the node give-up policy. Provider errors, exhausted retries,
authentication/configuration errors, hard quota stops, cancellation,
`RequestJournalError`, and run budgets bypass that fallback handler: remaining
nodes stay unattempted/missing with no fabricated model failures or identity
outputs.

## Completed-Node Recovery and `operational-retry-v1` Checkpoints

Checkpoints remain atomic completed-node steps (schema `3.0`). Completed steps
and hypotheses reuse without new provider calls, trajectory appends, or
duplicate commit/complete events. Repeated interruption attempts remain
auditable; outcome counts reflect current distinct nodes while effort sums
distinct attempts. Resume verifies full child beams (not only node IDs) and
refuses dangling internal-child or fallback steps.

- **Crash-window recovery:** Under `operational-retry-v1`, a finalized `5.0`
  trajectory written before checkpoint persistence is recoverable only when it
  matches the run/configuration, saved child beams, and a completed internal
  subtree, with every child receipt preceding its ancestor receipt (preventing a
  later identity child from laundering an earlier fallback-dependent ancestor).
  Partial receipts or missing steps are never synthesized. An interrupted node's
  conversation, preview handles, thought signatures, and uncommitted tool state
  are always restarted cleanly.
- **`operational-retry-v1` digest policy:** Only the four retry controls
  (`--max-retries`, `--retry-backoff-seconds`, `--max-retry-seconds`,
  `--retry-max-delay-seconds`) are excluded from the semantic configuration
  digest; their digest and original values remain recorded, and changed values
  emit `resume_settings_changed`. Two live-discovered resume overrides also
  preserve `configuration_sha256` and emit `resume_settings_changed` (and are
  forwarded by `tools/real_family_benchmark_probe.py run-stage2-resume`):
  - **Bounded unknown-cost reserve (`--unknown-cost-reserve-usd`):** Permits
    bounded `--resume` under `--max-total-cost-usd` after a timeout/unknown-state
    request by reserving an explicit positive worst-case USD amount per
    unknown-cost request (`component: "unknown-cost reserve"`).
  - **Resume-only per-node loop overrides (`--resume-max-turns`,
    `--resume-max-tool-calls`):** Require `--resume` and accept `>= 0` (`0`
    removes the per-node cap, relying on cumulative cost/time/stall caps instead;
    `component: "per-node loop limits"`), letting an interrupted high-complexity
    node finish on resume without invalidating completed nodes' checkpoints.
  Instructions, native tool schemas, node commit requirements, inputs, tree,
  anchors, overlays, phoneme-class configuration, child-beam survey cap,
  evidence/backend/version, model, sampler, timeout, beam settings, truncation
  token-override permission/ceiling, and base turn/tool budgets remain strict.
- **Legacy compatibility:** Earlier `3.0` checkpoints default to `strict-v1`
  (recomputing their original digest with original retry settings and refusing
  changed legacy advisory controls). Historical `1.0`/`2.0` checkpoints and
  `2.0`–`4.0` trajectories remain audit-readable; `1.0`/`2.0` checkpoints refuse
  resume under `units-v2`.

## Interruption Artifacts and Interpretation

- **Trajectories and events:** New `5.0` trajectories add nullable
  `failure_kind`, `failure_error_type`, `provider_failure`, and
  `interruption_reason`. Events record structured retries, `node_interrupted`,
  `run_interrupted`, and `resume_settings_changed`; model protocol failures
  retain `node_failed` and direct/ancestor fallback semantics.
- **Atomic `run_summary.json`:** `infer` writes an atomic `run_summary.json`
  beside the requested result path even when no `result.json` can be produced,
  recording `complete`, `status`, cause/stop reason,
  planned/attempted/completed/restored/unattempted/fallback node IDs, cost
  coverage, usage, retry controls, and `task02-v1` missing evaluations.
  `active_trajectory_ids` identifies current realized outcomes so prior
  fallback-dependent ancestor receipts stay auditable without supplying output
  after an earlier interruption, and an interruption summary takes precedence
  over any stale `result.json`.
- **Sweep and `VOID.txt` semantics:** `VOID.txt` at seed or sweep level excludes
  that seed from linguistic quality aggregates (including committed root hits)
  while preserving raw audit outcomes and operational coverage without parsing
  prose. Ordinary provider interruptions retain their full planned set and
  completed nodes without retroactively marking completed nodes void.

Example CLI forwarding:

```sh
cognate-reconstruct run-benchmark --benchmark FROZEN_PAYLOAD --model MODEL --seeds 2 --out-dir NEW_RUN_DIR --no-oracle --infer-arg=--max-retries=6 --infer-arg=--retry-backoff-seconds=10 --infer-arg=--max-retry-seconds=300 --infer-arg=--retry-max-delay-seconds=60 --infer-arg=--max-run-seconds=1800
conda run -n llm_reconstruction python tools/evaluate_run.py RUN_DIR --payload FROZEN_PAYLOAD --json
```

## Durable Abrupt-Loss Accounting (`request-journal-v1`)

To prevent an abrupt process exit (OOM kill, `SIGKILL`, `os._exit`, power loss)
from resetting capped effort to zero, checkpointed runs maintain an fsynced
append-only `request-journal-v1` (`<checkpoint>.requests.jsonl`,
`cognate_reconstruction/agent/request_journal.py`), written before each counted
turn, provider request, and tool call, and closed on response/error/abandonment.
Usage records declare `usage_accounting_version="abrupt-loss-v1"` with
`effort_counts_known` and `unrecorded_requests`:

- **Reconciliation boundary:** A `usage_recorded` marker is appended after each
  durable `run_summary.json`. Resume reconciles only journal records after the
  last marker so graceful post-commit failures are not misread as abrupt loss.
- **Caps and history completeness:** Turn and tool-call caps count journaled
  lost effort exactly (`effort_counts_known=true`). Known priced responses
  restore into `reported_cost_usd`; elapsed time is a lower bound (refusing
  `--max-run-seconds`), and `history_complete` remains `false`. Legacy
  checkpoints lacking a run summary are not certified complete (refusing
  cumulative caps). A journal write failure stops the run immediately
  (`RequestJournalError`, `failure_kind="request_journal_failure"`) rather than
  triggering fallbacks.
- **Stage 1 hardening (raw-byte torn-tail & unknown-cost tracking):** Both
  `_drop_torn_tail()` (before the next append) and `read_request_journal()`
  handle truncated EOF records at the raw-byte level, safely tolerating torn
  multi-byte UTF-8 sequences at EOF without corrupting subsequent appends. Any
  unclosed `request_start`, any `outcome="abandoned"` request (e.g. Ctrl-C or
  cancelled in-flight call), any non-retryable `response_state="unknown"`
  failure, and any terminal retryable `response_state="unknown"` error
  increments `responses_without_cost`, keeping spend explicitly unknown and
  refusing silent continuation under a cost cap. This guarantee covers journaled
  abrupt loss (not simultaneous loss of the journal file itself).
