# Protocol Contract — `stored-hypothesis` and Exact Commitment

This document specifies the active hypothesis-preview and commitment protocol
(`stored-hypothesis`, with backward-compatible alias `stored-hypothesis-v2`) and
its compatibility with `full-payload` and rule-cascade commitments. Historical
Task 05 measurements, early smoke diaries, and R01–R04 empirical diagnostics are
summarized in [model_diagnostics_r01_r04.md](model_diagnostics_r01_r04.md) and
preserved in git history.

## Scope and Representational Boundaries

- **Two inventory profiles plus rule cascades:** `stored-hypothesis` is the
  canonical inventory protocol
  (`cognate_reconstruction/agent/tools/stored_hypothesis.py`,
  `proto_assembly.py`, `commit_reconstruction.py`,
  `cognate_reconstruction/agent/prompts/stored_hypothesis.md`).
  `--inventory-protocol full-payload` remains supported and shares the same
  readiness, structural, and supplementary-evidence guards. Individually
  validated rule cascades (`test_sound_law`, `test_rule_cascade`,
  `commit_reconstruction` rule path) remain supported without a separate handle
  framework; `test_rule_cascade` defaults to `detail="summary"` (omitting bulky
  `final_forms` while staying commit-compatible).
- **Literal rule-engine boundaries:** Ordered cascades execute literal token
  rewrites (including novel symbols and multi-token expansions such as
  `⁵⁵ > ⁴` on `a p ⁵⁵`). Empty targets (arbitrary zero-position insertion),
  identity rules, structural boundary targets/insertions (`+`, `-`), and
  deletions that empty a form are refused. Operational child-to-parent rewrites
  are distinct from forward historical sound change, and the inventory's
  `derived_rules` remain an unscoped approximation
  (`derived_rules_scope="unscoped_view"`).
- **Evidence and guidance boundaries:** Under `independent-etyma-v1`
  ([evidence_contract.md](evidence_contract.md)), singleton support is a valid
  sparse observation rather than proof of innovation; witness gaps and
  uninspected outgroups are diagnostic, not positive evidence; targets,
  reference bindings, and answer keys never enter model contexts or tools.

## Compact Local `choices` and `shared_claims`

- **Flat compact `choices` (`LocalCorrespondenceChoice`):** `test_proto_assembly`
  accepts flat top-level `choices`, one item per local `csu-*` `set_id`,
  supplying required `proto_segment` (including explicit `null`), required
  `confidence` in `(0, 1]`, and optional `conditioning`, `merges_with_set_id`,
  `rationale`, and `directionality_rationale`. Only reflexes and harness support
  are resolved from the current inventory; proto-values, nulls, confidence, and
  scientific reasoning are never inferred. Unknown IDs, `csp-*` IDs used in
  `choices`, nested per-concept structures, and duplicate
  `(set_id, conditioning)` claims are rejected.
- **Explicit claim collection:** When `base_hypothesis_id` is omitted,
  `test_proto_assembly` requires at least one explicitly passed claim collection
  (`choices`, `commitments`, or `shared_claims`); passing `choices=[]` declares
  deliberate identity/abstention, whereas omitting all three is refused.
- **`shared_claims` auto-expansion and `exclude_set_ids`:** Each
  `SharedCorrespondenceClaim` names a descriptive `csp-*` `pattern_id` plus
  proto-value, confidence, rationale, and optional conditioning/directionality.
  Omitting `member_set_ids` (`member_set_ids=None`) auto-expands to all current
  sorted local `csu-*` members of `pattern_id`; `exclude_set_ids` carves out
  exceptions (enforcing mutual-exclusion/disjointness checks with explicit
  `member_set_ids` and surfacing actionable per-ID diffs on
  `unknown-correspondence-set`). Persisted commits materialize concrete
  `member_set_ids` onto `CommittedProtoInventory.approved_shared_claims` while
  preserving `exclude_set_ids` provenance.

## Incremental Patching (`base_hypothesis_id`)

Instead of re-emitting full inventories on each refinement turn,
`test_proto_assembly` accepts a same-session `base_hypothesis_id` and merges
only the delta:

| Surface | Merge / Patch Behavior | Removal Field |
| --- | --- | --- |
| `choices` / `commitments` & `shared_claims` | Inherited unless overridden; incoming `shared_claims` supersede prior local `choices` on the same `(set_id, conditioning)`, and incoming local `choices` carve exceptions out of prior `shared_claims` (`_carve_shared_claim`). | `drop_set_ids`, `drop_pattern_ids` |
| `span_dispositions` | Merged incrementally by `(concept_id, peripheral_span_id)` for atomic retain/drop of `pspan-*` peripheral single-witness spans; phonological commitments strictly outrank `span_dispositions`. | `drop_span_disposition_ids` |
| `residue_dispositions` | Merged incrementally by `(concept_id, evidence_column_id)` or `(concept_id, column_index)`. | `drop_residue_disposition_keys` |
| `restorations` | Patched incrementally while retaining `unit_id` outgroup-licensing checks. | `drop_restoration_keys` |
| `phoneme_classes` | Declared/updated inline under `--phoneme-class-mode model`. | `drop_phoneme_class_ids` |

Unchanged `residue_policy`, `residue_witness_child_id`,
`allow_high_drop_residue`, overlays, and `unit_orders` carry forward
automatically. Repeating the same `(set_id, conditioning)` in both `choices` and
`shared_claims` within one call remains refused. Changing
`segmentation_overlay_id`, `alignment_overlay_id`, or `unit_orders` creates a
new `evidence_revision` and requires re-surveying and starting a fresh preview
without `base_hypothesis_id`.

## Conditioning, `phoneme_classes`, and `$CLASS_ID` Desugaring

- **Compact conditioning & Strict Elsewhere Condition:**
  `LocalCorrespondenceChoice.conditioning` and
  `SharedCorrespondenceClaim.conditioning` accept compact DSL environment
  strings (e.g. `'ʔ _'`, `'_ {i, e}'`, `'{p, t, k, ʔ} _'`, `'# _'`, `'_ #'`, or
  `'$CLASS_ID _'`), canonicalized into `RuleEnvironment` slots
  (`ContextExpression.slots`, preserving legacy JSON/dict compatibility).
  Left/right token contexts work identically in both `stored-hypothesis` and
  `full-payload` profiles. Same-pattern conditioned splits obey the **Strict
  Elsewhere Condition**: any satisfied conditioned claim supersedes
  `conditioning=null` regardless of relative confidence.
- **Phoneme classes (`--phoneme-class-mode off|model|file`):** When enabled
  (`model` via inline `phoneme_classes` / `drop_phoneme_class_ids`, or `file`
  via `--phoneme-classes-file PATH`), `$CLASS_ID` references deterministically
  desugar into canonical `RuleEnvironment` slots across `test_proto_assembly`,
  `commit_reconstruction`, `test_sound_law`, and `test_rule_cascade`. The active
  phoneme-class configuration is hashed into
  `_behavioural_input_digests["the phoneme class configuration"]`.

## Readiness, Immutable Handles, and Safety Guards

- **`executable` vs. `commit_ready`:** Any mechanically valid preview returns
  `executable=true`. `commit_ready` additionally checks all commit-time
  requirements—multi-set `rationale`, deletion/merger
  `directionality_rationale`, and the residue-drop guard—reporting concrete gaps
  in `missing_commit_requirements` before the terminal call. Missing
  explanations do not block mechanical inspection and never receive silent
  defaults. Final `summary` and `anomalies` are always supplied separately at
  `commit_reconstruction`.
- **Immutable session-local `hypothesis_id`:** Every valid preview returns a
  session-local `hypothesis_id` bound to the serialized full resolved
  specification, node/child order, exact hypothesis digest, active-column
  `evidence_revision`, supplementary witness/anchor digest, overlays, and
  validation ID. Identical reinspection preserves the snapshot. Committing by
  handle passes only `node_id`, `hypothesis_id`, `summary`, and `anomalies`; any
  extra payload or overlay field (including explicit empty or `null` overrides)
  is refused. Handle commit runs the full commit/assembly/stale-evidence/
  restoration checks and persists the complete expanded request plus original
  validation ID. Handles never enter checkpoints or cross node, session, or
  `--resume` boundaries.
- **Supplementary witness/anchor digest:** Both `stored-hypothesis` and
  `full-payload` freeze supplementary witnesses and anchors in the preview
  digest so independent witness/anchor changes invalidate prior previews.
- **Structural proto-segment guard (`validate_live_proto_segment`):** Live
  previews and commits reject blank strings and structural morpheme boundary
  tokens (`+`, `-`) as `proto_segment`, and normalize literal gap spellings
  (`"null"`, `"None"`, `"Ø"`, etc.) to `None`. Banked legacy artifacts remain
  losslessly readable via `tolerant_legacy_deserialization()`.
- **Excessive unaccounted residue-drop guard (`excessive-unaccounted-residue-drop`):**
  When `residue_policy="drop"` leaves `>5%` of columns unaccounted or silently
  erases concepts, `commit_ready` is `false` and commit is refused with
  `excessive-unaccounted-residue-drop` unless the hypothesis switches to
  `retain_from_witness`, raises coverage, or explicitly acknowledges the drop
  via `allow_high_drop_residue=true`.

## `full-payload` Compatibility and Strict Configuration Digests

`--inventory-protocol full-payload` keeps full explicit `commitments` at preview
and commit while enforcing the same readiness, structural proto-segment,
residue-drop, and supplementary-evidence guards. System instructions, native
tool schemas, node commit requirements, phoneme-class configuration, and
selected inventory protocol are strict configuration inputs hashed into
run/checkpoint digests; modifying any of them refuses `--resume` and requires a
fresh run.
