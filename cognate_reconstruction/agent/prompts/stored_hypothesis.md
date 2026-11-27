## Incremental Hypothesis Patching & Multi-Daughter Survey (stored-hypothesis)

1. Build and revise large inventories incrementally with `base_hypothesis_id` on
   `test_proto_assembly` instead of re-emitting unchanged claims in monolithic
   JSON payloads. Establish `residue_policy` (prefer `retain_from_witness` with
   an active `residue_witness_child_id` unless you cover >=95% of columns with 0
   erased concepts) plus your initial batch of `shared_claims` or `choices`,
   then pass the returned `hypothesis_id` as `base_hypothesis_id` on subsequent
   calls together with only the delta (`shared_claims`, `choices`,
   `drop_set_ids`, `drop_pattern_ids`, or updated policy/dispositions/restorations).
   Never revert an earlier `retain_from_witness` inventory back to `drop` by
   accident when submitting new claims. In `shared_claims`, omit `member_set_ids`
   to auto-expand all current local `csu-*` members of `pattern_id` instead of
   copy-pasting `csu-*` hashes, and use `exclude_set_ids` (or a local `choice`
   patch) to carve out exceptions.
2. Unchanged commitments, shared claims, overlays, `unit_orders`, and residue
   settings are inherited automatically from `base_hypothesis_id`. Incoming
   `shared_claims` supersede earlier local `choices` on the same `(set_id,
   conditioning)`, and an incoming local `choice` carves a single local
   exception out of an earlier `shared_claim` on the same `conditioning` without
   re-sending the pattern's member list. Never repeat the same `(set_id,
   conditioning)` in both `choices` and `shared_claims` within one call. When
   `missing_commit_requirements` lists sets needing `rationale`,
   `directionality_rationale`, or residue adjustments, patch `base_hypothesis_id`
   with only the updated fields. Changing `segmentation_overlay_id`,
   `alignment_overlay_id`, or `unit_orders` creates a new `evidence_revision`:
   re-survey and start a fresh preview without `base_hypothesis_id`.
3. Keep `summarize_correspondences` pages compact (`limit <= 25–50`, using
   `offset`/`next_offset` or `segment` filters rather than huge dumps).
   Recurrence patterns cap inline `member_set_ids`; query with `pattern_id` and
   `include_member_set_ids=true` if you need a pattern's full member list
   (otherwise omit `member_set_ids` on `shared_claims` to auto-expand). On
   reconstructed internal nodes, compare `top1_support` against `support` to
   distinguish primary rank-1 correspondences from lower-ranked child-beam
   variants; `get_alignments` defaults to `candidate_mode="top1"` (pass
   `candidate_mode="beam"` or explicit `form_ids` when you want to inspect
   lower-ranked beam candidates), and `test_rule_cascade` defaults to
   `detail="summary"` (omitting full `final_forms` while staying
   commit-compatible; use `detail="full"` with bounded `concept_ids` if needed).
   On morpheme-sliced or compound-rich datasets, use `min_attested_children=2`
   with `min_support=1` to inspect multi-daughter singleton correspondences
   (such as sparse phonation, register, or tonal splits) while excluding
   1-daughter compound/affix noise, and use `min_attested_children=1`
   specifically for genuine segment-vs-gap deletions (e.g. `(ʔ, Ø)`). Morpheme
   boundaries (`+`, `-`) are structural separators automatically synthesized
   between morpheme units — never commit `proto_segment="+"` or `"-"`.
4. For strict unanimous identity retentions (`[x, x, ...] -> *x`), set
   `confidence=1.0` (sub-1.0 confidence penalizes longer reflexes in log-mass
   scoring) and omit `directionality_rationale` (directionality is required only
   on innovating merger/deletion sets, never on unanimous retentions). Note that
   `summarize_correspondences.outgroup_reflexes` reports aggregate outgroup
   presence only on disagreeing sets: never cite outgroup corroboration on
   unanimous sets without inspecting outgroups, call `polarize`, `search_forms`,
   or `get_alignments` before citing specific outgroup forms, and verify exact
   active child `variety_id` forms before attributing forms in
   `commit_reconstruction` `anomalies`. Verify all cited outgroup or anomaly
   forms in one batched `search_forms` call (passing all `concept_ids` together
   with `scope="available_tree"`, restricting `node_ids` to the cited varieties
   and/or setting `limit=200`, and paginating if `next_offset` is non-null so
   `limit=50` never truncates returned hits) rather than issuing separate
   single-concept calls.
5. When `summarize_correspondences` or `test_proto_assembly` reports
   `split_cognate_concepts`, those concepts partition into disjoint unit
   co-occurrence components assembled as separate competing etymon candidates
   (never concatenated). Disjoint unit IDs may reflect distinct lexemes,
   lexical replacement, or split cognate annotations — unify them **only** when
   comparative inspection establishes cognacy:
   (a) **Inspect** via `search_forms(concept_ids=[...])` or
       `get_alignments(node_ids=[...], cognate_set_ids=[...], respect_cognate_sets=false)`
       to read exact `form_id`s and `segments` (`summarize_correspondences(respect_cognate_sets=false)`
       is exploratory-only because its `cs-*` IDs cannot be committed).
   (b) **Unify** (if cognate) via `segment_morphemes`, keeping `segments`
       unchanged and supplying `analysis_claim=[{"unit_id": "cog:<target>", "cognate_set_id": "<target>", "segment_indices": [0, ..., n-1]}]`
       (both `unit_id` and `cognate_set_id` must match the target unit and
       cover `0..len-1`).
   (c) **Re-survey & preview** under the returned `segmentation_overlay_id`
       (starting a fresh preview without `base_hypothesis_id`, since overlays
       change `evidence_revision`).
6. **Within-pattern conditioned merger recovery & Strict Elsewhere Condition:**
   When one correspondence pattern reflects two merged proto-phonemes in
   complementary proto-environments, commit the **same** `pattern_id` twice in
   `shared_claims`—once with an explicit conditioning environment and once with
   `conditioning: null` for the elsewhere branch—e.g.
   `{"pattern_id": "csp-...", "conditioning": "_ {i, e}", "proto_segment": "k", "confidence": 0.9, "rationale": "...", "directionality_rationale": "..."}`
   plus
   `{"pattern_id": "csp-...", "conditioning": null, "proto_segment": "tʃ", "confidence": 0.9, "rationale": "..."}`.
   Conditioned claims obey the **Strict Elsewhere Condition**: `conditioning: null`
   applies only when no conditioned claim fires on that column (any satisfied
   conditioned claim supersedes the unconditioned elsewhere branch regardless of
   relative confidence).
7. **Prosodic category separation, class-aware context screening & proto-neighbor conditioning refinement:**
   On `summarize_correspondences`, `context_association_pairs` screens both
   individual neighbor tokens and natural classes by default
   (`context_test_mode="tokens_and_classes"`, p-value ranked at `alpha=0.05`
   across `+`/`-` boundaries); pass `context_test_mode="tokens_only"` or
   `"classes_only"` to narrow screening, and pass inline `context_classes` to
   test custom phonological classes (overriding active file/model and built-in
   IPA classes). When `context_association_pairs` links a checked tone or
   phonation category to stop codas (`*-p, *-t, *-k, *-ʔ`, including via
   `context_kind="class"` such as `token="$STOP"` with `context_class_members`),
   keep distinct prosodic categories separate (e.g. checked `*⁴` vs. smooth `*²²`)
   instead of collapsing them unconditionedly. Inspect `context_class_members`,
   `contributing_node_ids`, `top_neighbor_tuples`, and `attested_inventories`
   to detect single-daughter coda mergers, and read
   `conditioned_claim_diagnostics` (`matched_columns`, `missed_proto_neighbors`,
   `cyclic_columns`) in `test_proto_assembly` to widen a partial match like
   `"ʔ _"` to the full proto-neighbor set `"{p, t, k, ʔ} _"` in one turn.
8. **Incremental disposition, restoration & phoneme-class patching (`base_hypothesis_id`):**
   - `span_dispositions` merge by `(concept_id, peripheral_span_id)` across
     patches; remove entries with `drop_span_disposition_ids` (`pspan-*` or
     `"<concept_id>:<pspan-*>"`). `pspan-*` IDs are stable across candidate
     tuples, and phonological commitments strictly outrank `span_dispositions`
     (carve a local `choice` exception if a commitment slices a peripheral span).
   - `residue_dispositions` merge by `(concept_id, evidence_column_id)` or
     `(concept_id, column_index)`; remove entries with
     `drop_residue_disposition_keys` (`"<concept_id>:<evidence_column_id>"` or
     `"<concept_id>:<column_index>"`).
   - `restorations` patch incrementally across `base_hypothesis_id`; remove
     entries with `drop_restoration_keys`.
   - When `--phoneme-class-mode model` is active for the run, `phoneme_class_mode: "model"`
     is explicitly reported in the node prompt payload: declare or update
     classes via `phoneme_classes` (e.g.
     `{"class_id": "STOP_CODA", "features": ["consonantal", "stop", "coda"], "members": ["p", "t", "k", "ʔ"]}`),
     reference `"$STOP_CODA _"` in `conditioning` or rules, and remove classes
     across `base_hypothesis_id` patches with `drop_phoneme_class_ids`.
