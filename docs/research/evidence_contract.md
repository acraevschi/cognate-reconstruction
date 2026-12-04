# Evidence and execution contract — `units-v2`

> **Legacy compatibility (`units-v1` and legacy whole-string):** The initial
> Task 03 `units-v1` contract is superseded and `units-v1` execution is
> explicitly refused on the current runtime (requiring its original checkout to
> execute). Historical `2.0`–`4.0` trajectories, `1.0`/`2.0` checkpoints, and
> persisted `contract_version == "legacy"` whole-string inventories remain
> audit-readable and replayable without restamping; persisted legacy
> `proto_segment` strings (such as historical literal `"null"` or `"+"`) are
> loaded losslessly via `tolerant_legacy_deserialization()` in
> `cognate_reconstruction/schemas/inventory.py`. Current trajectories and
> checkpoints write schema `5.0` / `3.0` (`units-v2` evidence, `units-v1` piece
> representation).

## Piece provenance, alignment bindings, and candidate merging

The evidence model pairs typed piece analysis (`FormAnalysis`) with exact column
bindings built by the shared unit aligner
(`cognate_reconstruction/alignment/units.py`):

- **Source and reconstructed pieces:** Source pieces record source form,
  membership, `cognate_set_id`, and exact zero-based segment positions.
  Reconstructed pieces record emitted positions and source/column provenance,
  inheriting cognacy only from an explicit source unit. Unannotated or
  whole-form inputs follow an equivalent whole-unit geometry; mixed,
  overlapping, or discontinuous source annotations take an explicit
  `whole:unknown` fallback retaining every supplied membership as provenance,
  replaceable by the model via `analysis_claim`. Uncovered segments and
  structural boundaries remain explicit and are never discarded.
- **Exact column bindings and scope:** An evidence column names concept, ordered
  child inputs, unit/piece, alignment reading, overlays, and column position.
  Every inventory binds its local `csu-*` set IDs to the exact columns surveyed;
  execution cannot fire a set outside that binding. Whole-form and full-span
  simplex units share the same local scoping and geometry. Survey, preview, and
  commit consider every retained candidate analysis (not a hidden first/last
  reading).
- **Piece order and overlays:** Piece order follows the union of source orders
  when they agree; conflicting orders require an explicit `unit_orders` claim
  (no lexical sorting or automatic splitting). Changing `unit_orders`,
  `segmentation_overlay_id`, or `alignment_overlay_id` changes
  `evidence_revision` and requires re-surveying and a fresh preview. Realignment
  preserves tokens and source positions; ambiguous whole-word edits on partial
  units are refused.
- **Candidate merging and preflight caps:** Candidates merge by surface plus
  compatible unit claims (unit ID, cognate ID, kind, emitted positions, and
  order status), combining derivations without splitting branch-support mass.
  Incompatible analyses with equal surfaces remain separate. Cartesian work is
  counted before alignment against caps of **4,096** tuples per concept,
  **65,536** per node, and **250,000** projected columns (and **4,096** for rule
  combinations); exceeding a cap rejects explicitly with required/allowed counts
  rather than silently dropping analyses (with best-first truncation where
  explicitly bounded).
- **Derived DSL boundary:** `derived_rules_scope="unscoped_view"` marks the
  inventory's derived branch-rule view as an unscoped approximation rather than
  an executable substitute for approved column-bound assembly. Individually
  validated rule commits remain executable.

## Local sets, descriptive recurrence, and `shared_claims`

- **Survey readings:** `summarize_correspondences` defaults to
  `reading="recurrence"`, returning descriptive `csp-*` pattern rows over
  compatible reflex tuples with explicit local `member_set_ids`. Structural
  boundary patterns stay separate from material patterns. Use
  `reading="local", min_support=1` to inspect individual `csu-*` execution sets.
  Recurrence rows do not declare cognacy or authorize execution on their own.
- **Explicit shared expansion:** `shared_claims` select a `csp-*` `pattern_id`
  with one `proto_segment` (including explicit `null`), `confidence`,
  `rationale`, and optional `conditioning` / `directionality_rationale` (plus
  optional `member_set_ids` or `exclude_set_ids`; see
  [protocol_revision.md](protocol_revision.md)). Only selected local `csu-*`
  members expand into ordinary column-bound local commitments. Persisted commits
  store both expanded local commitments and materialized
  `approved_shared_claims` provenance.
- **Model vs. harness boundary:** The model chooses proto-values, deletions,
  residue policy/dispositions, restorations, conditioning, and unresolved
  ancestral piece orders. The harness aligns identified pieces, verifies exact
  provenance/bindings, and reports uncertainty; it never infers cognacy from
  spelling or imports scorer-only targets.

## Count semantics — `independent-etyma-v1`

| Field | Meaning in `units-v2` |
| --- | --- |
| `etymon_count` | Distinct supplied `cognate_set_id` values across concepts/columns; a supplied ID is not proof of historical independence. |
| `unresolved_unit_count` | Distinct `(concept_id, unit_id)` opportunities without a supplied etymon; explicitly unresolved, never inferred as independent etyma. |
| `support` | `etymon_count + unresolved_unit_count`; computed by the harness, never a model estimate. |
| `concept_count` | Distinct concepts; may exceed `support` when one supplied etymon recurs in multiple concepts. |
| `source_column_count` | Distinct unit and positioned child-source combinations; repeated tuple executions deduplicate while alternatives may add combinations. |
| `occurrence_count` | Distinct exact execution column IDs, including candidate/alternative-dependent possibilities. |

Repeated positions or unrelated child alternatives never inflate independent
`support`; `min_support` is an inspection filter, not a ban on sparse
commitments. On internal nodes, `CorrespondenceSet.top1_support` reports rank-1
child-beam support separately from total `support`. `realign.joins_set_id`
verifies increased `source_column_count` (accepting a local `csu-*` or
descriptive `csp-*` handle) and reports `joined_source_column_delta` separately
from `joined_set_support_delta`.

## Contrast, choice identity, and scoped witness rules

- **Contrast and choice identity:** Contrast/merger detection requires differing
  actual child reflex tuples among unconditioned sets sharing a `proto_segment`;
  distinct scope IDs with identical reflexes are not a merger. `units-v2`
  permits multiple conditioned values on one local `set_id` (refusing only
  duplicate `(set_id, conditioning)` pairs) under the **Strict Elsewhere
  Condition**: any satisfied conditioned claim supersedes `conditioning=null`
  regardless of relative confidence, and ties among competing applicable claims
  resolve by `(-confidence, proto_segment, set_id)`. Additive resolution
  diagnostics record `ColumnResolution.competing_choices` /
  `decided_by_equal_confidence` and
  `ReconstructionDiagnostics.columns_with_competing_choices` /
  `columns_decided_by_equal_confidence` (retaining `columns_decided_by_tie_break`
  for its historical competing-set meaning).
  `FamilyReconstructionResult.internal_nodes[].best_lexicon` exports the top
  candidate's `FormAnalysis` as-is.
- **Local outgroup retrieval and `polarize`:** Local outgroup lookup compares
  each outgroup alternative separately within the named concept and unit and
  verifies that the active children's exact token positions match the approved
  column (a combined alignment shifting those positions cannot supply a local
  witness). Known/partial units require a supplied matching outgroup
  unit/cognacy; missing annotation is never filled from surface similarity.
  Outgroup alternatives are not multiplied into a joint Cartesian product and
  obey the same 65,536 pair / 250,000 projected-column cap (`outgroup_work`).
  Survey profiles report presence only and sample up to 8 witness pointers
  (`polarize` up to 24) with complete counts and explicit truncation; `polarize`
  reports observed gaps diagnostically without treating absence as positive
  witness support.
- **Restorations and targets:** Partial restorations require a named `unit_id`
  attested in the cited outgroup (a token in another morpheme of the same word
  does not license restoration) and respect active segmentation/analysis
  overlays. Hidden targets and `target_unit_layouts` remain strictly scorer-only
  (`task04-units-v1`; see [evaluation_contract.md](evaluation_contract.md)).

## Exact-reference, Wave 1/2, and Part 1 Stage 2 additions

- **Exact-reference & supplementary validation (Task 05 / R01):** Compact local
  `choices`, immutable same-session `hypothesis_id` handles, commit-readiness
  gating, and supplementary witness/anchor digests join active-column
  `evidence_revision` checks for both inventory profiles
  ([protocol_revision.md](protocol_revision.md);
  [model_diagnostics_r01_r04.md](model_diagnostics_r01_r04.md)).
- **Co-occurrence components (`p0_components_v1`, Wave 1):**
  `concept_unit_components` in `cognate_reconstruction/alignment/units.py`
  partitions concepts with disjoint cognate-unit co-occurrence graphs into
  separate competing etymon components assembled via `_assemble_component`
  (eliminating cross-etymon concatenation chimeras, with single-component
  `evidence_revision` bit-for-bit invariant and multi-component revisions tagged
  `p0_components_v1`). `split_cognate_concepts` surfaces neutral diagnostics
  without forcing unification.
- **Reduplication, canonical boundaries, and strict epistemic separation (Stage 2):**
  Repeated occurrences of the same cognate unit within one word receive
  occurrence-indexed IDs (`cog:<id>`, `cog:<id>#2`) rather than colliding.
  Structural boundaries carry canonical `boundary:{left}:{right}` IDs.
  `whole:unknown` and explicit `cog:*` units remain strictly separated
  epistemically (never merged or promoted by resemblance).
- **Boundary-free LingPy alignment & seam re-insertion (Stage 2):** New runs
  strip structural `+`/`-` tokens before LingPy SCA phonetic alignment and
  deterministically re-insert them at their exact phonetic seam, keeping rule
  and correspondence environments boundary-transparent unless `+` or `-` is
  explicitly named. Opt-in `legacy_boundary_blocks=True` is reserved strictly
  for replaying persisted `contract_version == "legacy"` inventories so
  historical Burmish beams and score records remain unchanged.
  `RuleBasedReconstructor` also preserves `FormAnalysis` when pieces remain
  intact.
- **Normalized beam scoring & tied-span mechanics (Wave 1/2 & Stage 2):**
  `beam.normalize_and_prune` stores normalized
  `log_score = min(0.0, score - normalizer)` (`ln(p) <= 0.0`) while retaining
  pre-normalization `raw_log_mass` for component quality; capped child beams
  (`survey_child_beam_top_k`) are renormalized; `max_group_deviations=1` prunes
  multi-flip chimeras while preserving exact ties and `cladistic_tie` peripheral
  spans.
