/**
 * Plain-English Methods & Tools Guide for Historical Linguists.
 *
 * Documents all 40 workspace tools in friendly comparative-linguistic terms
 * (zero Python jargon) so users can understand every method, inspect tooltips
 * inline on tool rows, and browse the searchable Methods Guide dialog.
 */

export type ToolGuideCategory =
  | "Exploring Data"
  | "Subgrouping & Rooting"
  | "Sound Changes"
  | "Proto-Forms"
  | "Borrowings & Semantic Shifts"
  | "Morphology & Orthography"
  | "Workflow";

export const TOOL_GUIDE_CATEGORIES: readonly ToolGuideCategory[] = [
  "Exploring Data",
  "Subgrouping & Rooting",
  "Sound Changes",
  "Proto-Forms",
  "Borrowings & Semantic Shifts",
  "Morphology & Orthography",
  "Workflow",
] as const;

export interface ToolGuideEntry {
  name: string;
  title: string;
  category: ToolGuideCategory;
  explanation: string;
  howToRead: string;
}

const GUIDE_ENTRIES: readonly ToolGuideEntry[] = [
  /* ------------------------------------------------------------------------ */
  /* Exploring Data                                                           */
  /* ------------------------------------------------------------------------ */
  {
    name: "read_working_board",
    title: "Check Reconstruction Summary",
    category: "Exploring Data",
    explanation:
      "Reads the compact overview of the current family tree, reconstruction progress on each ancestral node, and active focus branches.",
    howToRead:
      "Look at the active focus nodes, per-node completion counts, and any open puzzles listed.",
  },
  {
    name: "read_lexicon_slice",
    title: "Browse Attested Word Forms",
    category: "Exploring Data",
    explanation:
      "Filters and inspects attested word forms across selected languages, concepts, or specific sound segments.",
    howToRead:
      "Forms tagged as borrowed or emended show their current workspace status alongside their IPA segments.",
  },
  {
    name: "query_workspace_ledger",
    title: "Inspect Recorded Annotations",
    category: "Exploring Data",
    explanation:
      "Looks up full lists of previously recorded sound rules, loanwords, semantic shifts, cognate clusters, morpheme patterns, or dissolved subgroups.",
    howToRead:
      "Check the entry count and inspect individual IDs to see what has already been committed.",
  },
  {
    name: "survey_node_dossier",
    title: "Survey Branch Sound Patterns",
    category: "Exploring Data",
    explanation:
      "Produces a bird's-eye phonological dossier for a subgroup, summarizing regular sound correspondences, conservative vs. innovative daughters, and context-driven patterns.",
    howToRead:
      "Frequent patterns (P*) with high word support point to regular sound laws; conservatism notes highlight which daughters preserve older contrasts.",
  },
  {
    name: "summarize_correspondences",
    title: "List Sound Correspondence Sets",
    category: "Exploring Data",
    explanation:
      "Tabulates recurring sound correspondences across the daughters of a node and flags whether each pattern is already accounted for or still unexplained.",
    howToRead:
      "P* patterns are regular correspondences; U* flags highlight unaccounted patterns that still need a sound law, conditioning rule, or loanword explanation.",
  },
  {
    name: "get_alignments",
    title: "Inspect Word Alignments",
    category: "Exploring Data",
    explanation:
      "Displays column-by-column phonetic alignments of cognate words across the daughters of a node so matching sounds line up vertically.",
    howToRead:
      "Each column pairs homologous sounds across languages; dashes mark missing or lost segments, and brackets mark ambiguous reconstructed slots.",
  },
  {
    name: "inspect_paradigms",
    title: "Inspect Inflectional Paradigms",
    category: "Exploring Data",
    explanation:
      "Examines morphological paradigms (such as singular/plural or inflected verb forms) to recover older sounds preserved in morphophonemic alternations.",
    howToRead:
      "Sturtevant internal-reconstruction signals point to contrasts that were neutralized in citation forms but survive in inflected forms.",
  },
  {
    name: "inspect_clade_witnesses",
    title: "Inspect Sub-Branch Attested Evidence",
    category: "Exploring Data",
    explanation:
      "Drills down into a previously reconstructed subgroup to view its original attested daughter forms, alternative proto-form candidates, and relic archaisms.",
    howToRead:
      "Compare the top candidate proto-forms and attested leaf witnesses to see whether an ambiguous segment can be resolved using outside sisters.",
  },

  /* ------------------------------------------------------------------------ */
  /* Subgrouping & Rooting                                                    */
  /* ------------------------------------------------------------------------ */
  {
    name: "propose_clade",
    title: "Group Languages into a Subgroup",
    category: "Subgrouping & Rooting",
    explanation:
      "Creates a new intermediate proto-language node uniting two or more branches based on shared phonological innovations.",
    howToRead:
      "Review the grouped daughter branches, the defining shared sound changes, and the comparative rationale.",
  },
  {
    name: "test_clade_consistency",
    title: "Test Subgroup Support & Conflicts",
    category: "Subgrouping & Rooting",
    explanation:
      "Checks how well a proposed subgroup (or the entire tree) fits all non-borrowed sound correspondences, weighing shared innovations against cross-branch conflicts.",
    howToRead:
      "Higher shared innovations and positive net support strengthen a clade; cross-branch conflicts and alternative groupings reveal competing splits or undetected loans.",
  },
  {
    name: "dissolve_clade",
    title: "Dissolve a Falsified Subgroup",
    category: "Subgrouping & Rooting",
    explanation:
      "Undoes a subgroup that turned out to conflict with the evidence, returning its members to the parent node while recording why it was rejected.",
    howToRead:
      "Check the archived conflict summary; all loanword, cognate, and orthographic annotations stay safely preserved.",
  },
  {
    name: "move_subclade",
    title: "Relocate a Language or Subgroup",
    category: "Subgrouping & Rooting",
    explanation:
      "Moves an existing language or branch under a different ancestral node when new shared innovations show a better phylogenetic placement.",
    howToRead:
      "Check the old and new parent nodes; if the old parent is left with only one daughter, it collapses automatically.",
  },
  {
    name: "diagnose_root_asymmetries",
    title: "Evaluate Root Placement Evidence",
    category: "Subgrouping & Rooting",
    explanation:
      "Scores candidate root positions purely from directional linguistic asymmetries—irreversible sound mergers, lost conditioning triggers, and phonetic naturalness—never branch lengths.",
    howToRead:
      "Top-ranked root candidates show strong directional merger evidence; if the root is flagged as ambiguous, multiple rootings explain the data equally well.",
  },
  {
    name: "reroot_tree",
    title: "Reroot the Family Tree",
    category: "Subgrouping & Rooting",
    explanation:
      "Re-orients the tree around a better-supported ancestral root based on irreversible mergers or directional sound-change asymmetry.",
    howToRead:
      "Reversed branches are marked as needing reorientation so their sound-change rules can be checked in the new historical direction.",
  },
  {
    name: "commit_macro_triage",
    title: "Partition Large Family into Subgroups",
    category: "Subgrouping & Rooting",
    explanation:
      "For large language families, divides the dataset into coherent working sub-branches and isolates so each subgroup can be reconstructed thoroughly before stitching them together.",
    howToRead:
      "Review the proposed clades and any isolate languages kept separate for the top-level root reconstruction.",
  },

  /* ------------------------------------------------------------------------ */
  /* Sound Changes                                                            */
  /* ------------------------------------------------------------------------ */
  {
    name: "edit_branch_rules",
    title: "Edit Ordered Sound Changes",
    category: "Sound Changes",
    explanation:
      "Adds, updates, removes, or reorders historical sound-change rules along a specific branch of the family tree.",
    howToRead:
      "Rules apply sequentially from top to bottom (+ added, − removed, ↕ reordered); order matters when one change feeds or bleeds another.",
  },
  {
    name: "test_sound_law",
    title: "Preview a Single Sound Law",
    category: "Sound Changes",
    explanation:
      "Tests one candidate sound change on a branch's forms without modifying the workspace, checking how accurately it predicts the daughter forms.",
    howToRead:
      "Look at the exact-match percentage and inspect any residual mismatches to see if a conditioning environment is missing.",
  },
  {
    name: "test_rule_cascade",
    title: "Preview Ordered Sound-Change Sequence",
    category: "Sound Changes",
    explanation:
      "Simulates an entire ordered sequence of sound changes on a branch to check rule interactions (feeding, bleeding, counterbleeding) before committing.",
    howToRead:
      "Higher exact-match fit indicates cleaner regularity; order-swap diagnostics show which rule pairs strictly depend on chronological order.",
  },
  {
    name: "verify_branch_derivation",
    title: "Verify Branch Sound Derivation",
    category: "Sound Changes",
    explanation:
      "Runs a branch's committed sound changes forward from parent proto-forms to daughter forms and reports exact matches, phonetic distance, and remaining exceptions.",
    howToRead:
      "Aim for high exact-match fit with minimal residuals; vacuous rules apply to zero words, and swap sensitivity flags ordering constraints.",
  },
  {
    name: "verify_family_derivation",
    title: "Verify Whole-Family Derivation",
    category: "Sound Changes",
    explanation:
      "Applies every branch's sound-change cascade all the way from the Proto-Root down to every attested language to verify end-to-end consistency.",
    howToRead:
      "Check overall exact-match fit and pinpoint which specific branch introduces any remaining mismatch on a daughter language.",
  },
  {
    name: "polarize",
    title: "Determine Original vs. Innovated Sound",
    category: "Sound Changes",
    explanation:
      "Compares competing reflexes against outgroup languages, typological phonetic naturalness, and optional paradigm alternations to infer which sound is ancestral.",
    howToRead:
      "Higher outgroup share and stronger naturalness score point toward the original proto-sound; paradigm IR badges indicate corroborating morphological alternations.",
  },

  /* ------------------------------------------------------------------------ */
  /* Proto-Forms                                                              */
  /* ------------------------------------------------------------------------ */
  {
    name: "test_proto_assembly",
    title: "Preview Reconstructed Proto-Forms",
    category: "Proto-Forms",
    explanation:
      "Assembles candidate proto-forms for an ancestral node from its correspondences and rules as a non-destructive preview before committing.",
    howToRead:
      "Review how many concepts reconstruct cleanly, check candidate beam rankings, and inspect any flagged anomalies or residuals.",
  },
  {
    name: "commit_node_proto_lexicon",
    title: "Commit Ancestral Proto-Lexicon",
    category: "Proto-Forms",
    explanation:
      "Saves or updates the reconstructed proto-vocabulary for an internal node, making its proto-forms available as witnesses for higher branches.",
    howToRead:
      "Check reconstructed concept coverage (e.g. 98/100) and forward exact-match fit to gauge reconstruction completeness.",
  },
  {
    name: "revise_promoted_proto_form",
    title: "Refine Sub-Branch Proto-Form",
    category: "Proto-Forms",
    explanation:
      "Updates a proto-form promoted from an earlier sub-branch reconstruction when evidence from sister clades clarifies an ambiguous segment.",
    howToRead:
      "Compare the original and revised IPA forms along with the sister-clade witness forms cited in the rationale.",
  },

  /* ------------------------------------------------------------------------ */
  /* Borrowings & Semantic Shifts                                             */
  /* ------------------------------------------------------------------------ */
  {
    name: "mark_borrowing",
    title: "Flag or Quarantine a Loanword",
    category: "Borrowings & Semantic Shifts",
    explanation:
      "Marks a word as borrowed (quarantining it from regular sound-law testing), suspect (watchlist), or inherited (clearing a previous flag), with optional donor and relative timing.",
    howToRead:
      "Check the donor → recipient direction and any before/after rule bounds placing the loan in relative chronology.",
  },
  {
    name: "check_loan_stratum",
    title: "Trace Loanword Donor & Timing",
    category: "Borrowings & Semantic Shifts",
    explanation:
      "Tests a suspected loanword against candidate donor branches and sound-change prefixes to determine which language lent it and which sound changes it underwent or skipped.",
    howToRead:
      "Look at the top candidate donors, which donor changes appear baked into the word, and the best timing window along the recipient branch.",
  },
  {
    name: "link_semantic_shift",
    title: "Link Cognates Across Meanings",
    category: "Borrowings & Semantic Shifts",
    explanation:
      "Connects etymologically related words whose meanings shifted (for example, 'tree' and 'wood') into one shared cognate set while tracking the likely original meaning.",
    howToRead:
      "Check the linked concepts, preferred ancestral meaning, and the justification for the direction of semantic change.",
  },
  {
    name: "inspect_cognate_candidates",
    title: "Scan for Cognates & Outliers",
    category: "Borrowings & Semantic Shifts",
    explanation:
      "Scans the lexicon for borderline cognate pairs, irregular outlier forms that may be non-cognate or borrowed, and cross-meaning matches hinting at semantic shifts.",
    howToRead:
      "Borderline pairs merit manual checking; rule outliers are prime candidates for false-cognate ejection or loanword testing.",
  },
  {
    name: "edit_cognate_clusters",
    title: "Update Cognate Groupings",
    category: "Borrowings & Semantic Shifts",
    explanation:
      "Merges true cognates, splits unrelated roots, or ejects false cognates within a concept's cognate clusters so alignments compare only genuine relatives.",
    howToRead:
      "Review the action taken (merge, split, eject) and the affected cluster and concept IDs.",
  },

  /* ------------------------------------------------------------------------ */
  /* Morphology & Orthography                                                 */
  /* ------------------------------------------------------------------------ */
  {
    name: "realign",
    title: "Adjust Phonetic Alignment",
    category: "Morphology & Orthography",
    explanation:
      "Overrides an automatic alignment for specific words when linguistic knowledge shows a different column pairing of homologous segments.",
    howToRead:
      "Inspect the updated alignment rows; unaffected sound correspondences keep their existing IDs.",
  },
  {
    name: "segment_morphemes",
    title: "Mark Morpheme Boundaries",
    category: "Morphology & Orthography",
    explanation:
      "Inserts stem and affix boundaries (such as '-' or '+') into specific word forms so comparative alignment focuses on cognate roots rather than fossilized affixes.",
    howToRead:
      "Updated forms show explicit boundary chips separating roots from prefixes, suffixes, or compound elements.",
  },
  {
    name: "apply_morpheme_pattern",
    title: "Strip Recurring Affix Pattern",
    category: "Morphology & Orthography",
    explanation:
      "Previews or systematically marks a recurring prefix, suffix, infix, circumfix, or reduplication pattern across a language's vocabulary.",
    howToRead:
      "Dry-run previews test coverage safely; committed patterns show the affix and how many words were segmented.",
  },
  {
    name: "remove_morpheme_pattern",
    title: "Remove Recurring Affix Pattern",
    category: "Morphology & Orthography",
    explanation:
      "Retracts a previously applied morpheme-stripping pattern and rebuilds the affected alignments without disturbing tree or loanword annotations.",
    howToRead:
      "Confirms the removed pattern ID and restored alignments.",
  },
  {
    name: "emend_form_orthography",
    title: "Correct Transcription Error",
    category: "Morphology & Orthography",
    explanation:
      "Non-destructively corrects a suspected typo, OCR glitch, or orthographic transcription inconsistency on an attested word after ruling out genuine phonological or lexical causes.",
    howToRead:
      "Shows the original vs. corrected IPA form alongside the three required checks ruling out retention, conditioning, and borrowing.",
  },
  {
    name: "revert_orthography_emendation",
    title: "Undo Transcription Correction",
    category: "Morphology & Orthography",
    explanation:
      "Reverts a previous orthographic emendation, restoring the raw attested transcription from the original dataset.",
    howToRead:
      "Confirms the reverted emendation ID and restored segments.",
  },

  /* ------------------------------------------------------------------------ */
  /* Workflow                                                                 */
  /* ------------------------------------------------------------------------ */
  {
    name: "set_board_focus",
    title: "Focus Working Attention",
    category: "Workflow",
    explanation:
      "Shifts the workspace focus lens onto 1–4 specific branches so their rules, open puzzles, and diagnostics stay front and center.",
    howToRead:
      "Focused nodes appear with a focus star on the tree and in the sticky Working Board summary.",
  },
  {
    name: "compact_context",
    title: "Summarize Working Memory",
    category: "Workflow",
    explanation:
      "Condenses long conversation history into a concise analytical notebook at a natural milestone while retaining the full tree, rules, and human notes.",
    howToRead:
      "Expand the memory divider to review active hypotheses, ruled-out ideas, open puzzles, and planned next steps.",
  },
  {
    name: "revert_workspace",
    title: "Roll Back to Earlier Revision",
    category: "Workflow",
    explanation:
      "Restores the family tree and rules to an earlier revision as a new monotonic step while keeping full history and optional lexical annotations intact.",
    howToRead:
      "Click the Diff link to compare exactly what changed before and after the rollback.",
  },
  {
    name: "ask_linguist",
    title: "Consult the Linguist",
    category: "Workflow",
    explanation:
      "Pauses to ask you for expert judgment when comparative evidence genuinely ties (such as rooting ties, dialect continua, or uncertain semantic direction).",
    howToRead:
      "Review what the assistant already checked, pick one of the candidate options, or type your own guidance.",
  },
  {
    name: "finalize_reconstruction",
    title: "Run Final Audit & Finalize",
    category: "Workflow",
    explanation:
      "Runs a comprehensive quality audit across all reconstructed proto-languages and sound changes, checking coverage and residuals before concluding the session.",
    howToRead:
      "Check the PASS/FAIL badge, exact-match fit, proto-form coverage, and any advisory findings or declared ambiguities.",
  },
];

export const TOOL_GUIDE: Record<string, ToolGuideEntry> = Object.fromEntries(
  GUIDE_ENTRIES.map((entry) => [entry.name, entry]),
);

export const TOOL_GUIDE_LIST: readonly ToolGuideEntry[] = GUIDE_ENTRIES;

export function getToolGuide(toolName: string | null | undefined): ToolGuideEntry | undefined {
  if (!toolName) return undefined;
  return TOOL_GUIDE[toolName];
}
