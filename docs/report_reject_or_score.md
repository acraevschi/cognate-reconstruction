# Report, reject, or score

Current interpretation (2026-09-15): see [current state](current_state.md) and
[experiment policy](experiment_policy.md). Linguistic diagnostics remain reports,
including outside-selection hits. Neither copying nor novelty alone establishes
historical correctness. The worked examples below retain their original context.

Task02-v1's [evaluation contract](research/evaluation_contract.md) applies the
same boundary to binding validity, selection overlap, token/morpheme diagnostics,
conditional quality and end-to-end coverage. None reaches a gate or candidate
ranking. Proxy/unknown/underdetermined references retain their raw comparisons
while being excluded from explicitly validated-target summaries. The same
report-only boundary governs `R06` forward-prediction metrics
(`cognate_reconstruction/evaluation/forward.py`), `R07` tiered hypothesis critic
hard defects vs non-blocking advisory warnings
(`cognate_reconstruction/evaluation/critic.py`), and the
`suprasegmental-stripped-v1` diagnostic.

Where a new signal belongs. This is the reasoning behind the invariant
"distinguish mechanical correctness, workflow quality, and linguistic truth",
written down because the three collapse into each other whenever nobody is
watching.

## Three questions, not one

"Was this run good?" is three separate questions with three different answerers:

| Question | Who can answer it | Where it lives |
| --- | --- | --- |
| Did the machinery do exactly what it was told? | Deterministic code, with certainty | `rules/`, `traversal/`, tool rejections in `agent/tools/` |
| Was this a good example of an agent using these tools? | A heuristic, guessing | `high_quality` in `agent/trajectory.py` |
| Is this reconstruction historically correct? | A comparative linguist, not this repo | nothing |

The first is provable. The third is a research question the harness is not
equipped to answer. The second is the awkward middle: a judgement the repo makes
anyway, because something has to decide which trajectories enter a future
fine-tuning corpus.

## The failure mode: answering one with another's evidence

`runs/google-gemma-4-e4b-20260815-101423`, the pre-change baseline, is one run
with three true and different verdicts:

- **linguistically** correct — `p a`, `p u r`;
- **mechanically** correct — the committed rule was validated and applied
  exactly as written;
- **as a tool-use example** poor — three of seven calls were rejected
  commit-schema errors, so training on it teaches fumbling the commit protocol
  three times before getting it right.

It reported `high_quality: 1`, because the flag was answering "is it correct?"
when its job was "is it a good example?"

The `rule_coverage` defect was the same mistake pointing the other way. A
correct `f > p / #_` scoped to three children scored 0.33 while the identical
reconstruction scoped to the one child showing `f` scored 1.0 — a *mechanical*
counter measuring a *scoping convention* and being read as quality, which
pressured the model to narrow a linguistic claim to satisfy a number. The
coupling was the defect, not the scope.

## Why "gate" is a special word

A report is read by a human who then decides. A gate decides without one:
`export-trajectories --high-quality-only` uses `high_quality` to choose what
enters the corpus.

- **Adding a number to a report is reversible.** Print a line, decide it was
  noise, delete the line. Nothing downstream remembers.
- **Adding a number to a gate is not.** Once it filters, corpora exist that were
  selected by it — already written, already exported, possibly already trained
  on. You cannot un-select them.

Same asymmetry that governs `schema_version`: bumping later is trivial,
un-bumping after files exist in the wild is impossible — which is why it stayed
at `2.0` through every additive change and widened across `2.0` through `5.0`
only when a reader genuinely had to branch. When the cost of being
wrong is lopsided, the cheap direction is the default and the expensive one
needs evidence.

**And a gate can go wrong without anything being added to it.** A gate can
*loosen*. When the per-correspondence-set commit protocol landed, three of
`high_quality`'s five failure conditions read counters that a session using the
new protocol leaves at zero — it calls `test_proto_assembly` rather than
`test_sound_law`, and commits correspondence sets rather than rules. Left alone,
each condition would have quietly evaluated to "no problem": every new-protocol
session would pass all three unconditionally, the suite would stay green because
nothing crashed, and the corpora selected under the loosened gate could not be
un-selected. The asymmetry is symmetric in that respect — a corpus cannot be
un-selected whether the gate got stricter or laxer.

Tests must distinguish a passed check from an inapplicable one. The implemented
gate is shape-specific: the later decision in inventory design §7.23 retained
different applicable workflow conditions and made export report the mix. Do not
assume equal numbers of conditions or silently pool these filters as equivalent
linguistic grading. A shared defect should be checked wherever it applies.

## The worked example: cross-node consistency

A live two-node run: `INNER` committed `f > p / #_`, then `PROTO` committed an
identity reconstruction. `inspect-run` observes that `PROTO` never mentions a
correspondence established below it.

The observation is correct **and the run is perfect** — the change was already
complete below, so the parent has nothing to say about it. Wire the same signal
into the gate and this run is disqualified: a correct reconstruction excluded
from the corpus by a rule that sounded reasonable when it was written.

Hence the question to keep in your pocket: **what happens when this fires on a
correct run?**

- "A human reads a line and moves on" — report it.
- "The run is disqualified" — you now need evidence about how often it fires on
  correct runs, and that evidence is a corpus of graded trajectories, which does
  not exist yet.


Adjacent nodes mapping `f` to `p` and to `b` in the same environment genuinely
deserves attention. Whether it means one rule is wrong, the tree is wrong, the
cognate set is wrong, or it is ordinary chronological layering is exactly the
linguistic-truth question this harness cannot answer. Printing it is honest;
scoring it would be the harness claiming expertise it does not have.

## The second worked example: child convergence

`child_convergence_rate` measures the share of concepts on which every active
child, after its own scoped cascade, produced the identical parent form. It is
the first diagnostic that measures the reconstruction rather than the rules, and
it was classified as a **score and a report**, not a rejection. That decision is
recorded here because it is the sort of thing a later reader will want to
re-litigate.

The case for rejecting looks strong at first. A live node committed
`f > p / _eː` scoped to Tongan **and** `p > f / _e` scoped to Niuean —
contradictory claims about one correspondence, guaranteeing that the branches
could not agree. Both rules were validated, both were accepted at confidence 1.0,
no protocol failure was recorded, and the session passed `high_quality`. Every
rule diagnostic reported a flawless node.

Run that through the question in the pocket: **what happens when this fires on a
correct run?**

It fires constantly, and correctly. A comparative argument routinely leaves a
residue — forms the regular correspondences do not yet explain — and the honest
hypothesis is the one that says so, in `anomalies`, rather than the one that
invents a rule per exception until everything lines up. Rejecting divergence at
the tool boundary would reward exactly the padding the anomaly channel exists to
avoid. And an identity commit at a node whose children genuinely differ is a
legitimate, conservative claim: nothing yet explains this, so nothing is
asserted. Deterministic code cannot tell that apart from the Tongan/Niuean case,
because the difference is whether the rules are *true*, which is question three.

So it lands on rule 2 of the decision rule below: a fact about the session that a
human wants, where "bad" needs judgement. It is reported to the model in the
`test_rule_cascade` and `commit_reconstruction` results, recorded in
`ReconstructionDiagnostics`, and printed by `inspect-run` and
`summarize-trajectories`. It is deliberately **not** a condition of
`high_quality`: that flag is documented as protocol hygiene making no linguistic
claim, and convergence is much closer to linguistic than to protocol. Adding it
would quietly change what `--high-quality-only` selects for, in the direction of
over-fitted rule sets, and — per the asymmetry above — corpora selected by it
cannot be un-selected.

Note what *is* a rejection in the same area, and why. A rule that cannot change
any token sequence is refused by the parser: that is question one, provable by
deterministic code, no judgement involved. "These children still disagree" is
not.

There is one place convergence does change what a machine does, and it is worth
naming rather than eliding: branch support now weights the beam, so how many
children back a form affects which form wins the node. That is scoring — a
research-owner policy decision tracked in [experiment policy](experiment_policy.md)
and [current state](current_state.md) — and it is bounded: it orders candidates
the harness already computed.
It does not decide whether a run is valid, and no trajectory is filtered by it.

### What happened to this example, and why it is the best possible outcome

Under the per-correspondence-set commit protocol
(`docs/proto_inventory_design.md`), **the case this example is about became
unrepresentable.** `f > p / _eː` scoped to Tongan and `p > f / _e` scoped to
Niuean are two claims about one correspondence, and a correspondence carries
exactly one proto-phoneme, so a session cannot state both. Nothing detects the
contradiction because nothing can express it.

More broadly, the metric's *subject* is gone on such a node. One candidate tuple
assembles into exactly one parent form, so "did the children end up agreeing
about the parent?" has no content: they cannot disagree. `child_convergence_rate`
and `divergent_concept_count` are therefore inapplicable to inventory nodes
rather than reimplemented — they stay `None`-defaulted, 2.0 records keep the
real values they carry, and 3.0+ inventory steps (`3.0`–`5.0`) read as "not
recorded", which is honest rather than lossy.

Two things replace them, and it takes two because the one measure was doing two
jobs: `cross_branch_assembly_rate` (did the reconstruction actually need
evidence from more than one branch) and `unaccounted_column_rate` (how much of
the evidence the committed inventory explained). Both are reports, for the same
reason convergence was: a high residue rate can be an honest reading of a messy
lexicon, and a `cross_branch_assembly_rate` of 0 is a perfectly good node whose
children happened to agree.

**The lesson worth keeping is about the decision rule rather than about this
metric.** Running the question in the pocket — *what happens when this fires on
a correct run?* — kept convergence out of the gate. It fired constantly and
correctly, and gating on it would have selected for over-fitted rule sets. Then
the representation changed and the failure it was watching for stopped being
possible at all. Had it been wired into `high_quality`, the corpora selected
under it would still exist and would still have been selected against a defect
that no longer has a name. Reports can be deleted when their subject goes away.
Gates leave a residue.

## The third worked example: a lost contrast

Directionality produced the first rejection in this repository that is neither a
mechanical defect nor a linguistic judgement, and the split it needed is worth
recording because it looks at first like a violation of the rule above.

The problem: rules are child-to-parent, so two disagreeing children can always
be reconciled by rewriting either one, and nothing asked which branch innovated.
A live run committed `ʔ > Ø / #_` scoped to the Tongic branch that *preserves*
`*ʔ`, and `f > h` and `t > k` scoped to North Marquesan when Hawaiian innovated
both. Every one of those rules was validated, applied exactly as written, and
mechanically flawless.

Run it through the decision rule and the three parts land in three different
places.

- **"This rule deletes or merges" is question one.** Applying the cascade
  induces a mapping from input sequences to output sequences; whether the
  replacement is empty, and whether two distinct inputs produce one output, are
  arithmetic. Deterministic code is certain about it. So it is *detected*
  mechanically — but detection is not the rejection, because a merger is not a
  defect. Mergers are ordinary sound change, and a harness that refused them
  would be refusing the comparative method.
- **"This branch is the one that innovated" is question three.** No amount of
  deterministic code can answer it. `polarize` retrieves the distributional
  evidence and deliberately stops there; it reports what the out-groups show and
  never says which value is original.
- **What is rejected is the *absence of an answer*.** Not a wrong answer — the
  harness cannot recognise one — and not the rule. A commit whose
  contrast-reducing rules carry no `directionality_rationale` is refused; a
  commit whose rationale is nonsense is accepted, recorded, and left for a
  reviewer. That is question one applied to a *protocol* fact ("a required field
  is empty"), not to the linguistics, which is why the code is classified
  `PROTOCOL` alongside `missing-rule-rationale` rather than as a tested
  hypothesis.

Ask the question in the pocket — **what happens when this fires on a correct
run?** — and the answer is: the model writes one sentence saying which branch
changed, which it should be able to do for any rule it believes, and which is
exactly the sentence a reviewer needs. That is a cheap thing to demand of a
correct run. Demanding that the sentence be *right* would not be, because
nothing here can check it.

The counts that come with it — how many available nodes still attest the
discarded material — are rule 2 outright: a fact a human wants, where "bad"
needs judgement. `contrast_reducing_rule_count` in the diagnostics is the same,
and it exists because `rule_coverage` rises when rules fire and the cheapest way
to make a rule fire is to delete a distinction. Printing the two together is a
report. Scoring the second one, or gating on it, would be the harness deciding
that contrast loss is a defect, which is question three wearing a number.

Held-out concepts land in the same place. A rule generalised from one word looks
perfect on the concepts it was fitted to; measured on concepts it was not, it
may fire on nothing at all. That is worth reporting to the model, to the
trajectory, and to `inspect-run` — and it is *not* worth rejecting on, because a
narrowly conditioned rule that never applies to a held-out form may be entirely
correct, and rejecting on it would reward padding a cascade until the number
moved.

## The fourth worked example: a score that is actually about correctness

Everything before this measured the machinery or the session. Normalized edit
distance, B-Cubed F1, and rule precision against a synthetic answer key measure
**whether the reconstruction is right**. That is question three, the one this
repository says it cannot answer — so it is worth being precise about what
changed and what did not.

What changed is that for a *particular* gold set, question three is decidable.
Given Proto-Polynesian as published, "is `a l e l o` the right answer?" has an
answer. Given a synthetic family, so does "did this branch innovate?", because
the answer key says which branch got a rule.

What did not change is that these are still reports, and the reason is the
asymmetry this document opens with. These are the closest this repository has
come to grading linguistic truth, which makes them the most tempting numbers to
gate on, and gating is the irreversible direction. The moment NED filters
`export-trajectories --high-quality-only`, a corpus exists that was selected by
it — already written, possibly already trained on — and the threshold that
selected it has become the operative definition of a valid reconstruction.

Run the question in the pocket — **what happens when this fires on a correct
run?** — against each of them and the answers are not reassuring:

- **NED on a published gold** fires on a run that disagrees with Walworth. That
  is sometimes the run being wrong and sometimes the reconstruction being a
  defensible alternative; a published proto-form is somebody's analysis, and
  `GoldEvidenceKind` exists to keep saying so. Gating would define agreement
  with one analysis as validity.
- **B-Cubed F1** scores `p a` against `b e` as 1.0, because the correspondence
  is consistent. A gate would reward a systematically wrong reconstruction over
  an inconsistent nearly-right one.
- **Rule precision** matches spellings, so `e > a / ʔ_` and `ʔ e > ʔ a` do not
  match. A gate would select for the spelling the answer key happened to use.
- **The directionality check on a synthetic family** is the only one that is
  genuinely certain — a rule scoped to a branch the key gave no rule to is
  pointed at a branch that did not change — and it is certain only *there*. On
  a published benchmark the same question has no answer key, so a gate built on
  it would work on three toy families and silently mean nothing everywhere else.

The structural directionality report on published benchmarks lands in the same
place for a different reason. "This session's `polarize` calls returned no
out-group, and it committed a directionality claim" is mechanically decidable —
`polarize` tags every node it reports with a `relation`, and whether a node has
an out-group is a property of the tree. But **bad** still needs judgement: the
rationale may be citing something the session saw at a lower node, or be loosely
worded, and the harness never reads it. Rule 2, a report, and deliberately not a
content check on the prose — that would be the harness grading a linguistic
claim by keyword.

So: printed in `inspect-run`, in `result.json`, in `summarize-trajectories`, and
in the multi-seed aggregate. Consumed by nothing.

## The decision rule

For anything new, in order:

1. **Can deterministic code be certain this is a defect?** A DSL that does not
   parse, a commit referencing a validation that does not exist, a rule that
   changed nothing. Reject it at the tool boundary — that is a fact, not a
   judgement.
2. **Is it a fact about the session a human would want, where "bad" needs
   judgement?** Confidence spread across nodes, a wide scope, an anomaly rate.
   Report it and let the reader decide.
3. **Would it change which trajectories are exported, or which candidate wins
   the beam?** Stop. That is the definition of "what counts as a valid
   reconstruction" and belongs to the research owner, alongside the branch
   penalty, the anchor boost, and whether parsimony should affect scoring. See
   [experiment policy](experiment_policy.md) and [current state](current_state.md).

If you are unsure which layer you are editing, ask whether the number you are
adding can change something a machine does. If it can, it is a gate.
