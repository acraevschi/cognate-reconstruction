"""Verification suite for incremental borrowings, semantic shifts, blind cognacy, morpheme patterns & attested-only orthography emendation.

Covers all 5 §10.2 M5 verification gates plus:
- ``check_loan_stratum`` forward-engine stratum bracketing & ``MarginalSegmentProfile`` signals,
- pure-Python 28-feature BIPA + LexStat-PMI cold-start cognacy bootstrap (tau_seed=0.62),
- ``inspect_cognate_candidates`` & ``edit_cognate_clusters`` (merge/split/eject),
- all 5 ``pattern_kind``s (prefix, suffix, infix, circumfix, reduplication) & ``remove_morpheme_pattern``,
- ``CheckpointStore`` v4.0 roundtrip & localized ``units-v3`` ID preservation across M5 mutations.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from cognate_reconstruction.agent.error_codes import ToolInputError
from cognate_reconstruction.agent.schemas import LLMToolCall
from cognate_reconstruction.agent.tools import default_workspace_tool_registry
from cognate_reconstruction.alignment.correspondence_sets import build_correspondence_sets
from cognate_reconstruction.cognacy.bootstrap import (
    DEFAULT_TAU_SEED,
    CognacyFormRecord,
    LexStatPmiScorer,
)
from cognate_reconstruction.forward.synthesizer import resolve_leaf_active_forms
from cognate_reconstruction.forward.verifier import (
    verify_branch_derivation,
    verify_family_derivation,
)
from cognate_reconstruction.schemas.lexical_repairs import EmendFormOrthographyArgs
from cognate_reconstruction.schemas.wordlist_input import (
    InputForm,
    TaxonSpec,
    WordlistInput,
)
from cognate_reconstruction.schemas.workspace import (
    NodeProtoLexiconState,
    OrderedSoundRule,
)
from cognate_reconstruction.traversal.checkpoint import (
    CheckpointStore,
    FamilyCheckpoint,
    WorkspaceSessionCheckpoint,
)
from cognate_reconstruction.workspace.cognacy import (
    edit_cognate_clusters,
    inspect_cognate_candidates,
)
from cognate_reconstruction.workspace.contact import (
    check_loan_stratum,
    link_semantic_shift,
    mark_borrowing,
)
from cognate_reconstruction.workspace.lexical_repairs import (
    apply_morpheme_pattern,
    build_morpheme_pattern_form_analysis,
    emend_form_orthography,
    match_morpheme_pattern,
    remove_morpheme_pattern,
    revert_orthography_emendation,
)
from cognate_reconstruction.workspace.state import FamilyWorkspace
from cognate_reconstruction.workspace.topology import (
    dissolve_clade,
    move_subclade,
    propose_clade,
    reroot_tree,
    revert_workspace,
    test_clade_consistency as run_clade_consistency,
)


# ---------------------------------------------------------------------------
# Shared canonical 4-language (A, B, C, D) builder modeled on §11.1
# ---------------------------------------------------------------------------

def _build_canonical_abcd_workspace(
    *,
    include_promoted_taxon: bool = False,
    non_colon_loan_id: bool = False,
    include_verb_suffix_ta: bool = False,
    include_digraph_typo: bool = False,
    include_exotic_substrate: bool = False,
) -> tuple[FamilyWorkspace, dict[str, tuple[str, ...]], dict[str, tuple[str, ...]]]:
    """Construct a clean 4-language (A, B, C, D) blind WordlistInput following §11.1.

    True rules:
    - Root -> Proto_West(A, B): W1 (p > f / _), W2 (t > θ / _), W3 (q > k / _)
    - Proto_West -> A: A1 (θ > ð / V _ V) >> A2 (V > Ø / _ #) >> A3 (k > ʃ / _ i)
    - Proto_West -> B: B1 (θ > t / _ #)
    - Root -> Proto_East(C, D): E1 (t > s / _), E2 (q > χ / _)
    - Proto_East -> C: C1 (k > ʃ / _ i)
    - Proto_East -> D: D1 (u > o / _ C)
    """
    taxa = [
        TaxonSpec(taxon_id="A", origin="attested"),
        TaxonSpec(taxon_id="B", origin="attested"),
        TaxonSpec(taxon_id="C", origin="attested"),
        TaxonSpec(taxon_id="D", origin="attested"),
    ]
    if include_promoted_taxon:
        taxa.append(
            TaxonSpec(
                taxon_id="Proto_South",
                origin="llm_reconstructed",
                subsession_id="s1",
                member_leaf_ids=("S1", "S2"),
                promoted_inventory=("p", "t", "k", "q", "a", "i", "u", "o", "l", "m", "n", "s"),
            )
        )

    # Regular 16-concept core + loan C017 ("iron") + semantic shift C018/C019 + verb/typo concepts
    # Tuple: (cid, root_proto, pw_proto, A, B, C, D, pos)
    rows: list[
        tuple[
            str,
            tuple[str, ...],
            tuple[str, ...],
            tuple[str, ...],
            tuple[str, ...],
            tuple[str, ...],
            tuple[str, ...],
            str | None,
        ]
    ] = [
        ("C001", ("p", "a", "t", "a"), ("f", "a", "θ", "a"), ("f", "a", "ð"), ("f", "a", "θ", "a"), ("p", "a", "s", "a"), ("p", "a", "s", "a"), "noun"),
        ("C002", ("m", "o", "t", "u"), ("m", "o", "θ", "u"), ("m", "o", "ð"), ("m", "o", "θ", "u"), ("m", "o", "s", "u"), ("m", "o", "s", "u"), "noun"),
        ("C003", ("p", "u", "t", "a"), ("f", "u", "θ", "a"), ("f", "u", "ð"), ("f", "u", "θ", "a"), ("p", "u", "s", "a"), ("p", "o", "s", "a"), "noun"),
        ("C004", ("p", "a", "n", "i"), ("f", "a", "n", "i"), ("f", "a", "n"), ("f", "a", "n", "i"), ("p", "a", "n", "i"), ("p", "a", "n", "i"), "verb"),
        ("C005", ("s", "i", "l", "a"), ("s", "i", "l", "a"), ("s", "i", "l"), ("s", "i", "l", "a"), ("s", "i", "l", "a"), ("s", "i", "l", "a"), "verb"),
        ("C006", ("k", "o", "r", "u"), ("k", "o", "r", "u"), ("k", "o", "r"), ("k", "o", "r", "u"), ("k", "o", "r", "u"), ("k", "o", "r", "u"), "verb"),
        ("C007", ("m", "a", "l", "a"), ("m", "a", "l", "a"), ("m", "a", "l"), ("m", "a", "l", "a"), ("m", "a", "l", "a"), ("m", "a", "l", "a"), "verb"),
        ("C008", ("n", "a", "m", "u"), ("n", "a", "m", "u"), ("n", "a", "m"), ("n", "a", "m", "u"), ("n", "a", "m", "u"), ("n", "a", "m", "u"), "verb"),
        ("C009", ("p", "o", "m", "a"), ("f", "o", "m", "a"), ("f", "o", "m"), ("f", "o", "m", "a"), ("p", "o", "m", "a"), ("p", "o", "m", "a"), "noun"),
        ("C010", ("t", "a", "l", "u"), ("θ", "a", "l", "u"), ("θ", "a", "l"), ("θ", "a", "l", "u"), ("s", "a", "l", "u"), ("s", "a", "l", "u"), "noun"),
        ("C011", ("q", "a", "n", "a"), ("k", "a", "n", "a"), ("k", "a", "n"), ("k", "a", "n", "a"), ("χ", "a", "n", "a"), ("χ", "a", "n", "a"), "noun"),
        ("C012", ("q", "u", "m", "a"), ("k", "u", "m", "a"), ("k", "u", "m"), ("k", "u", "m", "a"), ("χ", "u", "m", "a"), ("χ", "o", "m", "a"), "noun"),
        ("C013", ("k", "i", "l", "u"), ("k", "i", "l", "u"), ("ʃ", "i", "l"), ("k", "i", "l", "u"), ("ʃ", "i", "l", "u"), ("k", "i", "l", "u"), "noun"),
        ("C014", ("p", "i", "k", "a"), ("f", "i", "k", "a"), ("f", "i", "k"), ("f", "i", "k", "a"), ("p", "i", "k", "a"), ("p", "i", "k", "a"), "noun"),
        ("C015", ("t", "o", "n", "a"), ("θ", "o", "n", "a"), ("θ", "o", "n"), ("θ", "o", "n", "a"), ("s", "o", "n", "a"), ("s", "o", "n", "a"), "noun"),
        # C016 ("iron"): A borrowed ("p","i","s","a") from C AFTER A2 apocope! (true PW *fiθa -> inherited *fið)
        ("C016", ("p", "i", "t", "a"), ("f", "i", "θ", "a"), ("p", "i", "s", "a"), ("f", "i", "θ", "a"), ("p", "i", "s", "a"), ("p", "i", "s", "a"), "noun"),
        # C017 ("fire"): Root *qalu; A replaced with unrelated "b u r t", B=kalu, C=χalu, D=χalu
        ("C017", ("q", "a", "l", "u"), ("k", "a", "l", "u"), ("b", "u", "r", "t"), ("k", "a", "l", "u"), ("χ", "a", "l", "u"), ("χ", "a", "l", "u"), "noun"),
        # C018 ("warm"): A shifted *qalu -> "k a l" here! B/C/D have inherited *tuma
        ("C018", ("t", "u", "m", "a"), ("θ", "u", "m", "a"), ("k", "a", "l"), ("θ", "u", "m", "a"), ("s", "u", "m", "a"), ("s", "o", "m", "a"), "noun"),
        # C019 ("mid-stratum loan"): A borrowed ("p","a","s") from C AFTER W1 (*p>f) but BEFORE A2 (apocope)!
        ("C019", ("p", "a", "t", "u"), ("f", "a", "θ", "u"), ("p", "a", "s"), ("f", "a", "θ", "u"), ("p", "a", "s", "u"), ("p", "a", "s", "u"), "noun"),
        # C020 ("digraph typo concept"): B has isolated digraph typo ("f","a","t","h","a") when enabled
        ("C020", ("p", "a", "t", "o"), ("f", "a", "θ", "o"), ("f", "a", "ð"), ("f", "a", "t", "h", "a") if include_digraph_typo else ("f", "a", "θ", "o"), ("p", "a", "s", "o"), ("p", "a", "s", "o"), "noun"),
    ]

    if include_exotic_substrate:
        # C021: A has an exotic lateral fricative ɬ substrate loan not attested anywhere else!
        rows.append(
            ("C021", ("m", "a", "t", "a"), ("m", "a", "θ", "a"), ("ɬ", "e", "k", "u"), ("m", "a", "θ", "a"), ("m", "a", "s", "a"), ("m", "a", "s", "a"), "noun")
        )

    forms: list[InputForm] = []
    root_protos: dict[str, tuple[str, ...]] = {}
    pw_protos: dict[str, tuple[str, ...]] = {}
    concept_ids = tuple(r[0] for r in rows)

    for cid, r_p, pw_p, a_s, b_s, c_s, d_s, pos in rows:
        root_protos[cid] = r_p
        pw_protos[cid] = pw_p
        # Optionally append recurring verbal suffix -ta to verbs in A (plus a short monosyllabic verb & root-internal -ta)
        a_eff = a_s + ("t", "a") if (include_verb_suffix_ta and pos == "verb") else a_s
        a_fid = "loan_form_iron" if (non_colon_loan_id and cid == "C016") else f"A:{cid}:1"
        forms.append(InputForm(form_id=a_fid, taxon_id="A", concept_id=cid, segments=a_eff, pos=pos))
        forms.append(InputForm(form_id=f"B:{cid}:1", taxon_id="B", concept_id=cid, segments=b_s, pos=pos))
        forms.append(InputForm(form_id=f"C:{cid}:1", taxon_id="C", concept_id=cid, segments=c_s, pos=pos))
        forms.append(InputForm(form_id=f"D:{cid}:1", taxon_id="D", concept_id=cid, segments=d_s, pos=pos))
        if include_promoted_taxon:
            forms.append(
                InputForm(
                    form_id=f"Proto_South:{cid}:k1",
                    taxon_id="Proto_South",
                    concept_id=cid,
                    segments=r_p,
                    pos=pos,
                    origin="llm_reconstructed",
                    candidate_rank=1,
                    confidence=0.90,
                    witness_role="primary_proto",
                    witness_support_count=2,
                )
            )

    if include_verb_suffix_ta:
        # Add a short verb ("m", "t", "a") where stripping -ta leaves len=1 < min_stem_length=2
        concept_ids = (*concept_ids, "C022", "C023")
        forms.extend(
            [
                InputForm(form_id="A:C022:1", taxon_id="A", concept_id="C022", segments=("m", "t", "a"), pos="verb"),
                InputForm(form_id="B:C022:1", taxon_id="B", concept_id="C022", segments=("m", "t", "a"), pos="verb"),
                InputForm(form_id="C:C022:1", taxon_id="C", concept_id="C022", segments=("m", "t", "a"), pos="verb"),
                InputForm(form_id="D:C022:1", taxon_id="D", concept_id="C022", segments=("m", "t", "a"), pos="verb"),
                # Root-internal -ta verb in A (all sisters ALSO end in -ta -> excluded with rationale!)
                InputForm(form_id="A:C023:1", taxon_id="A", concept_id="C023", segments=("l", "a", "t", "a"), pos="verb"),
                InputForm(form_id="B:C023:1", taxon_id="B", concept_id="C023", segments=("l", "a", "t", "a"), pos="verb"),
                InputForm(form_id="C:C023:1", taxon_id="C", concept_id="C023", segments=("l", "a", "t", "a"), pos="verb"),
                InputForm(form_id="D:C023:1", taxon_id="D", concept_id="C023", segments=("l", "a", "t", "a"), pos="verb"),
            ]
        )

    wl = WordlistInput(
        dataset_id="abcd_contact_suite",
        taxa=tuple(taxa),
        concept_ids=concept_ids,
        forms=tuple(forms),
    )
    ws = FamilyWorkspace(wl)
    return ws, root_protos, pw_protos


def _install_west_east_clades_and_rules(
    ws: FamilyWorkspace,
    root_protos: dict[str, tuple[str, ...]],
    pw_protos: dict[str, tuple[str, ...]],
) -> None:
    """Establish Proto_West(A, B) and Proto_East(C, D) clades, ordered rules, and proto-lexicons."""
    propose_clade(
        ws,
        rationale="Shared innovations W1 (*p>f), W2 (*t>θ), and W3 (*q>k) unite A and B.",
        parent_id="Root",
        children=("A", "B"),
        proposed_node_id="Proto_West",
        defining_rules=(
            OrderedSoundRule(rule_id="W1", dsl="p > f / _", rationale="Labial spirantization."),
            OrderedSoundRule(rule_id="W2", dsl="t > θ / _", rationale="Coronal spirantization."),
            OrderedSoundRule(rule_id="W3", dsl="q > k / _", rationale="Uvular fronting merger."),
        ),
    )
    propose_clade(
        ws,
        rationale="Shared innovations E1 (*t>s) and E2 (*q>χ) unite C and D.",
        parent_id="Root",
        children=("C", "D"),
        proposed_node_id="Proto_East",
        defining_rules=(
            OrderedSoundRule(rule_id="E1", dsl="t > s / _", rationale="Coronal assibilation."),
            OrderedSoundRule(rule_id="E2", dsl="q > χ / _", rationale="Uvular spirantization."),
        ),
    )

    def _seed_rules_and_protos(snap, _alloc):
        rules = dict(snap.branch_rules)
        rules["Proto_West->A"] = (
            OrderedSoundRule(rule_id="A1", dsl="θ > ð / V _ V", rationale="Intervocalic voicing."),
            OrderedSoundRule(rule_id="A2", dsl="V > Ø / _ #", rationale="Final vowel apocope."),
            OrderedSoundRule(rule_id="A3", dsl="k > ʃ / _ i", rationale="Palatalization before i."),
        )
        rules["Proto_West->B"] = (
            OrderedSoundRule(rule_id="B1", dsl="θ > t / _ #", rationale="Final fortition."),
        )
        rules["Proto_East->C"] = (
            OrderedSoundRule(rule_id="C1", dsl="k > ʃ / _ i", rationale="Parallel palatalization."),
        )
        rules["Proto_East->D"] = (
            OrderedSoundRule(rule_id="D1", dsl="u > o / _ C", rationale="Pre-consonantal lowering."),
        )
        pe_protos = {
            cid: tuple("s" if s == "t" else ("χ" if s == "q" else s) for s in segs)
            for cid, segs in root_protos.items()
        }
        lexicons = dict(snap.node_proto_lexicons)
        lexicons["Root"] = NodeProtoLexiconState(
            node_id="Root",
            committed_at_rev=snap.rev + 1,
            proto_forms_by_concept=root_protos,
            reconstructed_concept_count=len(root_protos),
            total_target_concepts=len(ws.wordlist_input.concept_ids),
            unaccounted_column_rate=0.0,
            status="draft",
        )
        lexicons["Proto_West"] = NodeProtoLexiconState(
            node_id="Proto_West",
            committed_at_rev=snap.rev + 1,
            proto_forms_by_concept=pw_protos,
            reconstructed_concept_count=len(pw_protos),
            total_target_concepts=len(ws.wordlist_input.concept_ids),
            unaccounted_column_rate=0.0,
            status="draft",
        )
        lexicons["Proto_East"] = NodeProtoLexiconState(
            node_id="Proto_East",
            committed_at_rev=snap.rev + 1,
            proto_forms_by_concept=pe_protos,
            reconstructed_concept_count=len(pe_protos),
            total_target_concepts=len(ws.wordlist_input.concept_ids),
            unaccounted_column_rate=0.0,
            status="draft",
        )
        return {"branch_rules": rules, "node_proto_lexicons": lexicons}

    ws.commit_mutation(
        "seed_branch_rules_and_protos",
        "Install Proto_West/Proto_East branch rules and draft proto-lexicons for verification.",
        _seed_rules_and_protos,
    )


# =============================================================================
# GATE 1: mark_borrowing with donor="?" immediately excludes from correspondences
# =============================================================================


def test_mark_borrowing_unknown_donor_immediately_excludes_from_correspondences() -> None:
    """Gate 1: donor='?' immediately excludes form from P*/U*, clade conflicts, verification & pins unaffected units-v3 IDs."""
    ws, root_protos, pw_protos = _build_canonical_abcd_workspace(non_colon_loan_id=True)
    _install_west_east_clades_and_rules(ws, root_protos, pw_protos)
    registry = default_workspace_tool_registry()

    # Warm Proto_West units-v3 alignment map and snapshot its P* IDs before quarantining
    pre_sum = registry.execute(
        LLMToolCall(
            call_id="s-pre",
            name="summarize_correspondences",
            arguments={"node_id": "Proto_West", "limit": 50},
        ),
        ws,  # type: ignore[arg-type]
    )
    assert pre_sum.ok, pre_sum.error
    pre_map = ws._node_alignment_maps["Proto_West:feature_msa"]
    pre_inv = build_correspondence_sets(pre_map, node_ids=("A", "B"))
    pre_p_ids = {s.segments: s.set_id for s in pre_inv.recurrence_patterns}

    # Verify C016 ("loan_form_iron" = p i s a) currently causes a residual on Proto_West->A
    pre_ver = verify_branch_derivation(
        ws, "Proto_West", "A", concept_ids=("C001", "C002", "C003", "C016"), failures_only=False
    )
    assert pre_ver.excluded_borrowed_count == 0
    assert any(e.concept_id == "C016" and not e.exact_match for e in pre_ver.entries)

    # First test non-exclusive status="suspect" watchlist: flags [suspect-loan] WITHOUT excluding!
    sus_res = registry.execute(
        LLMToolCall(
            call_id="mb-sus",
            name="mark_borrowing",
            arguments={
                "rationale": "Form loan_form_iron (p i s a) shows irregular p- and -a; watchlisting while testing strata.",
                "form_id": "loan_form_iron",
                "status": "suspect",
                "donor": "?",
            },
        ),
        ws,  # type: ignore[arg-type]
    )
    assert sus_res.ok, sus_res.error
    assert sus_res.result["borrowing_id"] == "b1"
    assert sus_res.result["taxon_quarantined_loan_count"] == 0
    assert sus_res.result["taxon_unresolved_donor_count"] == 0

    # [suspect-loan] MUST appear in get_alignments AND verify_branch_derivation without exclusion!
    aln_sus = registry.execute(
        LLMToolCall(
            call_id="aln-sus",
            name="get_alignments",
            arguments={"node_id": "Proto_West", "concept_ids": ["C016"]},
        ),
        ws,  # type: ignore[arg-type]
    )
    assert aln_sus.ok, aln_sus.error
    a_rows = [
        r
        for aln in aln_sus.result["alignments"]
        for r in aln["rows"]
        if r["form_id"] == "loan_form_iron"
    ]
    assert len(a_rows) == 1
    assert "[suspect-loan]" in a_rows[0]["badge"]
    assert a_rows[0]["suspect_loan"] is True

    ver_sus = verify_branch_derivation(
        ws, "Proto_West", "A", concept_ids=("C001", "C016"), failures_only=False
    )
    assert ver_sus.excluded_borrowed_count == 0
    assert ver_sus.suspect_loan_count == 1
    c016_item = next(e for e in ver_sus.entries if e.concept_id == "C016")
    assert c016_item.suspect_loan is True
    assert "[suspect-loan]" in c016_item.flags
    assert any("[suspect-loan]" in adv for adv in ver_sus.advisories)

    # Now escalate b1 -> status="borrowed" with donor="?" (UNKNOWN donor!) -> IMMEDIATE EXCLUSION!
    quar_res = registry.execute(
        LLMToolCall(
            call_id="mb-quar",
            name="mark_borrowing",
            arguments={
                "rationale": "Form loan_form_iron (p i s a) violates W1 (*p>f), W2 (*t>θ), and A2 apocope; quarantining immediately.",
                "form_id": "loan_form_iron",
                "status": "borrowed",
                "donor": "?",
                "after_rule": None,
                "before_rule": None,
            },
        ),
        ws,  # type: ignore[arg-type]
    )
    assert quar_res.ok, quar_res.error
    assert quar_res.result["borrowing_id"] == "b1"  # Preserved b1 in-place!
    assert quar_res.result["action"] == "updated_in_place"
    assert quar_res.result["taxon_id"] == "A"  # Resolved via forms_by_id despite no ':'!
    assert quar_res.result["taxon_quarantined_loan_count"] == 1
    assert quar_res.result["taxon_unresolved_donor_count"] == 1
    assert quar_res.result["total_unresolved_donors"] == 1

    # Localized units-v3 Merkle re-binding touched ONLY C016 & pinned unaffected P* IDs!
    rebind = quar_res.result["rebind_summary"]
    assert rebind["affected_concept_ids"] == ["C016"]
    post_map = ws._node_alignment_maps["Proto_West:feature_msa"]
    post_inv = build_correspondence_sets(post_map, node_ids=("A", "B"))
    post_p_ids = {s.segments: s.set_id for s in post_inv.recurrence_patterns}
    # Every surviving pattern retains its exact pre-quarantine P* ID!
    for segs, old_pid in pre_p_ids.items():
        if segs in post_p_ids:
            assert post_p_ids[segs] == old_pid

    # Excluded from inherited alignments, clade consistency, and branch/family verification!
    aln_post = registry.execute(
        LLMToolCall(
            call_id="aln-post",
            name="get_alignments",
            arguments={"node_id": "Proto_West", "concept_ids": ["C016"]},
        ),
        ws,  # type: ignore[arg-type]
    )
    assert aln_post.ok
    assert aln_post.result["alignments"] == []  # A excluded -> only B left -> no alignment!

    post_ver = verify_branch_derivation(
        ws, "Proto_West", "A", concept_ids=("C001", "C002", "C003", "C016"), failures_only=False
    )
    assert post_ver.excluded_borrowed_count == 1
    assert post_ver.exact_match_rate == 1.0  # 3/3 inherited concepts exact!
    assert all(e.concept_id != "C016" for e in post_ver.entries)

    fam_ver = verify_family_derivation(ws, concept_ids=("C001", "C002", "C003", "C016"))
    assert fam_ver.excluded_borrowed_count == 1
    assert fam_ver.end_to_end_exact_match_rate == 1.0

    # Tier A & Tier B WorkingBoard + query_workspace_ledger reflect quarantined open donor="?" loan
    board = ws.render_working_board()
    rollup_a = next(r for r in board.node_rollups if r.node_id == "A")
    assert rollup_a.quarantined_loan_count == 1
    assert rollup_a.unresolved_donor_count == 1
    assert board.total_unresolved_donors == 1
    assert any("b1 loan_form_iron [borrowed, donor=?, stratum=unspecified]" in line for line in board.focused_open_borrowings_and_shifts)
    ledger = ws.query_ledger("borrowings", unresolved_only=True)
    assert ledger["total_count"] == 1
    assert ledger["items"][0]["borrowing_id"] == "b1"

    # Also test clade consistency excludes the quarantined loan from Proto_West conflicts
    cons = run_clade_consistency(ws, node_id="Proto_West")
    assert all("C016" not in c["example_concepts"] for c in cons["cross_branch_conflicts"])

    # Reversible: status="inherited" removes b1 cleanly and re-includes loan_form_iron!
    rev_res = mark_borrowing(
        ws,
        rationale="Testing clean reversibility of borrowing quarantine back to inherited status.",
        form_id="loan_form_iron",
        status="inherited",
    )
    assert rev_res.action == "reverted_to_inherited"
    assert rev_res.borrowing_id == "b1"
    assert "loan_form_iron" not in ws.current_snapshot.borrowings
    assert rev_res.rebind_summary is not None
    assert rev_res.rebind_summary.affected_concept_ids == ("C016",)
    re_ver = verify_branch_derivation(
        ws, "Proto_West", "A", concept_ids=("C001", "C016"), failures_only=False
    )
    assert re_ver.excluded_borrowed_count == 0
    assert any(e.concept_id == "C016" for e in re_ver.entries)


# =============================================================================
# GATE 2: mark_borrowing in-place stratum update + check_loan_stratum
# =============================================================================


def test_mark_borrowing_in_place_stratum_update() -> None:
    """Gate 2: check_loan_stratum identifies donor + (after_rule, before_rule) & mark_borrowing updates b1 in-place."""
    ws, root_protos, pw_protos = _build_canonical_abcd_workspace(include_exotic_substrate=True)
    _install_west_east_clades_and_rules(ws, root_protos, pw_protos)

    # Step 1: Quarantine A:C016:1 immediately with donor="?" -> mints b1
    r1 = mark_borrowing(
        ws,
        rationale="A:C016:1 (p i s a) violates W1/W2/A2; quarantining with unknown donor first.",
        form_id="A:C016:1",
        status="borrowed",
        donor="?",
    )
    assert r1.borrowing_id == "b1"
    assert r1.action == "created"
    created_rev = r1.annotation.created_at_rev if r1.annotation else -1
    assert created_rev == r1.rev
    assert r1.taxon_unresolved_donor_count == 1

    # Step 2: Run read-only check_loan_stratum on quarantined A:C016:1 (works even after quarantine!)
    diag_late = check_loan_stratum(ws, form_id="A:C016:1")
    assert diag_late.suggested_donor in ("C", "D")
    assert diag_late.suggested_after_rule == "A2"
    assert diag_late.suggested_before_rule is None
    top_c = next(c for c in diag_late.candidates if c.donor_id == "C")
    assert top_c.exact_match is True
    assert top_c.feature_ned == 0.0
    assert "E1" in top_c.donor_rules_baked_in
    assert "W1" in top_c.recipient_rules_skipped
    assert "A2" in top_c.recipient_rules_skipped
    assert top_c.suggested_after_rule == "A2"
    assert top_c.suggested_before_rule is None

    # Also test mid-chronology stratum bracket on A:C019:1 ("p a s": skipped W1, UNDERWENT A2 apocope!)
    diag_mid = check_loan_stratum(ws, form_id="A:C019:1", candidate_donor_ids=("C",))
    assert diag_mid.suggested_donor == "C"
    assert diag_mid.suggested_after_rule == "W1"
    assert diag_mid.suggested_before_rule == "A2"
    assert "A2" in diag_mid.candidates[0].recipient_rules_undergone
    assert "W1" in diag_mid.candidates[0].recipient_rules_skipped

    # Also test exotic substrate MarginalSegmentProfile detection on A:C021:1 ("ɬ e k u")
    diag_sub = check_loan_stratum(ws, form_id="A:C021:1")
    assert any(mp.segment == "ɬ" for mp in diag_sub.exotic_segment_signals)

    # Step 3: Refine b1 IN-PLACE with donor="C", after_rule="A2", stratum_label="late_C_to_A"
    r2 = mark_borrowing(
        ws,
        rationale="check_loan_stratum matched C:C016:1 (p i s a) with E1 baked in and W1/A2 skipped.",
        form_id="A:C016:1",
        status="borrowed",
        donor="C",
        after_rule="A2",
        before_rule=None,
        stratum_label="late_C_to_A",
    )
    assert r2.action == "updated_in_place"
    assert r2.borrowing_id == "b1"  # Exact same compact ID preserved!
    assert r2.annotation is not None
    assert r2.annotation.created_at_rev == created_rev
    assert r2.annotation.updated_at_rev == r2.rev
    assert r2.annotation.donor == "C"
    assert r2.annotation.after_rule == "A2"
    assert r2.annotation.before_rule is None
    assert r2.annotation.stratum_label == "late_C_to_A"
    assert r2.taxon_quarantined_loan_count == 1
    assert r2.taxon_unresolved_donor_count == 0
    assert r2.total_unresolved_donors == 0
    assert len(ws.current_snapshot.borrowings) == 1

    # Validation guards: self-donor, ancestor-donor, unknown rule, inverted rule bracket
    with pytest.raises(ToolInputError) as exc_self:
        mark_borrowing(ws, rationale="Invalid self borrowing test case.", form_id="A:C016:1", donor="A")
    assert exc_self.value.code == "invalid-borrowing-argument"

    with pytest.raises(ToolInputError) as exc_anc:
        mark_borrowing(ws, rationale="Invalid ancestor donor test case.", form_id="A:C016:1", donor="Proto_West")
    assert exc_anc.value.code == "invalid-borrowing-argument"

    with pytest.raises(ToolInputError) as exc_unk_rule:
        mark_borrowing(
            ws,
            rationale="Invalid unknown rule reference test case.",
            form_id="A:C016:1",
            donor="C",
            after_rule="NO_SUCH_RULE",
        )
    assert exc_unk_rule.value.code == "invalid-borrowing-argument"

    with pytest.raises(ToolInputError) as exc_ord:
        mark_borrowing(
            ws,
            rationale="Invalid inverted stratum bracket after=A2 before=W1.",
            form_id="A:C016:1",
            donor="C",
            after_rule="A2",
            before_rule="W1",
        )
    assert exc_ord.value.code == "invalid-borrowing-argument"


# =============================================================================
# GATE 3: link_semantic_shift tracks root_concept_candidates & unifies cross-concept cg*
# =============================================================================


def test_link_semantic_shift_tracks_root_concept_candidates() -> None:
    """Gate 3: inspect_cognate_candidates surfaces cross-concept shift & link_semantic_shift unifies cg* + tracks root candidates."""
    ws, root_protos, pw_protos = _build_canonical_abcd_workspace()
    _install_west_east_clades_and_rules(ws, root_protos, pw_protos)
    registry = default_workspace_tool_registry()

    # Verify cold-start separated A:C017:1 ("burt") from B/C/D:C017:1 ("kalu"/"χalu")
    # and separated A:C018:1 ("kal") from B/C/D:C018:1 ("θuma"/"suma"/"soma")!
    c017_clusters = [
        cg for cg in ws.current_snapshot.cognate_clusters.values() if cg.concept_id == "C017"
    ]
    fire_cg = next(cg for cg in c017_clusters if "B:C017:1" in cg.form_ids)
    assert set(fire_cg.form_ids) == {"B:C017:1", "C:C017:1", "D:C017:1"}
    assert "A:C017:1" not in fire_cg.form_ids

    # Read-only inspect_cognate_candidates MUST surface A:C018:1 ("kal") matching Root *qalu ("C017") at NED=0.0!
    scan = inspect_cognate_candidates(ws, include_cross_concept_shifts=True)
    hit = next(
        (
            sc
            for sc in scan.cross_concept_shift_candidates
            if sc.source_concept_id == "C017" and sc.candidate_form_id == "A:C018:1"
        ),
        None,
    )
    assert hit is not None
    assert hit.target_concept_id == "C018"
    assert hit.projected_segments == ("k", "a", "l")
    assert hit.feature_ned == 0.0

    # Warm Root units-v3 map before linking so we verify localized re-binding on ONLY (C017, C018)
    pre_dos = registry.execute(
        LLMToolCall(call_id="d-pre", name="survey_node_dossier", arguments={"node_id": "Root"}),
        ws,  # type: ignore[arg-type]
    )
    assert pre_dos.ok, pre_dos.error

    # Link semantic shift C017 ("fire") <-> C018 ("warm") with preferred_root_concept_id="C017"
    link_res = registry.execute(
        LLMToolCall(
            call_id="ls-1",
            name="link_semantic_shift",
            arguments={
                "rationale": "A:C018:1 kal ('warm') reflects W3 (*q>k) + A2 (apocope) from Root *qalu ('fire', B kalu, C/D χalu).",
                "source_concept_id": "C017",
                "target_concept_id": "C018",
                "linked_form_ids": ["A:C018:1", "B:C017:1", "C:C017:1", "D:C017:1"],
                "target_cognate_cluster_id": fire_cg.cluster_id,
                "proposed_root_proto_form": ["q", "a", "l", "u"],
                "root_concept_candidates": ["C017", "C018"],
                "preferred_root_concept_id": "C017",
                "shift_direction_rationale": "Three branches across both primary clades retain 'fire'; only A shifted to 'warm'.",
            },
        ),
        ws,  # type: ignore[arg-type]
    )
    assert link_res.ok, link_res.error
    assert link_res.result["shift_id"] == "s1"
    assert link_res.result["cognate_cluster_id"] == fire_cg.cluster_id
    assert link_res.result["root_concept_candidates"] == ["C017", "C018"]
    assert link_res.result["preferred_root_concept_id"] == "C017"

    # Merged cluster unites A:C018:1 + B/C/D:C017:1 while unshifted A:C017:1 ("burt") remains separate!
    merged_cg = ws.current_snapshot.cognate_clusters[fire_cg.cluster_id]
    assert merged_cg.origin == "semantic_shift"
    assert set(merged_cg.form_ids) == {"A:C018:1", "B:C017:1", "C:C017:1", "D:C017:1"}
    unshifted_a_cgs = [
        cg for cg in ws.current_snapshot.cognate_clusters.values() if "A:C017:1" in cg.form_ids
    ]
    assert len(unshifted_a_cgs) == 1 and unshifted_a_cgs[0].cluster_id != fire_cg.cluster_id

    # Localized units-v3 rebind touched ONLY C017 / C018!
    rebind = link_res.result["rebind_summary"]
    assert set(rebind["affected_concept_ids"]) <= {"C017", "C018"}

    # Proto_West alignments now align A:C018:1 (k a l) directly with B:C017:1 (k a l u) under C017!
    pw_aln = registry.execute(
        LLMToolCall(
            call_id="aln-pw-c17",
            name="get_alignments",
            arguments={"node_id": "Proto_West", "concept_ids": ["C017"]},
        ),
        ws,  # type: ignore[arg-type]
    )
    assert pw_aln.ok, pw_aln.error
    fids_in_pw_c17 = {
        r["form_id"] for aln in pw_aln.result["alignments"] for r in aln["rows"]
    }
    assert fids_in_pw_c17 == {"A:C018:1", "B:C017:1"}

    # verify_branch_derivation(Proto_West, A) now derives C017 (*kalu -> A2 -> kal) EXACTLY against A:C018:1!
    ver_pw_a = verify_branch_derivation(
        ws, "Proto_West", "A", concept_ids=("C001", "C017"), failures_only=False
    )
    c17_entry = next(e for e in ver_pw_a.entries if e.concept_id == "C017")
    assert c17_entry.child_form_id == "A:C018:1"
    assert c17_entry.exact_match is True

    # WorkingBoard Tier A & Tier B surface s1 and semantic_shift_count!
    board = ws.render_working_board()
    rollup_a = next(r for r in board.node_rollups if r.node_id == "A")
    assert rollup_a.semantic_shift_count == 1
    assert any("s1 C017<->C018 (forms=4, root=C017)" in line for line in board.focused_open_borrowings_and_shifts)

    # Also test underdetermined root meaning (preferred_root_concept_id=None) -> unresolved_only=True surfaces it!
    ambig_res = link_semantic_shift(
        ws,
        rationale="Cross-concept linkage with genuinely underdetermined proto-meaning between C014 and C015.",
        source_concept_id="C014",
        target_concept_id="C015",
        linked_form_ids=("A:C014:1", "B:C015:1"),
        root_concept_candidates=("C014", "C015"),
        preferred_root_concept_id=None,
    )
    assert ambig_res.shift_id == "s2"
    assert ambig_res.preferred_root_concept_id is None
    unresolved_shifts = ws.query_ledger("semantic_shifts", unresolved_only=True)
    assert unresolved_shifts["total_count"] == 1
    assert unresolved_shifts["items"][0]["shift_id"] == "s2"

    # Validation guard: preferred_root_concept_id not in root_concept_candidates rejected
    with pytest.raises(ToolInputError) as exc_pref:
        link_semantic_shift(
            ws,
            rationale="Invalid preferred root outside candidates.",
            source_concept_id="C001",
            target_concept_id="C002",
            linked_form_ids=("A:C001:1", "B:C002:1"),
            root_concept_candidates=("C001",),
            preferred_root_concept_id="C002",
        )
    assert exc_pref.value.code == "invalid-semantic-shift"


# =============================================================================
# GATE 4: apply_morpheme_pattern enforces lexicon-wide consistency (+ all 5 kinds + remove)
# =============================================================================


def test_apply_morpheme_pattern_enforces_lexicon_wide_consistency() -> None:
    """Gate 4: dry_run preview, >= 3 lexicon-wide consistency gate, exclude rationales, all 5 pattern_kinds & remove."""
    ws, root_protos, pw_protos = _build_canonical_abcd_workspace(include_verb_suffix_ta=True)
    _install_west_east_clades_and_rules(ws, root_protos, pw_protos)
    registry = default_workspace_tool_registry()

    # 1. Dry-run preview (default dry_run=True, Class C): rev stays UNCHANGED!
    rev_before = ws.rev
    prev_res = registry.execute(
        LLMToolCall(
            call_id="mp-dry",
            name="apply_morpheme_pattern",
            arguments={
                "rationale": "Verbal stems in A carry an invariant final -ta suffix absent in B, C, D.",
                "language_id": "A",
                "pattern_kind": "suffix",
                "affix_segments": ["t", "a"],
                "pos_filter": "verb",
                "min_stem_length": 2,
                "exclude_form_ids": ["A:C023:1"],
                "exclude_rationales": {
                    "A:C023:1": "Sisters B/C/D all retain root-internal -ta in lata."
                },
            },
        ),
        ws,  # type: ignore[arg-type]
    )
    assert prev_res.ok, prev_res.error
    assert ws.rev == rev_before  # dry_run=True MUST NOT mutate rev!
    assert prev_res.result["dry_run"] is True
    assert prev_res.result["status"] == "preview"
    assert prev_res.result["matched_count"] == 5  # C004..C008 verbs
    assert prev_res.result["excluded_count"] == 1  # A:C023:1 excluded with rationale
    assert prev_res.result["skipped_short_stem_count"] == 1  # A:C022:1 ('m','t','a') -> stem len 1 < 2
    assert prev_res.result["skipped_short_stem_form_ids"] == ["A:C022:1"]
    assert prev_res.result["sister_corroborated_count"] == 5
    assert prev_res.result["consistency_gate_passed"] is True
    assert len(prev_res.result["pattern_preview_hash"]) == 16

    # 2. Consistency gate REJECTS single-word / rare (< 3) cherry-picking when irregular_exception=False!
    cherry_res = registry.execute(
        LLMToolCall(
            call_id="mp-cherry",
            name="apply_morpheme_pattern",
            arguments={
                "rationale": "Trying to cherry-pick a rare ending on fewer than 3 forms in A.",
                "language_id": "A",
                "pattern_kind": "suffix",
                "affix_segments": ["r", "t"],  # Matches only A:C017:1 ("burt") -> count = 1 < 3!
                "dry_run": False,
            },
        ),
        ws,  # type: ignore[arg-type]
    )
    assert not cherry_res.ok
    assert cherry_res.error is not None
    assert cherry_res.error.code == "morpheme-pattern-insufficient-support"
    assert ws.rev == rev_before

    # 3. Validation guards: missing exclude_rationale & exception_form_ids without irregular_exception=True
    with pytest.raises(ToolInputError) as exc_exrat:
        apply_morpheme_pattern(
            ws,
            rationale="Missing exclude rationale must fail cleanly.",
            language_id="A",
            pattern_kind="suffix",
            affix_segments=("t", "a"),
            exclude_form_ids=("A:C023:1",),
            exclude_rationales={},
            dry_run=True,
        )
    assert exc_exrat.value.code == "invalid-morpheme-pattern"

    with pytest.raises(ToolInputError) as exc_exfids:
        apply_morpheme_pattern(
            ws,
            rationale="exception_form_ids forbidden when irregular_exception=False.",
            language_id="A",
            pattern_kind="suffix",
            affix_segments=("t", "a"),
            irregular_exception=False,
            exception_form_ids=("A:C004:1",),
            dry_run=True,
        )
    assert exc_exfids.value.code == "invalid-morpheme-pattern"

    # 4. Commit lexicon-wide dry_run=False -> registers mp1 + overlay m1, aligns bare stems & fixes verifier!
    pre_ver_verbs = verify_branch_derivation(
        ws, "Proto_West", "A", concept_ids=("C004", "C005", "C006", "C007", "C008"), failures_only=False
    )
    assert pre_ver_verbs.exact_match_rate == 0.0  # All 5 verbs had extra -ta tail!

    commit_res = registry.execute(
        LLMToolCall(
            call_id="mp-commit",
            name="apply_morpheme_pattern",
            arguments={
                "rationale": "All 5 inherited verbs in A carry recurring -ta suffix absent in B, C, D (5/5 sister corroborated).",
                "language_id": "A",
                "pattern_kind": "suffix",
                "affix_segments": ["t", "a"],
                "pos_filter": "verb",
                "min_stem_length": 2,
                "exclude_form_ids": ["A:C023:1"],
                "exclude_rationales": {
                    "A:C023:1": "Sisters B/C/D all retain root-internal -ta in lata."
                },
                "dry_run": False,
            },
        ),
        ws,  # type: ignore[arg-type]
    )
    assert commit_res.ok, commit_res.error
    assert commit_res.result["pattern_id"] == "mp1"
    assert commit_res.result["segmentation_overlay_id"] == "m1"
    assert commit_res.result["matched_count"] == 5
    # Segmentation overlay preserves phonetic content + boundary marker; bare stem aligns cleanly!
    assert ws.current_snapshot.segmentation_overlays["m1"]["A:C004:1"] == ("f", "a", "n", "-", "t", "a")
    # Raw InputForm.segments NEVER mutated!
    assert ws.forms_by_id["A:C004:1"].segments == ("f", "a", "n", "t", "a")
    # Active resolved stem is ("f", "a", "n") -> 100% exact match in verify_branch_derivation!
    post_ver_verbs = verify_branch_derivation(
        ws, "Proto_West", "A", concept_ids=("C004", "C005", "C006", "C007", "C008"), failures_only=False
    )
    assert post_ver_verbs.exact_match_rate == 1.0
    # Excluded A:C023:1 ('l','a','t','a') remained intact!
    leaf_a, _ = resolve_leaf_active_forms(ws, "A", concept_ids=("C004", "C022", "C023"))
    assert leaf_a["C004"][0].segments == ("f", "a", "n")
    assert leaf_a["C022"][0].segments == ("m", "t", "a")  # Skipped short stem
    assert leaf_a["C023"][0].segments == ("l", "a", "t", "a")  # Justified exclusion

    # WorkingBoard Tier A repair_count & Tier B focused_repairs_summary updated!
    board = ws.render_working_board()
    rollup_a = next(r for r in board.node_rollups if r.node_id == "A")
    assert rollup_a.repair_count == 1
    assert any("mp1 A suffix -ta (n=5)" in line for line in board.focused_repairs_summary)

    # 5. irregular_exception=True allows a documented single fossil with explicit exception_form_ids
    exc_res = apply_morpheme_pattern(
        ws,
        rationale="Documented fossilized -rt ending strictly on A:C017:1.",
        language_id="A",
        pattern_kind="suffix",
        affix_segments=("r", "t"),
        irregular_exception=True,
        exception_form_ids=("A:C017:1",),
        dry_run=False,
    )
    assert exc_res.pattern_id == "mp2"
    assert exc_res.affected_form_ids == ("A:C017:1",)

    # 6. remove_morpheme_pattern retracts mp1 cleanly while preserving clades & mp2!
    rem_res = remove_morpheme_pattern(
        ws,
        rationale="Retracting mp1 to verify clean segmentation overlay rebuild and clade preservation.",
        pattern_id="mp1",
    )
    assert rem_res.removed_pattern_id == "mp1"
    assert [mp.pattern_id for mp in ws.current_snapshot.morpheme_patterns] == ["mp2"]
    assert "Proto_West" in ws.current_snapshot.nodes
    leaf_a_after, _ = resolve_leaf_active_forms(ws, "A", concept_ids=("C004",))
    assert leaf_a_after["C004"][0].segments == ("f", "a", "n", "t", "a")

    # 7. Verify ALL 5 pattern_kinds uniformly (prefix, suffix, infix, circumfix, reduplication)!
    m_pref = match_morpheme_pattern(("m", "a", "k", "a", "n"), pattern_kind="prefix", affix_segments=("m", "a"))
    assert m_pref.matched and m_pref.stem_segments == ("k", "a", "n") and m_pref.segmented_segments == ("m", "a", "-", "k", "a", "n")
    m_inf = match_morpheme_pattern(("k", "u", "m", "a", "n"), pattern_kind="infix", affix_segments=("u", "m"))
    assert m_inf.matched and m_inf.stem_segments == ("k", "a", "n") and m_inf.segmented_segments == ("k", "-", "u", "m", "-", "a", "n")
    m_circ = match_morpheme_pattern(
        ("k", "a", "b", "a", "t", "u", "a", "n"),
        pattern_kind="circumfix",
        affix_segments=("k", "a", "...", "a", "n"),
    )
    assert m_circ.matched and m_circ.stem_segments == ("b", "a", "t", "u") and m_circ.segmented_segments == ("k", "a", "-", "b", "a", "t", "u", "-", "a", "n")
    m_red_cv = match_morpheme_pattern(("b", "a", "b", "a", "t", "u"), pattern_kind="reduplication", affix_segments=("CV",))
    assert m_red_cv.matched and m_red_cv.stem_segments == ("b", "a", "t", "u") and m_red_cv.segmented_segments == ("b", "a", "-", "b", "a", "t", "u")
    m_red_full = match_morpheme_pattern(("k", "a", "l", "k", "a", "l"), pattern_kind="reduplication", affix_segments=("FULL",))
    assert m_red_full.matched and m_red_full.stem_segments == ("k", "a", "l") and m_red_full.segmented_segments == ("k", "a", "l", "-", "k", "a", "l")

    # Verify FormAnalysis validity across discontinuous infix/circumfix & reduplication
    for kind, m_obj in (
        ("prefix", m_pref),
        ("infix", m_inf),
        ("circumfix", m_circ),
        ("reduplication", m_red_cv),
    ):
        fa = build_morpheme_pattern_form_analysis(
            m_obj, pattern_id="mp9", pattern_kind=kind, cognate_set_id="cg1"  # type: ignore[arg-type]
        )
        assert fa is not None
        fa.validate_segments(len(m_obj.segmented_segments))
        if kind == "infix":
            assert any(p.discontinuous_group_id is not None and p.piece_role == "root" for p in fa.pieces)
        if kind == "circumfix":
            assert any(p.discontinuous_group_id is not None and p.piece_role == "prefix" for p in fa.pieces)
            assert any(p.discontinuous_group_id is not None and p.piece_role == "suffix" for p in fa.pieces)
        if kind == "reduplication":
            assert any(p.piece_role == "reduplicant" and p.occurrence_index == 2 for p in fa.pieces)

    # End-to-end workspace commit with infix (-um-) + circumfix (ka...an) + reduplication (CV)
    morph_forms: list[InputForm] = []
    cids = tuple(f"M{i:03d}" for i in range(1, 11))
    base_stems = [
        ("k", "a", "n"), ("p", "a", "t"), ("t", "a", "l"),
        ("b", "a", "t", "u"), ("m", "a", "n", "u"), ("s", "a", "k", "i"),
        ("p", "o", "l", "a"), ("t", "i", "k", "a"), ("k", "a", "r", "u"), ("l", "a", "m", "a"),
    ]
    for idx, (cid, st) in enumerate(zip(cids, base_stems, strict=True)):
        if idx < 3:
            # Infix -um- after initial C in L1
            l1_segs = (st[0], "u", "m", *st[1:])
        elif idx < 6:
            # Circumfix ka-...-an in L1
            l1_segs = ("k", "a", *st, "a", "n")
        else:
            # CV reduplication in L1
            l1_segs = (st[0], st[1], *st)
        morph_forms.append(InputForm(form_id=f"L1:{cid}:1", taxon_id="L1", concept_id=cid, segments=l1_segs))
        morph_forms.append(InputForm(form_id=f"L2:{cid}:1", taxon_id="L2", concept_id=cid, segments=st))
    ws_m = FamilyWorkspace(
        WordlistInput(
            dataset_id="five_kind_morph_test",
            taxa=(TaxonSpec(taxon_id="L1"), TaxonSpec(taxon_id="L2")),
            concept_ids=cids,
            forms=tuple(morph_forms),
        )
    )
    r_inf = apply_morpheme_pattern(
        ws_m,
        rationale="L1 shows productive post-onset -um- infix across 3 roots vs bare stems in L2.",
        language_id="L1",
        pattern_kind="infix",
        affix_segments=("u", "m"),
        dry_run=False,
    )
    r_circ = apply_morpheme_pattern(
        ws_m,
        rationale="L1 shows productive ka-...-an circumfix across 3 roots vs bare stems in L2.",
        language_id="L1",
        pattern_kind="circumfix",
        affix_segments=("k", "a", "...", "a", "n"),
        dry_run=False,
    )
    r_red = apply_morpheme_pattern(
        ws_m,
        rationale="L1 shows productive CV reduplication across 4 roots vs simplex stems in L2.",
        language_id="L1",
        pattern_kind="reduplication",
        affix_segments=("CV",),
        dry_run=False,
    )
    assert r_inf.matched_count == 3 and r_circ.matched_count == 3 and r_red.matched_count == 4
    l1_resolved, _ = resolve_leaf_active_forms(ws_m, "L1")
    for cid, expected_stem in zip(cids, base_stems, strict=True):
        assert l1_resolved[cid][0].segments == expected_stem


# =============================================================================
# GATE 5: emend_form_orthography checklist, attested-only guard & revert
# =============================================================================


def test_emend_form_orthography_checklist_attested_only_and_revert() -> None:
    """Gate 5: always registered, hard-rejects llm_reconstructed, enforces 3-part checklist & stale-read, non-destructive & reversible."""
    ws, root_protos, pw_protos = _build_canonical_abcd_workspace(
        include_promoted_taxon=True,
        include_digraph_typo=True,
    )
    registry = default_workspace_tool_registry(include_paradigms=False)
    assert "emend_form_orthography" in {d.name for d in registry.definitions()}

    # 1. STRICT origin == 'attested' guard: llm_reconstructed form MUST be hard-rejected with exact §7.3 pointer!
    promo_res = registry.execute(
        LLMToolCall(
            call_id="em-promo",
            name="emend_form_orthography",
            arguments={
                "rationale": "Attempting to orthography-emend a Stage-2 promoted proto-form hypothesis.",
                "ruling_out_untouched_retention": "All attested sisters show divergent reflexes across the family.",
                "ruling_out_unrecognized_conditioning": "No conditioning environment accounts for the mismatch here.",
                "ruling_out_borrowing_or_analogy": "Not a borrowing or morphological leveling across daughters.",
                "form_id": "Proto_South:C001:k1",
                "error_kind": "digraph_typo",
                "original_segments": ["p", "a", "t", "a"],
                "emended_segments": ["f", "a", "t", "a"],
            },
        ),
        ws,  # type: ignore[arg-type]
    )
    assert not promo_res.ok
    assert promo_res.error is not None
    assert promo_res.error.code == "orthography-emendation-forbidden-origin"
    assert "origin='attested'" in promo_res.error.message
    assert "inspect_clade_witnesses" in promo_res.error.message
    assert "revise_promoted_proto_form" in promo_res.error.message

    # 2. 3-part MinLen20Str checklist & MinLen16Str rationale schema enforcement
    with pytest.raises(ValidationError):
        EmendFormOrthographyArgs(
            rationale="Too short.",  # < 16
            ruling_out_untouched_retention="B has no /t h/ cluster phonotactically and W2 yields /θ/.",
            ruling_out_unrecognized_conditioning="Unique single-form spelling where all other B cognates use θ.",
            ruling_out_borrowing_or_analogy="A fað and C/D paso match inherited *pato with W1 *p>f applied.",
            form_id="B:C020:1",
            error_kind="digraph_typo",
            original_segments=("f", "a", "t", "h", "a"),
            emended_segments=("f", "a", "θ", "o"),
        )

    # 3. Stale-read & no-op guards
    with pytest.raises(ToolInputError) as exc_stale:
        emend_form_orthography(
            ws,
            rationale="Isolated 'th' digraph transcription artifact on B:C020:1.",
            ruling_out_untouched_retention="B has no /t h/ cluster phonotactically and W2 yields /θ/.",
            ruling_out_unrecognized_conditioning="Unique single-form spelling where all other B cognates use θ.",
            ruling_out_borrowing_or_analogy="A fað and C/D paso match inherited *pato with W1 *p>f applied.",
            form_id="B:C020:1",
            error_kind="digraph_typo",
            original_segments=("f", "a", "t", "a"),  # Wrong! Raw is ('f','a','t','h','a')
            emended_segments=("f", "a", "θ", "o"),
        )
    assert exc_stale.value.code == "orthography-stale-read"

    with pytest.raises(ToolInputError) as exc_noop:
        emend_form_orthography(
            ws,
            rationale="No-op orthography edit where emended equals original.",
            ruling_out_untouched_retention="B has no /t h/ cluster phonotactically and W2 yields /θ/.",
            ruling_out_unrecognized_conditioning="Unique single-form spelling where all other B cognates use θ.",
            ruling_out_borrowing_or_analogy="A fað and C/D paso match inherited *pato with W1 *p>f applied.",
            form_id="B:C020:1",
            error_kind="digraph_typo",
            original_segments=("f", "a", "t", "h", "a"),
            emended_segments=("f", "a", "t", "h", "a"),
        )
    assert exc_noop.value.code == "orthography-stale-read"

    # 4. Valid attested digraph emendation -> non-destructive overlay e1 + localized units-v3 rebind!
    # Warm Root units-v3 cache first
    pre_sum = registry.execute(
        LLMToolCall(call_id="s0", name="summarize_correspondences", arguments={"node_id": "Root"}),
        ws,  # type: ignore[arg-type]
    )
    assert pre_sum.ok
    pre_map = ws._node_alignment_maps["Root:feature_msa"]
    pre_p_ids = {
        s.segments: s.set_id
        for s in build_correspondence_sets(pre_map, node_ids=pre_map.variety_ids).recurrence_patterns
    }

    em_res = registry.execute(
        LLMToolCall(
            call_id="em-ok",
            name="emend_form_orthography",
            arguments={
                "rationale": "Isolated 'th' digraph typo for /θ/ plus final vowel transcription slip in B:C020:1.",
                "ruling_out_untouched_retention": "B has no /t h/ cluster phonotactically and W2 yields /θ/ across all cognates.",
                "ruling_out_unrecognized_conditioning": "Unique single-form spelling in C020 while every other medial *t in B is written θ.",
                "ruling_out_borrowing_or_analogy": "A fað and C/D paso confirm inherited *pato with Proto_West W1 (*p>f) already applied.",
                "form_id": "B:C020:1",
                "error_kind": "digraph_typo",
                "original_segments": ["f", "a", "t", "h", "a"],
                "emended_segments": ["f", "a", "θ", "o"],
            },
        ),
        ws,  # type: ignore[arg-type]
    )
    assert em_res.ok, em_res.error
    assert em_res.result["emendation_id"] == "e1"
    # Raw InputForm.segments is NEVER mutated!
    assert ws.forms_by_id["B:C020:1"].segments == ("f", "a", "t", "h", "a")
    # Active resolved segments reflect the non-destructive overlay!
    b_resolved, _ = resolve_leaf_active_forms(ws, "B", concept_ids=("C020",))
    assert b_resolved["C020"][0].segments == ("f", "a", "θ", "o")
    # Localized units-v3 re-binding touched ONLY C020 and pinned surviving P* IDs!
    assert em_res.result["rebind_summary"]["affected_concept_ids"] == ["C020"]
    post_map = ws._node_alignment_maps["Root:feature_msa"]
    post_p_ids = {
        s.segments: s.set_id
        for s in build_correspondence_sets(post_map, node_ids=post_map.variety_ids).recurrence_patterns
    }
    for segs, pid in pre_p_ids.items():
        if segs in post_p_ids:
            assert post_p_ids[segs] == pid

    # WorkingBoard Tier A & Tier B reflect e1
    board = ws.render_working_board()
    rollup_b = next(r for r in board.node_rollups if r.node_id == "B")
    assert rollup_b.repair_count == 1
    assert any("e1 B:C020:1 [digraph_typo]" in line for line in board.focused_repairs_summary)

    # 5. revert_orthography_emendation cleanly restores raw segments & rebinds ONLY C020!
    rev_res = registry.execute(
        LLMToolCall(
            call_id="em-rev",
            name="revert_orthography_emendation",
            arguments={
                "rationale": "Reverting e1 to verify clean non-destructive rollback of orthography overlay.",
                "emendation_id": "e1",
            },
        ),
        ws,  # type: ignore[arg-type]
    )
    assert rev_res.ok, rev_res.error
    assert rev_res.result["reverted_emendation_id"] == "e1"
    assert rev_res.result["restored_raw_segments"] == ["f", "a", "t", "h", "a"]
    assert rev_res.result["rebind_summary"]["affected_concept_ids"] == ["C020"]
    assert "B:C020:1" not in ws.current_snapshot.orthography_emendations
    b_reverted, _ = resolve_leaf_active_forms(ws, "B", concept_ids=("C020",))
    assert b_reverted["C020"][0].segments == ("f", "a", "t", "h", "a")


# =============================================================================
# ADDITIONAL M5 TESTS: Cold-start LexStat-PMI, inspect_cognate_candidates,
# edit_cognate_clusters, CheckpointStore v4.0 roundtrip & revert hygiene
# =============================================================================


def test_cold_start_lexstat_pmi_bootstrap_and_cognate_cluster_revision() -> None:
    """Verify pure-Python LexStat-PMI bootstrap (tau_seed=0.62), outlier/borderline detection & cluster edits."""
    # Build 12 concepts: 10 regular shifted cognates, 1 borderline pair (C011), 1 false-cognate merge test (C012)
    cids = tuple(f"K{i:03d}" for i in range(1, 13))
    rows = [
        ("K001", ("f", "a", "ð"), ("f", "a", "θ", "a"), ("p", "a", "s", "a")),
        ("K002", ("m", "o", "ð"), ("m", "o", "θ", "u"), ("m", "o", "s", "u")),
        ("K003", ("f", "u", "ð"), ("f", "u", "θ", "a"), ("p", "u", "s", "a")),
        ("K004", ("f", "a", "n"), ("f", "a", "n", "i"), ("p", "a", "n", "i")),
        ("K005", ("k", "a", "l"), ("k", "a", "l", "u"), ("χ", "a", "l", "u")),
        ("K006", ("k", "a", "n"), ("k", "a", "n", "a"), ("χ", "a", "n", "a")),
        ("K007", ("θ", "a", "l"), ("θ", "a", "l", "u"), ("s", "a", "l", "u")),
        ("K008", ("f", "o", "m"), ("f", "o", "m", "a"), ("p", "o", "m", "a")),
        ("K009", ("f", "i", "k"), ("f", "i", "k", "a"), ("p", "i", "k", "a")),
        ("K010", ("θ", "o", "n"), ("θ", "o", "n", "a"), ("s", "o", "n", "a")),
        # K011: Borderline pair A vs B (partial resemblance 0.25 <= P_PMI < 0.62) + unrelated C
        ("K011", ("p", "a", "t", "a"), ("p", "o", "k", "u"), ("s", "i", "n", "e")),
        # K012: Unrelated lexical replacement in A ("b u r t") vs cognate B/C ("k a l u" / "χ a l u")
        ("K012", ("b", "u", "r", "t"), ("k", "a", "l", "u"), ("χ", "a", "l", "u")),
    ]
    forms: list[InputForm] = []
    for cid, a_s, b_s, c_s in rows:
        forms.append(InputForm(form_id=f"A:{cid}:1", taxon_id="A", concept_id=cid, segments=a_s))
        forms.append(InputForm(form_id=f"B:{cid}:1", taxon_id="B", concept_id=cid, segments=b_s))
        forms.append(InputForm(form_id=f"C:{cid}:1", taxon_id="C", concept_id=cid, segments=c_s))

    wl = WordlistInput(
        dataset_id="cognacy_bootstrap_suite",
        taxa=(TaxonSpec(taxon_id="A"), TaxonSpec(taxon_id="B"), TaxonSpec(taxon_id="C")),
        concept_ids=cids,
        forms=tuple(forms),
    )
    ws = FamilyWorkspace(wl)
    assert ws.current_snapshot.cognate_clusters  # Cold-start populated automatically!
    assert all(cg.origin == "bootstrap" for cg in ws.current_snapshot.cognate_clusters.values())

    # K001..K010 regular cognates clustered together; K012 partitioned cleanly!
    k001_cgs = [cg for cg in ws.current_snapshot.cognate_clusters.values() if cg.concept_id == "K001"]
    assert len(k001_cgs) == 1 and len(k001_cgs[0].form_ids) == 3
    k012_cgs = [cg for cg in ws.current_snapshot.cognate_clusters.values() if cg.concept_id == "K012"]
    assert len(k012_cgs) == 2
    assert any(set(cg.form_ids) == {"A:K012:1"} for cg in k012_cgs)
    assert any(set(cg.form_ids) == {"B:K012:1", "C:K012:1"} for cg in k012_cgs)

    # inspect_cognate_candidates surfaces borderline K011 pair (0.25 <= P_PMI < 0.62)
    scan = inspect_cognate_candidates(ws, concept_ids=("K011",), include_cross_concept_shifts=False)
    assert scan.tau_seed == DEFAULT_TAU_SEED
    assert any(
        {bp.form_a_id, bp.form_b_id} == {"A:K011:1", "B:K011:1"}
        and 0.25 <= bp.pmi_score < 0.62
        for bp in scan.borderline_pairs
    )

    # edit_cognate_clusters: merge_forms on K011, then force-merge A:K012:1 -> detect outlier -> eject_false_cognate!
    merge_k11 = edit_cognate_clusters(
        ws,
        rationale="Merging borderline K011 pair A and B after manual correspondence verification.",
        concept_id="K011",
        action="merge_forms",
        form_ids=("A:K011:1", "B:K011:1"),
    )
    assert merge_k11.rebind_summary is not None
    assert merge_k11.rebind_summary.affected_concept_ids == ("K011",)
    assert any(
        {"A:K011:1", "B:K011:1"} <= set(cg.form_ids)
        for cg in ws.current_snapshot.cognate_clusters.values()
    )

    # Split B:K011:1 back out via split_form
    split_k11 = edit_cognate_clusters(
        ws,
        rationale="Splitting B:K011:1 into its own cluster after rejecting labial correspondence.",
        concept_id="K011",
        action="split_form",
        form_ids=("B:K011:1",),
    )
    assert split_k11.rebind_summary is not None
    assert split_k11.rebind_summary.affected_concept_ids == ("K011",)
    assert not any(
        {"A:K011:1", "B:K011:1"} <= set(cg.form_ids)
        for cg in ws.current_snapshot.cognate_clusters.values()
    )

    # Merge unrelated A:K012:1 into B/C cluster -> inspect_cognate_candidates flags it as outlier -> eject!
    bc_cg = next(
        cg for cg in ws.current_snapshot.cognate_clusters.values() if "B:K012:1" in cg.form_ids
    )
    edit_cognate_clusters(
        ws,
        rationale="Temporarily merging A:K012:1 into B/C cluster to test outlier detection.",
        concept_id="K012",
        action="merge_forms",
        form_ids=("A:K012:1",),
        target_cluster_id=bc_cg.cluster_id,
    )
    scan_out = inspect_cognate_candidates(ws, concept_ids=("K012",), include_cross_concept_shifts=False)
    assert any(o.form_id == "A:K012:1" for o in scan_out.cluster_outliers)

    eject_res = edit_cognate_clusters(
        ws,
        rationale="Ejecting false cognate A:K012:1 (b u r t) from B/C *qalu cluster.",
        concept_id="K012",
        action="eject_false_cognate",
        form_ids=("A:K012:1",),
    )
    assert eject_res.rebind_summary is not None
    assert eject_res.rebind_summary.affected_concept_ids == ("K012",)
    assert "A:K012:1" not in ws.current_snapshot.cognate_clusters[bc_cg.cluster_id].form_ids

    # Direct scorer sanity: identical=1.0, unrelated < 0.25
    scorer = LexStatPmiScorer(
        [
            CognacyFormRecord("A:1", "A", "K001", ("p", "a", "t", "a")),
            CognacyFormRecord("B:1", "B", "K001", ("s", "i", "n", "o")),
        ]
    )
    assert scorer.score_forms("A:1", "A:1") == 1.0
    assert scorer.score_forms("A:1", "B:1") < 0.25


def test_checkpoint_v4_roundtrip_and_units_v3_id_preservation_across_m5_mutations(
    tmp_path: Path,
) -> None:
    """Verify CheckpointStore v4.0 roundtrip & revert_workspace preserve borrowings, shifts, mp*, e*, and units-v3 IDs."""
    ws, root_protos, pw_protos = _build_canonical_abcd_workspace(
        include_verb_suffix_ta=True,
        include_digraph_typo=True,
    )
    _install_west_east_clades_and_rules(ws, root_protos, pw_protos)
    registry = default_workspace_tool_registry()

    # Warm Root & Proto_West units-v3 caches
    assert registry.execute(
        LLMToolCall(call_id="c1", name="summarize_correspondences", arguments={"node_id": "Proto_West"}),
        ws,  # type: ignore[arg-type]
    ).ok

    # Apply all M5 mutation families
    mark_borrowing(
        ws,
        rationale="Quarantine C016 loan from C after A2.",
        form_id="A:C016:1",
        status="borrowed",
        donor="C",
        after_rule="A2",
        stratum_label="late_C_to_A",
    )
    fire_cg = next(
        cg for cg in ws.current_snapshot.cognate_clusters.values()
        if cg.concept_id == "C017" and "B:C017:1" in cg.form_ids
    )
    link_semantic_shift(
        ws,
        rationale="Link shifted A:C018:1 kal with C017 *qalu fire cognates.",
        source_concept_id="C017",
        target_concept_id="C018",
        linked_form_ids=("A:C018:1", "B:C017:1", "C:C017:1", "D:C017:1"),
        target_cognate_cluster_id=fire_cg.cluster_id,
        root_concept_candidates=("C017", "C018"),
        preferred_root_concept_id="C017",
    )
    apply_morpheme_pattern(
        ws,
        rationale="Segment recurring -ta suffix on all 5 inherited verbs in A.",
        language_id="A",
        pattern_kind="suffix",
        affix_segments=("t", "a"),
        pos_filter="verb",
        exclude_form_ids=("A:C023:1",),
        exclude_rationales={"A:C023:1": "Root-internal -ta across all sisters."},
        dry_run=False,
    )
    emend_form_orthography(
        ws,
        rationale="Fix isolated 'th' digraph typo on attested B:C020:1.",
        ruling_out_untouched_retention="B has no /t h/ cluster phonotactically and W2 yields /θ/.",
        ruling_out_unrecognized_conditioning="Unique single-form spelling while all other medial *t in B use θ.",
        ruling_out_borrowing_or_analogy="A fað and C/D paso confirm inherited *pato with W1 applied.",
        form_id="B:C020:1",
        error_kind="digraph_typo",
        original_segments=("f", "a", "t", "h", "a"),
        emended_segments=("f", "a", "θ", "o"),
    )

    pre_pw_map = ws._node_alignment_maps["Proto_West:feature_msa"]
    pre_pw_p_ids = {
        s.segments: s.set_id
        for s in build_correspondence_sets(pre_pw_map, node_ids=("A", "B")).recurrence_patterns
    }

    # Save FamilyCheckpoint v4.0 and reload via CheckpointStore
    latest_snap, delta_journal, id_counters = ws.export_checkpoint_state()
    persisted_hyps, persisted_maps = ws.export_runtime_state()
    ckpt_path = tmp_path / "m5_workspace_checkpoint.json"
    store = CheckpointStore(ckpt_path)
    ckpt = FamilyCheckpoint(
        run_id="run-m5-checkpoint",
        input_sha256="a" * 64,
        configuration_sha256="b" * 64,
        normalized_tree_sha256="c" * 64,
    ).with_workspace_session(
        WorkspaceSessionCheckpoint(
            dataset_id=ws.dataset_id,
            wordlist_input=ws.wordlist_input,
            latest_snapshot=latest_snap,
            delta_journal=delta_journal,
            id_counters=id_counters,
            stored_node_hypotheses=persisted_hyps,
            units_v3_id_maps=persisted_maps,
        )
    )
    store.save(ckpt)
    loaded = store.load()
    assert loaded.schema_version == "4.0"
    assert loaded.workspace_session is not None
    wses = loaded.workspace_session

    restored_ws = FamilyWorkspace.from_checkpoint_state(
        wses.wordlist_input,
        latest_snapshot=wses.latest_snapshot,
        delta_journal=wses.delta_journal,
        id_counters=wses.id_counters,
    )
    restored_ws.restore_runtime_state(
        stored_node_hypotheses=wses.stored_node_hypotheses,
        units_v3_id_maps=wses.units_v3_id_maps,
    )

    assert restored_ws.rev == ws.rev
    assert "A:C016:1" in restored_ws.current_snapshot.borrowings
    assert len(restored_ws.current_snapshot.semantic_shifts) == 1
    assert len(restored_ws.current_snapshot.morpheme_patterns) == 1
    assert "B:C020:1" in restored_ws.current_snapshot.orthography_emendations
    assert restored_ws.current_snapshot.active_segmentation_overlay_id == "m1"

    # P* IDs remain bit-for-bit identical after cold reload from CheckpointStore v4.0!
    assert registry.execute(
        LLMToolCall(call_id="c2", name="summarize_correspondences", arguments={"node_id": "Proto_West"}),
        restored_ws,  # type: ignore[arg-type]
    ).ok
    post_pw_map = restored_ws._node_alignment_maps["Proto_West:feature_msa"]
    post_pw_p_ids = {
        s.segments: s.set_id
        for s in build_correspondence_sets(post_pw_map, node_ids=("A", "B")).recurrence_patterns
    }
    assert post_pw_p_ids == pre_pw_p_ids

    # revert_workspace(preserve_lexical_annotations=True) keeps borrowings, shifts, mp1 & e1 intact!
    rev_out = revert_workspace(
        restored_ws,
        rationale="Roll back topology while preserving all M5 lexical/contact annotations.",
        to_rev=0,
        preserve_lexical_annotations=True,
    )
    assert rev_out["rev"] == restored_ws.rev
    assert "A:C016:1" in restored_ws.current_snapshot.borrowings
    assert len(restored_ws.current_snapshot.semantic_shifts) == 1
    assert len(restored_ws.current_snapshot.morpheme_patterns) == 1
    assert "B:C020:1" in restored_ws.current_snapshot.orthography_emendations
    assert "m1" in restored_ws.current_snapshot.segmentation_overlays
    assert restored_ws.current_snapshot.active_segmentation_overlay_id == "m1"


# =============================================================================
# GATE 5 CROSS-FEATURE SYNCHRONIZATION & COMPOSABILITY REGRESSION TESTS
# =============================================================================


def test_morpheme_pattern_and_orthography_order_independence_and_overlay_sync() -> None:
    """Defect 1 regression: mp* + e* produces identical active stems, m* overlays, and affected_form_ids in both edit orders and across revert."""
    # Build 10-concept dataset where A has 3 regular -ta verbs (C001..C003),
    # 1 verb with affix OCR typo (C004: m a l t u -> should emend to m a l t a and match mp1!),
    # and 1 verb with stem digraph typo (C005: f a t h a t a -> emends to f a θ a t a and stays in mp1!).
    cids = tuple(f"V{i:03d}" for i in range(1, 11))
    rows = [
        ("V001", ("f", "a", "n", "t", "a"), ("f", "a", "n", "i"), ("p", "a", "n", "i"), "verb"),
        ("V002", ("s", "i", "l", "t", "a"), ("s", "i", "l", "a"), ("s", "i", "l", "a"), "verb"),
        ("V003", ("k", "o", "r", "t", "a"), ("k", "o", "r", "u"), ("k", "o", "r", "u"), "verb"),
        ("V004", ("m", "a", "l", "t", "u"), ("m", "a", "l", "a"), ("m", "a", "l", "a"), "verb"),
        ("V005", ("f", "a", "t", "h", "a", "t", "a"), ("f", "a", "θ", "a"), ("p", "a", "s", "a"), "verb"),
        ("V006", ("p", "a", "t", "a"), ("p", "a", "t", "a"), ("p", "a", "t", "a"), "noun"),
        ("V007", ("k", "a", "l", "u"), ("k", "a", "l", "u"), ("k", "a", "l", "u"), "noun"),
        ("V008", ("m", "o", "t", "u"), ("m", "o", "t", "u"), ("m", "o", "t", "u"), "noun"),
        ("V009", ("n", "a", "m", "a"), ("n", "a", "m", "a"), ("n", "a", "m", "a"), "noun"),
        ("V010", ("t", "o", "n", "a"), ("t", "o", "n", "a"), ("t", "o", "n", "a"), "noun"),
    ]

    def _make_ws() -> FamilyWorkspace:
        forms: list[InputForm] = []
        for cid, a_s, b_s, c_s, pos in rows:
            forms.append(InputForm(form_id=f"A:{cid}:1", taxon_id="A", concept_id=cid, segments=a_s, pos=pos))
            forms.append(InputForm(form_id=f"B:{cid}:1", taxon_id="B", concept_id=cid, segments=b_s, pos=pos))
            forms.append(InputForm(form_id=f"C:{cid}:1", taxon_id="C", concept_id=cid, segments=c_s, pos=pos))
        return FamilyWorkspace(
            WordlistInput(
                dataset_id="mp_emend_compose",
                taxa=(TaxonSpec(taxon_id="A"), TaxonSpec(taxon_id="B"), TaxonSpec(taxon_id="C")),
                concept_ids=cids,
                forms=tuple(forms),
            )
        )

    # Order A: mp1 FIRST, then e1 (affix typo fix V004 matu -> mata) + e2 (stem fix V005 fathata -> faθata)
    ws_mp_first = _make_ws()
    apply_morpheme_pattern(
        ws_mp_first,
        rationale="Recurring verbal -ta suffix across verbs in A absent in B and C.",
        language_id="A",
        pattern_kind="suffix",
        affix_segments=("t", "a"),
        pos_filter="verb",
        dry_run=False,
    )
    assert len(ws_mp_first.current_snapshot.morpheme_patterns[0].affected_form_ids) == 4  # V001,V002,V003,V005

    emend_form_orthography(
        ws_mp_first,
        rationale="OCR vowel slip u for a in verbal -ta suffix of A:V004:1.",
        ruling_out_untouched_retention="No other verb in A or sisters shows -tu suffix; B/C retain mala.",
        ruling_out_unrecognized_conditioning="Isolated final vowel glyph after l+t; all other verbs take -ta.",
        ruling_out_borrowing_or_analogy="Stem mal matches inherited mala in B/C; not a loanword.",
        form_id="A:V004:1",
        error_kind="ocr_glitch",
        original_segments=("m", "a", "l", "t", "u"),
        emended_segments=("m", "a", "l", "t", "a"),
    )
    emend_form_orthography(
        ws_mp_first,
        rationale="Digraph 'th' typo for /θ/ in stem of A:V005:1.",
        ruling_out_untouched_retention="A has no /t h/ consonant cluster; sister B attests /θ/ directly.",
        ruling_out_unrecognized_conditioning="Single-form digraph spelling not conditioned by vowel context.",
        ruling_out_borrowing_or_analogy="Initial f- confirms inherited labial shift; not a loanword.",
        form_id="A:V005:1",
        error_kind="digraph_typo",
        original_segments=("f", "a", "t", "h", "a", "t", "a"),
        emended_segments=("f", "a", "θ", "a", "t", "a"),
    )

    # Order B: e1 + e2 FIRST, then mp1!
    ws_em_first = _make_ws()
    emend_form_orthography(
        ws_em_first,
        rationale="OCR vowel slip u for a in verbal -ta suffix of A:V004:1.",
        ruling_out_untouched_retention="No other verb in A or sisters shows -tu suffix; B/C retain mala.",
        ruling_out_unrecognized_conditioning="Isolated final vowel glyph after l+t; all other verbs take -ta.",
        ruling_out_borrowing_or_analogy="Stem mal matches inherited mala in B/C; not a loanword.",
        form_id="A:V004:1",
        error_kind="ocr_glitch",
        original_segments=("m", "a", "l", "t", "u"),
        emended_segments=("m", "a", "l", "t", "a"),
    )
    emend_form_orthography(
        ws_em_first,
        rationale="Digraph 'th' typo for /θ/ in stem of A:V005:1.",
        ruling_out_untouched_retention="A has no /t h/ consonant cluster; sister B attests /θ/ directly.",
        ruling_out_unrecognized_conditioning="Single-form digraph spelling not conditioned by vowel context.",
        ruling_out_borrowing_or_analogy="Initial f- confirms inherited labial shift; not a loanword.",
        form_id="A:V005:1",
        error_kind="digraph_typo",
        original_segments=("f", "a", "t", "h", "a", "t", "a"),
        emended_segments=("f", "a", "θ", "a", "t", "a"),
    )
    apply_morpheme_pattern(
        ws_em_first,
        rationale="Recurring verbal -ta suffix across verbs in A absent in B and C.",
        language_id="A",
        pattern_kind="suffix",
        affix_segments=("t", "a"),
        pos_filter="verb",
        dry_run=False,
    )

    # Active stems, affected_form_ids, and active segmentation overlay MUST match identically across BOTH orders!
    res_a, _ = resolve_leaf_active_forms(ws_mp_first, "A")
    res_b, _ = resolve_leaf_active_forms(ws_em_first, "A")
    for cid in cids:
        assert res_a[cid][0].segments == res_b[cid][0].segments
    assert res_a["V004"][0].segments == ("m", "a", "l")
    assert res_a["V005"][0].segments == ("f", "a", "θ", "a")

    mp_a = ws_mp_first.current_snapshot.morpheme_patterns[0]
    mp_b = ws_em_first.current_snapshot.morpheme_patterns[0]
    assert mp_a.affected_form_ids == mp_b.affected_form_ids
    assert "A:V004:1" in mp_a.affected_form_ids and len(mp_a.affected_form_ids) == 5

    ov_a = ws_mp_first.current_snapshot.segmentation_overlays[
        ws_mp_first.current_snapshot.active_segmentation_overlay_id  # type: ignore[index]
    ]
    ov_b = ws_em_first.current_snapshot.segmentation_overlays[
        ws_em_first.current_snapshot.active_segmentation_overlay_id  # type: ignore[index]
    ]
    assert ov_a == ov_b
    assert ov_a["A:V004:1"] == ("m", "a", "l", "-", "t", "a")
    assert ov_a["A:V005:1"] == ("f", "a", "θ", "a", "-", "t", "a")

    # Reverting e1 (affix fix) prunes A:V004:1 from mp1.affected_form_ids & active m* overlay (Tier-B n= drops 5->4)!
    revert_orthography_emendation(
        ws_em_first,
        rationale="Reverting affix OCR edit e1 to verify mp1 affected_form_ids and m* overlay prune cleanly.",
        emendation_id="e1",
    )
    mp_after_rev_e1 = ws_em_first.current_snapshot.morpheme_patterns[0]
    assert "A:V004:1" not in mp_after_rev_e1.affected_form_ids
    assert len(mp_after_rev_e1.affected_form_ids) == 4
    ov_after_rev_e1 = ws_em_first.current_snapshot.segmentation_overlays[
        ws_em_first.current_snapshot.active_segmentation_overlay_id  # type: ignore[index]
    ]
    assert "A:V004:1" not in ov_after_rev_e1
    board_after_rev_e1 = ws_em_first.render_working_board()
    assert any("mp1 A suffix -ta (n=4)" in line for line in board_after_rev_e1.focused_repairs_summary)

    # Reverting e2 (stem fix) updates m* overlay to raw segmented ('f','a','t','h','a','-','t','a') without stale θ!
    revert_orthography_emendation(
        ws_em_first,
        rationale="Reverting stem edit e2 to verify m* overlay drops stale θ token cleanly.",
        emendation_id="e2",
    )
    ov_after_rev_e2 = ws_em_first.current_snapshot.segmentation_overlays[
        ws_em_first.current_snapshot.active_segmentation_overlay_id  # type: ignore[index]
    ]
    assert ov_after_rev_e2["A:V005:1"] == ("f", "a", "t", "h", "a", "-", "t", "a")
    res_after_rev_e2, _ = resolve_leaf_active_forms(ws_em_first, "A", concept_ids=("V004", "V005"))
    assert res_after_rev_e2["V004"][0].segments == ("m", "a", "l", "t", "u")
    assert res_after_rev_e2["V005"][0].segments == ("f", "a", "t", "h", "a")


def test_revert_workspace_preserves_active_m_overlay_and_semantic_shift_clusters() -> None:
    """Defect 2 regression: revert_workspace(preserve_lexical_annotations=True) keeps active m* and semantic_shift cg* live."""
    ws, root_protos, pw_protos = _build_canonical_abcd_workspace(
        include_verb_suffix_ta=True,
        include_digraph_typo=True,
    )
    _install_west_east_clades_and_rules(ws, root_protos, pw_protos)

    # Apply semantic shift s1 -> fire_cg, morpheme pattern mp1 -> m1, and orthography emendation e1
    fire_cg = next(
        cg for cg in ws.current_snapshot.cognate_clusters.values()
        if cg.concept_id == "C017" and "B:C017:1" in cg.form_ids
    )
    link_semantic_shift(
        ws,
        rationale="Link shifted A:C018:1 kal with C017 *qalu fire cognates.",
        source_concept_id="C017",
        target_concept_id="C018",
        linked_form_ids=("A:C018:1", "B:C017:1", "C:C017:1", "D:C017:1"),
        target_cognate_cluster_id=fire_cg.cluster_id,
        root_concept_candidates=("C017", "C018"),
        preferred_root_concept_id="C017",
    )
    apply_morpheme_pattern(
        ws,
        rationale="Segment recurring -ta suffix on all 5 inherited verbs in A.",
        language_id="A",
        pattern_kind="suffix",
        affix_segments=("t", "a"),
        pos_filter="verb",
        exclude_form_ids=("A:C023:1",),
        exclude_rationales={"A:C023:1": "Root-internal -ta across all sisters."},
        dry_run=False,
    )
    emend_form_orthography(
        ws,
        rationale="Fix isolated 'th' digraph typo on attested B:C020:1.",
        ruling_out_untouched_retention="B has no /t h/ cluster phonotactically and W2 yields /θ/.",
        ruling_out_unrecognized_conditioning="Unique single-form spelling while all other medial *t in B use θ.",
        ruling_out_borrowing_or_analogy="A fað and C/D paso confirm inherited *pato with W1 applied.",
        form_id="B:C020:1",
        error_kind="digraph_typo",
        original_segments=("f", "a", "t", "h", "a"),
        emended_segments=("f", "a", "θ", "o"),
    )

    # Revert back to rev=0 with preserve_lexical_annotations=True!
    revert_workspace(
        ws,
        rationale="Revert topology to flat rev=0 while keeping s1->cg*, mp1->m1, and e1 intact.",
        to_rev=0,
        preserve_lexical_annotations=True,
    )
    snap = ws.current_snapshot
    assert snap.nodes["Root"].children == ("A", "B", "C", "D")
    # Active segmentation overlay MUST remain active (not dropped to None!)
    assert snap.active_segmentation_overlay_id is not None
    assert snap.active_segmentation_overlay_id in snap.segmentation_overlays
    assert "A:C004:1" in snap.segmentation_overlays[snap.active_segmentation_overlay_id]
    # Semantic shift link AND its merged cross-concept cognate cluster MUST both survive!
    assert len(snap.semantic_shifts) == 1
    assert snap.semantic_shifts[0].target_cognate_cluster_id == fire_cg.cluster_id
    assert snap.cognate_clusters[fire_cg.cluster_id].origin == "semantic_shift"
    assert "A:C018:1" in snap.cognate_clusters[fire_cg.cluster_id].form_ids
    # resolve_leaf_active_forms(..., apply_semantic_shifts=True) MUST still route A:C018:1 to C017!
    leaf_a_shifted, _ = resolve_leaf_active_forms(
        ws, "A", concept_ids=("C017",), apply_semantic_shifts=True
    )
    assert [rf.form_id for rf in leaf_a_shifted["C017"]] == ["A:C018:1"]


def test_topology_mutators_and_revert_keep_units_v3_alignment_cache_fresh() -> None:
    """Defect 3 regression: propose_clade, dissolve_clade, move_subclade, reroot_tree & revert_workspace leave zero stale _node_alignment_maps."""
    from cognate_reconstruction.agent.tools.node_assembly_tools import _build_node_units_v3_map

    ws, root_protos, pw_protos = _build_canonical_abcd_workspace()
    registry = default_workspace_tool_registry()

    def _assert_cache_100pct_fresh(workspace: FamilyWorkspace) -> None:
        snap = workspace.current_snapshot
        for ck, cached_map in workspace._node_alignment_maps.items():
            nid, _sep, ak = ck.rpartition(":")
            assert nid in snap.nodes and not snap.nodes[nid].is_leaf, f"Stale removed node {ck}"
            assert tuple(cached_map.variety_ids) == tuple(snap.nodes[nid].children), (
                f"Stale variety_ids on {ck}: {cached_map.variety_ids} != {snap.nodes[nid].children}"
            )
            _, fresh_map, _, _ = _build_node_units_v3_map(
                workspace,
                nid,
                aligner_kind="syllable_tier" if ak == "syllable_tier" else "feature_msa",
                use_rebind_cache=False,
            )
            assert cached_map.evidence_revision == fresh_map.evidence_revision, (
                f"Stale evidence_revision on {ck}: {cached_map.evidence_revision} != {fresh_map.evidence_revision}"
            )

    # Warm Root at rev=0
    assert registry.execute(
        LLMToolCall(call_id="w0", name="summarize_correspondences", arguments={"node_id": "Root"}),
        ws,  # type: ignore[arg-type]
    ).ok
    _assert_cache_100pct_fresh(ws)

    # 1. propose_clade(Proto_West) -> evicts old Root(A,B,C,D) map cleanly
    propose_clade(
        ws,
        rationale="Group A and B under Proto_West based on W1/W2/W3.",
        parent_id="Root",
        children=("A", "B"),
        proposed_node_id="Proto_West",
    )
    _assert_cache_100pct_fresh(ws)

    # Warm Root(Proto_West, C, D) and Proto_West(A, B)
    assert registry.execute(
        LLMToolCall(call_id="w1", name="summarize_correspondences", arguments={"node_id": "Root"}),
        ws,  # type: ignore[arg-type]
    ).ok
    assert registry.execute(
        LLMToolCall(call_id="w2", name="summarize_correspondences", arguments={"node_id": "Proto_West"}),
        ws,  # type: ignore[arg-type]
    ).ok
    _assert_cache_100pct_fresh(ws)

    # 2. move_subclade(C into Proto_West) -> evicts changed parent maps cleanly
    move_subclade(
        ws,
        rationale="Temporarily test moving C under Proto_West.",
        node_id="C",
        new_parent_id="Proto_West",
    )
    _assert_cache_100pct_fresh(ws)

    # Warm Proto_West(A, B, C) & Root(Proto_West, D), then dissolve_clade(Proto_West)
    assert registry.execute(
        LLMToolCall(call_id="w3", name="summarize_correspondences", arguments={"node_id": "Proto_West"}),
        ws,  # type: ignore[arg-type]
    ).ok
    assert registry.execute(
        LLMToolCall(call_id="w4", name="summarize_correspondences", arguments={"node_id": "Root"}),
        ws,  # type: ignore[arg-type]
    ).ok
    dissolve_clade(
        ws,
        rationale="Dissolve Proto_West(A,B,C) due to conflicts.",
        node_id="Proto_West",
        conflict_evidence_summary="C conflicts with A/B across W1/W2/W3.",
    )
    assert "Proto_West:feature_msa" not in ws._node_alignment_maps
    assert "Root:feature_msa" not in ws._node_alignment_maps
    _assert_cache_100pct_fresh(ws)

    # 3. Apply a borrowing, warm Root(A,B,C,D), then revert_workspace(preserve_lexical_annotations=False) -> rebinds Root immediately!
    mark_borrowing(
        ws,
        rationale="Quarantine A:C016:1 before testing revert cache synchronization.",
        form_id="A:C016:1",
        status="borrowed",
        donor="?",
    )
    assert registry.execute(
        LLMToolCall(call_id="w5", name="summarize_correspondences", arguments={"node_id": "Root"}),
        ws,  # type: ignore[arg-type]
    ).ok
    revert_workspace(
        ws,
        rationale="Revert to rev=0 dropping lexical annotations to verify cached Root map rebinds cleanly.",
        to_rev=0,
        preserve_lexical_annotations=False,
    )
    _assert_cache_100pct_fresh(ws)

    # 4. Propose Proto_West + Proto_East, warm maps, then reroot_tree -> zero stale entries!
    _install_west_east_clades_and_rules(ws, root_protos, pw_protos)
    assert registry.execute(
        LLMToolCall(call_id="w6", name="summarize_correspondences", arguments={"node_id": "Root"}),
        ws,  # type: ignore[arg-type]
    ).ok
    reroot_tree(
        ws,
        rationale="Test rerooting along Root->Proto_West edge to verify cache eviction/rebind.",
        asymmetry_evidence_summary="Testing merger asymmetry edge split on Root->Proto_West.",
        target_mode="split_edge",
        edge_parent_id="Root",
        edge_child_id="Proto_West",
    )
    _assert_cache_100pct_fresh(ws)


def test_edit_cognate_clusters_on_semantic_shift_and_check_loan_stratum_cascade_rules() -> None:
    """Defect 4 + Polish 1 regression: eject/split on shift cluster restores native concept_id & cleans s*, and check_loan_stratum reports strictly fired donor rules."""
    ws, root_protos, pw_protos = _build_canonical_abcd_workspace()
    _install_west_east_clades_and_rules(ws, root_protos, pw_protos)

    # Polish 1: check_loan_stratum on Proto_East for C016 (*pita -> *pisa) must report ONLY ('E1',),
    # NOT vacuous ('E1', 'E2') since E2 (q > χ) never fired on *pita!
    diag_pe = check_loan_stratum(ws, form_id="A:C016:1", candidate_donor_ids=("Proto_East", "C"))
    pe_cand = next(c for c in diag_pe.candidates if c.donor_id == "Proto_East")
    assert pe_cand.donor_rules_baked_in == ("E1",)
    c_cand = next(c for c in diag_pe.candidates if c.donor_id == "C")
    assert c_cand.donor_rules_baked_in == ("E1",)

    # Defect 4: link semantic shift s1 linking A:C018:1 into C017's fire_cg, then eject A:C018:1!
    fire_cg = next(
        cg for cg in ws.current_snapshot.cognate_clusters.values()
        if cg.concept_id == "C017" and "B:C017:1" in cg.form_ids
    )
    link_semantic_shift(
        ws,
        rationale="Link shifted A:C018:1 kal with C017 *qalu fire cognates.",
        source_concept_id="C017",
        target_concept_id="C018",
        linked_form_ids=("A:C018:1", "B:C017:1", "C:C017:1", "D:C017:1"),
        target_cognate_cluster_id=fire_cg.cluster_id,
        root_concept_candidates=("C017", "C018"),
        preferred_root_concept_id="C017",
    )
    assert len(ws.current_snapshot.semantic_shifts) == 1
    assert ws.current_snapshot.cognate_clusters[fire_cg.cluster_id].origin == "semantic_shift"

    # Eject A:C018:1 via edit_cognate_clusters(concept_id="C017", action="eject_false_cognate")
    ej_res = edit_cognate_clusters(
        ws,
        rationale="Ejecting A:C018:1 back out of C017 shift cluster to verify native concept_id and shift cleanup.",
        concept_id="C017",
        action="eject_false_cognate",
        form_ids=("A:C018:1",),
    )
    # Newly minted cluster for A:C018:1 MUST carry its native concept_id "C018", NOT "C017"!
    a_c18_cg = next(
        cg for cg in ws.current_snapshot.cognate_clusters.values()
        if "A:C018:1" in cg.form_ids
    )
    assert a_c18_cg.concept_id == "C018"
    assert a_c18_cg.form_ids == ("A:C018:1",)
    # Remaining fire_cg downgraded from semantic_shift -> agent_edited; stale shift link s1 retracted!
    assert ws.current_snapshot.cognate_clusters[fire_cg.cluster_id].origin == "agent_edited"
    assert ws.current_snapshot.semantic_shifts == ()
    assert ej_res.rebind_summary is not None
    assert set(ej_res.rebind_summary.affected_concept_ids) <= {"C017", "C018"}

    # Also test split_form on a semantic shift cluster returns native concept_id="C018" and retracts s2!
    link_semantic_shift(
        ws,
        rationale="Re-linking A:C018:1 with C017 *qalu to test split_form cleanup.",
        source_concept_id="C017",
        target_concept_id="C018",
        linked_form_ids=("A:C018:1", "B:C017:1", "C:C017:1", "D:C017:1"),
        target_cognate_cluster_id=fire_cg.cluster_id,
        root_concept_candidates=("C017", "C018"),
        preferred_root_concept_id="C017",
    )
    assert len(ws.current_snapshot.semantic_shifts) == 1
    edit_cognate_clusters(
        ws,
        rationale="Splitting A:C018:1 back out of C017 shift cluster into its own cluster.",
        concept_id="C017",
        action="split_form",
        form_ids=("A:C018:1",),
    )
    a_c18_cg2 = next(
        cg for cg in ws.current_snapshot.cognate_clusters.values()
        if "A:C018:1" in cg.form_ids
    )
    assert a_c18_cg2.concept_id == "C018"
    assert ws.current_snapshot.cognate_clusters[fire_cg.cluster_id].origin == "agent_edited"
    assert ws.current_snapshot.semantic_shifts == ()

