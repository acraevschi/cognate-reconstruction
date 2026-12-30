"""Comprehensive unit and regression tests for all 10 diverse-typology bugfixes.

Covers:
- Subsystem A (Fixes 1, 2, 3): Explicit tone rules (`³³ > ⁵⁵`, `³³ > Ø`, `@checked_stop_coda`,
  tone-deleting `COALESCE` `a ³³ > aː`), tone-conditioned segmental rules (`t > Ø / _ ²²`,
  `a > o / _ ²²`, `a > o / ²¹ C _ #`), explicit tone epenthesis (`Ø > ⁵⁵ / V _ #` without
  double-inserting on `p a ³³`), stranded-tone cleanup on vowel deletion (`a > Ø / C _ ²²`),
  custom tone phoneme classes, `tone_only_residual_count` independent of `segmental_exact_match_rate`,
  stress-adjusted `forward_cascade_residual_mismatch` advisory gating, and `FamilyBranchRollup` fields.
- Subsystem B (Fixes 4, 5, 6, 7): Scale-invariant pairwise collapse + lone-preserver asymmetry
  regression tests (9 merged + 1 archaic preserver -> preserver ranks #1; 1 conditioned splitter +
  9 conservative sisters -> 9 sisters NOT flagged `contrast_collapse` and splitter does NOT win),
  product coda scale & `is_true_coda_erosion` sparse-coda guards, medial anaptyxis attenuation,
  unclipped consonant retention for archaic isolates, `eroding_residue_witness` structural-flag +
  conservatism-gap blocking gate, `unconditioned_prosodic_merger` advisory severity with explicit-tone
  outgoing rule detection + Proto-Tai parallel-split test, and `taxon_has_explicit_stress` >= 50%
  polysyllabic threshold.
- Subsystem C (Fixes 8, 9): `@prev_vowel:*` / `@next_vowel:*` eligibility restriction +
  `@initial_syllable`, `@final_syllable`, `@penultimate_syllable`, `@stressed` vowel-tier screening;
  `MORPHOLOGICAL_BOUNDARY_TOKENS` `#` non-membership assertion; tone-skipping context extraction;
  `_assess_merger_conditioning` syllable-position, `stressed_vowel` (including unstressed merged
  sisters), and local + cross-taxon `onset_voicing` (with Bonferroni M accounting);
  `test_clade_consistency` single-outgroup 0.25x downweighting vs `len(outgroup) == 1` full weight;
  `diagnose_root_asymmetries` partial-coverage fragment folding, candidate-rooted unary contraction +
  `u_lca` + parent complement + monophyly guards on mergers and lost triggers, and scaled
  `is_root_ambiguous` tie margin.
- Subsystem D (Fix 10): `_rule_extension_similarity` strict 0.0 on disjoint concrete triples and
  tightened concept-only fallback restricted to empty-ext abstract or tonogenesis/registrogenesis ops.
"""

from __future__ import annotations

import pytest

from cognate_reconstruction.agent.tools.chronology_tools import (
    EditBranchRulesArgs,
    edit_branch_rules,
)
from cognate_reconstruction.agent.tools.node_assembly_tools import (
    CommitNodeProtoLexiconArgs,
    SurveyNodeDossierArgs,
    WorkspaceSharedClaimSpec,
    WorkspaceTestProtoAssemblyArgs,
    commit_node_proto_lexicon,
    survey_node_dossier,
    workspace_test_proto_assembly,
)
from cognate_reconstruction.alignment.correspondence_sets import (
    prosodic_context_association_pairs,
)
from cognate_reconstruction.alignment.units import evidence_map
from cognate_reconstruction.phonology.prosody import SyllableTierAligner
from cognate_reconstruction.evaluation.substance_critic import (
    evaluate_real_run_substance_v2,
)
from cognate_reconstruction.evaluation.synthphylo_rules import (
    _rule_extension_similarity,
)
from cognate_reconstruction.forward.synthesizer import taxon_has_explicit_stress
from cognate_reconstruction.forward.verifier import (
    verify_branch_derivation,
    verify_family_derivation,
)
from cognate_reconstruction.phonology.conservatism import (
    compute_child_conservatism_reports,
)
from cognate_reconstruction.rules.forward_engine import ForwardRuleEngine
from cognate_reconstruction.schemas.common import MORPHOLOGICAL_BOUNDARY_TOKENS
from cognate_reconstruction.schemas.evidence import UNITS_V3_CONTRACT_VERSION
from cognate_reconstruction.schemas.forward import (
    ForwardRuleOperation,
    ProsodicTier,
)
from cognate_reconstruction.schemas.lexicon import (
    FormProvenance,
    LanguageLexicon,
    LexicalForm,
)
from cognate_reconstruction.schemas.wordlist_input import (
    InputForm,
    TaxonSpec,
    WordlistInput,
)
from cognate_reconstruction.agent.tools.topology_tools import OrderedSoundRuleSpec
from cognate_reconstruction.workspace.state import FamilyWorkspace
from cognate_reconstruction.workspace.topology import (
    diagnose_root_asymmetries,
    propose_clade,
    test_clade_consistency as run_clade_consistency,
)


def _make_ws(
    dataset_id: str,
    taxa: tuple[str, ...],
    concept_forms: dict[str, dict[str, tuple[str, ...]]],
) -> FamilyWorkspace:
    cids = tuple(sorted(concept_forms.keys()))
    forms: list[InputForm] = []
    for cid in cids:
        for tid in taxa:
            segs = concept_forms[cid].get(tid)
            if segs is not None:
                forms.append(
                    InputForm(
                        form_id=f"F_{tid}_{cid}_01",
                        taxon_id=tid,
                        concept_id=cid,
                        segments=segs,
                        origin="attested",
                    )
                )
    wl = WordlistInput(
        dataset_id=dataset_id,
        taxa=tuple(TaxonSpec(taxon_id=t, origin="attested") for t in taxa),
        concept_ids=cids,
        forms=tuple(forms),
    )
    return FamilyWorkspace(wl)


# =============================================================================
# Subsystem A — Fixes 1, 2, 3: Explicit Tone Rules & Verifier Transparency
# =============================================================================


def test_fix1_and_fix2_explicit_tone_and_tone_conditioned_rules() -> None:
    """Explicit tone substitutions/deletions/coalescences/epenthesis and tone-conditioned rules execute cleanly."""
    engine = ForwardRuleEngine(phoneme_classes={"HIGH_T": ("⁵⁵", "³⁵")})

    # 1. Explicit tone substitution (both default segmental tier and explicit tone tier)
    r_sub_seg = engine.parse("³³ > ⁵⁵", rule_id="t1")
    r_sub_tone = engine.parse("³³ > ⁵⁵", rule_id="t2", tier=ProsodicTier.TONE)
    assert engine._rule_targets_explicit_tone(r_sub_seg) is True
    assert ForwardRuleEngine._rule_targets_explicit_tone(r_sub_seg) is True
    assert engine._rule_references_explicit_tone(r_sub_seg) is True

    step1 = engine.apply_rule(r_sub_seg, ("m", "a", "³³"))
    assert step1.applied and step1.output_segments == ("m", "a", "⁵⁵")
    step2 = engine.apply_rule(r_sub_tone, ("m", "a", "³³"))
    assert step2.applied and step2.output_segments == ("m", "a", "⁵⁵")

    # 2. Explicit tone deletion & prosodic anchor (@checked_stop_coda)
    r_del = engine.parse("³³ > Ø", rule_id="t3")
    step_del = engine.apply_rule(r_del, ("m", "a", "³³"))
    assert step_del.applied and step_del.output_segments == ("m", "a")

    r_chk = engine.parse("³³ > ⁵⁵ / @checked_stop_coda", rule_id="t4")
    s_chk_hit = engine.apply_rule(r_chk, ("m", "a", "t", "³³"))
    s_chk_miss = engine.apply_rule(r_chk, ("m", "a", "³³"))
    assert s_chk_hit.applied and s_chk_hit.output_segments == ("m", "a", "t", "⁵⁵")
    assert not s_chk_miss.applied and s_chk_miss.output_segments == ("m", "a", "³³")

    # 3. Tone-deleting coalescence `a ³³ > aː` must NOT re-attach deleted `³³`
    r_coal = engine.parse("a ³³ > aː", operation=ForwardRuleOperation.COALESCE, rule_id="t5")
    s_coal = engine.apply_rule(r_coal, ("p", "a", "³³"))
    assert s_coal.applied and s_coal.output_segments == ("p", "aː")

    # 4. Tone-conditioned segmental rules (must bypass autosegmental tone stripping)
    r_cond_del = engine.parse("t > Ø / _ ²²", rule_id="t6")
    assert engine._rule_references_explicit_tone(r_cond_del) is True
    assert not engine._rule_targets_explicit_tone(r_cond_del)
    s_t_hit = engine.apply_rule(r_cond_del, ("m", "a", "t", "²²"))
    s_t_miss = engine.apply_rule(r_cond_del, ("m", "a", "t", "³³"))
    assert s_t_hit.applied and s_t_hit.output_segments == ("m", "a", "²²")
    assert not s_t_miss.applied and s_t_miss.output_segments == ("m", "a", "t", "³³")

    r_cond_v = engine.parse("a > o / _ ²²", rule_id="t7")
    s_v_hit = engine.apply_rule(r_cond_v, ("p", "a", "²²"))
    assert s_v_hit.applied and s_v_hit.output_segments == ("p", "o", "²²")

    # Non-tone-targeting rule with tone in left context still skips word-final tone for `#`
    r_cond_edge = engine.parse("a > o / ²¹ C _ #", rule_id="t8")
    s_edge = engine.apply_rule(r_cond_edge, ("p", "a", "²¹", "t", "a", "³³"))
    assert s_edge.applied and s_edge.output_segments == ("p", "a", "²¹", "t", "o", "³³")

    # 5. Explicit tone epenthesis must insert on untoned `p a` and NOT double-insert on `p a ³³`
    r_ep = engine.parse("Ø > ⁵⁵ / V _ #", rule_id="t9")
    assert engine._rule_replaces_explicit_tone(r_ep) is True
    s_ep_hit = engine.apply_rule(r_ep, ("p", "a"))
    s_ep_miss = engine.apply_rule(r_ep, ("p", "a", "³³"))
    assert s_ep_hit.applied and s_ep_hit.output_segments == ("p", "a", "⁵⁵")
    assert not s_ep_miss.applied and s_ep_miss.output_segments == ("p", "a", "³³")

    # 6. Custom tone phoneme class matcher detection
    r_cls = engine.parse("$HIGH_T > ²¹", rule_id="t10")
    assert engine._rule_targets_explicit_tone(r_cls) is True
    s_cls = engine.apply_rule(r_cls, ("p", "a", "⁵⁵"))
    assert s_cls.applied and s_cls.output_segments == ("p", "a", "²¹")

    # 7. Stranded-tone cleanup when a tone-conditioned vowel deletion empties all vowels in a domain
    r_vdel = engine.parse("a > Ø / C _ ²²", rule_id="t11")
    s_vdel_mono = engine.apply_rule(r_vdel, ("p", "a", "²²"))
    assert s_vdel_mono.applied and s_vdel_mono.output_segments == ("p",)
    s_vdel_redock = engine.apply_rule(r_vdel, ("p", "a", "²²", "t", "i"))
    assert s_vdel_redock.applied and s_vdel_redock.output_segments == ("p", "t", "i", "²²")


def test_fix3_verifier_tone_only_residuals_and_stress_adjusted_rollup() -> None:
    """segmental_exact_match_rate strips both tone and stress, while stress_adjusted and blocking critic keep tone blocking."""
    # Family with one tone-divergent leaf (L_TONE) and one stress-transcribed leaf (L_STRESS)
    concepts = {
        f"C{i:02d}": {
            "L_BASE": (onset, "a", "t", "i", "³³"),
            "L_TONE": (onset, "a", "t", "i", "⁵⁵"),
            "L_STRESS": (onset, "ˈa", "t", "i", "³³"),
        }
        for i, onset in enumerate(["p", "t", "k", "m", "n", "s", "l", "r", "w", "j"], start=1)
    }
    ws = _make_ws("fix3_verifier", ("L_BASE", "L_TONE", "L_STRESS"), concepts)
    asm = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(node_id="Root", residue_witness_child_id="L_BASE"),
        ws,
        "call_asm",
    )
    commit_node_proto_lexicon(
        CommitNodeProtoLexiconArgs(
            rationale="Commit unstressed ³³ Root proto-lexicon.",
            node_id="Root",
            hypothesis_id=asm.hypothesis_id,
        ),
        ws,
        "call_commit",
    )

    br_tone = verify_branch_derivation(ws, "Root", "L_TONE")
    assert br_tone.exact_match_count == 0
    assert br_tone.tone_only_residual_count == 10
    assert br_tone.stress_only_residual_count == 0
    # Genuinely segmental rate strips both tone and stress, while stress_adjusted_exact_match_rate
    # NEVER waives tone residuals so forward_cascade_residual_mismatch & critic stay blocking!
    assert br_tone.segmental_exact_match_rate == 1.0
    assert br_tone.segmental_mean_feature_ned == 0.0
    assert br_tone.stress_adjusted_exact_match_rate == 0.0
    assert any("tone_only_residuals" in a for a in br_tone.advisories)
    assert any("forward_cascade_residual_mismatch" in a for a in br_tone.advisories)

    br_stress = verify_branch_derivation(ws, "Root", "L_STRESS")
    assert br_stress.exact_match_count == 0
    assert br_stress.stress_only_residual_count == 10
    assert br_stress.tone_only_residual_count == 0
    assert br_stress.segmental_exact_match_rate == 1.0
    assert br_stress.stress_adjusted_exact_match_rate == 1.0
    # Stress-only residuals when parent lacks stress MUST NOT fire forward_cascade_residual_mismatch!
    assert not any("forward_cascade_residual_mismatch" in a for a in br_stress.advisories)

    fam = verify_family_derivation(ws)
    rollups = {r.child_id: r for r in fam.branch_rollups}
    assert rollups["L_STRESS"].segmental_exact_match_rate == 1.0
    assert rollups["L_STRESS"].stress_adjusted_exact_match_rate == 1.0
    assert rollups["L_STRESS"].stress_only_residual_count == 10
    assert rollups["L_STRESS"].tone_only_residual_count == 0
    assert rollups["L_TONE"].segmental_exact_match_rate == 1.0
    assert rollups["L_TONE"].stress_adjusted_exact_match_rate == 0.0
    assert rollups["L_TONE"].tone_only_residual_count == 10

    # Substance critic MUST still block on L_TONE (tone residuals are NOT waived) while NOT blocking on L_STRESS!
    rep = evaluate_real_run_substance_v2(ws)
    tone_blocks = [
        f
        for f in rep.findings
        if f.check_kind == "forward_cascade_residual_mismatch"
        and f.severity == "blocking"
        and f.edge_key == "Root->L_TONE"
    ]
    stress_blocks = [
        f
        for f in rep.findings
        if f.check_kind == "forward_cascade_residual_mismatch"
        and f.severity == "blocking"
        and f.edge_key == "Root->L_STRESS"
    ]
    assert len(tone_blocks) == 1
    assert stress_blocks == []


# =============================================================================
# Subsystem B — Fixes 4, 5, 6, 7: Conservatism, Critic & Stress Gate
# =============================================================================


def test_fix4_opus_regression_9_merged_plus_1_archaic_preserver() -> None:
    """Opus #460 regression 1: 9 sisters merged *o,*u > u while 1 archaic isolate kept o vs u -> isolate ranks #1."""
    taxa = ("ISO",) + tuple(f"M{i}" for i in range(1, 10))
    # Unconditioned contrast of o vs u in identical C_C / C_# frames
    iso_forms = [
        ("p", "o", "t", "a"),
        ("p", "u", "t", "a"),
        ("k", "o", "m", "i"),
        ("k", "u", "m", "i"),
        ("t", "o", "n", "a"),
        ("t", "u", "n", "a"),
        ("s", "o", "l", "i"),
        ("s", "u", "l", "i"),
        ("m", "o", "p", "a"),
        ("m", "u", "p", "a"),
        ("n", "o", "k", "i"),
        ("n", "u", "k", "i"),
    ]
    merged_forms = [tuple("u" if tok == "o" else tok for tok in f) for f in iso_forms]
    forms_by_taxon = {"ISO": iso_forms, **{t: merged_forms for t in taxa[1:]}}
    concept_forms = {
        t: {f"C{idx:02d}": form for idx, form in enumerate(forms_by_taxon[t], start=1)}
        for t in taxa
    }
    corr_tuples: list[tuple[str | None, ...]] = []
    for f_iso, f_m in zip(iso_forms, merged_forms, strict=True):
        for s_iso, s_m in zip(f_iso, f_m, strict=True):
            corr_tuples.append((s_iso,) + (s_m,) * 9)

    reps = compute_child_conservatism_reports(
        forms_by_taxon,
        correspondence_tuples=corr_tuples,
        taxon_order=taxa,
        concept_forms_by_taxon=concept_forms,
    )
    by_id = {r.taxon_id: r for r in reps}
    assert by_id["ISO"].recommended_witness is True
    assert by_id["ISO"].correspondence_collapse_ratio == 0.0
    for m_tid in taxa[1:]:
        assert by_id[m_tid].correspondence_collapse_ratio > 0.0
        assert by_id["ISO"].conservatism_score > by_id[m_tid].conservatism_score


def test_fix4_opus_regression_1_conditioned_splitter_plus_9_conservative_sisters() -> None:
    """Opus #460 regression 2: 1 sister splits k > kʲ / _ i (and V > Vː / initial) -> 9 conservative sisters NOT penalized."""
    taxa = ("SPLIT",) + tuple(f"C{i}" for i in range(1, 10))
    cons_forms = [
        ("k", "i", "t", "a"),
        ("k", "i", "m", "u"),
        ("k", "i", "n", "a"),
        ("k", "i", "l", "u"),
        ("k", "a", "t", "a"),
        ("k", "a", "m", "u"),
        ("k", "u", "n", "a"),
        ("k", "u", "l", "i"),
        ("p", "i", "k", "i"),
        ("t", "a", "k", "a"),
        ("m", "u", "k", "u"),
        ("s", "a", "k", "i"),
    ]
    split_forms = []
    for f in cons_forms:
        out: list[str] = []
        v_seen = 0
        for idx, tok in enumerate(f):
            if tok == "k" and idx + 1 < len(f) and f[idx + 1] == "i":
                out.append("kʲ")
            elif tok in {"a", "i", "u", "o", "e"}:
                if v_seen == 0:
                    out.append(f"{tok}ː")
                else:
                    out.append(tok)
                v_seen += 1
            else:
                out.append(tok)
        split_forms.append(tuple(out))

    forms_by_taxon = {"SPLIT": split_forms, **{t: cons_forms for t in taxa[1:]}}
    concept_forms = {
        t: {f"C{idx:02d}": form for idx, form in enumerate(forms_by_taxon[t], start=1)}
        for t in taxa
    }
    corr_tuples: list[tuple[str | None, ...]] = []
    for f_sp, f_c in zip(split_forms, cons_forms, strict=True):
        for s_sp, s_c in zip(f_sp, f_c, strict=True):
            corr_tuples.append((s_sp,) + (s_c,) * 9)

    reps = compute_child_conservatism_reports(
        forms_by_taxon,
        correspondence_tuples=corr_tuples,
        taxon_order=taxa,
        concept_forms_by_taxon=concept_forms,
    )
    by_id = {r.taxon_id: r for r in reps}
    assert by_id["SPLIT"].recommended_witness is False
    for c_tid in taxa[1:]:
        assert "contrast_collapse" not in by_id[c_tid].erosion_flags
        assert by_id[c_tid].correspondence_collapse_ratio == 0.0
        assert by_id[c_tid].conservatism_score >= by_id["SPLIT"].conservatism_score


def test_fix4_medial_syncope_vs_predictable_anaptyxis_and_peer_apocope_coda_guard() -> None:
    """Medial syncope (contrastive or single-vowel *i) never penalizes conservative sisters, while true anaptyxis is penalized."""
    # Base *CVCVCV forms with 5 contrasting lexical medial vowels (a, e, i, o, u)
    cons_contrastive = [
        ("p", "a", "t", "a", "k", "a"),
        ("k", "i", "m", "u", "l", "a"),
        ("t", "o", "n", "a", "p", "i"),
        ("s", "a", "l", "e", "m", "u"),
        ("m", "u", "p", "i", "t", "o"),
        ("n", "e", "k", "o", "s", "a"),
        ("l", "a", "s", "u", "k", "e"),
        ("r", "i", "t", "e", "m", "o"),
        ("w", "o", "p", "i", "n", "a"),
        ("p", "u", "k", "o", "l", "e"),
    ]
    sync_contrastive = [f[:3] + f[4:] for f in cons_contrastive]
    apoc_contrastive = [f[:-1] for f in cons_contrastive]

    # Case 1: K=5 (4 CONS + 1 SYNC) with 5 contrastive lexical medial vowels
    taxa_k5 = ("C1", "C2", "C3", "C4", "SYNC")
    forms_k5 = {
        "C1": cons_contrastive,
        "C2": cons_contrastive,
        "C3": cons_contrastive,
        "C4": cons_contrastive,
        "SYNC": sync_contrastive,
    }
    cf_k5 = {
        t: {f"C{i:02d}": form for i, form in enumerate(forms_k5[t], start=1)}
        for t in taxa_k5
    }
    reps_k5 = {
        r.taxon_id: r
        for r in compute_child_conservatism_reports(
            forms_k5, taxon_order=taxa_k5, concept_forms_by_taxon=cf_k5
        )
    }
    assert reps_k5["SYNC"].recommended_witness is False
    for c_tid in ("C1", "C2", "C3", "C4"):
        assert reps_k5[c_tid].conservatism_score > reps_k5["SYNC"].conservatism_score

    # Case 2: K=5 (4 CONS + 1 SYNC) with single-vowel *i-syncope (*i > Ø / C _ C)
    cons_i_sync = [
        ("p", "a", "t", "i", "k", "a"),
        ("k", "o", "m", "i", "l", "a"),
        ("t", "u", "n", "i", "p", "o"),
        ("s", "a", "l", "i", "m", "u"),
        ("m", "e", "p", "i", "t", "a"),
        ("n", "o", "k", "i", "s", "e"),
        ("l", "a", "s", "i", "k", "u"),
        ("r", "u", "t", "i", "m", "o"),
        ("w", "e", "p", "i", "n", "a"),
        ("p", "o", "k", "i", "l", "e"),
    ]
    sync_i = [f[:3] + f[4:] for f in cons_i_sync]
    forms_k5_i = {
        "C1": cons_i_sync,
        "C2": cons_i_sync,
        "C3": cons_i_sync,
        "C4": cons_i_sync,
        "SYNC": sync_i,
    }
    cf_k5_i = {
        t: {f"C{i:02d}": form for i, form in enumerate(forms_k5_i[t], start=1)}
        for t in taxa_k5
    }
    reps_k5_i = {
        r.taxon_id: r
        for r in compute_child_conservatism_reports(
            forms_k5_i, taxon_order=taxa_k5, concept_forms_by_taxon=cf_k5_i
        )
    }
    assert reps_k5_i["SYNC"].recommended_witness is False
    for c_tid in ("C1", "C2", "C3", "C4"):
        assert reps_k5_i[c_tid].conservatism_score > reps_k5_i["SYNC"].conservatism_score

    # Case 3: K=2 (1 CONS + 1 SYNC) with contrastive lexical medial vowels
    taxa_k2 = ("CONS", "SYNC")
    forms_k2 = {"CONS": cons_contrastive, "SYNC": sync_contrastive}
    cf_k2 = {
        t: {f"C{i:02d}": form for i, form in enumerate(forms_k2[t], start=1)}
        for t in taxa_k2
    }
    reps_k2 = {
        r.taxon_id: r
        for r in compute_child_conservatism_reports(
            forms_k2, taxon_order=taxa_k2, concept_forms_by_taxon=cf_k2
        )
    }
    assert reps_k2["CONS"].recommended_witness is True
    assert reps_k2["SYNC"].recommended_witness is False
    assert reps_k2["CONS"].conservatism_score > reps_k2["SYNC"].conservatism_score

    # Case 4: K=3 (1 CONS + 1 SYNC + 1 APOC) — CONS ranks #1, SYNC gets NO false coda_erosion from APOC
    taxa_k3 = ("CONS", "SYNC", "APOC")
    forms_k3 = {
        "CONS": cons_contrastive,
        "SYNC": sync_contrastive,
        "APOC": apoc_contrastive,
    }
    cf_k3 = {
        t: {f"C{i:02d}": form for i, form in enumerate(forms_k3[t], start=1)}
        for t in taxa_k3
    }
    reps_k3 = {
        r.taxon_id: r
        for r in compute_child_conservatism_reports(
            forms_k3, taxon_order=taxa_k3, concept_forms_by_taxon=cf_k3
        )
    }
    assert reps_k3["CONS"].recommended_witness is True
    assert reps_k3["CONS"].conservatism_score > reps_k3["SYNC"].conservatism_score
    assert reps_k3["CONS"].conservatism_score > reps_k3["APOC"].conservatism_score
    assert "coda_erosion" not in reps_k3["SYNC"].erosion_flags
    assert "vowel_apocope" in reps_k3["APOC"].erosion_flags

    # Case 5 (positive controls): genuine uniform ('i') and echo-vowel medial anaptyxis ARE penalized
    anap_echo = [
        f[:3] + (f[1],) + f[3:]  # copies preceding syllable vowel into CC cluster
        for f in sync_i
    ]
    for label, anap_forms in (("fixed_i", cons_i_sync), ("echo_v", anap_echo)):
        taxa_anap = ("C1", "C2", "ANAP")
        forms_anap = {"C1": sync_i, "C2": sync_i, "ANAP": anap_forms}
        cf_anap = {
            t: {f"C{i:02d}": form for i, form in enumerate(forms_anap[t], start=1)}
            for t in taxa_anap
        }
        reps_anap = {
            r.taxon_id: r
            for r in compute_child_conservatism_reports(
                forms_anap, taxon_order=taxa_anap, concept_forms_by_taxon=cf_anap
            )
        }
        assert reps_anap["ANAP"].recommended_witness is False, f"{label} ANAP should not win"
        assert reps_anap["C1"].conservatism_score > reps_anap["ANAP"].conservatism_score, label


def test_fix6_proto_tai_parallel_conditioned_tone_split_is_advisory_and_explicit_tone_rule_clears_it() -> None:
    """Proto-Tai/Sinitic Yin-Yang parallel onset-voicing split across ALL daughters emits advisory (KEEP proto-tone)."""
    # Both daughters split *A independently by onset voicing (no shared reflex in either column!)
    concepts: dict[str, dict[str, tuple[str, ...]]] = {}
    vl_onsets = ["p", "t", "k", "p", "t", "k"]
    vd_onsets = ["b", "d", "g", "b", "d", "g"]
    vowels = ["a", "i", "u", "a", "i", "u"]
    for idx in range(6):
        concepts[f"C{idx+1:02d}"] = {
            "TAI_A": (vl_onsets[idx], vowels[idx], "⁵⁵"),
            "TAI_B": (vl_onsets[idx], vowels[idx], "³⁵"),
        }
    for idx in range(6):
        concepts[f"C{idx+7:02d}"] = {
            "TAI_A": (vd_onsets[idx], vowels[idx], "²¹"),
            "TAI_B": (vd_onsets[idx], vowels[idx], "¹³"),
        }

    ws = _make_ws("fix6_proto_tai", ("TAI_A", "TAI_B"), concepts)
    dos = survey_node_dossier(
        SurveyNodeDossierArgs(node_id="Root", aligner_kind="syllable_tier"),
        ws,
        "call_dos",
    )
    tone_pats = [
        p.pattern_id
        for p in dos.disagreeing_patterns
        if any(seg in {"⁵⁵", "³⁵", "²¹", "¹³"} for seg in p.reflexes if seg)
    ]
    assert len(tone_pats) == 2

    asm = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(
            node_id="Root",
            aligner_kind="syllable_tier",
            shared_claims=tuple(
                WorkspaceSharedClaimSpec(
                    pattern_id=pid,
                    proto_segment="³³",
                    confidence=0.95,
                    rationale="Reconstruct single Proto-Tai Tone A before Yin-Yang split.",
                )
                for pid in tone_pats
            ),
        ),
        ws,
        "call_asm",
    )
    commit_node_proto_lexicon(
        CommitNodeProtoLexiconArgs(
            rationale="Commit single-tone Proto-Tai Root.",
            node_id="Root",
            hypothesis_id=asm.hypothesis_id,
        ),
        ws,
        "call_commit",
    )
    rep = evaluate_real_run_substance_v2(ws)
    pros_findings = [
        f for f in rep.findings if f.check_kind == "unconditioned_prosodic_merger"
    ]
    assert len(pros_findings) >= 1
    assert all(f.severity == "advisory" for f in pros_findings)
    assert all("KEEP single proto-tone" in f.remediation for f in pros_findings)

    # Adding an explicit-tone rule on default tier="segmental" recognizes outgoing prosodic rule!
    edit_branch_rules(
        EditBranchRulesArgs(
            rationale="Add explicit tone shift on default segmental tier.",
            parent_id="Root",
            child_id="TAI_A",
            action="append",
            rules=(
                OrderedSoundRuleSpec(
                    rule_id="r1",
                    dsl="³³ > ⁵⁵",
                    rationale="Explicit tone shift on default segmental tier.",
                ),
            ),
        ),
        ws,
        "call_rule",
    )
    rep_after = evaluate_real_run_substance_v2(ws)
    assert not any(
        f.check_kind == "unconditioned_prosodic_merger" for f in rep_after.findings
    )


def test_fix7_taxon_has_explicit_stress_polysyllabic_50pct_threshold() -> None:
    """Incidental stress leakage (20% of polysyllables) returns False; systematic (>=50%) returns True."""
    concepts: dict[str, dict[str, tuple[str, ...]]] = {}
    for i in range(1, 11):
        concepts[f"C{i:02d}"] = {
            "L_FULL": ("p", "ˈa", "t", "a"),
            "L_LEAK": ("p", "ˈa", "t", "a") if i <= 2 else ("p", "a", "t", "a"),
            "L_MONO_HEAVY": (
                ("p", "ˈa", "t", "a") if i <= 3 else ("p", "a", "t")
            ),
        }
    ws = _make_ws("fix7_stress", ("L_FULL", "L_LEAK", "L_MONO_HEAVY"), concepts)
    assert taxon_has_explicit_stress(ws, "L_FULL") is True
    assert taxon_has_explicit_stress(ws, "L_LEAK") is False
    # 3/3 polysyllabic forms are stressed even though 7/10 forms are unstressed monosyllables -> True!
    assert taxon_has_explicit_stress(ws, "L_MONO_HEAVY") is True


# =============================================================================
# Subsystem C — Fixes 8 & 9: Prosodic Screening & Topology / Rooting
# =============================================================================


def test_fix8_prosodic_screening_edge_restriction_and_syllable_position_tags() -> None:
    """@prev_vowel/@next_vowel restrict to eligible non-edge syllables and @initial_syllable/@stressed fire cleanly."""
    # Trisyllabic words so @initial_syllable is distinct from not-@final_syllable!
    rows = [
        ("C01", ("p", "ˈaː", "t", "u", "k", "i"), ("p", "a", "t", "u", "k", "i")),
        ("C02", ("t", "ˈaː", "k", "i", "m", "u"), ("t", "a", "k", "i", "m", "u")),
        ("C03", ("k", "ˈaː", "m", "u", "n", "i"), ("k", "a", "m", "u", "n", "i")),
        ("C04", ("m", "ˈaː", "n", "i", "l", "u"), ("m", "a", "n", "i", "l", "u")),
        ("C05", ("s", "ˈaː", "l", "u", "p", "i"), ("s", "a", "l", "u", "p", "i")),
        ("C06", ("p", "i", "t", "a", "k", "u"), ("p", "i", "t", "a", "k", "u")),
        ("C07", ("t", "i", "k", "a", "m", "u"), ("t", "i", "k", "a", "m", "u")),
        ("C08", ("k", "i", "m", "a", "n", "u"), ("k", "i", "m", "a", "n", "u")),
        ("C09", ("m", "i", "n", "a", "l", "u"), ("m", "i", "n", "a", "l", "u")),
        ("C10", ("s", "i", "l", "a", "p", "u"), ("s", "i", "l", "a", "p", "u")),
    ]
    lex1 = LanguageLexicon(
        variety_id="L1",
        name="L1",
        forms=tuple(
            LexicalForm(
                form_id=f"L1:{cid}:1",
                variety_id="L1",
                concept_id=cid,
                segments=s1,
                cognate_set_id=cid,
                provenance=FormProvenance(dataset_id="fix8", source_form_id=f"L1:{cid}"),
            )
            for cid, s1, _ in rows
        ),
    )
    lex2 = LanguageLexicon(
        variety_id="L2",
        name="L2",
        forms=tuple(
            LexicalForm(
                form_id=f"L2:{cid}:1",
                variety_id="L2",
                concept_id=cid,
                segments=s2,
                cognate_set_id=cid,
                provenance=FormProvenance(dataset_id="fix8", source_form_id=f"L2:{cid}"),
            )
            for cid, _, s2 in rows
        ),
    )
    aln_map, _ = evidence_map(
        (lex1, lex2),
        SyllableTierAligner(),
        evidence_contract_version=UNITS_V3_CONTRACT_VERSION,
    )
    assocs = prosodic_context_association_pairs(aln_map, columns=("L1", "L2"), min_support=2)
    assert assocs
    # Must NOT emit spurious @prev_vowel alert on word-initial stressed vowels!
    assert not any(a.condition.startswith("@prev_vowel:") for a in assocs)
    assert any(
        a.tier == "vowel" and a.condition in {"@initial_syllable", "@stressed"}
        for a in assocs
    )


def test_fix9_boundary_invariant_and_single_outgroup_downweight() -> None:
    """'#' is never in MORPHOLOGICAL_BOUNDARY_TOKENS; single-outgroup patterns downweight 0.25x only when |outgroup| >= 2."""
    assert "#" not in MORPHOLOGICAL_BOUNDARY_TOKENS

    # 4 taxa: clade (A, B), outgroup (C, D).
    # Concepts C01..C04 are attested ONLY in A, B, C (D missing!) where A,B=tʃ vs C=k -> 1 of 2 outgroups!
    # Concepts C05..C08 are attested in all 4 taxa where A,B=p vs C,D=p (invariant) except C05..C08 A,B=f vs C,D=p -> 2 of 2 outgroups!
    concepts: dict[str, dict[str, tuple[str, ...]]] = {}
    for i in range(1, 6):
        concepts[f"C{i:02d}"] = {
            "A": ("tʃ", "a", "m", "a"),
            "B": ("tʃ", "a", "m", "a"),
            "C": ("k", "a", "m", "a"),
        }
    for i in range(6, 11):
        concepts[f"C{i:02d}"] = {
            "A": ("f", "u", "n", "a"),
            "B": ("f", "u", "n", "a"),
            "C": ("p", "u", "n", "a"),
            "D": ("p", "u", "n", "a"),
        }
    ws = _make_ws("fix9_c3a", ("A", "B", "C", "D"), concepts)
    propose_clade(
        ws,
        parent_id="Root",
        proposed_node_id="Clade_AB",
        children=("A", "B"),
        rationale="Test single-outgroup downweighting.",
    )
    cc = run_clade_consistency(ws, node_id="Clade_AB")
    syns = cc["consistent_synapomorphies"]
    unpol = [s for s in syns if s.get("unpolarized_single_outgroup")]
    pol = [s for s in syns if not s.get("unpolarized_single_outgroup")]
    assert len(unpol) >= 1 and len(pol) >= 1
    assert unpol[0]["weighted_specificity"] < pol[0]["weighted_specificity"]

    # When len(outgroup) == 1 (3-taxon family: Clade_AB vs single outgroup C), keep full weight (NOT flagged unpolarized)!
    concepts_3 = {
        f"C{i:02d}": {
            "A": ("f", "u", "n", "a"),
            "B": ("f", "u", "n", "a"),
            "C": ("p", "u", "n", "a"),
        }
        for i in range(1, 11)
    }
    ws3 = _make_ws("fix9_c3a_3tax", ("A", "B", "C"), concepts_3)
    propose_clade(
        ws3,
        parent_id="Root",
        proposed_node_id="Clade_AB",
        children=("A", "B"),
        rationale="Basal 2-way split with 1 outgroup.",
    )
    cc3 = run_clade_consistency(ws3, node_id="Clade_AB")
    assert cc3["consistent_synapomorphies"]
    assert all(
        not s.get("unpolarized_single_outgroup")
        for s in cc3["consistent_synapomorphies"]
    )


def test_fix9_polytomy_areal_wave_monophyly_guard_and_scaled_ambiguity() -> None:
    """An areal o>u merger spanning paraphyletic branches of a polytomy must NOT grant split_edge fake polarized credit."""
    # 6 taxa in a flat polytomy Root(L1, L2, L3, L4, L5, L6):
    # Areal wave o>u hit {L1, L3, L4, L5}, while BOTH L2 and L6 retain o vs u!
    # Neither split_edge:Root->L2 nor promote_node:Root makes {L1,L3,L4,L5} monophyletic excluding {L2,L6}.
    base_words = [
        ("p", "o", "t", "a"),
        ("p", "u", "t", "a"),
        ("k", "o", "m", "a"),
        ("k", "u", "m", "a"),
        ("t", "o", "n", "a"),
        ("t", "u", "n", "a"),
        ("s", "o", "l", "a"),
        ("s", "u", "l", "a"),
        ("m", "o", "p", "a"),
        ("m", "u", "p", "a"),
    ]
    concepts: dict[str, dict[str, tuple[str, ...]]] = {}
    for idx, w in enumerate(base_words, start=1):
        merged_w = tuple("u" if tok == "o" else tok for tok in w)
        concepts[f"C{idx:02d}"] = {
            "L1": merged_w,
            "L2": w,
            "L3": merged_w,
            "L4": merged_w,
            "L5": merged_w,
            "L6": w,
        }
    ws = _make_ws("fix9_c3b_areal", ("L1", "L2", "L3", "L4", "L5", "L6"), concepts)
    diag = diagnose_root_asymmetries(ws, max_candidates=10)
    by_id = {c["candidate_id"]: c for c in diag["ranked_candidates"]}
    assert by_id["split_edge:Root->L2"]["merger_asymmetry_score"] == 0.0
    assert by_id["promote_node:Root"]["merger_asymmetry_score"] == 0.0
    assert by_id["promote_node:Root"]["impossible_unconditioned_split_count"] == 0
    assert diag["is_root_ambiguous"] is True


def test_fix4_sparse_secondary_coda_and_medial_anaptyxis_guards() -> None:
    """5% secondary codas do NOT stamp coda_erosion onto open-syllable sisters; medial anaptyxis gets zero length bonus."""
    # Open-syllable family where L_ANAP inserted medial -i- breaking C_C clusters (anaptyxis)
    # and L_SPARSE has only 1/12 (8%) consonant-final word.
    base = [
        ("p", "a", "m", "l", "a"),
        ("k", "i", "t", "r", "a"),
        ("t", "u", "n", "k", "i"),
        ("s", "a", "l", "p", "u"),
        ("m", "e", "r", "t", "a"),
        ("n", "o", "k", "l", "i"),
        ("p", "u", "s", "k", "a"),
        ("k", "a", "m", "p", "u"),
        ("t", "i", "l", "k", "a"),
        ("s", "u", "n", "t", "a"),
        ("m", "a", "p", "l", "i"),
        ("n", "i", "k", "t", "u"),
    ]
    anap = [(*w[:3], "i", *w[3:]) for w in base]  # Ø > i / C _ C on 100% of stems!
    sparse_coda = list(base)
    sparse_coda[0] = ("p", "a", "m", "l", "a", "t")  # 1/12 = 8.3% coda rate

    forms_by_taxon = {"CONS_A": base, "CONS_B": base, "L_ANAP": anap, "L_SPARSE": sparse_coda}
    concept_forms = {
        tid: {f"C{i:02d}": form for i, form in enumerate(flist, start=1)}
        for tid, flist in forms_by_taxon.items()
    }
    reps = compute_child_conservatism_reports(
        forms_by_taxon,
        taxon_order=("L_ANAP", "L_SPARSE", "CONS_A", "CONS_B"),
        concept_forms_by_taxon=concept_forms,
    )
    by_id = {r.taxon_id: r for r in reps}
    assert "coda_erosion" not in by_id["CONS_A"].erosion_flags
    assert "coda_erosion" not in by_id["CONS_B"].erosion_flags
    assert by_id["L_ANAP"].recommended_witness is False
    assert by_id["CONS_A"].conservatism_score > by_id["L_ANAP"].conservatism_score


def test_fix5_eroding_residue_witness_blocking_requires_structural_flag_and_score_gap() -> None:
    """Non-structural contrast_collapse alone is advisory (non-blocking), while structural coda_erosion + gap >= 0.50 blocks."""
    # Structural coda_erosion fixture: CONS keeps rich -p/-t/-k/-m/-n/-s codas, ERO drops all codas!
    codas = ["p", "t", "k", "m", "n", "s", "l", "r", "p", "t", "k", "m"]
    onsets = ["p", "t", "k", "m", "n", "s", "l", "r", "b", "d", "g", "w"]
    vowels = ["a", "i", "u", "e", "o", "a", "i", "u", "e", "o", "a", "i"]
    concepts_struct = {
        f"C{i+1:02d}": {
            "CONS": (onsets[i], vowels[i], codas[i]),
            "ERO": (onsets[i], vowels[i]),
        }
        for i in range(12)
    }
    ws_s = _make_ws("fix5_structural", ("CONS", "ERO"), concepts_struct)
    asm_s = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(node_id="Root", residue_witness_child_id="ERO"),
        ws_s,
        "call_s",
    )
    commit_node_proto_lexicon(
        CommitNodeProtoLexiconArgs(
            rationale="Commit structurally eroding coda-loss witness ERO.",
            node_id="Root",
            hypothesis_id=asm_s.hypothesis_id,
        ),
        ws_s,
        "call_cs",
    )
    rep_s = evaluate_real_run_substance_v2(ws_s)
    erod_s = [f for f in rep_s.findings if f.check_kind == "eroding_residue_witness"]
    assert any(f.severity == "blocking" for f in erod_s)

    # Non-structural contrast_collapse only (open syllables, same length, merged vowels only) -> advisory!
    concepts_coll = {
        f"C{i+1:02d}": {
            "CONS": (onsets[i], vowels[i], onsets[(i + 1) % 12], vowels[(i + 2) % 12]),
            "MERGED": (
                onsets[i],
                "a" if vowels[i] in {"a", "o", "e"} else "i",
                onsets[(i + 1) % 12],
                "a" if vowels[(i + 2) % 12] in {"a", "o", "e"} else "i",
            ),
        }
        for i in range(12)
    }
    ws_c = _make_ws("fix5_nonstructural", ("CONS", "MERGED"), concepts_coll)
    asm_c = workspace_test_proto_assembly(
        WorkspaceTestProtoAssemblyArgs(node_id="Root", residue_witness_child_id="MERGED"),
        ws_c,
        "call_c",
    )
    commit_node_proto_lexicon(
        CommitNodeProtoLexiconArgs(
            rationale="Commit non-structurally merged witness MERGED.",
            node_id="Root",
            hypothesis_id=asm_c.hypothesis_id,
        ),
        ws_c,
        "call_cc",
    )
    rep_c = evaluate_real_run_substance_v2(ws_c)
    erod_c = [f for f in rep_c.findings if f.check_kind == "eroding_residue_witness"]
    assert all(f.severity == "advisory" for f in erod_c)


def test_fix9_c2_tone_skipping_penultimate_stress_and_cross_taxon_onset_voicing() -> None:
    """diagnose_root_asymmetries detects penultimate-stressed lengthening (even with unstressed sisters) and cross-taxon onset registrogenesis."""
    # Part A: L1 lengthens penultimate stressed vowels (`a > aː / @stressed`) while L2..L4 have unstressed `a`.
    concepts_str: dict[str, dict[str, tuple[str, ...]]] = {}
    onsets = ["p", "t", "k", "m", "n", "s", "l", "r", "w", "j", "b", "d"]
    for i in range(12):
        o1, o2, o3 = onsets[i], onsets[(i + 3) % 12], onsets[(i + 6) % 12]
        # Trisyllable: BOTH initial `a` and penultimate `ˈaː` sit in coarse C_C context,
        # separated ONLY by penultimate syllable / stress (which L2..L4 do not transcribe)!
        concepts_str[f"C{i+1:02d}"] = {
            "L1": (o1, "a", o2, "ˈaː", o3, "i"),
            "L2": (o1, "a", o2, "a", o3, "i"),
            "L3": (o1, "a", o2, "a", o3, "i"),
            "L4": (o1, "a", o2, "a", o3, "i"),
        }
    ws_str = _make_ws("fix9_penult_stress", ("L1", "L2", "L3", "L4"), concepts_str)
    diag_str = diagnose_root_asymmetries(ws_str)
    l1_mergers = [
        m for m in diag_str["detected_merger_pairs"]
        if m["distinguishing_taxa"] == ["L1"] and set(m["distinguished_reflexes"]) == {"a", "aː"}
    ]
    assert l1_mergers, f"Expected L1 a/aː pair in {diag_str['detected_merger_pairs']}"
    assert all(m["is_conditioned_split"] for m in l1_mergers), f"Expected conditioned split, got {l1_mergers}"
    l1_cand = next(c for c in diag_str["ranked_candidates"] if c["candidate_id"] == "split_edge:Root->L1")
    assert l1_cand["merger_asymmetry_score"] == 0.0

    # Part B: N01 (L1, L2) underwent registrogenesis (voiceless -> ⁵¹, voiced -> ³¹) AND devoiced stops (b/d/g > p/t/k),
    # while conservative sisters (L3, L4) kept voiced vs voiceless stops and single tone ²¹!
    # Cross-taxon onset_voicing_column MUST still detect the onset-voicing conditioning!
    concepts_reg: dict[str, dict[str, tuple[str, ...]]] = {}
    vl = ["p", "t", "k", "p", "t", "k"]
    vd = ["b", "d", "g", "b", "d", "g"]
    vows = ["a", "i", "u", "e", "o", "a"]
    for i in range(6):
        concepts_reg[f"C{i+1:02d}"] = {
            "L1": (vl[i], vows[i], "⁵¹"),
            "L2": (vl[i], vows[i], "⁵¹"),
            "L3": (vl[i], vows[i], "²¹"),
            "L4": (vl[i], vows[i], "²¹"),
        }
    for i in range(6):
        concepts_reg[f"C{i+7:02d}"] = {
            "L1": (vl[i], vows[i], "³¹"),  # stop devoiced in L1!
            "L2": (vl[i], vows[i], "³¹"),  # stop devoiced in L2!
            "L3": (vd[i], vows[i], "²¹"),  # voicing retained in L3!
            "L4": (vd[i], vows[i], "²¹"),  # voicing retained in L4!
        }
    ws_reg = _make_ws("fix9_registrogenesis", ("L1", "L2", "L3", "L4"), concepts_reg)
    diag_reg = diagnose_root_asymmetries(ws_reg)
    reg_mergers = [
        m for m in diag_reg["detected_merger_pairs"]
        if m["merged_reflex"] == "²¹" and set(m["distinguished_reflexes"]) == {"⁵¹", "³¹"}
    ]
    assert reg_mergers, f"Expected registrogenesis tone pair, got {diag_reg['detected_merger_pairs']}"
    assert all(
        m["is_conditioned_split"] and (m["conditioning_view"] or "").startswith("onset_voicing")
        for m in reg_mergers
    ), f"Expected onset_voicing conditioning despite L1/L2 devoicing, got {reg_mergers}"


# =============================================================================
# Subsystem D — Fix 10: Rule Extension Similarity
# =============================================================================


def test_fix10_rule_extension_similarity_blocks_disjoint_concrete_rules() -> None:
    """Disjoint non-empty concrete triples return 0.0; concept fallback applies strictly to abstract/tonogenesis ops."""
    # Opposite-polarity concrete segmental rules on identical concepts -> MUST be 0.0!
    assert (
        _rule_extension_similarity(
            frozenset({("C01", "aː", "a"), ("C02", "aː", "a")}),
            frozenset({("C01", "a", "aː"), ("C02", "a", "aː")}),
            frozenset({"C01", "C02"}),
            frozenset({"C01", "C02"}),
            "substitute",
            "substitute",
        )
        == 0.0
    )
    # Concrete inferred substitute vs empty-ext abstract substitute -> MUST be 0.0!
    assert (
        _rule_extension_similarity(
            frozenset({("C01", "e", "ɯ")}),
            frozenset(),
            frozenset({"C01"}),
            frozenset({"C01"}),
            "substitute",
            "substitute",
        )
        == 0.0
    )
    # Both empty-ext abstract rules with same op -> concept Dice fallback still works!
    assert _rule_extension_similarity(
        frozenset(),
        frozenset(),
        frozenset({"C01", "C02"}),
        frozenset({"C01", "C02", "C03"}),
        "substitute",
        "substitute",
    ) == pytest.approx(0.8)
    # Tonogenesis/registrogenesis ops with one empty ext -> concept Dice fallback still works!
    assert _rule_extension_similarity(
        frozenset(),
        frozenset({("C01", "p", "Ø")}),
        frozenset({"C01", "C02"}),
        frozenset({"C01", "C02"}),
        "tonogenesis_coda",
        "tonogenesis_coda",
    ) == pytest.approx(1.0)
    assert _rule_extension_similarity(
        frozenset({("C01", "b", "p")}),
        frozenset(),
        frozenset({"C01", "C02"}),
        frozenset({"C01", "C02"}),
        "registrogenesis_onset",
        "registrogenesis_onset",
    ) == pytest.approx(1.0)
