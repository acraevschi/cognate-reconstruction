"""Dedicated regression & linguistic-invariant tests for Bucket C heuristics and outliers.

Covers:
- Fix A (``phonology/conservatism.py``): Distinguishing apocope-exposed pseudo-codas
  from genuine coda erosion (deletion & neutralization), plus verification on
  ``SYNTH_5LANG_BLIND_070`` ``Proto_B = (L02, L04)``.
- Fix B (``workspace/topology.py`` ``diagnose_root_asymmetries``): Conditioned-split
  discounting on merger pairs, single-leaf merger/deletion polarity neutrality, and
  single-taxon uniform word-edge vowel paragoge/apocope symmetry, plus verification
  on ``SYNTH_5LANG_BLIND_070`` ``(Proto_North(L01,L03,L05), Proto_South(L02,L04))``.
- Fix C (``workspace/cognacy.py`` ``inspect_cognate_candidates``): Separating
  donor-corroborated / singleton-substrate loans from uncorroborated lexical-replacement
  coinages/compounds, ranking donor-corroborated loans ahead of non-loan singletons,
  and filtering degenerate 1-segment reconstructed proto stubs from cross-concept shifts
  and spurious forward mismatches.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from cognate_reconstruction.agent.tools.node_assembly_tools import (
    SurveyNodeDossierArgs,
    survey_node_dossier,
)
from cognate_reconstruction.ingestion.synthphylo import load_synthphylo_solver_input
from cognate_reconstruction.phonology.conservatism import compute_child_conservatism_reports
from cognate_reconstruction.schemas.wordlist_input import InputForm, TaxonSpec, WordlistInput
from cognate_reconstruction.schemas.workspace import NodeProtoLexiconState, OrderedSoundRule
from cognate_reconstruction.workspace.cognacy import (
    edit_cognate_clusters,
    inspect_cognate_candidates,
)
from cognate_reconstruction.workspace.state import FamilyWorkspace
from cognate_reconstruction.workspace.topology import diagnose_root_asymmetries, propose_clade

SYNTH_5LANG_SOLVER_DIR = Path(
    "/Users/acraev/Work/cognate-reconstruction/runs/unsloth_inkling_5lang/"
    "SYNTH_5LANG_BLIND_070/solver_input"
)
SYNTH_5LANG_RUN9_CKPT = Path(
    "/Users/acraev/Work/cognate-reconstruction/runs/unsloth_inkling_5lang/"
    "run9_gemini_helium_medium/checkpoint.json"
)


# =============================================================================
# Fix A — conservatism.py: Apocope-Induced Pseudo-Codas vs True Coda Erosion
# =============================================================================


def test_conservatism_apocope_pseudo_codas_do_not_penalize_vowel_retaining_sister() -> None:
    """Apocope (*puki/*tsalo > puk/tsal) exposes pseudo-codas; vowel-preserving sister wins."""
    proto_cvcv = (
        ("p", "u", "k", "i"),
        ("ts", "a", "l", "o"),
        ("k", "a", "n", "e"),
        ("m", "u", "b", "i"),
        ("n", "u", "k", "u"),
        ("t", "a", "l", "i"),
        ("b", "o", "d", "a"),
        ("m", "e", "r", "o"),
        ("s", "i", "p", "a"),
        ("l", "o", "g", "i"),
        ("d", "a", "m", "u"),
        ("r", "e", "t", "i"),
    )
    # Conservative keeps full CVCV; Apocopated drops final vowels exposing 10+ coda types!
    forms_by_taxon = {
        "Conservative": proto_cvcv,
        "Apocopated": tuple(w[:-1] for w in proto_cvcv),
    }
    reports = compute_child_conservatism_reports(
        forms_by_taxon, taxon_order=("Conservative", "Apocopated")
    )
    by_tid = {r.taxon_id: r for r in reports}

    assert "coda_erosion" not in by_tid["Conservative"].erosion_flags
    assert "vowel_apocope" in by_tid["Apocopated"].erosion_flags
    assert by_tid["Conservative"].mean_vowel_count == pytest.approx(2.0)
    assert by_tid["Apocopated"].mean_vowel_count == pytest.approx(1.0)
    assert by_tid["Conservative"].mean_consonant_count == pytest.approx(2.0)
    assert by_tid["Apocopated"].mean_consonant_count == pytest.approx(2.0)
    assert by_tid["Conservative"].conservatism_score > by_tid["Apocopated"].conservatism_score
    assert by_tid["Conservative"].recommended_witness is True
    assert by_tid["Apocopated"].recommended_witness is False


def test_conservatism_partial_apocope_still_prefers_vowel_retaining_sister() -> None:
    """Partial final-vowel apocope (~50% of words) still favors the vowel-retaining sister."""
    proto_cvcv = (
        ("p", "u", "k", "i"),
        ("t", "a", "l", "i"),
        ("k", "a", "n", "i"),
        ("m", "u", "b", "i"),
        ("n", "u", "r", "i"),
        ("s", "o", "m", "i"),
        ("b", "a", "d", "a"),
        ("l", "e", "g", "a"),
        ("r", "o", "t", "a"),
        ("d", "a", "p", "a"),
        ("g", "o", "s", "a"),
        ("m", "a", "k", "a"),
    )
    # High-vowel apocope deletes -i (6/12 words) while keeping -a (6/12 words).
    partial_apoc = tuple(w[:-1] if w[-1] == "i" else w for w in proto_cvcv)
    reports = compute_child_conservatism_reports(
        {"Retaining": proto_cvcv, "HighVApoc": partial_apoc},
        taxon_order=("Retaining", "HighVApoc"),
    )
    by_tid = {r.taxon_id: r for r in reports}

    assert "coda_erosion" not in by_tid["Retaining"].erosion_flags
    assert "vowel_apocope" in by_tid["HighVApoc"].erosion_flags
    assert by_tid["Retaining"].conservatism_score > by_tid["HighVApoc"].conservatism_score
    assert by_tid["Retaining"].recommended_witness is True


def test_conservatism_true_coda_deletion_still_flags_coda_erosion_and_picks_cvc() -> None:
    """True coda deletion (*puk/*kan/*tal > pu/ka/ta) MUST still flag coda_erosion on CV."""
    proto_cvc = (
        ("p", "u", "k"),
        ("k", "a", "n"),
        ("t", "a", "l"),
        ("m", "i", "p"),
        ("r", "o", "t"),
        ("s", "a", "m"),
        ("b", "e", "r"),
        ("l", "u", "g"),
        ("n", "o", "d"),
        ("d", "a", "s"),
    )
    forms_by_taxon = {
        "CVC_Retaining": proto_cvc,
        "CV_Eroded": tuple(w[:-1] for w in proto_cvc),
    }
    reports = compute_child_conservatism_reports(
        forms_by_taxon, taxon_order=("CVC_Retaining", "CV_Eroded")
    )
    by_tid = {r.taxon_id: r for r in reports}

    assert "coda_erosion" in by_tid["CV_Eroded"].erosion_flags
    assert "vowel_apocope" not in by_tid["CV_Eroded"].erosion_flags
    assert "coda_erosion" not in by_tid["CVC_Retaining"].erosion_flags
    assert by_tid["CVC_Retaining"].mean_vowel_count == pytest.approx(1.0)
    assert by_tid["CV_Eroded"].mean_vowel_count == pytest.approx(1.0)
    assert by_tid["CVC_Retaining"].mean_consonant_count > by_tid["CV_Eroded"].mean_consonant_count
    assert by_tid["CVC_Retaining"].conservatism_score > by_tid["CV_Eroded"].conservatism_score
    assert by_tid["CVC_Retaining"].recommended_witness is True
    assert by_tid["CV_Eroded"].recommended_witness is False


@pytest.mark.skipif(
    not SYNTH_5LANG_SOLVER_DIR.exists(),
    reason="Real SYNTH_5LANG_BLIND_070 benchmark fixture not present on disk.",
)
def test_conservatism_real_synth_5lang_blind_070_proto_b_prefers_l02_over_apocopated_l04() -> None:
    """Real benchmark gate: on SYNTH_5LANG_BLIND_070 Proto_B=(L02, L04), L02 beats L04 cleanly."""
    wl = load_synthphylo_solver_input(SYNTH_5LANG_SOLVER_DIR)

    # 1. Direct conservatism report on (L02, L04)
    forms_pair: dict[str, list[tuple[str, ...]]] = {"L02": [], "L04": []}
    for form in wl.forms:
        if form.taxon_id in forms_pair:
            forms_pair[form.taxon_id].append(form.segments)
    direct = {
        r.taxon_id: r
        for r in compute_child_conservatism_reports(forms_pair, taxon_order=("L02", "L04"))
    }
    assert "coda_erosion" not in direct["L02"].erosion_flags
    assert "vowel_apocope" in direct["L04"].erosion_flags
    assert direct["L02"].conservatism_score > direct["L04"].conservatism_score
    assert direct["L02"].recommended_witness is True
    assert direct["L04"].recommended_witness is False

    # 2. Full survey_node_dossier(Proto_B=(L02, L04)) with alignment correspondence tuples
    ws = FamilyWorkspace(wl)
    propose_clade(
        ws,
        rationale="Group L02 and L04 as Proto_B to verify witness conservatism.",
        parent_id="Root",
        children=("L02", "L04"),
        proposed_node_id="Proto_B",
    )
    dossier = survey_node_dossier(SurveyNodeDossierArgs(node_id="Proto_B"), ws, "call-proto-b")
    by_tid = {r.taxon_id: r for r in dossier.conservatism_reports}
    assert "coda_erosion" not in by_tid["L02"].erosion_flags
    assert "vowel_apocope" in by_tid["L04"].erosion_flags
    assert by_tid["L02"].conservatism_score > by_tid["L04"].conservatism_score
    assert by_tid["L02"].recommended_witness is True
    assert by_tid["L04"].recommended_witness is False


# =============================================================================
# Fix B — topology.py (diagnose_root_asymmetries): Conditioned Split & Paragoge
# =============================================================================


def test_diagnose_root_asymmetries_discounts_conditioned_split_and_single_taxon_paragoge() -> None:
    """Conditioned i > e / _ C + uniform single-taxon paragoge Ø > i / C _ # must not hijack root."""
    # True tree: Root -> (Clade_AB(A, B), Clade_CD(C, D))
    # - Clade_AB: shared unconditioned p > f (natural lenition)
    # - D alone:
    #   (1) uniform word-final paragoge Ø > i / C _ # on 8 consonant-final stems
    #   (2) conditioned closed-syllable lowering i > e / _ C on 8 stems (retaining i / _ # on 8 stems),
    #       plus 1 irregular exception where D has i before C so coarse context signatures still overlap!
    concept_specs: list[tuple[str, tuple[str, ...], bool]] = []
    # 8 C-final stems where D adds uniform paragogic -i (Ø > i / C _ #)
    for idx, (c1, v1, c2) in enumerate(
        (
            ("p", "a", "n"),
            ("p", "o", "l"),
            ("p", "u", "m"),
            ("p", "a", "r"),
            ("k", "a", "n"),
            ("k", "o", "l"),
            ("m", "a", "r"),
            ("s", "a", "l"),
        ),
        start=1,
    ):
        concept_specs.append((f"PAR{idx:02d}", (c1, v1, c2), False))

    # 8 stems with word-final -i (D retains i / _ #)
    for idx, (c1, v1, c2) in enumerate(
        (
            ("m", "a", "l"),
            ("n", "a", "r"),
            ("l", "o", "m"),
            ("s", "a", "n"),
            ("t", "a", "l"),
            ("k", "o", "n"),
            ("m", "o", "r"),
            ("n", "u", "l"),
        ),
        start=1,
    ):
        concept_specs.append((f"FIN{idx:02d}", (c1, v1, c2, "i"), False))

    # 8 stems with pre-consonantal i (D lowers i > e / _ C)
    for idx, (c1, c2, v2) in enumerate(
        (
            ("m", "l", "a"),
            ("n", "r", "a"),
            ("l", "m", "o"),
            ("s", "n", "a"),
            ("t", "l", "o"),
            ("k", "n", "a"),
            ("m", "r", "u"),
            ("n", "l", "a"),
        ),
        start=1,
    ):
        concept_specs.append((f"PRE{idx:02d}", (c1, "i", c2, v2), False))

    # 1 irregular/loan exception with pre-consonantal i preserved in D (breaks strict disjointness!)
    concept_specs.append(("EXC01", ("r", "i", "l", "a"), True))

    forms: list[InputForm] = []
    for cid, stem, is_exc in concept_specs:
        ab_segs = tuple("f" if s == "p" else s for s in stem)
        c_segs = stem
        d_list = list(stem)
        if not is_exc:
            for pos in range(len(d_list) - 1):
                if d_list[pos] == "i" and d_list[pos + 1] not in {"a", "e", "i", "o", "u"}:
                    d_list[pos] = "e"
        if d_list[-1] not in {"a", "e", "i", "o", "u"}:
            d_list.append("i")
        d_segs = tuple(d_list)
        for tid, segs in (("A", ab_segs), ("B", ab_segs), ("C", c_segs), ("D", d_segs)):
            forms.append(
                InputForm(form_id=f"{tid}:{cid}:1", taxon_id=tid, concept_id=cid, segments=segs)
            )

    wl = WordlistInput(
        dataset_id="conditioned_split_paragoge_test",
        taxa=tuple(TaxonSpec(taxon_id=t) for t in ("A", "B", "C", "D")),
        concept_ids=tuple(c[0] for c in concept_specs),
        forms=tuple(forms),
    )
    ws = FamilyWorkspace(wl)
    propose_clade(
        ws,
        rationale="Group A and B based on shared p > f.",
        parent_id="Root",
        children=("A", "B"),
        proposed_node_id="Clade_AB",
    )
    propose_clade(
        ws,
        rationale="Group C and D as sister clade.",
        parent_id="Root",
        children=("C", "D"),
        proposed_node_id="Clade_CD",
    )

    diag = diagnose_root_asymmetries(ws)

    # 1. Conditioned {i, e} split in D MUST be flagged as conditioned (not an irreversible merger).
    ie_mergers = [
        m
        for m in diag["detected_merger_pairs"]
        if m["merged_reflex"] == "i" and set(m["distinguished_reflexes"]) == {"i", "e"}
    ]
    assert ie_mergers, f"Expected {{i, e}} pair to be inspected; got {diag['detected_merger_pairs']}"
    assert all(m["is_conditioned_split"] is True for m in ie_mergers)

    # 2. Uniform single-taxon final -i in D MUST be flagged paragoge/apocope-symmetric.
    d_paragoge = [
        lt
        for lt in diag["lost_trigger_witnesses"]
        if lt["preserved_taxa"] == ["D"] and "['i']" in lt["description"]
    ]
    assert d_paragoge, f"Expected D final-i witness; got {diag['lost_trigger_witnesses']}"
    assert all(lt["paragoge_apocope_symmetric"] is True for lt in d_paragoge)

    # 3. True basal root Clade_AB <-> Clade_CD MUST have 0 impossible splits & 0 lost-trigger violations,
    #    and MUST NOT be beaten by split_edge:Clade_CD->D!
    by_id = {c["candidate_id"]: c for c in diag["ranked_candidates"]}
    basal = by_id["split_edge:Clade_AB<->Clade_CD"]
    wrong_d = by_id["split_edge:Clade_CD->D"]
    assert basal["impossible_unconditioned_split_count"] == 0
    assert basal["lost_trigger_violations"] == []
    assert basal["total_asymmetry_score"] >= wrong_d["total_asymmetry_score"]
    assert diag["ranked_candidates"][0]["candidate_id"] == "split_edge:Clade_AB<->Clade_CD"


@pytest.mark.skipif(
    not SYNTH_5LANG_SOLVER_DIR.exists(),
    reason="Real SYNTH_5LANG_BLIND_070 benchmark fixture not present on disk.",
)
def test_diagnose_root_asymmetries_real_synth_5lang_blind_070_does_not_falsely_root_on_l02() -> None:
    """Real benchmark gate: Proto_North<->Proto_South ranks #1 with 0 impossible splits (not -98 pts behind L02)."""
    wl = load_synthphylo_solver_input(SYNTH_5LANG_SOLVER_DIR)
    ws = FamilyWorkspace(wl)
    propose_clade(
        ws,
        rationale="Group L01, L03, L05 as Proto_North.",
        parent_id="Root",
        children=("L01", "L03", "L05"),
        proposed_node_id="Proto_North",
    )
    propose_clade(
        ws,
        rationale="Group L02, L04 as Proto_South.",
        parent_id="Root",
        children=("L02", "L04"),
        proposed_node_id="Proto_South",
    )

    diag = diagnose_root_asymmetries(ws)
    by_id = {c["candidate_id"]: c for c in diag["ranked_candidates"]}
    basal = by_id["split_edge:Proto_North<->Proto_South"]
    l02_edge = by_id["split_edge:Proto_South->L02"]

    # Previously L02 beat Proto_North<->Proto_South by +98.48 pts with imp_split=1 on basal!
    assert basal["impossible_unconditioned_split_count"] == 0
    assert basal["lost_trigger_violations"] == []
    assert basal["total_asymmetry_score"] > l02_edge["total_asymmetry_score"] + 3.0
    assert diag["ranked_candidates"][0]["candidate_id"] == "split_edge:Proto_North<->Proto_South"

    # Verify both underlying forensic diagnostics fired accurately.
    ie_l02 = [
        m
        for m in diag["detected_merger_pairs"]
        if m["distinguishing_taxa"] == ["L02"] and set(m["distinguished_reflexes"]) == {"i", "e"}
    ]
    assert ie_l02 and all(m["is_conditioned_split"] is True for m in ie_l02)
    l02_par = [
        lt
        for lt in diag["lost_trigger_witnesses"]
        if lt["preserved_taxa"] == ["L02"] and len(lt["deleted_taxa"]) >= 2
    ]
    assert l02_par and all(lt["paragoge_apocope_symmetric"] is True for lt in l02_par)


# =============================================================================
# Fix C — cognacy.py (inspect_cognate_candidates): Loans vs Lexical Replacements
# =============================================================================


def test_inspect_cognate_candidates_separates_loans_from_coinages_and_filters_stub_protos() -> None:
    """Donor-corroborated loans rank ahead of coinages; coinages never get check_loan_stratum; 1-seg stubs filtered."""
    # Build 36 concepts across 3 taxa (L01, L02, L03) with Proto_BC(L02, L03):
    # - Root -> L01: t > ts (so 'ts' is frequent in L01, absent natively in L02/L03)
    # - Root -> Proto_BC: p > f
    # - Proto_BC -> L02: k > x, V > Ø / _ # (final vowel apocope)
    # - Proto_BC -> L03: (conservative inside Proto_BC)
    # Also include common pan-family < 2% phonemes ('ʔ' and 'b') across multiple taxa so
    # they appear in MarginalSegmentProfile (< 2%) WITHOUT being singleton-taxon substrate segments!
    concepts = tuple(f"C{i:03d}" for i in range(1, 37))
    base_stems = (
        ("p", "a", "t", "a"),
        ("t", "a", "k", "a"),
        ("k", "o", "t", "u"),
        ("m", "a", "n", "i"),
        ("t", "o", "l", "a"),
        ("p", "i", "n", "u"),
        ("t", "u", "m", "a"),
        ("k", "a", "r", "i"),
        ("s", "e", "t", "u"),
        ("h", "o", "g", "a"),
    )
    root_protos: dict[str, tuple[str, ...]] = {}
    bc_protos: dict[str, tuple[str, ...]] = {}
    forms: list[InputForm] = []

    # 8 lexical-replacement coinages/compounds in L02 (NO plausible external donor!):
    # Includes pan-family 'ʔ'/'b'/'g'/'h' (< 2% or multi-taxon native phonemes) and
    # same-CV-template unrelated forms ('bolu', 'se', 'ugin').
    coinage_map: dict[str, tuple[str, ...]] = {
        "C021": ("u", "g", "i", "n"),
        "C022": ("b", "o", "l", "u"),
        "C023": ("s", "e"),
        "C024": ("p", "a", "ʔ", "e", "t", "a", "l", "o"),
        "C025": ("n", "o", "m", "a", "l", "k", "a"),
        "C026": ("h", "r", "u", "b"),
        "C027": ("h", "e", "r", "ʔ"),
        "C028": ("u", "l", "g", "a"),
    }

    for idx, cid in enumerate(concepts):
        if cid == "C001":
            # Spread 'ʔ' across all 3 taxa once -> 3 tokens across 3 taxa (< 2% global, NOT singleton!)
            stem: tuple[str, ...] = ("ʔ", "a", "m", "a")
        elif cid == "C002":
            # Spread 'b' across all 3 taxa once -> 3 tokens across 3 taxa (< 2% global, NOT singleton!)
            stem = ("b", "a", "n", "a")
        elif cid == "C022":
            # Give L01/L03 same-template unrelated 'noke' so L02 'bolu' tests template-NED FP!
            stem = ("n", "o", "k", "e")
        elif cid == "C023":
            # Give L01/L03 short 'dʒa' so L02 'se' tests 2-segment template-NED FP!
            stem = ("dʒ", "a")
        elif cid == "C032":
            # TRUE LOAN #2 (Tier 1): Root='ramon' retained in L01 (fwd_ned=0.0), while Proto_BC
            # innovated 'faku' (retained in L03, predicted 'fax' in L02), and L02 borrowed 'ramon' from L01!
            stem = ("r", "a", "m", "o", "n")
        else:
            stem = base_stems[idx % len(base_stems)]

        root_protos[cid] = stem
        bc_stem = ("f", "a", "k", "u") if cid == "C032" else tuple("f" if s == "p" else s for s in stem)
        bc_protos[cid] = bc_stem

        l01_segs = tuple("ts" if s == "t" else s for s in stem)
        l03_segs = bc_stem
        l02_reg = tuple("x" if s == "k" else s for s in bc_stem[:-1]) if len(bc_stem) > 2 else bc_stem

        if cid == "C031":
            # TRUE LOAN #1 (Tier 0): asymmetric donor-phoneme loan into L02 carrying 'ts' from L01!
            l02_segs: tuple[str, ...] = l01_segs
        elif cid == "C032":
            # TRUE LOAN #2 (Tier 1): direct external loan from L01 ('r a m o n' vs pred 'f a x')
            l02_segs = ("r", "a", "m", "o", "n")
        elif cid == "C033":
            # TRUE LOAN #3 (Tier 1): genuine singleton-taxon exotic substrate loan ('qʼ')
            l02_segs = ("qʼ", "ø", "ʁ", "y", "m", "a")
        elif cid in coinage_map:
            l02_segs = coinage_map[cid]
        elif cid == "C034":
            # Concept with degenerate 1-segment stub proto ('l',) on Proto_BC & Root!
            l01_segs = ("l", "a", "h", "u", "j", "i")
            l03_segs = ("l", "a", "h", "u", "j", "e")
            l02_segs = ("l", "a", "h", "u", "j")
        elif cid == "C035":
            # Concept with degenerate 1-segment stub proto ('ʔ',) on Proto_BC & Root!
            l01_segs = ("ʔ", "i", "n", "a")
            l03_segs = ("ʔ", "i", "n", "a")
            l02_segs = ("ʔ", "i")
        else:
            l02_segs = l02_reg

        forms.append(InputForm(form_id=f"L01:{cid}:1", taxon_id="L01", concept_id=cid, segments=l01_segs))
        forms.append(InputForm(form_id=f"L02:{cid}:1", taxon_id="L02", concept_id=cid, segments=l02_segs))
        forms.append(InputForm(form_id=f"L03:{cid}:1", taxon_id="L03", concept_id=cid, segments=l03_segs))

    wl = WordlistInput(
        dataset_id="fix_c_loans_vs_coinages_test",
        taxa=(TaxonSpec(taxon_id="L01"), TaxonSpec(taxon_id="L02"), TaxonSpec(taxon_id="L03")),
        concept_ids=concepts,
        forms=tuple(forms),
    )
    ws = FamilyWorkspace(wl)
    propose_clade(
        ws,
        rationale="Group L02 and L03 as Proto_BC based on shared p > f.",
        parent_id="Root",
        children=("L02", "L03"),
        proposed_node_id="Proto_BC",
        defining_rules=(
            {"rationale": "Labial spirantization p > f.", "rule_id": "BC1", "dsl": "p > f / _"},
        ),
    )

    # Ensure coinage forms and C032/C033 are in singleton clusters (as cold-start leaves divergent forms)
    for scid in (*coinage_map.keys(), "C032", "C033"):
        fid = f"L02:{scid}:1"
        cg = next((c for c in ws.current_snapshot.cognate_clusters.values() if fid in c.form_ids), None)
        if cg is not None and len(cg.form_ids) > 1:
            edit_cognate_clusters(
                ws,
                rationale=f"Keep {fid} in a singleton cluster for outlier classification test.",
                concept_id=scid,
                action="split_form",
                form_ids=(fid,),
            )

    # Inject degenerate 1-segment stub protos for C034 ('l',) and C035 ('ʔ',)
    root_protos["C034"] = ("l",)
    bc_protos["C034"] = ("l",)
    root_protos["C035"] = ("ʔ",)
    bc_protos["C035"] = ("ʔ",)

    def _install_protos_and_rules(snap, _alloc):
        rules = dict(snap.branch_rules)
        rules["Root->L01"] = (
            OrderedSoundRule(rule_id="L1", dsl="t > ts / _", rationale="Coronal affrication."),
        )
        rules["Proto_BC->L02"] = (
            OrderedSoundRule(rule_id="L2", dsl="k > x / _", rationale="Velar spirantization."),
            OrderedSoundRule(
                rule_id="L3",
                operation="delete",
                dsl="V > Ø / _ #",
                rationale="Final vowel apocope.",
            ),
        )
        # Add paragoge rule on Proto_BC->L03 to test that 1-segment stub ('ʔ',) + paragoge -> ('ʔ','i')
        # is STILL filtered out before rule projection in cross_concept_shift_candidates!
        rules["Proto_BC->L03"] = (
            OrderedSoundRule(
                rule_id="L4",
                operation="epenthesis",
                dsl="Ø > i / ʔ _ #",
                rationale="Paragoge test rule after glottal stop.",
            ),
        )
        lexicons = dict(snap.node_proto_lexicons)
        lexicons["Root"] = NodeProtoLexiconState(
            node_id="Root",
            committed_at_rev=snap.rev + 1,
            proto_forms_by_concept=root_protos,
            reconstructed_concept_count=len(root_protos),
            total_target_concepts=len(concepts),
            unaccounted_column_rate=0.0,
            status="draft",
        )
        lexicons["Proto_BC"] = NodeProtoLexiconState(
            node_id="Proto_BC",
            committed_at_rev=snap.rev + 1,
            proto_forms_by_concept=bc_protos,
            reconstructed_concept_count=len(bc_protos),
            total_target_concepts=len(concepts),
            unaccounted_column_rate=0.0,
            status="draft",
        )
        return {"branch_rules": rules, "node_proto_lexicons": lexicons}

    ws.commit_mutation(
        "install_test_protos_rules",
        "Install proto-lexicons (including 1-segment stubs) and branch rules.",
        _install_protos_and_rules,
    )

    # 1. With tight limit=3, ALL 3 true loans MUST surface at the top (never crowded out by 8 coinages!)
    scan_top3 = inspect_cognate_candidates(ws, include_cross_concept_shifts=True, limit=3)
    top3_fids = [o.form_id for o in scan_top3.cluster_outliers]
    assert set(top3_fids) == {"L02:C031:1", "L02:C032:1", "L02:C033:1"}
    assert all(o.recommended_action == "check_loan_stratum" for o in scan_top3.cluster_outliers)
    # Tier-0 asymmetric donor-phoneme loan MUST rank #1!
    assert top3_fids[0] == "L02:C031:1"

    # 2. Full scan: ZERO non-loan coinages/compounds get check_loan_stratum, and all rank AFTER loans!
    scan_all = inspect_cognate_candidates(ws, include_cross_concept_shifts=True, limit=50)
    by_fid = {o.form_id: o for o in scan_all.cluster_outliers}
    loan_indices = [
        idx
        for idx, o in enumerate(scan_all.cluster_outliers)
        if o.recommended_action == "check_loan_stratum"
    ]
    non_loan_indices = [
        idx
        for idx, o in enumerate(scan_all.cluster_outliers)
        if o.recommended_action != "check_loan_stratum"
    ]
    assert loan_indices and non_loan_indices
    assert max(loan_indices) < min(non_loan_indices)

    for cid in coinage_map:
        fid = f"L02:{cid}:1"
        assert fid in by_fid, f"Expected coinage {fid} in low-priority non-loan tail"
        cand = by_fid[fid]
        assert cand.recommended_action == "eject_false_cognate"
        assert "no close external donor" in cand.reason
        assert "edit_cognate_clusters" in cand.reason
        assert "rather than mark_borrowing" in cand.reason

    # 3. Inherited multi-segment forms under 1-segment stub proto C034 ('l',) are NOT false loans!
    assert "L01:C034:1" not in by_fid
    assert "L03:C034:1" not in by_fid

    # 4. Degenerate 1-segment proto stubs ('l',) and ('ʔ',) MUST NOT pollute cross_concept_shift_candidates!
    for sc in scan_all.cross_concept_shift_candidates:
        assert len(sc.source_proto_or_stem) >= 2, (
            f"Degenerate 1-segment proto stub leaked into cross_concept_shift_candidates: {sc}"
        )
        assert sc.source_concept_id not in {"C034", "C035"} or sc.source_node_id not in {
            "Root",
            "Proto_BC",
        }


def test_diagnose_root_asymmetries_preserves_diverse_vowel_lone_survivor_apocope_signal() -> None:
    """A lone survivor keeping diverse lexical final vowels (-a/-i/-u) is NOT uniform paragoge."""
    stems = (
        ("m", "a", "l", "a"),
        ("n", "o", "r", "a"),
        ("k", "u", "n", "a"),
        ("t", "a", "m", "a"),
        ("m", "a", "n", "i"),
        ("n", "o", "l", "i"),
        ("k", "a", "r", "i"),
        ("t", "o", "m", "i"),
        ("m", "o", "r", "u"),
        ("n", "a", "l", "u"),
        ("k", "o", "m", "u"),
        ("t", "a", "n", "u"),
    )
    forms: list[InputForm] = []
    cids = tuple(f"V{i:02d}" for i in range(1, len(stems) + 1))
    for cid, stem in zip(cids, stems, strict=True):
        for tid in ("A", "B", "C"):
            forms.append(InputForm(form_id=f"{tid}:{cid}:1", taxon_id=tid, concept_id=cid, segments=stem[:-1]))
        forms.append(InputForm(form_id=f"D:{cid}:1", taxon_id="D", concept_id=cid, segments=stem))

    wl = WordlistInput(
        dataset_id="diverse_final_vowel_apocope_test",
        taxa=tuple(TaxonSpec(taxon_id=t) for t in ("A", "B", "C", "D")),
        concept_ids=cids,
        forms=tuple(forms),
    )
    ws = FamilyWorkspace(wl)
    propose_clade(
        ws,
        rationale="Group A and B under Clade_AB.",
        parent_id="Root",
        children=("A", "B"),
        proposed_node_id="Clade_AB",
    )
    propose_clade(
        ws,
        rationale="Group C and D under Clade_CD.",
        parent_id="Root",
        children=("C", "D"),
        proposed_node_id="Clade_CD",
    )
    diag = diagnose_root_asymmetries(ws)
    d_lts = [lt for lt in diag["lost_trigger_witnesses"] if lt["preserved_taxa"] == ["D"]]
    assert len(d_lts) == 3  # -a, -i, -u (33% share each -> NOT uniform paragoge!)
    assert all(lt["paragoge_apocope_symmetric"] is False for lt in d_lts)


@pytest.mark.skipif(
    not (SYNTH_5LANG_SOLVER_DIR.exists() and SYNTH_5LANG_RUN9_CKPT.exists()),
    reason="Real SYNTH_5LANG_BLIND_070 run9 checkpoint not present on disk.",
)
def test_inspect_cognate_candidates_real_run9_checkpoint_precision_and_ranking() -> None:
    """Real benchmark gate on run9 checkpoint: true loans rank at top; non-loan singletons never get check_loan_stratum."""
    from cognate_reconstruction.traversal.checkpoint import CheckpointStore

    wl = load_synthphylo_solver_input(SYNTH_5LANG_SOLVER_DIR)
    ckpt = CheckpointStore(SYNTH_5LANG_RUN9_CKPT).load()
    ws_ckpt = ckpt.workspace_session
    assert ws_ckpt is not None
    ws = FamilyWorkspace.from_checkpoint_state(
        wl,
        latest_snapshot=ws_ckpt.latest_snapshot,
        delta_journal=ws_ckpt.delta_journal,
        id_counters=ws_ckpt.id_counters,
        stored_node_hypotheses=ws_ckpt.stored_node_hypotheses,
        units_v3_id_maps=ws_ckpt.units_v3_id_maps,
    )
    ws.commit_mutation(
        "tmp_clear_borrowings_readonly_test",
        "In-memory clear of borrowings to evaluate pre-quarantine outlier ranking.",
        lambda _s, _a: {"borrowings": {}},
    )

    scan = inspect_cognate_candidates(ws, include_cross_concept_shifts=True, limit=25)
    fids = [o.form_id for o in scan.cluster_outliers]
    by_fid = {o.form_id: o for o in scan.cluster_outliers}

    # True loans kato (Tier 0) and rilir (Tier 1) MUST surface in top 3 (previously rilir was #23!)
    assert fids[0] == "F_L02_CONCEPT_044_01"
    assert by_fid["F_L02_CONCEPT_044_01"].recommended_action == "check_loan_stratum"
    assert "F_L02_CONCEPT_007_01" in fids[:4]
    assert by_fid["F_L02_CONCEPT_007_01"].recommended_action == "check_loan_stratum"

    # Non-loan lexical-replacement coinages/compounds MUST NEVER get check_loan_stratum!
    known_non_loans = (
        "F_L02_CONCEPT_054_01",  # kʔa
        "F_L04_CONCEPT_048_01",  # hrub
        "F_L03_CONCEPT_042_01",  # paʔetalo
        "F_L02_CONCEPT_057_01",  # kul
        "F_L03_CONCEPT_054_01",  # nomalkʷa
        "F_L04_CONCEPT_066_01",  # hʔisr
        "F_L02_CONCEPT_012_01",  # mubero
        "F_L04_CONCEPT_022_01",  # herʔ
        "F_L02_CONCEPT_004_01",  # kegedzu
        "F_L04_CONCEPT_035_01",  # ulga
    )
    for fid in known_non_loans:
        if fid in by_fid:
            assert by_fid[fid].recommended_action == "eject_false_cognate", (
                f"Non-loan coinage {fid} wrongly badged check_loan_stratum: {by_fid[fid]}"
            )

    # Zero 1-segment stub proto stems in cross_concept_shift_candidates!
    assert all(len(sc.source_proto_or_stem) >= 2 for sc in scan.cross_concept_shift_candidates)

