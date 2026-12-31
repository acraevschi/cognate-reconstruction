"""Tests for Aztecan CLDF ingestion hygiene, prosodic-word minimality, and low-vowel conditioning."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cognate_reconstruction.ingestion.cldf import (
    AFFIX_HYPHEN_BOUNDARY_RULE_ID,
    EJECTIVE_APOSTROPHE_RULE_ID,
    GRAPHEME_ACUTE_STRESS_RULE_ID,
    load_cldf_dataset,
    load_cldf_wordlist_input,
)
from cognate_reconstruction.phonology.features import parse_bipa_segment
from cognate_reconstruction.phonology.prosody import (
    SyllableGrammar,
    analyze_prosodic_word,
    opaque_compound_boundary_indices,
)
from cognate_reconstruction.phonology.tonal import resolve_floating_tones_for_bare_deletion
from cognate_reconstruction.rules.engine import RuleEngine
from cognate_reconstruction.rules.forward_engine import ForwardRuleEngine
from cognate_reconstruction.rules.parser import parse_rule
from cognate_reconstruction.schemas.lexicon import LexicalForm
from cognate_reconstruction.schemas.wordlist_input import (
    InputForm,
    TaxonSpec,
    WordlistInput,
)
from cognate_reconstruction.workspace.state import FamilyWorkspace
from cognate_reconstruction.workspace.topology import (
    _ColumnWitness,
    _CorrespondencePattern,
    _assess_merger_conditioning,
    _pattern_context_signature,
    diagnose_root_asymmetries,
)

def _resolve_lexibank_dir() -> Path:
    local = REPO_ROOT / "data" / "lexibank"
    if local.is_dir():
        return local
    git_entry = REPO_ROOT / ".git"
    if git_entry.is_file():
        text = git_entry.read_text(encoding="utf-8").strip()
        if text.startswith("gitdir:"):
            gitdir = Path(text.split(":", 1)[1].strip())
            if not gitdir.is_absolute():
                gitdir = (REPO_ROOT / gitdir).resolve()
            if gitdir.parent.name == "worktrees":
                main_repo = gitdir.parent.parent.parent
                candidate = main_repo / "data" / "lexibank"
                if candidate.is_dir():
                    return candidate
    return local


REPO_ROOT = Path(__file__).resolve().parents[2]
_LEXIBANK_DIR = _resolve_lexibank_dir()
DAVLETSHINAZTECAN = _LEXIBANK_DIR / "davletshinaztecan"
POLYNESIAN = _LEXIBANK_DIR / "walworthpolynesian"
HILLBURMISH = _LEXIBANK_DIR / "hillburmish"


def _make_synthetic_cldf(
    root: Path,
    *,
    languages_csv: str,
    parameters_csv: str,
    forms_csv: str,
    paradigms_csv: str | None = None,
) -> Path:
    """Create a minimal cognate-free CLDF wordlist directory for ingestion tests."""
    cldf = root / "cldf"
    cldf.mkdir(parents=True, exist_ok=True)
    tables: list[dict[str, object]] = [
        {
            "url": "languages.csv",
            "dc:conformsTo": "http://cldf.clld.org/v1.0/terms.rdf#LanguageTable",
            "tableSchema": {
                "columns": [
                    {"name": "ID", "propertyUrl": "http://cldf.clld.org/v1.0/terms.rdf#id"},
                    {"name": "Name", "propertyUrl": "http://cldf.clld.org/v1.0/terms.rdf#name"},
                    {"name": "Glottocode", "propertyUrl": "http://cldf.clld.org/v1.0/terms.rdf#glottocode"},
                ]
            },
        },
        {
            "url": "parameters.csv",
            "dc:conformsTo": "http://cldf.clld.org/v1.0/terms.rdf#ParameterTable",
            "tableSchema": {
                "columns": [
                    {"name": "ID", "propertyUrl": "http://cldf.clld.org/v1.0/terms.rdf#id"},
                    {"name": "Name", "propertyUrl": "http://cldf.clld.org/v1.0/terms.rdf#name"},
                ]
            },
        },
        {
            "url": "forms.csv",
            "dc:conformsTo": "http://cldf.clld.org/v1.0/terms.rdf#FormTable",
            "tableSchema": {
                "columns": [
                    {"name": "ID", "propertyUrl": "http://cldf.clld.org/v1.0/terms.rdf#id"},
                    {"name": "Language_ID", "propertyUrl": "http://cldf.clld.org/v1.0/terms.rdf#languageReference"},
                    {"name": "Parameter_ID", "propertyUrl": "http://cldf.clld.org/v1.0/terms.rdf#parameterReference"},
                    {"name": "Value", "propertyUrl": "http://cldf.clld.org/v1.0/terms.rdf#value"},
                    {"name": "Form", "propertyUrl": "http://cldf.clld.org/v1.0/terms.rdf#form"},
                    {"name": "Segments", "propertyUrl": "http://cldf.clld.org/v1.0/terms.rdf#segments", "separator": " "},
                ]
            },
        },
    ]
    if paradigms_csv is not None:
        tables.append(
            {
                "url": "paradigms.csv",
                "tableSchema": {
                    "columns": [
                        {"name": "ID"},
                        {"name": "Language_ID"},
                        {"name": "Parameter_ID"},
                        {"name": "Cell_ID"},
                        {"name": "Is_Citation"},
                        {"name": "Form"},
                        {"name": "Value"},
                        {"name": "Segments", "separator": " "},
                    ]
                },
            }
        )
    metadata = {
        "@context": ["http://www.w3.org/ns/csvw", {"@language": "en"}],
        "dc:conformsTo": "http://cldf.clld.org/v1.0/modules/Wordlist",
        "tables": tables,
    }
    (cldf / "cldf-metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    (cldf / "languages.csv").write_text(languages_csv, encoding="utf-8")
    (cldf / "parameters.csv").write_text(parameters_csv, encoding="utf-8")
    (cldf / "forms.csv").write_text(forms_csv, encoding="utf-8")
    if paradigms_csv is not None:
        (cldf / "paradigms.csv").write_text(paradigms_csv, encoding="utf-8")
    return root


# ---------------------------------------------------------------------------
# (a) CLDF ingestion hygiene (`ingestion/cldf.py`)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not (DAVLETSHINAZTECAN / "cldf").is_dir(),
    reason="Real davletshinaztecan CLDF dataset not present on host",
)
def test_davletshinaztecan_cldf_wordlist_input_normalizations_and_provenance() -> None:
    """`load_cldf_wordlist_input` normalizes Aztecan affixes, Pochutec stress, and Boas ejectives."""
    wl = load_cldf_wordlist_input(DAVLETSHINAZTECAN, strip_dataset_prefix=True)
    by_id = {f.form_id: f for f in wl.forms}

    # 1. Hyphenated absolutive affix `omi-tl` -> `-` (while multi-word `teː_tesu` stays `+`)
    assert by_id["ClassicalNahuatl-10_bone-1"].segments == ("o", "m", "i", "-", "tɬ")
    assert by_id["PajapanNahuat-10_bone-1"].segments == ("o", "m", "i", "-", "t")
    assert by_id["Pochutec-14_cloud-1"].segments == ("p", "i", "x", "-", "t")
    assert by_id["Pipil-62_not-1"].segments == ("t", "eː", "+", "t", "e", "s", "u")

    # 2. Pochutec grapheme acute stress (`nochó` -> `ˈo`, `tem-í_` -> `ˈi`)
    assert by_id["Pochutec-1_alltodos-1"].segments == ("n", "o", "tʃ", "ˈo")
    assert by_id["Pochutec-19_drink-1"].segments == ("t", "e", "m", "-", "ˈi")

    # 3. Boas U+2019 ejective apostrophe `g’` -> U+02BC `gʼ` (recognized as glottalized in BIPA)
    assert by_id["Pochutec-99_woman-1"].segments == ("gʼ", "l", "a", "s", "-", "t")
    parsed_g = parse_bipa_segment("gʼ")
    assert parsed_g.features["constricted_glottis"] == "+"
    assert parsed_g.phonation == "glottalized"

    # 4. Compatibility rule IDs & `source_segments` recorded on `load_cldf_dataset(..., =True)`
    loaded = load_cldf_dataset(
        DAVLETSHINAZTECAN,
        require_cognates=False,
        normalize_affix_boundaries=True,
        preserve_grapheme_stress=True,
        normalize_ejective_apostrophes=True,
    )
    forms_by_src = {
        f.provenance.source_form_id: f
        for lex in loaded.lexicons
        for f in lex.forms
    }
    bone = forms_by_src["ClassicalNahuatl-10_bone-1"]
    assert AFFIX_HYPHEN_BOUNDARY_RULE_ID in bone.provenance.compatibility_rule_ids
    assert bone.provenance.source_segments == ("o", "m", "i", "+", "tɬ")

    nocho = forms_by_src["Pochutec-1_alltodos-1"]
    assert GRAPHEME_ACUTE_STRESS_RULE_ID in nocho.provenance.compatibility_rule_ids
    assert nocho.provenance.source_segments == ("n", "o", "tʃ", "ó/o")

    woman = forms_by_src["Pochutec-99_woman-1"]
    assert EJECTIVE_APOSTROPHE_RULE_ID in woman.provenance.compatibility_rule_ids
    assert AFFIX_HYPHEN_BOUNDARY_RULE_ID in woman.provenance.compatibility_rule_ids
    assert woman.provenance.source_segments == ("g’", "l", "a", "s", "+", "t")


@pytest.mark.skipif(
    not ((POLYNESIAN / "cldf").is_dir() and (HILLBURMISH / "cldf").is_dir()),
    reason="Real walworthpolynesian/hillburmish CLDF datasets not present on host",
)
def test_load_cldf_dataset_defaults_leave_polynesian_and_hillburmish_untouched() -> None:
    """Default `load_cldf_dataset` keeps all 3 normalization flags False (zero baseline drift)."""
    poly = load_cldf_dataset(POLYNESIAN)
    assert [
        f.form_id
        for lex in poly.lexicons
        for f in lex.forms
        if f.provenance.source_segments
    ] == []

    hb = load_cldf_dataset(HILLBURMISH)
    hb_form = next(
        f
        for lex in hb.lexicons
        for f in lex.forms
        if f.form_id == "hillburmish:Rangoon-962_alleverything-1"
    )
    assert hb_form.segments == (
        "m̥", "ɑ̃", "²²", "+", "tθ", "ɑ", "⁵³", "+", "m̥", "j", "ɑ", "⁵³",
    )
    assert all(
        AFFIX_HYPHEN_BOUNDARY_RULE_ID not in f.provenance.compatibility_rule_ids
        and GRAPHEME_ACUTE_STRESS_RULE_ID not in f.provenance.compatibility_rule_ids
        and EJECTIVE_APOSTROPHE_RULE_ID not in f.provenance.compatibility_rule_ids
        for lex in hb.lexicons
        for f in lex.forms
    )


def test_grapheme_stress_guard_rejects_french_czech_bantu_and_chao_tone_datasets(
    tmp_path: Path,
) -> None:
    """Fail-safe two-pass guard never injects bogus stress on quality/length/tone acutes."""
    languages_csv = "ID,Name,Glottocode\nFrench,French,\nCzech,Czech,\nBantu,Bantu,\nMarked,Marked,\n"
    parameters_csv = "ID,Name\n" + "".join(f"c{i},c{i}\n" for i in range(1, 11))
    filler_rows = [
        f"fill_{lang}_{i},{lang},c{i},pata,pata,p a t a"
        for lang in ("French", "Czech", "Bantu", "Marked")
        for i in range(4, 11)
    ]
    forms_csv = "\n".join(
        [
            "ID,Language_ID,Parameter_ID,Value,Form,Segments",
            # French: multiple quality acutes (`é/e`) per word -> fails <=1 per word (>=90%) guard
            "fr1,French,c1,éléphant,éléphant,é/e l é/e f a",
            "fr2,French,c2,répéter,répéter,r é/e p é/e t é/e",
            "fr3,French,c3,café,café,k a f é/e",
            # Czech/Hungarian: length acutes (`á/aː`, `é/eː`) -> fails base(grapheme)==phoneme guard
            "cz1,Czech,c1,kráva,kráva,k r á/aː v a",
            "cz2,Czech,c2,léto,léto,l é/eː t o",
            "cz3,Czech,c3,víno,víno,v í/iː n o",
            # Bantu: multiple H-tone acutes per word -> fails <=1 per word guard
            "bn1,Bantu,c1,kámá,kámá,k á/a m á/a",
            "bn2,Bantu,c2,báná,báná,b á/a n á/a",
            "bn3,Bantu,c3,tátá,tátá,t á/a t á/a",
            # Taxon already having explicit ˈ mark -> disqualified
            "mk1,Marked,c1,pata,pata,p ˈa t a",
            "mk2,Marked,c2,tako,tako,t a k ó/o",
            "mk3,Marked,c3,moka,moka,m o k a",
            *filler_rows,
        ]
    )
    root = _make_synthetic_cldf(
        tmp_path / "false_positive_acutes",
        languages_csv=languages_csv,
        parameters_csv=parameters_csv,
        forms_csv=forms_csv,
    )
    wl = load_cldf_wordlist_input(root, strip_dataset_prefix=True)
    by_id = {f.form_id: f for f in wl.forms}
    assert by_id["fr1"].segments == ("e", "l", "e", "f", "a")
    assert by_id["fr3"].segments == ("k", "a", "f", "e")
    assert by_id["cz1"].segments == ("k", "r", "aː", "v", "a")
    assert by_id["bn1"].segments == ("k", "a", "m", "a")
    assert by_id["mk2"].segments == ("t", "a", "k", "o")

    # Dataset containing ANY Chao tone token suppresses grapheme acute stress dataset-wide.
    tonal_fillers = [
        f"tf_{lang}_{i},{lang},c{i},pata,pata,p a t a"
        for lang in ("L1", "L2")
        for i in range(3, 11)
    ]
    tonal_root = _make_synthetic_cldf(
        tmp_path / "chao_tonal",
        languages_csv="ID,Name,Glottocode\nL1,L1,\nL2,L2,\n",
        parameters_csv=parameters_csv,
        forms_csv="\n".join(
            [
                "ID,Language_ID,Parameter_ID,Value,Form,Segments",
                "t1,L1,c1,pa,pa,p a ⁵¹",
                "t1b,L1,c2,ta,ta,t a",
                "t2a,L2,c1,pa,pa,p a",
                "t2,L2,c2,notʃó,notʃó,n o tʃ ó/o",
                *tonal_fillers,
            ]
        ),
    )
    tonal_wl = load_cldf_wordlist_input(tonal_root, strip_dataset_prefix=True)
    tonal_by_id = {f.form_id: f for f in tonal_wl.forms}
    assert tonal_by_id["t2"].segments == ("n", "o", "tʃ", "o")


def test_cldf_fail_closed_boundaries_apostrophe_scope_and_paradigms_propagation(
    tmp_path: Path,
) -> None:
    """Verify fail-closed boundary mapping, obstruent-only U+2019 norm, and paradigm propagation."""
    parameters_csv = "ID,Name\n" + "".join(f"c{i},c{i}\n" for i in range(1, 11))
    fillers = [
        f"fill_L1_{i},L1,c{i},pata,pata,p a t a" for i in range(6, 11)
    ] + [
        f"fill_L2_{i},L2,c{i},pata,pata,p a t a" for i in range(1, 11)
    ]
    root = _make_synthetic_cldf(
        tmp_path / "edge_cases",
        languages_csv="ID,Name,Glottocode\nL1,L1,\nL2,L2,\n",
        parameters_csv=parameters_csv,
        forms_csv="\n".join(
            [
                "ID,Language_ID,Parameter_ID,Value,Form,Segments",
                # 1-to-1 mixed hyphen & space
                "f1,L1,c1,o-mi te,o-mi te,o + m i + t e",
                # Mismatched mixed hyphen & space -> fail-closed keeps `+`
                "f2,L1,c2,o-mi te,o-mi te,o m i + t e",
                # Empty Form falls back to Value
                "f3,L1,c3,omi-tl,,o m i + tɬ",
                # Obstruents normalized (`t’`, `tɬ’`, `kʷ’`, `s’`, `ɬ’`), standalone `’` & vowel `a’` untouched
                "f4,L1,c4,test,test,t’ tɬ’ kʷ’ s’ ɬ’ ’ a’",
                # Qualifying acute stress
                "f5,L1,c5,nochó,nochó,n o tʃ ó/o",
                *fillers,
            ]
        ),
        paradigms_csv="\n".join(
            [
                "ID,Language_ID,Parameter_ID,Cell_ID,Is_Citation,Form,Value,Segments",
                "p1,L1,c1,SG,true,omi-tl,omi-tl,g’ o m í/i + tɬ",
            ]
        ),
    )
    wl = load_cldf_wordlist_input(
        root,
        include_paradigms=True,
        strip_dataset_prefix=True,
    )
    by_id = {f.form_id: f for f in wl.forms}
    assert by_id["f1"].segments == ("o", "-", "m", "i", "+", "t", "e")
    assert by_id["f2"].segments == ("o", "m", "i", "+", "t", "e")
    assert by_id["f3"].segments == ("o", "m", "i", "-", "tɬ")
    assert by_id["f4"].segments == ("tʼ", "tɬʼ", "kʷʼ", "sʼ", "ɬʼ", "’", "a’")
    assert by_id["f5"].segments == ("n", "o", "tʃ", "ˈo")

    # Paradigms table receives all 3 normalizations when `include_paradigms=True`
    assert len(wl.paradigms) == 1
    assert wl.paradigms[0].cells[0].segments == ("gʼ", "o", "m", "ˈi", "-", "tɬ")


# ---------------------------------------------------------------------------
# (b) Prosodic-word minimality guard (`prosody`, `tonal`, `engine`, `forward_engine`)
# ---------------------------------------------------------------------------


def test_prosodic_minimality_blocks_apocope_before_vowelless_plus_and_preserves_opaque_compounds() -> None:
    """Sub-minimal `+ tɬ`/`+ t` behaves transparently; syllabic/tonal/apical compounds stay opaque."""
    eng = ForwardRuleEngine()
    r_i_del = eng.parse("i > Ø / $CONSONANT _ #", rule_id="APOCOPE_I")
    r_e_del = eng.parse("e > Ø / _ #", rule_id="APOCOPE_E")

    # Does NOT fire stem-finally before `- tɬ`, `+ tɬ`, `+ t`, `+ ʔ`, `+ n`
    assert eng.apply_rule(r_i_del, ("o", "m", "i", "-", "tɬ")).output_segments == (
        "o", "m", "i", "-", "tɬ"
    )
    assert eng.apply_rule(r_i_del, ("o", "m", "i", "+", "tɬ")).output_segments == (
        "o", "m", "i", "+", "tɬ"
    )
    assert eng.apply_rule(r_e_del, ("t", "e", "+", "t")).output_segments == (
        "t", "e", "+", "t"
    )
    assert eng.apply_rule(r_i_del, ("o", "m", "i", "+", "ʔ")).output_segments == (
        "o", "m", "i", "+", "ʔ"
    )
    assert eng.apply_rule(r_i_del, ("m", "o", "tʃ", "i", "+", "n")).output_segments == (
        "m", "o", "tʃ", "i", "+", "n"
    )

    # DOES fire on true word-final vowels
    assert eng.apply_rule(r_i_del, ("o", "m", "i")).output_segments == ("o", "m")
    assert eng.apply_rule(r_e_del, ("t", "e")).output_segments == ("t",)

    # STILL fires before opaque syllabic compound `+`
    assert eng.apply_rule(r_i_del, ("k", "a", "t", "i", "+", "p", "a")).output_segments == (
        "k", "a", "t", "+", "p", "a"
    )

    # Sinitic syllabic nasal + Chao tone and Sinitic apical vowels stay opaque!
    assert opaque_compound_boundary_indices(("t", "a", "⁵¹", "+", "ŋ̍", "²¹⁴")) == frozenset({3})
    assert opaque_compound_boundary_indices(("s", "ɿ", "+", "t", "a")) == frozenset({2})
    assert opaque_compound_boundary_indices(("s", "ʅ", "+", "t", "a")) == frozenset({2})
    # Immediate flanking chunk check (not cumulative): `ka + t + po` has vowelless `t`
    assert opaque_compound_boundary_indices(("k", "a", "+", "t", "+", "p", "o")) == frozenset()

    r_a_final = eng.parse("a > o / _ #", rule_id="FINAL_A")
    assert eng.apply_rule(
        r_a_final, ("t", "a", "⁵¹", "+", "ŋ̍", "²¹⁴")
    ).output_segments == ("t", "o", "⁵¹", "+", "ŋ̍", "²¹⁴")

    r_t_init = eng.parse("t > d / # _", rule_id="INIT_T")
    assert eng.apply_rule(r_t_init, ("s", "ɿ", "+", "t", "a")).output_segments == (
        "s", "ɿ", "+", "d", "a"
    )


def test_transparent_plus_context_skipping_metathesis_block_and_legacy_rule_engine() -> None:
    """Critical Trap 1: context skips transparent `+`, METATHESIS blocks it, `+` never orphaned."""
    eng = ForwardRuleEngine()

    # Right context skips transparent `+` just like `-`
    r_before_tl = eng.parse("i > e / _ tɬ", rule_id="BEFORE_TL")
    assert eng.apply_rule(r_before_tl, ("o", "m", "i", "+", "tɬ")).output_segments == (
        "o", "m", "e", "+", "tɬ"
    )

    # METATHESIS blocks across transparent `+` just like `-`
    r_meta = eng.parse("METATHESIS: $VOWEL $CONSONANT > \\2 \\1", rule_id="META")
    assert eng.apply_rule(r_meta, ("t", "e", "+", "t")).applied is False
    assert eng.apply_rule(r_meta, ("t", "e", "-", "t")).applied is False

    # Deleting `+ tɬ` does NOT drop `+` as an orphaned dash (while `- tɬ` does clean up `-`)
    r_del_tl = eng.parse("tɬ > Ø / _ #", rule_id="DEL_TL")
    assert eng.apply_rule(r_del_tl, ("o", "m", "i", "+", "tɬ")).output_segments == (
        "o", "m", "i", "+"
    )
    assert eng.apply_rule(r_del_tl, ("o", "m", "i", "-", "tɬ")).output_segments == (
        "o", "m", "i"
    )

    # Legacy RuleEngine with compound_boundary_opaque=True enforces the exact same minimality
    legacy_eng = RuleEngine(compound_boundary_opaque=True)
    legacy_rule = parse_rule("i > Ø / _ #", rule_id="L_APOC")
    f_sub = LexicalForm(
        form_id="f_sub",
        variety_id="V",
        concept_id="C",
        segments=("o", "m", "i", "+", "tɬ"),
    )
    f_cmp = LexicalForm(
        form_id="f_cmp",
        variety_id="V",
        concept_id="C",
        segments=("k", "a", "t", "i", "+", "p", "a"),
    )
    report = legacy_eng.apply_rule(legacy_rule, (f_sub, f_cmp))
    assert report.results[0].output_segments == ("o", "m", "i", "+", "tɬ")
    assert report.results[1].output_segments == ("k", "a", "t", "+", "p", "a")


def test_delete_stress_and_tone_redocking_uses_pre_deletion_opaque_domains() -> None:
    """Critical Trap 2: deleting a compound stem's sole vowel never shifts `dom_idx` mid-rule."""
    eng = ForwardRuleEngine()
    r_del_a = eng.parse("a > Ø", rule_id="DEL_A")

    # Non-autosegmental: deleting member 0's sole stressed vowel `ˈa` must NOT leak ˈ onto member 1's `o`
    assert eng.apply_rule(r_del_a, ("k", "ˈa", "+", "t", "o")).output_segments == (
        "k", "+", "t", "o"
    )
    # Deleting member 0's sole vowel `a` AND member 1's stressed `ˈa` must STILL redock ˈ onto member 1's `o`
    assert eng.apply_rule(
        r_del_a, ("k", "a", "+", "p", "ˈa", "t", "o")
    ).output_segments == ("k", "+", "p", "t", "ˈo")

    # Autosegmental Chao-toned path: deleting member 0's sole stressed toned vowel `ˈa ⁵¹`
    # keeps member 1's stress and tone untouched (zero cross-domain leakage!)
    assert eng.apply_rule(
        r_del_a, ("k", "ˈa", "⁵¹", "+", "t", "o", "²²")
    ).output_segments == ("k", "+", "t", "o", "²²")

    # Direct tonal helper: pre-deletion opaque domain prevents floating tone leaking across `+`
    res = resolve_floating_tones_for_bare_deletion(
        bare_before=("k", "a", "+", "t", "o"),
        bare_after=("k", "+", "t", "o"),
        kept_before_to_after={0: 0, 2: 1, 3: 2, 4: 3},
        deleted_before_indices=frozenset({1}),
        tones_before={1: ("H", "⁵¹"), 4: ("L", "²²")},
        syllable_grammar=SyllableGrammar(),
        respect_compound_boundary=True,
    )
    assert res == {3: ("L", "²²")}


# ---------------------------------------------------------------------------
# (c) Low-vowel conditioning in `topology._assess_merger_conditioning`
# ---------------------------------------------------------------------------


def test_topology_assess_merger_conditioning_detects_t_to_tl_before_low_vowel() -> None:
    """`*t > tɬ / _ a` is detected as a conditioned split via `right_low` (and `left_low`)."""
    # 1. End-to-end via `diagnose_root_asymmetries`
    stems_ta = (
        ("t", "a", "l", "i"),
        ("t", "a", "k", "a"),
        ("t", "a", "m", "a"),
        ("t", "a", "n", "i"),
        ("t", "aː", "t", "o"),
        ("p", "a", "t", "a"),
        ("k", "o", "t", "a"),
        ("m", "i", "t", "a"),
    )
    stems_other = (
        ("t", "e", "l", "i"),
        ("t", "i", "k", "a"),
        ("t", "o", "m", "a"),
        ("t", "u", "n", "i"),
        ("t", "oː", "p", "o"),
        ("p", "a", "t", "e"),
        ("k", "o", "t", "i"),
        ("m", "i", "t", "u"),
    )
    forms: list[InputForm] = []
    cids: list[str] = []
    for idx, stem in enumerate(stems_ta, start=1):
        cid = f"TA{idx}"
        cids.append(cid)
        for tid in ("A", "B"):
            forms.append(InputForm(form_id=f"{tid}_{cid}", taxon_id=tid, concept_id=cid, segments=stem))
        shifted = tuple(
            "tɬ" if (tok == "t" and i + 1 < len(stem) and stem[i + 1] in {"a", "aː"}) else tok
            for i, tok in enumerate(stem)
        )
        for tid in ("C", "D"):
            forms.append(InputForm(form_id=f"{tid}_{cid}", taxon_id=tid, concept_id=cid, segments=shifted))
    for idx, stem in enumerate(stems_other, start=1):
        cid = f"TO{idx}"
        cids.append(cid)
        for tid in ("A", "B", "C", "D"):
            forms.append(InputForm(form_id=f"{tid}_{cid}", taxon_id=tid, concept_id=cid, segments=stem))

    wl = WordlistInput(
        dataset_id="azt_t_tl_low_vowel",
        taxa=tuple(TaxonSpec(taxon_id=t) for t in ("A", "B", "C", "D")),
        concept_ids=tuple(cids),
        forms=tuple(forms),
    )
    ws = FamilyWorkspace(wl)
    diag = diagnose_root_asymmetries(ws)
    t_pairs = [
        m
        for m in diag["detected_merger_pairs"]
        if m["merged_reflex"] == "t"
        and set(m["merged_taxa"]) == {"A", "B"}
        and set(m["distinguishing_taxa"]) == {"C", "D"}
    ]
    assert t_pairs
    assert all(m["conditioning_view"] == "right_low" for m in t_pairs)
    assert all(m["is_conditioned_split"] is True for m in t_pairs)
    assert all(m["conditioning_p_value"] < 0.02 for m in t_pairs)
    assert all(m["conditioning_separation"] >= 0.65 for m in t_pairs)

    # 2. Direct `_assess_merger_conditioning` unit check for `left_low` + unchanged `_pattern_context_signature`
    w_low = tuple(
        _ColumnWitness(
            group_id=f"G_low_{i}",
            concept_id=f"C_low_{i}",
            column_index=2,
            reflexes={"A": "t", "B": "t", "C": "tɬ", "D": "tɬ"},
            left_context={"A": "a", "B": "a", "C": "a", "D": "a"},
            right_context={"A": "o", "B": "o", "C": "o", "D": "o"},
        )
        for i in range(6)
    )
    w_nonlow = tuple(
        _ColumnWitness(
            group_id=f"G_non_{i}",
            concept_id=f"C_non_{i}",
            column_index=2,
            reflexes={"A": "t", "B": "t", "C": "t", "D": "t"},
            left_context={"A": "o", "B": "o", "C": "o", "D": "o"},
            right_context={"A": "o", "B": "o", "C": "o", "D": "o"},
        )
        for i in range(6)
    )
    pa = _CorrespondencePattern(
        pattern_id="P1",
        reflexes={"A": "t", "B": "t", "C": "tɬ", "D": "tɬ"},
        support=6,
        example_concepts=tuple(w.concept_id for w in w_low[:5]),
        witnesses=w_low,
        right_front_ratio=0.0,
        word_final_ratio=0.0,
        intervocalic_ratio=1.0,
        dominant_context="V _ V",
        is_conditioned_homoplasy_prone=False,
        homoplasy_reason=None,
        specificity_bits=5.0,
        base_specificity_bits=5.0,
    )
    pb = _CorrespondencePattern(
        pattern_id="P2",
        reflexes={"A": "t", "B": "t", "C": "t", "D": "t"},
        support=6,
        example_concepts=tuple(w.concept_id for w in w_nonlow[:5]),
        witnesses=w_nonlow,
        right_front_ratio=0.0,
        word_final_ratio=0.0,
        intervocalic_ratio=1.0,
        dominant_context="V _ V",
        is_conditioned_homoplasy_prone=False,
        homoplasy_reason=None,
        specificity_bits=5.0,
        base_specificity_bits=5.0,
    )
    # `_pattern_context_signature` must keep `"V_other"` unchanged
    assert _pattern_context_signature(pa) == {("V", "V_other")}
    assert _pattern_context_signature(pb) == {("V", "V_other")}

    tvd, view, p_bonf, is_cond = _assess_merger_conditioning(
        pa,
        pb,
        merged_taxa=frozenset({"A", "B"}),
        distinguishing_taxa=frozenset({"C", "D"}),
        merged_reflex="t",
        all_patterns=(pa, pb),
    )
    assert view == "left_low"
    assert is_cond is True
    assert tvd == 1.0
    assert p_bonf < 0.02
