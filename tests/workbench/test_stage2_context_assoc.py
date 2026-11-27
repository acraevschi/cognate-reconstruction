"""Stage 2 Wave 2A (Workstream S2-2: 1C #3, Branch 5b) unit tests (`$0`)."""

from __future__ import annotations

import json
import math
from typing import Any

import pytest

from cognate_reconstruction.agent.context import AgentContext
from cognate_reconstruction.agent.providers import LiteLLMProvider
from cognate_reconstruction.agent.schemas import (
    LLMMessage,
    LLMToolCall,
    MessageRole,
    SummarizeCorrespondencesArgs,
)
from cognate_reconstruction.agent.tools import default_tool_registry
from cognate_reconstruction.agent.tools.correspondences import summarize_correspondences
from cognate_reconstruction.alignment.correspondence_sets import (
    BUILTIN_IPA_NATURAL_CLASSES,
    DEFAULT_CONTEXT_ASSOCIATION_ALPHA,
    MAX_CONTEXT_ASSOCIATION_PAIRS,
    _fisher_exact_two_sided,
    build_correspondence_sets,
    context_association_pairs,
    normalize_ipa_base_symbol,
)
from cognate_reconstruction.alignment.lingpy_adapter import LingPyAligner
from cognate_reconstruction.alignment.units import evidence_map
from cognate_reconstruction.schemas.alignment import (
    AlignmentMember,
    AlignmentResult,
    ContextAssociationPair,
    MultipleAlignmentMap,
)
from cognate_reconstruction.schemas.evidence import (
    EvidencePiece,
    FormAnalysis,
    PieceSource,
)
from cognate_reconstruction.schemas.lexicon import LanguageLexicon, LexicalForm
from cognate_reconstruction.schemas.phoneme_classes import (
    PhonemeClassDefinition,
    PhonemeClassFileSpec,
)


def _unit_form(
    variety_id: str,
    concept_id: str,
    segments: tuple[str, ...],
    units: tuple[tuple[str, str, tuple[int, ...]], ...],
) -> LexicalForm:
    form_id = f"{variety_id}:{concept_id}"
    pieces = tuple(
        EvidencePiece(
            unit_id=unit_id,
            cognate_set_id=cog_id,
            kind="cognate",
            segment_indices=positions,
            sources=(
                PieceSource(
                    form_id=form_id,
                    membership_id=unit_id,
                    cognate_set_id=cog_id,
                    segment_indices=positions,
                ),
            ),
        )
        for unit_id, cog_id, positions in units
    )
    return LexicalForm(
        form_id=form_id,
        variety_id=variety_id,
        concept_id=concept_id,
        segments=segments,
        analysis=FormAnalysis(pieces=pieces, claim="source"),
    )


def _find_null_type_paths(node: object, path: str = "$") -> list[str]:
    hits: list[str] = []
    if isinstance(node, dict):
        node_type = node.get("type")
        if isinstance(node_type, str) and node_type.lower() == "null":
            hits.append(f"{path}.type={node_type!r}")
        elif isinstance(node_type, list) and any(
            isinstance(item, str) and item.lower() == "null" for item in node_type
        ):
            hits.append(f"{path}.type={node_type!r}")
        for key, value in node.items():
            hits.extend(_find_null_type_paths(value, f"{path}.{key}"))
    elif isinstance(node, list):
        for idx, item in enumerate(node):
            hits.extend(_find_null_type_paths(item, f"{path}[{idx}]"))
    return hits


def _build_burmish_unmerged_stop_coda_lexicons() -> tuple[LanguageLexicon, LanguageLexicon]:
    """8 checked-tone etyma after unmerged stops {p, t, k, ʔ} (2 each) vs 12 smooth after {m, n, a} (4 each)."""
    forms_a: list[LexicalForm] = []
    forms_b: list[LexicalForm] = []

    stop_codas = ("p", "p", "t", "t", "k", "k", "ʔ", "ʔ")
    for idx, coda in enumerate(stop_codas):
        cid = f"checked_{idx}"
        cog = f"cog:chk_{idx}"
        forms_a.append(_unit_form("A", cid, ("a", coda, "⁵⁵"), ((f"u_{cid}", cog, (0, 1, 2)),)))
        forms_b.append(_unit_form("B", cid, ("a", coda, "⁴"), ((f"u_{cid}", cog, (0, 1, 2)),)))

    smooth_codas = ("m", "m", "m", "m", "n", "n", "n", "n", "a", "a", "a", "a")
    for idx, coda in enumerate(smooth_codas):
        cid = f"smooth_{idx}"
        cog = f"cog:sm_{idx}"
        segs = ("k", coda) if coda == "a" else ("a", coda)
        forms_a.append(
            _unit_form(
                "A",
                cid,
                (*segs, "⁵⁵"),
                ((f"u_{cid}", cog, tuple(range(len(segs) + 1))),),
            )
        )
        forms_b.append(
            _unit_form(
                "B",
                cid,
                (*segs, "²²"),
                ((f"u_{cid}", cog, tuple(range(len(segs) + 1))),),
            )
        )

    return (
        LanguageLexicon(variety_id="A", name="A", forms=tuple(forms_a)),
        LanguageLexicon(variety_id="B", name="B", forms=tuple(forms_b)),
    )


def test_default_alpha_005_catches_polynesian_4_vs_4_and_3_vs_5_splits() -> None:
    """Default alpha=0.05 catches 4-vs-4 (*t > s / _ i, p=0.0286) and 3-vs-5 (p=0.0179)."""
    assert DEFAULT_CONTEXT_ASSOCIATION_ALPHA == 0.05
    assert _fisher_exact_two_sided(4, 0, 0, 4) == pytest.approx(2.0 / 70.0, abs=1e-12)
    assert _fisher_exact_two_sided(3, 0, 0, 5) == pytest.approx(1.0 / 56.0, abs=1e-12)

    # 1. Polynesian 4 vs 4: *t > s / _ i vs *t > t / _ a
    forms_a: list[LexicalForm] = []
    forms_b: list[LexicalForm] = []
    for idx in range(4):
        cid = f"ti_{idx}"
        forms_a.append(_unit_form("Tongan", cid, ("t", "i"), ((f"u_{cid}", f"cog:{cid}", (0, 1)),)))
        forms_b.append(_unit_form("Samoan", cid, ("s", "i"), ((f"u_{cid}", f"cog:{cid}", (0, 1)),)))
    for idx in range(4):
        cid = f"ta_{idx}"
        forms_a.append(_unit_form("Tongan", cid, ("t", "a"), ((f"u_{cid}", f"cog:{cid}", (0, 1)),)))
        forms_b.append(_unit_form("Samoan", cid, ("t", "a"), ((f"u_{cid}", f"cog:{cid}", (0, 1)),)))

    lex_t = LanguageLexicon(variety_id="Tongan", name="Tongan", forms=tuple(forms_a))
    lex_s = LanguageLexicon(variety_id="Samoan", name="Samoan", forms=tuple(forms_b))
    amap, _ = evidence_map((lex_t, lex_s), LingPyAligner())
    inv = build_correspondence_sets(amap, node_ids=("Tongan", "Samoan"))

    # Legacy alpha=0.01 misses 4-vs-4 (p=0.0286 > 0.01)
    pairs_001, total_001 = context_association_pairs(
        amap,
        inv.recurrence_patterns,
        node_ids=("Tongan", "Samoan"),
        recurrence_sets=inv.recurrence_patterns,
        min_support=2,
        alpha=0.01,
    )
    assert total_001 == 0
    assert pairs_001 == ()

    # Default alpha=0.05 catches it cleanly as a crisp single-token split
    pairs_005, total_005 = context_association_pairs(
        amap,
        inv.recurrence_patterns,
        node_ids=("Tongan", "Samoan"),
        recurrence_sets=inv.recurrence_patterns,
        min_support=2,
    )
    assert total_005 >= 1
    ts_pair = next(
        p for p in pairs_005 if set(p.segments) == {("t", "s"), ("t", "t")}
    )
    assert ts_pair.supports == (4, 4)
    assert ts_pair.side == "right"
    assert ts_pair.context_kind == "token"
    assert ts_pair.token in {"a", "i"}
    assert ts_pair.context_class_members is None
    assert set(ts_pair.with_token) == {0, 4}

    # 2. 3 vs 5 split (p = 1/56 = 0.0179)
    forms_3a: list[LexicalForm] = []
    forms_3b: list[LexicalForm] = []
    for idx in range(3):
        cid = f"ki_{idx}"
        forms_3a.append(_unit_form("A", cid, ("k", "i"), ((f"u_{cid}", f"cog:{cid}", (0, 1)),)))
        forms_3b.append(_unit_form("B", cid, ("tʃ", "i"), ((f"u_{cid}", f"cog:{cid}", (0, 1)),)))
    for idx in range(5):
        cid = f"ka_{idx}"
        forms_3a.append(_unit_form("A", cid, ("k", "a"), ((f"u_{cid}", f"cog:{cid}", (0, 1)),)))
        forms_3b.append(_unit_form("B", cid, ("k", "a"), ((f"u_{cid}", f"cog:{cid}", (0, 1)),)))

    amap_35, _ = evidence_map(
        (
            LanguageLexicon(variety_id="A", name="A", forms=tuple(forms_3a)),
            LanguageLexicon(variety_id="B", name="B", forms=tuple(forms_3b)),
        ),
        LingPyAligner(),
    )
    inv_35 = build_correspondence_sets(amap_35, node_ids=("A", "B"))
    pairs_35, _ = context_association_pairs(
        amap_35,
        inv_35.recurrence_patterns,
        node_ids=("A", "B"),
        recurrence_sets=inv_35.recurrence_patterns,
        min_support=2,
    )
    k_pair = next(
        p for p in pairs_35 if set(p.segments) == {("k", "tʃ"), ("k", "k")}
    )
    assert set(k_pair.supports) == {3, 5}
    assert k_pair.context_kind == "token"
    assert k_pair.token in {"a", "i"}


def test_p_value_ranking_keeps_sharp_split_above_noisy_high_support_pairs() -> None:
    """When > 15 pairs pass alpha=0.05, sharp low-p splits rank ahead of noisy high-support pairs."""
    alignments: list[AlignmentResult] = []
    al_idx = 0

    def _add_pair_alignment(seg_a: tuple[str, ...], seg_b: tuple[str, ...]) -> None:
        nonlocal al_idx
        cid = f"c_{al_idx}"
        al_idx += 1
        alignments.append(
            AlignmentResult(
                alignment_id=f"al_{al_idx}",
                concept_id=cid,
                members=(
                    AlignmentMember(
                        form_id=f"A:{cid}",
                        variety_id="A",
                        concept_id=cid,
                        aligned_segments=seg_a,
                    ),
                    AlignmentMember(
                        form_id=f"B:{cid}",
                        variety_id="B",
                        concept_id=cid,
                        aligned_segments=seg_b,
                    ),
                ),
            )
        )

    # 18 noisy high-support pairs (support=12 vs 12; table [[9, 3], [3, 9]] -> p=0.0391 <= 0.05).
    # Under the old support-first sort, these 18 pairs (support=12) would completely fill MAX=15
    # and evict the sharper 6-vs-6 phonological split below!
    for group in range(18):
        base = f"v{group}"
        alt = f"w{group}"
        ctx1 = f"x{group}"
        ctx2 = f"y{group}"
        for _ in range(9):
            _add_pair_alignment((base, ctx1), (base, ctx1))
        for _ in range(3):
            _add_pair_alignment((base, ctx2), (base, ctx2))
        for _ in range(3):
            _add_pair_alignment((base, ctx1), (alt, ctx1))
        for _ in range(9):
            _add_pair_alignment((base, ctx2), (alt, ctx2))

    # One sharp 6-vs-6 phonological split: ('p', 'f') before 'i' (6x) vs ('p', 'v') before 'a' (6x)
    # Table [[6, 0], [0, 6]] -> p = 2/924 = 0.002165 << 0.0391!
    for i in range(6):
        _add_pair_alignment(("p", "i"), ("f", "i"))
    for i in range(6):
        _add_pair_alignment(("p", "a"), ("v", "a"))

    amap = MultipleAlignmentMap(
        variety_ids=("A", "B"),
        alignments=tuple(alignments),
        pairwise_correspondences=(),
    )
    inv = build_correspondence_sets(amap, node_ids=("A", "B"))
    pairs, total = context_association_pairs(
        amap,
        inv.sets,
        node_ids=("A", "B"),
        min_support=2,
        context_test_mode="tokens_only",
    )
    assert total > MAX_CONTEXT_ASSOCIATION_PAIRS
    assert len(pairs) == MAX_CONTEXT_ASSOCIATION_PAIRS
    assert pairs[0].set_ids is not None
    assert set(pairs[0].segments) == {("p", "f"), ("p", "v")}
    assert pairs[0].supports == (6, 6)
    assert pairs[0].side == "right"
    assert pairs[0].token in {"a", "i"}


def test_builtin_stop_class_catches_burmish_8_vs_12_unmerged_stop_coda_split() -> None:
    """Built-in $STOP detects unmerged {p, t, k, ʔ} stop-coda vs nasal/open split (p << 0.01)."""
    lex_a, lex_b = _build_burmish_unmerged_stop_coda_lexicons()
    amap, _ = evidence_map((lex_a, lex_b), LingPyAligner())
    inv = build_correspondence_sets(amap, node_ids=("A", "B"))

    # Individual stops have 2/8 vs 0/12 (p = 28/190 = 0.1474 > 0.05), so tokens_only misses the split!
    pairs_tok, _ = context_association_pairs(
        amap,
        inv.recurrence_patterns,
        node_ids=("A", "B"),
        recurrence_sets=inv.recurrence_patterns,
        min_support=2,
        context_test_mode="tokens_only",
    )
    assert all(
        set(p.segments) != {("⁵⁵", "⁴"), ("⁵⁵", "²²")} for p in pairs_tok
    )

    # Default tokens_and_classes detects it via built-in $STOP with p = 1/C(20, 8) = 7.94e-6 << 0.01!
    pairs_default, _ = context_association_pairs(
        amap,
        inv.recurrence_patterns,
        node_ids=("A", "B"),
        recurrence_sets=inv.recurrence_patterns,
        min_support=2,
    )
    tone_pair = next(
        p for p in pairs_default if set(p.segments) == {("⁵⁵", "⁴"), ("⁵⁵", "²²")}
    )
    assert tone_pair.side == "left"
    assert tone_pair.token == "$STOP"
    assert tone_pair.context_kind == "class"
    assert tone_pair.context_class_members == ("k", "p", "t", "ʔ")
    assert set(tone_pair.with_token) == {0, 8}
    assert tone_pair.contributing_node_ids == ("A", "B")
    assert _fisher_exact_two_sided(8, 0, 0, 12) < 1e-4

    # JSON serialization round-trip preserves class metadata cleanly
    dumped = json.loads(tone_pair.model_dump_json())
    assert dumped["token"] == "$STOP"
    assert dumped["context_kind"] == "class"
    assert dumped["context_class_members"] == ["k", "p", "t", "ʔ"]
    assert ContextAssociationPair.model_validate_json(json.dumps(dumped)) == tone_pair


def test_ipa_base_symbol_normalization_and_builtin_catalog_hygiene() -> None:
    """Built-in IPA catalog handles diacritics/aspiration/length cleanly and excludes tones/edges."""
    class_ids = {defn.class_id for defn in BUILTIN_IPA_NATURAL_CLASSES}
    expected = {
        "STOP",
        "NASAL",
        "FRICATIVE",
        "AFFRICATE",
        "LIQUID",
        "GLIDE",
        "VOWEL",
        "SONORANT",
        "LABIAL",
        "CORONAL",
        "DORSAL",
        "LARYNGEAL",
        "FRONT_VOWEL",
        "BACK_VOWEL",
        "HIGH_VOWEL",
        "LOW_VOWEL",
        "ROUND_VOWEL",
        "VOICED_OBSTRUENT",
        "VOICELESS_OBSTRUENT",
    }
    assert expected <= class_ids

    assert normalize_ipa_base_symbol("pʰ") == "p"
    assert normalize_ipa_base_symbol("t̚") == "t"
    assert normalize_ipa_base_symbol("kʼ") == "k"
    assert normalize_ipa_base_symbol("t͡ʃʰ") == "tʃ"
    assert normalize_ipa_base_symbol("ʔ") == "ʔ"
    assert normalize_ipa_base_symbol("iː⁵⁵") == "i"
    assert normalize_ipa_base_symbol("a\u0303") == "a"
    assert normalize_ipa_base_symbol("⁵⁵") == ""
    assert normalize_ipa_base_symbol("˥˩") == ""
    assert normalize_ipa_base_symbol("#") == ""
    assert normalize_ipa_base_symbol("+") == ""
    assert normalize_ipa_base_symbol("-") == ""

    # Aspirated/unreleased/ejective stops {pʰ, t̚, kʼ, ʔ} still match built-in $STOP!
    alignments: list[AlignmentResult] = []
    stops = ("pʰ", "pʰ", "t̚", "t̚", "kʼ", "kʼ", "ʔ", "ʔ")
    for idx, coda in enumerate(stops):
        cid = f"asp_{idx}"
        alignments.append(
            AlignmentResult(
                alignment_id=f"al_asp_{idx}",
                concept_id=cid,
                members=(
                    AlignmentMember(form_id=f"A:{cid}", variety_id="A", concept_id=cid, aligned_segments=("a", coda, "⁵⁵")),
                    AlignmentMember(form_id=f"B:{cid}", variety_id="B", concept_id=cid, aligned_segments=("a", coda, "⁴")),
                ),
            )
        )
    for idx, coda in enumerate(("m", "m", "m", "m", "n", "n", "n", "n", "l", "l", "l", "l")):
        cid = f"son_{idx}"
        alignments.append(
            AlignmentResult(
                alignment_id=f"al_son_{idx}",
                concept_id=cid,
                members=(
                    AlignmentMember(form_id=f"A:{cid}", variety_id="A", concept_id=cid, aligned_segments=("a", coda, "⁵⁵")),
                    AlignmentMember(form_id=f"B:{cid}", variety_id="B", concept_id=cid, aligned_segments=("a", coda, "²²")),
                ),
            )
        )
    amap = MultipleAlignmentMap(
        variety_ids=("A", "B"),
        alignments=tuple(alignments),
        pairwise_correspondences=(),
    )
    inv = build_correspondence_sets(amap, node_ids=("A", "B"))
    pairs, _ = context_association_pairs(amap, inv.sets, node_ids=("A", "B"), min_support=2)
    pair = next(p for p in pairs if set(p.segments) == {("⁵⁵", "⁴"), ("⁵⁵", "²²")})
    assert pair.token == "$STOP"
    assert pair.context_kind == "class"
    assert pair.context_class_members == ("kʼ", "pʰ", "t̚", "ʔ")


@pytest.mark.parametrize("boundary", ["+", "-"])
def test_boundary_transparent_neighbor_extraction_preserves_6_vs_6_split(boundary: str) -> None:
    """Stepping cleanly over '+'/'-' boundary-only columns preserves a 6-vs-6 phonological split."""
    alignments: list[AlignmentResult] = []
    for idx in range(6):
        cid = f"pi_{idx}"
        alignments.append(
            AlignmentResult(
                alignment_id=f"al_pi_{idx}",
                concept_id=cid,
                members=(
                    AlignmentMember(
                        form_id=f"A:{cid}",
                        variety_id="A",
                        concept_id=cid,
                        aligned_segments=("p", boundary, "i"),
                    ),
                    AlignmentMember(
                        form_id=f"B:{cid}",
                        variety_id="B",
                        concept_id=cid,
                        aligned_segments=("f", boundary, "i"),
                    ),
                ),
            )
        )
    for idx in range(6):
        cid = f"pa_{idx}"
        alignments.append(
            AlignmentResult(
                alignment_id=f"al_pa_{idx}",
                concept_id=cid,
                members=(
                    AlignmentMember(
                        form_id=f"A:{cid}",
                        variety_id="A",
                        concept_id=cid,
                        aligned_segments=("p", boundary, "a"),
                    ),
                    AlignmentMember(
                        form_id=f"B:{cid}",
                        variety_id="B",
                        concept_id=cid,
                        aligned_segments=("v", boundary, "a"),
                    ),
                ),
            )
        )

    amap = MultipleAlignmentMap(
        variety_ids=("A", "B"),
        alignments=tuple(alignments),
        pairwise_correspondences=(),
    )
    inv = build_correspondence_sets(amap, node_ids=("A", "B"))
    pairs, total = context_association_pairs(amap, inv.sets, node_ids=("A", "B"), min_support=2)
    assert total >= 1
    pair = next(p for p in pairs if set(p.segments) == {("p", "f"), ("p", "v")})
    assert pair.side == "right"
    assert pair.token in {"a", "i"}
    assert pair.token not in {"+", "-"}
    assert pair.context_kind == "token"
    assert set(pair.with_token) == {0, 6}
    assert pair.contributing_node_ids == ("A", "B")
    neighbor_tuples = {nt.neighbors for nt in pair.top_neighbor_tuples}
    assert ("i", "i") in neighbor_tuples
    assert ("a", "a") in neighbor_tuples
    assert (boundary, boundary) not in neighbor_tuples


def test_all_three_context_test_modes_and_exact_tie_preference() -> None:
    """Verify tokens_and_classes, tokens_only, and classes_only via summarize_correspondences."""
    lex_a_stop, lex_b_stop = _build_burmish_unmerged_stop_coda_lexicons()

    # Add a crisp 1-token split: ('p', 'f') before 'i' (6x) vs ('p', 'v') before 'u' (6x)
    extra_a: list[LexicalForm] = list(lex_a_stop.forms)
    extra_b: list[LexicalForm] = list(lex_b_stop.forms)
    for idx in range(6):
        cid = f"pi_{idx}"
        extra_a.append(_unit_form("A", cid, ("p", "i"), ((f"u_{cid}", f"cog:{cid}", (0, 1)),)))
        extra_b.append(_unit_form("B", cid, ("f", "i"), ((f"u_{cid}", f"cog:{cid}", (0, 1)),)))
    for idx in range(6):
        cid = f"pu_{idx}"
        extra_a.append(_unit_form("A", cid, ("p", "u"), ((f"u_{cid}", f"cog:{cid}", (0, 1)),)))
        extra_b.append(_unit_form("B", cid, ("v", "u"), ((f"u_{cid}", f"cog:{cid}", (0, 1)),)))

    ctx = AgentContext(
        node_id="P",
        child_lexicons=(
            LanguageLexicon(variety_id="A", name="A", forms=tuple(extra_a)),
            LanguageLexicon(variety_id="B", name="B", forms=tuple(extra_b)),
        ),
        aligner=LingPyAligner(),
        report_extensions=frozenset({"context_association"}),
    )

    # 1. tokens_and_classes (default): single token wins exact tie on *p split, $STOP wins on tone split
    res_both = summarize_correspondences(
        SummarizeCorrespondencesArgs(
            reading="recurrence",
            include_outgroup=False,
            context_test_mode="tokens_and_classes",
        ),
        ctx,
        "mode-both",
    )
    both_pairs = res_both.context_association_pairs or ()
    p_split_both = next(p for p in both_pairs if set(p.segments) == {("p", "f"), ("p", "v")})
    tone_split_both = next(p for p in both_pairs if set(p.segments) == {("⁵⁵", "⁴"), ("⁵⁵", "²²")})
    assert p_split_both.context_kind == "token"
    assert p_split_both.token in {"i", "u"}
    assert p_split_both.context_class_members is None
    assert "context_class_members" not in json.loads(p_split_both.model_dump_json())
    assert tone_split_both.context_kind == "class"
    assert tone_split_both.token == "$STOP"
    assert tone_split_both.context_class_members == ("k", "p", "t", "ʔ")

    # 2. tokens_only: *p split surfaces as token, tone split does NOT surface
    res_tok = summarize_correspondences(
        SummarizeCorrespondencesArgs(
            reading="recurrence",
            include_outgroup=False,
            context_test_mode="tokens_only",
        ),
        ctx,
        "mode-tok",
    )
    tok_pairs = res_tok.context_association_pairs or ()
    assert all(p.context_kind == "token" and p.context_class_members is None for p in tok_pairs)
    assert any(set(p.segments) == {("p", "f"), ("p", "v")} for p in tok_pairs)
    assert all(set(p.segments) != {("⁵⁵", "⁴"), ("⁵⁵", "²²")} for p in tok_pairs)

    # 3. classes_only: every surfaced pair is context_kind="class" (including *p split via $FRONT_VOWEL / $BACK_VOWEL!)
    res_cls = summarize_correspondences(
        SummarizeCorrespondencesArgs(
            reading="recurrence",
            include_outgroup=False,
            context_test_mode="classes_only",
        ),
        ctx,
        "mode-cls",
    )
    cls_pairs = res_cls.context_association_pairs or ()
    assert cls_pairs
    assert all(
        p.context_kind == "class" and p.token.startswith("$") and bool(p.context_class_members)
        for p in cls_pairs
    )
    p_split_cls = next(p for p in cls_pairs if set(p.segments) == {("p", "f"), ("p", "v")})
    assert p_split_cls.token in {"$FRONT_VOWEL", "$BACK_VOWEL", "$ROUND_VOWEL"}
    assert any(
        set(p.segments) == {("⁵⁵", "⁴"), ("⁵⁵", "²²")} and p.token == "$STOP"
        for p in cls_pairs
    )


def test_context_classes_precedence_override_and_merge_with_file_and_model_classes() -> None:
    """Precedence: inline context_classes > active file/model phoneme_classes > BUILTIN_IPA_NATURAL_CLASSES."""
    lex_a, lex_b = _build_burmish_unmerged_stop_coda_lexicons()

    # 1. File-mode active phoneme_classes beats built-in $STOP on exact p-value tie
    file_spec = PhonemeClassFileSpec(
        classes=(
            PhonemeClassDefinition(
                class_id="FILE_STOP_CODA",
                features=("stop", "coda"),
                members=("p", "t", "k", "ʔ"),
            ),
        )
    )
    ctx_file = AgentContext(
        node_id="P",
        child_lexicons=(lex_a, lex_b),
        aligner=LingPyAligner(),
        report_extensions=frozenset({"context_association"}),
        phoneme_class_mode="file",
        file_phoneme_classes=file_spec,
    )
    res_file = summarize_correspondences(
        SummarizeCorrespondencesArgs(reading="recurrence", include_outgroup=False),
        ctx_file,
        "file-cls",
    )
    pair_file = next(
        p
        for p in (res_file.context_association_pairs or ())
        if set(p.segments) == {("⁵⁵", "⁴"), ("⁵⁵", "²²")}
    )
    assert pair_file.token == "$FILE_STOP_CODA"
    assert pair_file.context_kind == "class"
    assert pair_file.context_class_members == ("k", "p", "t", "ʔ")

    # 2. Inline context_classes overrides BOTH file-mode classes and built-ins via ToolRegistry JSON execution
    registry = default_tool_registry(inventory_protocol="stored-hypothesis")
    res_inline = registry.execute(
        LLMToolCall(
            call_id="inline-cls",
            name="summarize_correspondences",
            arguments={
                "reading": "recurrence",
                "include_outgroup": False,
                "context_classes": [
                    {
                        "class_id": "Z_INLINE_CODA",
                        "members": ["p", "t", "k", "ʔ"],
                    }
                ],
            },
        ),
        ctx_file,
    )
    assert res_inline.ok, res_inline.error
    pair_inline = next(
        p
        for p in res_inline.result["context_association_pairs"]
        if {tuple(s) for s in p["segments"]} == {("⁵⁵", "⁴"), ("⁵⁵", "²²")}
    )
    assert pair_inline["token"] == "$Z_INLINE_CODA"
    assert pair_inline["context_kind"] == "class"
    assert pair_inline["context_class_members"] == ["k", "p", "t", "ʔ"]

    # 3. Inline context_classes overriding built-in STOP with narrower members=("p", "t")
    #    replaces built-in STOP exact-match behavior (no fallback to built-in k/ʔ)!
    ctx_off = AgentContext(
        node_id="P",
        child_lexicons=(lex_a, lex_b),
        aligner=LingPyAligner(),
        report_extensions=frozenset({"context_association"}),
        phoneme_class_mode="off",
    )
    res_override = summarize_correspondences(
        SummarizeCorrespondencesArgs(
            reading="recurrence",
            include_outgroup=False,
            context_classes=(
                PhonemeClassDefinition(class_id="STOP", members=("p", "t")),
            ),
        ),
        ctx_off,
        "override-stop",
    )
    pair_override = next(
        p
        for p in (res_override.context_association_pairs or ())
        if set(p.segments) == {("⁵⁵", "⁴"), ("⁵⁵", "²²")}
    )
    # Overridden STOP only matches 4/8 (p=0.014), so built-in VOICELESS_OBSTRUENT (8/8, p=7.94e-6) now wins!
    assert pair_override.token != "$STOP"
    assert pair_override.token == "$VOICELESS_OBSTRUENT"
    assert pair_override.context_class_members == ("k", "p", "t", "ʔ")

    # 4. Model-mode latest_model_phoneme_classes also merges cleanly above built-ins
    ctx_model = AgentContext(
        node_id="P",
        child_lexicons=(lex_a, lex_b),
        aligner=LingPyAligner(),
        report_extensions=frozenset({"context_association"}),
        phoneme_class_mode="model",
        latest_model_phoneme_classes=(
            PhonemeClassDefinition(class_id="MODEL_STOPS", members=("p", "t", "k", "ʔ")),
        ),
    )
    res_model = summarize_correspondences(
        SummarizeCorrespondencesArgs(reading="recurrence", include_outgroup=False),
        ctx_model,
        "model-cls",
    )
    pair_model = next(
        p
        for p in (res_model.context_association_pairs or ())
        if set(p.segments) == {("⁵⁵", "⁴"), ("⁵⁵", "²²")}
    )
    assert pair_model.token == "$MODEL_STOPS"
    assert pair_model.context_kind == "class"

    # 5. Duplicate class_id in inline context_classes is rejected
    with pytest.raises(ValueError, match="unique"):
        SummarizeCorrespondencesArgs(
            context_classes=(
                PhonemeClassDefinition(class_id="DUP", members=("p",)),
                PhonemeClassDefinition(class_id="DUP", members=("t",)),
            )
        )


@pytest.mark.parametrize("protocol", ["stored-hypothesis", "full-payload"])
def test_summarize_correspondences_schema_gemini_wire_zero_nulls(protocol: str) -> None:
    """Updated SummarizeCorrespondencesArgs passes Gemini wire translation with ZERO type='null' nodes."""
    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.llms.vertex_ai.gemini.transformation import (
        sync_transform_request_body,
    )
    from litellm.utils import get_optional_params

    definitions = default_tool_registry(inventory_protocol=protocol).definitions()
    captured: dict[str, Any] = {}

    def completion(**kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        return {
            "id": "resp-s2",
            "model": "gemini-3.7-flash",
            "choices": [{"finish_reason": "stop", "message": {"content": "ok"}}],
        }

    provider = LiteLLMProvider(
        "gemini/gemini-3.7-flash",
        completion_kwargs={"api_key": "test-key"},
        completion_fn=completion,
    )
    provider.complete(
        (LLMMessage(role=MessageRole.USER, content="survey"),),
        definitions,
    )
    assert _find_null_type_paths(captured["tools"]) == []

    optional_params = get_optional_params(
        model="gemini-3.7-flash",
        custom_llm_provider="gemini",
        tools=json.loads(json.dumps(captured["tools"])),
        tool_choice="auto",
    )
    body = sync_transform_request_body(
        gemini_api_key="test-key",
        messages=captured["messages"],
        api_base=None,
        model="gemini-3.7-flash",
        client=None,
        timeout=None,
        extra_headers=None,
        optional_params=optional_params,
        logging_obj=Logging(
            model="gemini-3.7-flash",
            messages=captured["messages"],
            stream=False,
            call_type="completion",
            start_time=None,
            litellm_call_id="s2-test",
            function_id="s2-test",
        ),
        custom_llm_provider="gemini",
        litellm_params={},
        vertex_project=None,
        vertex_location=None,
        vertex_auth_header=None,
    )
    assert _find_null_type_paths(body["tools"]) == []

    declarations = {
        item["name"]: item["parameters"]
        for item in body["tools"][0]["function_declarations"]
    }
    survey_props = declarations["summarize_correspondences"]["properties"]
    assert "context_test_mode" in survey_props
    assert set(survey_props["context_test_mode"]["enum"]) == {
        "tokens_and_classes",
        "tokens_only",
        "classes_only",
    }
    assert "context_classes" in survey_props
    assert survey_props["context_classes"]["type"] == "array"
    assert "class_id" in survey_props["context_classes"]["items"]["properties"]
    assert "members" in survey_props["context_classes"]["items"]["properties"]
