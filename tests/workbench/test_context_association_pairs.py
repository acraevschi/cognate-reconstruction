"""Offline tests for P4 `context_association_pairs` and `report_extensions` (`$0`)."""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import pytest

from cognate_reconstruction.agent.context import AgentContext
from cognate_reconstruction.agent.instructions import load_agent_instructions
from cognate_reconstruction.agent.schemas import (
    LLMToolCall,
    SummarizeCorrespondencesArgs,
    SummarizeCorrespondencesV2Args,
)
from cognate_reconstruction.agent.tools import default_tool_registry
from cognate_reconstruction.agent.tools.correspondences import summarize_correspondences
from cognate_reconstruction.alignment.correspondence_sets import (
    DEFAULT_CONTEXT_ASSOCIATION_ALPHA,
    MAX_COMPLEMENTARY_CANDIDATES,
    MAX_CONTEXT_ASSOCIATION_PAIRS,
    _fisher_exact_two_sided,
    build_correspondence_sets,
    context_association_pairs,
)
from cognate_reconstruction.alignment.lingpy_adapter import LingPyAligner
from cognate_reconstruction.alignment.units import evidence_map
from cognate_reconstruction.ingestion import ingest_payload
from cognate_reconstruction.schemas.evidence import (
    EvidencePiece,
    FormAnalysis,
    PieceSource,
)
from cognate_reconstruction.schemas.ingestion import WorkbenchPayload
from cognate_reconstruction.schemas.lexicon import LanguageLexicon, LexicalForm

ROOT = Path(__file__).resolve().parents[2]
POLYNESIAN_BENCHMARK_PATH = ROOT / "runs/benchmarks/polynesian.json"
BURMISH_BENCHMARK_PATH = ROOT / "runs/benchmarks/burmish.json"

PINNED_FULL_PAYLOAD_INSTRUCTION_SHA256 = (
    "7df9096be95e65ab331ed615b7c9cf7b3cf1207e73497de9f05c67bdf819dbe8"
)
PINNED_FULL_PAYLOAD_TOOL_SCHEMA_SHA256 = (
    "48e43e6183bffbfd9d2c154db7ad14e5a7919fc58f233c3f2e9dbec8a2e8f294"
)
PINNED_STORED_HYPOTHESIS_INSTRUCTION_SHA256 = (
    "7acaad722c4778c081b11587e93a2c002a2d5b8e0281653f6d149de98372a0bc"
)
PINNED_STORED_HYPOTHESIS_TOOL_SCHEMA_SHA256 = (
    "695060fe056f80f6e437a31caab3d0d1d8433b1cd0c2a897710fc4b623032b9c"
)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _tool_schema_sha256(inventory_protocol: str) -> str:
    registry = default_tool_registry(inventory_protocol=inventory_protocol)
    payload = json.dumps(
        [definition.model_dump(mode="json") for definition in registry.definitions()],
        sort_keys=True,
        separators=(",", ":"),
    )
    return _sha256_text(payload)


def _unit_form(
    variety_id: str,
    concept_id: str,
    segments: tuple[str, ...],
    units: tuple[tuple[str, str, tuple[int, ...]], ...],
    *,
    suffix: str = "",
) -> LexicalForm:
    form_id = f"{variety_id}:{concept_id}{suffix}"
    pieces = tuple(
        EvidencePiece(
            unit_id=unit_id,
            cognate_set_id=cog_id,
            kind="cognate" if cog_id is not None else "unknown",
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


def _build_split_lexicons(
    *,
    repeated_etymon_in_a: bool = False,
    noisy_overlap: bool = False,
) -> tuple[LanguageLexicon, LanguageLexicon]:
    """Two daughters where A=(p,f) before 'i' and B=(p,v) before 'a' (plus filler sets)."""
    forms_a: list[LexicalForm] = []
    forms_b: list[LexicalForm] = []

    if repeated_etymon_in_a:
        # One etymon `cog:rep` repeated across 5 concepts (must count as n=1, not 5),
        # plus 1 distinct etymon with 'a' so pattern A has support=2.
        for idx in range(5):
            cid = f"rep_{idx}"
            forms_a.append(
                _unit_form(
                    "A",
                    cid,
                    ("p", "i"),
                    (("u_rep", "cog:rep", (0, 1)),),
                )
            )
            forms_b.append(
                _unit_form(
                    "B",
                    cid,
                    ("f", "i"),
                    (("u_rep", "cog:rep", (0, 1)),),
                )
            )
        forms_a.append(
            _unit_form("A", "other_a", ("p", "a"), (("u_other", "cog:other", (0, 1)),))
        )
        forms_b.append(
            _unit_form("B", "other_a", ("f", "a"), (("u_other", "cog:other", (0, 1)),))
        )
        for idx in range(8):
            cid = f"b_{idx}"
            cog = f"cog:b_{idx}"
            forms_a.append(
                _unit_form("A", cid, ("p", "a"), ((f"ub_{idx}", cog, (0, 1)),))
            )
            forms_b.append(
                _unit_form("B", cid, ("v", "a"), ((f"ub_{idx}", cog, (0, 1)),))
            )
        return (
            LanguageLexicon(variety_id="A", name="A", forms=tuple(forms_a)),
            LanguageLexicon(variety_id="B", name="B", forms=tuple(forms_b)),
        )

    # High-support filler sets so the split pair sits far past page=5.
    for idx in range(12):
        cid = f"filler1_{idx}"
        forms_a.append(
            _unit_form("A", cid, ("k", "u"), ((f"uf1_{idx}", f"cog:f1_{idx}", (0, 1)),))
        )
        forms_b.append(
            _unit_form("B", cid, ("k", "u"), ((f"uf1_{idx}", f"cog:f1_{idx}", (0, 1)),))
        )
    for idx in range(11):
        cid = f"filler2_{idx}"
        forms_a.append(
            _unit_form("A", cid, ("t", "o"), ((f"uf2_{idx}", f"cog:f2_{idx}", (0, 1)),))
        )
        forms_b.append(
            _unit_form("B", cid, ("t", "o"), ((f"uf2_{idx}", f"cog:f2_{idx}", (0, 1)),))
        )
    for idx in range(10):
        cid = f"filler3_{idx}"
        forms_a.append(
            _unit_form("A", cid, ("m", "e"), ((f"uf3_{idx}", f"cog:f3_{idx}", (0, 1)),))
        )
        forms_b.append(
            _unit_form("B", cid, ("m", "e"), ((f"uf3_{idx}", f"cog:f3_{idx}", (0, 1)),))
        )

    # Pattern A: (p, f) across 9 etyma (all right='i', or 8 'i' + 1 'a' if noisy).
    for idx in range(9):
        cid = f"split_a_{idx}"
        cog = f"cog:sa_{idx}"
        ctx = "a" if (noisy_overlap and idx == 0) else "i"
        forms_a.append(_unit_form("A", cid, ("p", ctx), ((f"usa_{idx}", cog, (0, 1)),)))
        forms_b.append(_unit_form("B", cid, ("f", ctx), ((f"usa_{idx}", cog, (0, 1)),)))

    # Pattern B: (p, v) across 9 etyma (all right='a', or 8 'a' + 1 'i' if noisy).
    for idx in range(9):
        cid = f"split_b_{idx}"
        cog = f"cog:sb_{idx}"
        ctx = "i" if (noisy_overlap and idx == 0) else "a"
        forms_a.append(_unit_form("A", cid, ("p", ctx), ((f"usb_{idx}", cog, (0, 1)),)))
        forms_b.append(_unit_form("B", cid, ("v", ctx), ((f"usb_{idx}", cog, (0, 1)),)))

    return (
        LanguageLexicon(variety_id="A", name="A", forms=tuple(forms_a)),
        LanguageLexicon(variety_id="B", name="B", forms=tuple(forms_b)),
    )


def test_fisher_exact_two_sided_exactness_symmetry_and_boundaries() -> None:
    assert MAX_COMPLEMENTARY_CANDIDATES == 20
    assert MAX_CONTEXT_ASSOCIATION_PAIRS == 15
    assert DEFAULT_CONTEXT_ASSOCIATION_ALPHA == 0.01

    assert _fisher_exact_two_sided(0, 0, 0, 0) == 1.0
    assert _fisher_exact_two_sided(5, 0, 3, 0) == 1.0
    assert _fisher_exact_two_sided(0, 4, 0, 2) == 1.0
    assert _fisher_exact_two_sided(0, 0, 4, 3) == 1.0

    # Exact values against hypergeometric enumeration
    p_8 = _fisher_exact_two_sided(8, 0, 0, 8)
    assert p_8 == pytest.approx(2.0 / math.comb(16, 8), rel=0, abs=1e-15)
    assert p_8 < 0.001

    p_7 = _fisher_exact_two_sided(7, 1, 1, 7)
    assert p_7 == pytest.approx(130.0 / math.comb(16, 8), rel=0, abs=1e-15)
    assert p_7 > 0.01

    p_9 = _fisher_exact_two_sided(8, 1, 1, 8)
    assert p_9 == pytest.approx(164.0 / math.comb(18, 9), rel=0, abs=1e-15)
    assert p_9 <= 0.01

    # Row swap, column swap, and transpose symmetry
    for table in ((8, 0, 0, 8), (8, 1, 1, 8), (6, 2, 1, 7), (5, 0, 2, 7)):
        a, b, c, d = table
        base = _fisher_exact_two_sided(a, b, c, d)
        assert _fisher_exact_two_sided(c, d, a, b) == pytest.approx(base, abs=1e-15)
        assert _fisher_exact_two_sided(b, a, d, c) == pytest.approx(base, abs=1e-15)
        assert _fisher_exact_two_sided(a, c, b, d) == pytest.approx(base, abs=1e-15)

    with pytest.raises(ValueError, match="non-negative"):
        _fisher_exact_two_sided(-1, 2, 3, 4)


def test_etymon_unit_counting_does_not_inflate_repeated_etymon() -> None:
    lex_a, lex_b = _build_split_lexicons(repeated_etymon_in_a=True)
    amap, _ = evidence_map((lex_a, lex_b), LingPyAligner())
    inv = build_correspondence_sets(amap, node_ids=("A", "B"))

    # Pattern ('p', 'f') has 6 column occurrences (5 from cog:rep + 1 from cog:other),
    # so its etymon-unit support must be 2, NOT 6, and must not trigger Fisher p <= 0.01.
    pf = next(item for item in inv.recurrence_patterns if item.segments == ("p", "f"))
    assert pf.support == 2
    assert pf.occurrence_count == 6

    pairs, total = context_association_pairs(
        amap,
        inv.recurrence_patterns,
        node_ids=("A", "B"),
        recurrence_sets=inv.recurrence_patterns,
        min_support=2,
    )
    assert total == 0
    assert pairs == ()


def test_noisy_split_and_off_page_discovery_across_recurrence_and_local() -> None:
    lex_a, lex_b = _build_split_lexicons(noisy_overlap=True)
    ctx_default = AgentContext(
        node_id="P",
        child_lexicons=(lex_a, lex_b),
        aligner=LingPyAligner(),
    )
    ctx_ext = AgentContext(
        node_id="P",
        child_lexicons=(lex_a, lex_b),
        aligner=LingPyAligner(),
        report_extensions=frozenset({"context_association"}),
    )

    # 1. Default report_extensions=frozenset(): byte-identical keys (extension fields omitted)
    baseline = default_tool_registry(inventory_protocol="stored-hypothesis-v2").execute(
        LLMToolCall(
            call_id="base",
            name="summarize_correspondences",
            arguments={"reading": "recurrence", "include_outgroup": False, "limit": 5},
        ),
        ctx_default,
    )
    assert baseline.ok, baseline.error
    assert "context_association_pairs" not in baseline.result
    assert "context_association_pair_count" not in baseline.result

    # 2. Canonical stored-hypothesis (and stored-hypothesis-v2 alias) and full-payload SHA-256 digests stay pinned
    assert _sha256_text(load_agent_instructions(inventory_protocol="full-payload")) == PINNED_FULL_PAYLOAD_INSTRUCTION_SHA256
    assert _tool_schema_sha256("full-payload") == PINNED_FULL_PAYLOAD_TOOL_SCHEMA_SHA256
    assert _sha256_text(load_agent_instructions(inventory_protocol="stored-hypothesis")) == PINNED_STORED_HYPOTHESIS_INSTRUCTION_SHA256
    assert _tool_schema_sha256("stored-hypothesis") == PINNED_STORED_HYPOTHESIS_TOOL_SCHEMA_SHA256
    assert _sha256_text(load_agent_instructions(inventory_protocol="stored-hypothesis-v2")) == PINNED_STORED_HYPOTHESIS_INSTRUCTION_SHA256
    assert _tool_schema_sha256("stored-hypothesis-v2") == PINNED_STORED_HYPOTHESIS_TOOL_SCHEMA_SHA256

    # 3. With extension enabled and limit=4 pushing ('p','f') and ('p','v') off the page:
    #    complementary_candidates (page-scoped) misses them, while context_association_pairs catches them.
    rec_res = summarize_correspondences(
        SummarizeCorrespondencesV2Args(
            reading="recurrence",
            include_outgroup=False,
            min_support=2,
            limit=4,
        ),
        ctx_ext,
        "rec-offpage",
    )
    page_ids = {item.set_id for item in rec_res.sets}
    assert rec_res.context_association_pair_count is not None
    assert rec_res.context_association_pair_count >= 1
    assert rec_res.context_association_pairs is not None

    split_pair = next(
        pair
        for pair in rec_res.context_association_pairs
        if set(pair.segments) == {("p", "f"), ("p", "v")}
    )
    assert split_pair.set_ids[0] not in page_ids or split_pair.set_ids[1] not in page_ids
    assert split_pair.supports == (9, 9)
    assert split_pair.side == "right"
    assert split_pair.token in {"a", "i"}
    assert set(split_pair.with_token) == {1, 8}
    assert split_pair.tested_token_count >= 2
    assert split_pair.query is not None
    assert split_pair.query.reading == "recurrence"
    assert split_pair.query.segment == "p"
    assert split_pair.query.segment_node_id == "A"
    # Verify complementary_candidates on page does NOT contain the off-page noisy pair
    assert all(
        set(split_pair.set_ids) != set(cand.set_ids)
        for cand in rec_res.complementary_candidates
    )

    # 4. Under reading="local" with min_support=2 (where csu-* scopes each have support=1),
    #    context_association_pairs matches reading="recurrence" identically.
    local_res = summarize_correspondences(
        SummarizeCorrespondencesV2Args(
            reading="local",
            include_outgroup=False,
            min_support=2,
            limit=4,
        ),
        ctx_ext,
        "local-offpage",
    )
    assert local_res.sets == ()
    assert local_res.context_association_pair_count == rec_res.context_association_pair_count
    assert local_res.context_association_pairs == rec_res.context_association_pairs

    # 5. Passing pair.query back to summarize_correspondences retrieves both csp-* patterns & member_set_ids.
    followup = summarize_correspondences(
        SummarizeCorrespondencesV2Args(
            reading=split_pair.query.reading,
            segment=split_pair.query.segment,
            segment_node_id=split_pair.query.segment_node_id,
            include_outgroup=False,
            min_support=2,
        ),
        ctx_ext,
        "followup",
    )
    returned_by_id = {item.set_id: item for item in followup.sets}
    assert set(split_pair.set_ids) <= set(returned_by_id)
    assert all(returned_by_id[sid].member_set_ids for sid in split_pair.set_ids)


def test_legacy_reading_without_evidence_revision_supported() -> None:
    lex_a, lex_b = _build_split_lexicons(noisy_overlap=False)
    ctx = AgentContext(
        node_id="P",
        child_lexicons=(lex_a, lex_b),
        aligner=LingPyAligner(),
        report_extensions=frozenset({"context_association"}),
    )
    res = summarize_correspondences(
        SummarizeCorrespondencesArgs(
            respect_cognate_sets=False,
            include_outgroup=False,
            min_support=2,
            limit=4,
        ),
        ctx,
        "legacy",
    )
    assert res.reading == "legacy"
    assert res.evidence_revision is None
    assert res.context_association_pair_count is not None
    assert res.context_association_pair_count >= 1
    assert any(
        set(pair.segments) == {("p", "f"), ("p", "v")}
        for pair in (res.context_association_pairs or ())
    )
    split_pair = next(
        pair
        for pair in (res.context_association_pairs or ())
        if set(pair.segments) == {("p", "f"), ("p", "v")}
    )
    assert split_pair.query is not None
    assert split_pair.query.reading == "legacy"
    q_res = summarize_correspondences(split_pair.query, ctx, "legacy-followup")
    assert q_res.reading == "legacy"
    assert set(split_pair.set_ids) <= {item.set_id for item in q_res.sets}

    # [R2-MED-1] Round-trip via ToolRegistry.execute(...) directly on pair.query JSON
    registry = default_tool_registry(inventory_protocol="stored-hypothesis-v2")
    reg_q = registry.execute(
        LLMToolCall(
            call_id="legacy-reg-followup",
            name="summarize_correspondences",
            arguments={**split_pair.query.model_dump(mode="json"), "include_outgroup": False},
        ),
        ctx,
    )
    assert reg_q.ok, reg_q.error
    assert reg_q.result["reading"] == "legacy"
    assert set(split_pair.set_ids) <= {item["set_id"] for item in reg_q.result["sets"]}

    # Custom node_ids=["B", "A"] populates query.node_ids and round-trips via ToolRegistry.execute(...)
    custom_res = registry.execute(
        LLMToolCall(
            call_id="custom-nodes",
            name="summarize_correspondences",
            arguments={
                "reading": "recurrence",
                "node_ids": ["B", "A"],
                "include_outgroup": False,
                "limit": 4,
            },
        ),
        ctx,
    )
    assert custom_res.ok, custom_res.error
    custom_pair = next(
        p
        for p in custom_res.result["context_association_pairs"]
        if {tuple(s) for s in p["segments"]} == {("f", "p"), ("v", "p")}
    )
    assert custom_pair["query"]["node_ids"] == ["B", "A"]
    custom_q = registry.execute(
        LLMToolCall(
            call_id="custom-nodes-q",
            name="summarize_correspondences",
            arguments={**custom_pair["query"], "include_outgroup": False},
        ),
        ctx,
    )
    assert custom_q.ok, custom_q.error
    assert set(custom_pair["set_ids"]) <= {item["set_id"] for item in custom_q.result["sets"]}


def test_high4_three_daughter_missing_witness_suppressed_while_present_deletion_fires() -> None:
    """[HIGH-4]: Word-absent daughter never fabricates splits; word-present deletion still fires."""
    forms_a: list[LexicalForm] = []
    forms_b: list[LexicalForm] = []
    forms_c: list[LexicalForm] = []

    # 10 full concepts: ka / ka / ko (C shifts *a > o unconditioned; zero k-splits)
    for idx in range(10):
        cid = f"full_k_{idx}"
        cog = f"cog:fk_{idx}"
        forms_a.append(_unit_form("A", cid, ("k", "a"), ((f"ufk_{idx}", cog, (0, 1)),)))
        forms_b.append(_unit_form("B", cid, ("k", "a"), ((f"ufk_{idx}", cog, (0, 1)),)))
        forms_c.append(_unit_form("C", cid, ("k", "o"), ((f"ufk_{idx}", cog, (0, 1)),)))

    # 8 C-missing concepts: ka / ka / —
    for idx in range(8):
        cid = f"miss_c_{idx}"
        cog = f"cog:mc_{idx}"
        forms_a.append(_unit_form("A", cid, ("k", "a"), ((f"umc_{idx}", cog, (0, 1)),)))
        forms_b.append(_unit_form("B", cid, ("k", "a"), ((f"umc_{idx}", cog, (0, 1)),)))

    # Genuine *p conditioned split across all 3 daughters: 7 pi/fi/pi vs 7 pu/vu/pu
    for idx in range(7):
        cid = f"split_pi_{idx}"
        cog = f"cog:spi_{idx}"
        forms_a.append(_unit_form("A", cid, ("p", "i"), ((f"uspi_{idx}", cog, (0, 1)),)))
        forms_b.append(_unit_form("B", cid, ("f", "i"), ((f"uspi_{idx}", cog, (0, 1)),)))
        forms_c.append(_unit_form("C", cid, ("p", "i"), ((f"uspi_{idx}", cog, (0, 1)),)))
    for idx in range(7):
        cid = f"split_pu_{idx}"
        cog = f"cog:spu_{idx}"
        forms_a.append(_unit_form("A", cid, ("p", "u"), ((f"uspu_{idx}", cog, (0, 1)),)))
        forms_b.append(_unit_form("B", cid, ("v", "u"), ((f"uspu_{idx}", cog, (0, 1)),)))
        forms_c.append(_unit_form("C", cid, ("p", "u"), ((f"uspu_{idx}", cog, (0, 1)),)))

    ctx = AgentContext(
        node_id="P",
        child_lexicons=(
            LanguageLexicon(variety_id="A", name="A", forms=tuple(forms_a)),
            LanguageLexicon(variety_id="B", name="B", forms=tuple(forms_b)),
            LanguageLexicon(variety_id="C", name="C", forms=tuple(forms_c)),
        ),
        aligner=LingPyAligner(),
        report_extensions=frozenset({"context_association"}),
    )
    res = summarize_correspondences(
        SummarizeCorrespondencesV2Args(reading="recurrence", include_outgroup=False),
        ctx,
        "high4-missing",
    )
    pairs = res.context_association_pairs or ()
    assert pairs, "genuine *p split should be surfaced"
    assert all(
        set(pair.segments) != {("k", "k", "k"), ("k", "k", None)}
        for pair in pairs
    )
    assert set(pairs[0].segments) == {("p", "f", "p"), ("p", "v", "p")}

    # Now test genuine conditioned deletion in word-present daughter C:
    # 10 concepts ka/ka/ka vs 10 concepts ko/ko/o (C is present in the alignment, k deleted before o).
    del_a: list[LexicalForm] = []
    del_b: list[LexicalForm] = []
    del_c: list[LexicalForm] = []
    for idx in range(10):
        cid = f"del_keep_{idx}"
        cog = f"cog:dk_{idx}"
        del_a.append(_unit_form("A", cid, ("k", "a"), ((f"udk_{idx}", cog, (0, 1)),)))
        del_b.append(_unit_form("B", cid, ("k", "a"), ((f"udk_{idx}", cog, (0, 1)),)))
        del_c.append(_unit_form("C", cid, ("k", "a"), ((f"udk_{idx}", cog, (0, 1)),)))
    for idx in range(10):
        cid = f"del_drop_{idx}"
        cog = f"cog:dd_{idx}"
        del_a.append(_unit_form("A", cid, ("k", "o"), ((f"udd_{idx}", cog, (0, 1)),)))
        del_b.append(_unit_form("B", cid, ("k", "o"), ((f"udd_{idx}", cog, (0, 1)),)))
        del_c.append(_unit_form("C", cid, ("o",), ((f"udd_{idx}", cog, (0,)),)))

    ctx_del = AgentContext(
        node_id="P",
        child_lexicons=(
            LanguageLexicon(variety_id="A", name="A", forms=tuple(del_a)),
            LanguageLexicon(variety_id="B", name="B", forms=tuple(del_b)),
            LanguageLexicon(variety_id="C", name="C", forms=tuple(del_c)),
        ),
        aligner=LingPyAligner(),
        report_extensions=frozenset({"context_association"}),
    )
    del_res = summarize_correspondences(
        SummarizeCorrespondencesV2Args(reading="recurrence", include_outgroup=False),
        ctx_del,
        "high4-del",
    )
    assert any(
        set(pair.segments) == {("k", "k", "k"), ("k", "k", None)}
        for pair in (del_res.context_association_pairs or ())
    )


def test_r2_high1_non_cognate_lexical_replacement_produces_zero_false_positives() -> None:
    """[R2-HIGH-1]: Replacing missing C with non-cognate C words under cog:repl_* suppresses artifacts."""
    forms_a: list[LexicalForm] = []
    forms_b: list[LexicalForm] = []
    forms_c: list[LexicalForm] = []

    # 10 full concepts: ka / ka / ko (C shifts *a > o unconditioned)
    for idx in range(10):
        cid = f"full_k_{idx}"
        cog = f"cog:fk_{idx}"
        forms_a.append(_unit_form("A", cid, ("k", "a"), ((f"ufk_{idx}", cog, (0, 1)),)))
        forms_b.append(_unit_form("B", cid, ("k", "a"), ((f"ufk_{idx}", cog, (0, 1)),)))
        forms_c.append(_unit_form("C", cid, ("k", "o"), ((f"ufk_{idx}", cog, (0, 1)),)))

    # 8 C-missing concepts where C has an unrelated non-cognate word ("p", "u") under cog:repl_*
    for idx in range(8):
        cid = f"miss_c_{idx}"
        cog = f"cog:mc_{idx}"
        forms_a.append(_unit_form("A", cid, ("k", "a"), ((f"umc_{idx}", cog, (0, 1)),)))
        forms_b.append(_unit_form("B", cid, ("k", "a"), ((f"umc_{idx}", cog, (0, 1)),)))
        forms_c.append(
            _unit_form("C", cid, ("p", "u"), ((f"urepl_{idx}", f"cog:repl_{idx}", (0, 1)),))
        )

    # Genuine *p conditioned split across all 3 daughters: 7 pi/fi/pi vs 7 pu/vu/pu
    for idx in range(7):
        cid = f"split_pi_{idx}"
        cog = f"cog:spi_{idx}"
        forms_a.append(_unit_form("A", cid, ("p", "i"), ((f"uspi_{idx}", cog, (0, 1)),)))
        forms_b.append(_unit_form("B", cid, ("f", "i"), ((f"uspi_{idx}", cog, (0, 1)),)))
        forms_c.append(_unit_form("C", cid, ("p", "i"), ((f"uspi_{idx}", cog, (0, 1)),)))
    for idx in range(7):
        cid = f"split_pu_{idx}"
        cog = f"cog:spu_{idx}"
        forms_a.append(_unit_form("A", cid, ("p", "u"), ((f"uspu_{idx}", cog, (0, 1)),)))
        forms_b.append(_unit_form("B", cid, ("v", "u"), ((f"uspu_{idx}", cog, (0, 1)),)))
        forms_c.append(_unit_form("C", cid, ("p", "u"), ((f"uspu_{idx}", cog, (0, 1)),)))

    ctx = AgentContext(
        node_id="P",
        child_lexicons=(
            LanguageLexicon(variety_id="A", name="A", forms=tuple(forms_a)),
            LanguageLexicon(variety_id="B", name="B", forms=tuple(forms_b)),
            LanguageLexicon(variety_id="C", name="C", forms=tuple(forms_c)),
        ),
        aligner=LingPyAligner(),
        report_extensions=frozenset({"context_association"}),
    )
    res = summarize_correspondences(
        SummarizeCorrespondencesV2Args(reading="recurrence", include_outgroup=False),
        ctx,
        "r2-high1-repl",
    )
    pairs = res.context_association_pairs or ()
    # Neither ('k','k','k') vs ('k','k',None) nor cross-unit ('a','a','o') vs ('a','a',None) may fire.
    assert all(
        set(pair.segments)
        not in (
            {("k", "k", "k"), ("k", "k", None)},
            {("a", "a", "o"), ("a", "a", None)},
        )
        for pair in pairs
    )
    assert any(
        set(pair.segments) == {("p", "f", "p"), ("p", "v", "p")}
        for pair in pairs
    )

    # With min_attested_children=2 (excluding 1-daughter cog:repl singletons), only *p split fires #0.
    res_att2 = summarize_correspondences(
        SummarizeCorrespondencesV2Args(
            reading="recurrence",
            min_attested_children=2,
            include_outgroup=False,
        ),
        ctx,
        "r2-high1-repl-att2",
    )
    assert len(res_att2.context_association_pairs or ()) == 1
    assert set(res_att2.context_association_pairs[0].segments) == {
        ("p", "f", "p"),
        ("p", "v", "p"),
    }

    # With non-overlapping C replacement ("t", "e"), even min_attested_children=1 yields only *p split.
    forms_c_te = [
        (
            _unit_form(
                "C",
                f.concept_id,
                ("t", "e"),
                ((f"urepl_{f.concept_id}", f"cog:repl_{f.concept_id}", (0, 1)),),
            )
            if f.concept_id.startswith("miss_c_")
            else f
        )
        for f in forms_c
    ]
    ctx_te = AgentContext(
        node_id="P",
        child_lexicons=(
            LanguageLexicon(variety_id="A", name="A", forms=tuple(forms_a)),
            LanguageLexicon(variety_id="B", name="B", forms=tuple(forms_b)),
            LanguageLexicon(variety_id="C", name="C", forms=tuple(forms_c_te)),
        ),
        aligner=LingPyAligner(),
        report_extensions=frozenset({"context_association"}),
    )
    res_te = summarize_correspondences(
        SummarizeCorrespondencesV2Args(reading="recurrence", include_outgroup=False),
        ctx_te,
        "r2-high1-te",
    )
    assert len(res_te.context_association_pairs or ()) == 1
    assert set(res_te.context_association_pairs[0].segments) == {
        ("p", "f", "p"),
        ("p", "v", "p"),
    }


def test_med7_direct_csu_auto_derives_and_subset_map_never_exceeds_support() -> None:
    """[MED-7]: Direct csu-* call with recurrence_sets=() works; subset map stays in bounds."""
    lex_a, lex_b = _build_split_lexicons(noisy_overlap=False)
    amap_full, _ = evidence_map((lex_a, lex_b), LingPyAligner())
    inv_full = build_correspondence_sets(amap_full, node_ids=("A", "B"))

    # Direct call with csu-* sets and empty recurrence_sets=() auto-derives csp-* patterns.
    pairs, total = context_association_pairs(
        amap_full,
        inv_full.sets,
        node_ids=("A", "B"),
        min_support=2,
    )
    assert total >= 1
    assert any(set(p.segments) == {("p", "f"), ("p", "v")} for p in pairs)

    # Passing full-map patterns (support=9) against a 6-concept subset alignment_map
    # must measure n_a=n_b=6 from alignment_map without raising ValidationError.
    keep_concepts = {f"split_a_{i}" for i in range(6)} | {f"split_b_{i}" for i in range(6)}
    sub_amap = amap_full.model_copy(
        update={
            "alignments": tuple(
                al for al in amap_full.alignments if al.concept_id in keep_concepts
            )
        }
    )
    sub_pairs, sub_total = context_association_pairs(
        sub_amap,
        inv_full.recurrence_patterns,
        node_ids=("A", "B"),
        recurrence_sets=inv_full.recurrence_patterns,
        min_support=2,
    )
    assert sub_total >= 1
    assert sub_pairs[0].supports == (6, 6)
    assert set(sub_pairs[0].with_token) == {0, 6}


@pytest.mark.skipif(
    not (POLYNESIAN_BENCHMARK_PATH.exists() and BURMISH_BENCHMARK_PATH.exists()),
    reason="Real benchmark files not present in checkout",
)
def test_real_polynesian_and_burmish_leaf_nodes_fast_and_surface_off_page_pairs() -> None:
    cases = (
        (
            POLYNESIAN_BENCHMARK_PATH,
            "tahitic",
            (
                "walworthpolynesian:Maori",
                "walworthpolynesian:Tahitian",
                "walworthpolynesian:Rarotongan",
            ),
        ),
        (
            POLYNESIAN_BENCHMARK_PATH,
            "tongic",
            (
                "walworthpolynesian:Tongan",
                "walworthpolynesian:Niuean",
            ),
        ),
        (
            BURMISH_BENCHMARK_PATH,
            "maruic",
            (
                "hillburmish:Atsi",
                "hillburmish:Bola",
                "hillburmish:Lashi",
                "hillburmish:Maru",
            ),
        ),
    )
    for path, node_id, child_ids in cases:
        payload = WorkbenchPayload.model_validate_json(path.read_text(encoding="utf-8"))
        ds = ingest_payload(payload)
        lex_by_id = {lex.variety_id: lex for lex in ds.lexicons}
        ctx = AgentContext(
            node_id=node_id,
            child_lexicons=tuple(lex_by_id[cid] for cid in child_ids),
            aligner=LingPyAligner(),
            concepts=ds.concepts,
            report_extensions=frozenset({"context_association"}),
        )
        t0 = time.perf_counter()
        res = summarize_correspondences(
            SummarizeCorrespondencesV2Args(
                reading="recurrence",
                include_outgroup=False,
                limit=25,
            ),
            ctx,
            f"real-{node_id}",
        )
        elapsed = time.perf_counter() - t0
        assert elapsed < 0.5
        assert res.context_association_pair_count is not None
        assert res.context_association_pair_count >= 1
        assert res.context_association_pairs is not None

        page_ids = {item.set_id for item in res.sets}
        off_page = [
            pair
            for pair in res.context_association_pairs
            if pair.set_ids[0] not in page_ids or pair.set_ids[1] not in page_ids
        ]
        assert off_page, f"{node_id} expected at least one off-page context association pair"

        # Actionable query check on the top surfaced pair
        top = res.context_association_pairs[0]
        assert top.query is not None
        q_res = summarize_correspondences(
            SummarizeCorrespondencesV2Args(
                reading=top.query.reading,
                segment=top.query.segment,
                segment_node_id=top.query.segment_node_id,
                include_outgroup=False,
                limit=50,
            ),
            ctx,
            f"real-{node_id}-q",
        )
        q_ids = {item.set_id for item in q_res.sets}
        assert set(top.set_ids) <= q_ids
