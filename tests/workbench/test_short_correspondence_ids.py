"""Unit and integration tests for compact correspondence, alignment, and overlay IDs."""

from __future__ import annotations

import hashlib
import json
import re

from cognate_reconstruction.agent.context import AgentContext
from cognate_reconstruction.agent.schemas import LLMToolCall
from cognate_reconstruction.agent.tools import default_tool_registry
from cognate_reconstruction.agent.tools.inventory_evidence import (
    column_bindings,
    node_inventory,
)
from cognate_reconstruction.alignment.correspondence_sets import (
    build_correspondence_sets,
    unit_set_id_map,
)
from cognate_reconstruction.alignment.lingpy_adapter import LingPyAligner
from cognate_reconstruction.alignment.short_ids import (
    is_legacy_local_set_id,
    is_legacy_pattern_id,
    is_local_set_id,
    is_pattern_id,
    short_base36,
)
from cognate_reconstruction.alignment.units import evidence_map
from cognate_reconstruction.schemas.evidence import (
    EvidencePiece,
    FormAnalysis,
    PieceSource,
    UnitOrderClaim,
    digest,
)
from cognate_reconstruction.schemas.lexicon import LanguageLexicon, LexicalForm
from cognate_reconstruction.schemas.traversal import (
    EvidenceKind,
    EvidenceRelation,
    NodeEvidence,
)


def _form(
    variety_id: str,
    concept_id: str,
    segments: tuple[str, ...],
    *,
    form_id: str | None = None,
    cognate_set_id: str | None = None,
    pieces: tuple[tuple[str, str | None, tuple[int, ...]], ...] | None = None,
) -> LexicalForm:
    fid = form_id or f"{variety_id}:{concept_id}"
    if pieces is not None:
        ev_pieces = tuple(
            EvidencePiece(
                unit_id=uid,
                cognate_set_id=csid,
                kind="cognate" if csid else "unknown",
                segment_indices=indices,
                sources=(
                    PieceSource(
                        form_id=fid,
                        cognate_set_id=csid,
                        segment_indices=indices,
                    ),
                ),
            )
            for uid, csid, indices in pieces
        )
        analysis = FormAnalysis(claim="source", pieces=ev_pieces)
    else:
        csid = cognate_set_id or f"cog_{concept_id}"
        indices = tuple(range(len(segments)))
        analysis = FormAnalysis(
            claim="source",
            pieces=(
                EvidencePiece(
                    unit_id=f"cog:{csid}",
                    cognate_set_id=csid,
                    kind="cognate",
                    segment_indices=indices,
                    sources=(
                        PieceSource(
                            form_id=fid,
                            cognate_set_id=csid,
                            segment_indices=indices,
                        ),
                    ),
                ),
            ),
        )
    return LexicalForm(
        form_id=fid,
        variety_id=variety_id,
        concept_id=concept_id,
        segments=segments,
        cognate_set_id=cognate_set_id or f"cog_{concept_id}",
        analysis=analysis,
    )


def _three_child_context() -> AgentContext:
    lex_a = LanguageLexicon(
        variety_id="A",
        name="LangA",
        forms=(
            _form("A", "one", ("p", "a", "t", "a")),
            _form("A", "two", ("p", "a", "k", "a")),
            _form("A", "three", ("p", "i", "t", "a")),
            _form("A", "four", ("t", "a", "k", "i")),
        ),
    )
    lex_b = LanguageLexicon(
        variety_id="B",
        name="LangB",
        forms=(
            _form("B", "one", ("f", "a", "t", "a")),
            _form("B", "two", ("f", "a", "k", "a")),
            _form("B", "three", ("f", "i", "t", "a")),
            _form("B", "four", ("t", "a", "k", "i")),
        ),
    )
    lex_c = LanguageLexicon(
        variety_id="C",
        name="LangC",
        forms=(
            _form("C", "one", ("p", "a", "t", "a")),
            _form("C", "two", ("p", "a", "k", "a")),
            _form("C", "three", ("p", "i", "t", "a")),
            _form("C", "four", ("t", "a", "k", "i")),
        ),
    )
    out = LanguageLexicon(
        variety_id="OUT",
        name="Outgroup",
        forms=(
            _form("OUT", "one", ("p", "a", "t", "a")),
            _form("OUT", "two", ("p", "a", "k", "a")),
            _form("OUT", "three", ("p", "i", "t", "a")),
            _form("OUT", "four", ("t", "a", "k", "i")),
        ),
    )
    return AgentContext(
        node_id="P",
        child_lexicons=(lex_a, lex_b, lex_c),
        aligner=LingPyAligner(),
        evidence=(
            NodeEvidence(node_id="A", kind=EvidenceKind.OBSERVED, relation=EvidenceRelation.ACTIVE_CHILD, lexicon=lex_a),
            NodeEvidence(node_id="B", kind=EvidenceKind.OBSERVED, relation=EvidenceRelation.ACTIVE_CHILD, lexicon=lex_b),
            NodeEvidence(node_id="C", kind=EvidenceKind.OBSERVED, relation=EvidenceRelation.ACTIVE_CHILD, lexicon=lex_c),
            NodeEvidence(node_id="OUT", kind=EvidenceKind.OBSERVED, relation=EvidenceRelation.OUTGROUP, lexicon=out),
        ),
    )


def _exec(ctx: AgentContext, name: str, call_id: str, **arguments):
    reg = default_tool_registry(inventory_protocol="stored-hypothesis")
    return reg.execute(
        LLMToolCall(call_id=call_id, name=name, arguments=arguments),
        ctx,
    )


def test_base_correspondence_alignment_and_column_ids_are_compact_and_deterministic() -> None:
    ctx = _three_child_context()
    inv1, map1 = node_inventory(ctx, segmentation_overlay_id=None, alignment_overlay_id=None)
    inv2, map2 = node_inventory(ctx, segmentation_overlay_id=None, alignment_overlay_id=None)

    assert [p.set_id for p in inv1.recurrence_patterns] == [
        p.set_id for p in inv2.recurrence_patterns
    ]
    assert [s.set_id for s in inv1.sets] == [s.set_id for s in inv2.sets]

    # Patterns are sequential P1..Pn in canonical descending-support order
    assert [p.set_id for p in inv1.recurrence_patterns] == [
        f"P{i}" for i in range(1, len(inv1.recurrence_patterns) + 1)
    ]
    # Local sets are sequential U1..Un in canonical descending-support order
    assert [s.set_id for s in inv1.sets] == [
        f"U{i}" for i in range(1, len(inv1.sets) + 1)
    ]
    assert all(is_pattern_id(p.set_id) and not is_local_set_id(p.set_id) for p in inv1.recurrence_patterns)
    assert all(is_local_set_id(s.set_id) and not is_pattern_id(s.set_id) for s in inv1.sets)
    assert all(not is_legacy_pattern_id(p.set_id) for p in inv1.recurrence_patterns)
    assert all(not is_legacy_local_set_id(s.set_id) for s in inv1.sets)

    # Column bindings match build_correspondence_sets 100%
    bindings = column_bindings(map1, ctx.child_ids)
    set_ids = {s.set_id for s in inv1.sets}
    assert bindings
    assert all(b.set_id in set_ids for b in bindings)

    # Tuple-local alignment, column, and analysis IDs are compact and contain no ":"
    for aln in map1.alignments:
        assert re.fullmatch(r"g[0-9a-z]{6}", aln.alignment_id)
        for idx, col in enumerate(aln.evidence_columns):
            assert re.fullmatch(rf"c{aln.alignment_id[1:]}\.{idx}", col.column_id)
            assert ":" not in col.column_id
        for member in aln.members:
            if member.analysis_id is not None:
                assert re.fullmatch(r"n[0-9a-z]{6}", member.analysis_id)

    # Concept-filtered get_alignments produces identical tuple-local column & alignment IDs
    ga = _exec(ctx, "get_alignments", "ga-1", node_ids=list(ctx.child_ids), concept_ids=["one"])
    assert ga.ok, ga.error
    full_one = next(a for a in map1.alignments if a.concept_id == "one")
    scoped_one = ga.result["alignment_map"]["alignments"][0]
    assert scoped_one["alignment_id"] == full_one.alignment_id
    assert [c["column_id"] for c in scoped_one["evidence_columns"]] == [
        c.column_id for c in full_one.evidence_columns
    ]


def test_concept_scoped_survey_preserves_full_node_pattern_and_local_ids() -> None:
    ctx = _three_child_context()
    full_survey = _exec(
        ctx, "summarize_correspondences", "s-full", min_support=1, reading="recurrence"
    )
    assert full_survey.ok, full_survey.error
    full_by_seg = {tuple(r["segments"]): r["set_id"] for r in full_survey.result["sets"]}

    scoped_survey = _exec(
        ctx,
        "summarize_correspondences",
        "s-scoped",
        min_support=1,
        reading="recurrence",
        concept_ids=["four"],
    )
    assert scoped_survey.ok, scoped_survey.error
    for row in scoped_survey.result["sets"]:
        assert row["set_id"] == full_by_seg[tuple(row["segments"])]

    # Outgroup profiles on scoped survey also match full-node IDs
    full_local = _exec(
        ctx, "summarize_correspondences", "s-loc-full", min_support=1, reading="local"
    )
    scoped_local = _exec(
        ctx,
        "summarize_correspondences",
        "s-loc-scoped",
        min_support=1,
        reading="local",
        concept_ids=["one"],
    )
    assert full_local.ok and scoped_local.ok
    full_local_by_key = {
        (tuple(r["segments"]), r["scope_id"]): r["set_id"]
        for r in full_local.result["sets"]
    }
    for row in scoped_local.result["sets"]:
        assert row["set_id"] == full_local_by_key[(tuple(row["segments"]), row["scope_id"])]
    assert any(p["set_id"] == full_local_by_key[(("p", "f", "p"), "cog:cog_one")] for p in scoped_local.result["outgroup_reflexes"])


def test_overlays_realign_unit_orders_and_subsets_strictly_invalidate_earlier_ids() -> None:
    ctx = _three_child_context()
    base_inv, _ = node_inventory(ctx, segmentation_overlay_id=None, alignment_overlay_id=None)
    base_pat_ids = {p.set_id for p in base_inv.recurrence_patterns}
    base_set_ids = {s.set_id for s in base_inv.sets}

    # 1. Segmentation overlay gets monotonic m1 and suffixes IDs with -m1
    seg1 = _exec(
        ctx,
        "segment_morphemes",
        "seg-1",
        segmentations=[{"form_id": "A:one", "segments": ["p", "a", "+", "t", "a"]}],
        rationale="test boundary",
    )
    assert seg1.ok, seg1.error
    m1 = seg1.result["segmentation_overlay_id"]
    assert m1 == "m1"

    # Idempotent identical segmentation returns the same m1
    seg1_dup = _exec(
        ctx,
        "segment_morphemes",
        "seg-1-dup",
        segmentations=[{"form_id": "A:one", "segments": ["p", "a", "+", "t", "a"]}],
        rationale="same boundary",
    )
    assert seg1_dup.ok and seg1_dup.result["segmentation_overlay_id"] == "m1"

    # Legacy seg-<12hex> alias resolves transparently to m1
    legacy_seg_id = next(iter(ctx._legacy_overlay_aliases))
    assert legacy_seg_id.startswith("seg-")
    assert ctx.resolve_overlay_id(legacy_seg_id) == "m1"
    assert ctx.forms_for_overlay(legacy_seg_id)["A:one"].segments == ("p", "a", "+", "t", "a")

    m1_inv, _ = node_inventory(ctx, segmentation_overlay_id=m1, alignment_overlay_id=None)
    m1_pat_ids = {p.set_id for p in m1_inv.recurrence_patterns}
    m1_set_ids = {s.set_id for s in m1_inv.sets}
    assert all(pid.endswith("-m1") for pid in m1_pat_ids)
    assert all(sid.endswith("-m1") for sid in m1_set_ids)
    assert not (base_pat_ids & m1_pat_ids)
    assert not (base_set_ids & m1_set_ids)

    # 2. Failed realign rolls back counter so next valid realign still gets a1
    bad_aln = _exec(
        ctx,
        "realign",
        "aln-bad",
        overrides=[
            {
                "concept_id": "one",
                "rows": [["p", "a", "t", "a"], ["f", "a", "t", "a"], ["p", "a", "t", "a"]],
                "joins_set_id": "P999",
                "rationale": "invalid join target",
            }
        ],
        rationale="should fail and roll back counter",
    )
    assert not bad_aln.ok
    assert ctx._alignment_overlay_counter == 0

    good_aln = _exec(
        ctx,
        "realign",
        "aln-good",
        overrides=[
            {
                "concept_id": "one",
                "rows": [["p", "a", "t", "a"], ["f", "a", "t", "a"], ["p", "a", "t", "a"]],
                "joins_set_id": None,
                "rationale": "explicit alignment overlay",
            }
        ],
        rationale="valid alignment overlay",
    )
    assert good_aln.ok, good_aln.error
    a1 = good_aln.result["alignment_overlay_id"]
    assert a1 == "a1"

    # Legacy aln-<12hex> alias resolves transparently to a1
    legacy_aln_id = next(iter(ctx._legacy_alignment_overlay_aliases))
    assert legacy_aln_id.startswith("aln-")
    assert ctx.resolve_alignment_overlay_id(legacy_aln_id) == "a1"

    a1_inv, _ = node_inventory(ctx, segmentation_overlay_id=None, alignment_overlay_id=a1)
    assert all(pid.endswith("-a1") for pid in {p.set_id for p in a1_inv.recurrence_patterns})
    assert all(sid.endswith("-a1") for sid in {s.set_id for s in a1_inv.sets})
    assert not (base_set_ids & {s.set_id for s in a1_inv.sets})

    # Stacked m1 + a1 produces -m1a1, disjoint from base, m1, and a1
    m1a1 = _exec(
        ctx,
        "realign",
        "aln-m1",
        segmentation_overlay_id=m1,
        overrides=[
            {
                "concept_id": "two",
                "rows": [["p", "a", "k", "a"], ["f", "a", "k", "a"], ["p", "a", "k", "a"]],
                "joins_set_id": None,
                "rationale": "stacked overlay",
            }
        ],
        rationale="stacked",
    )
    assert m1a1.ok, m1a1.error
    a2 = m1a1.result["alignment_overlay_id"]
    assert a2 == "a2"
    m1a2_inv, _ = node_inventory(ctx, segmentation_overlay_id=m1, alignment_overlay_id=a2)
    assert all(pid.endswith("-m1a2") for pid in {p.set_id for p in m1a2_inv.recurrence_patterns})

    # 3. Subset node_ids survey gets -s<3base36> tag, disjoint from full-node IDs
    sub_survey = _exec(
        ctx,
        "summarize_correspondences",
        "s-sub",
        node_ids=["A", "B"],
        min_support=1,
        reading="recurrence",
    )
    assert sub_survey.ok, sub_survey.error
    sub_ids = {r["set_id"] for r in sub_survey.result["sets"]}
    assert sub_ids and not (sub_ids & base_pat_ids)
    assert all(re.fullmatch(r"P[1-9]\d*-s[0-9a-z]{3}", sid) for sid in sub_ids)

    # Attempting to commit a subset pattern ID against full node is rejected
    bad_sub_commit = _exec(
        ctx,
        "test_proto_assembly",
        "bad-sub",
        shared_claims=[
            {
                "pattern_id": next(iter(sub_ids)),
                "proto_segment": "p",
                "confidence": 0.9,
                "rationale": "wrong scope id",
            }
        ],
        residue_policy="drop",
    )
    assert not bad_sub_commit.ok
    assert bad_sub_commit.error.code == "unknown-correspondence-set"

    # 4. Stale base ID rejected under alignment overlay a1
    stale = _exec(
        ctx,
        "test_proto_assembly",
        "stale-base",
        alignment_overlay_id=a1,
        shared_claims=[
            {
                "pattern_id": "P1",
                "proto_segment": "a",
                "confidence": 1.0,
                "rationale": "stale base pattern",
            }
        ],
        residue_policy="drop",
    )
    assert not stale.ok
    assert stale.error.code == "unknown-correspondence-set"

    # 5. unit_orders produces -r<4base36> tag, disjoint from base
    uo = (UnitOrderClaim(concept_id="one", unit_ids=("cog:cog_one",), rationale="explicit"),)
    uo_inv, _ = node_inventory(
        ctx, segmentation_overlay_id=None, alignment_overlay_id=None, unit_orders=uo
    )
    uo_ids = {p.set_id for p in uo_inv.recurrence_patterns}
    assert uo_ids and not (uo_ids & base_pat_ids)
    assert all(re.fullmatch(r"P[1-9]\d*-r[0-9a-z]{4}", pid) for pid in uo_ids)


def test_stored_hypothesis_handles_patch_drop_hints_and_commit() -> None:
    ctx = _three_child_context()
    inv, _ = node_inventory(ctx, segmentation_overlay_id=None, alignment_overlay_id=None)
    pf = next(p for p in inv.recurrence_patterns if p.segments == ("p", "f", "p"))
    aa = next(p for p in inv.recurrence_patterns if p.segments == ("a", "a", "a"))

    p1 = _exec(
        ctx,
        "test_proto_assembly",
        "prev-1",
        shared_claims=[
            {
                "pattern_id": pf.set_id,
                "proto_segment": "p",
                "confidence": 0.95,
                "rationale": "initial *p retained in A, C and lenited to f in B",
            }
        ],
        residue_policy="retain_from_witness",
        residue_witness_child_id="A",
    )
    assert p1.ok, p1.error
    assert p1.result["hypothesis_id"] == "h1"

    # Identical preview deduplicates to h1
    p1_again = _exec(
        ctx,
        "test_proto_assembly",
        "prev-1b",
        shared_claims=[
            {
                "pattern_id": pf.set_id,
                "proto_segment": "p",
                "confidence": 0.95,
                "rationale": "initial *p retained in A, C and lenited to f in B",
            }
        ],
        residue_policy="retain_from_witness",
        residue_witness_child_id="A",
    )
    assert p1_again.ok and p1_again.result["hypothesis_id"] == "h1"

    # Incremental patch allocates h2
    p2 = _exec(
        ctx,
        "test_proto_assembly",
        "prev-2",
        base_hypothesis_id="h1",
        shared_claims=[
            {
                "pattern_id": aa.set_id,
                "proto_segment": "a",
                "confidence": 1.0,
                "rationale": "unanimous *a",
            }
        ],
    )
    assert p2.ok, p2.error
    assert p2.result["hypothesis_id"] == "h2"

    # Wrong-prefix hints work for U* in drop_pattern_ids and P* in drop_set_ids
    wrong_drop_pat = _exec(
        ctx,
        "test_proto_assembly",
        "bad-drop-pat",
        base_hypothesis_id="h2",
        drop_pattern_ids=[pf.member_set_ids[0]],
    )
    assert not wrong_drop_pat.ok
    assert "drop_set_ids" in wrong_drop_pat.error.remediation

    wrong_drop_set = _exec(
        ctx,
        "test_proto_assembly",
        "bad-drop-set",
        base_hypothesis_id="h2",
        drop_set_ids=[pf.set_id],
    )
    assert not wrong_drop_set.ok
    assert "drop_pattern_ids" in wrong_drop_set.error.remediation

    # Commit via compact handle h2
    commit = _exec(
        ctx,
        "commit_reconstruction",
        "commit-1",
        node_id="P",
        hypothesis_id="h2",
        anomalies=[],
        summary="Compact ID reconstruction commit.",
    )
    assert commit.ok, commit.error
    assert ctx.commit is not None


def test_short_base36_and_significant_payload_size_reduction() -> None:
    sample_hex = digest(["example", "payload"])
    encoded = short_base36(sample_hex, 6)
    assert len(encoded) == 6
    assert re.fullmatch(r"[0-9a-z]{6}", encoded)
    assert short_base36(sample_hex, 6) == encoded

    # Verify concrete character savings on a correspondence survey payload
    ctx = _three_child_context()
    survey = _exec(
        ctx,
        "summarize_correspondences",
        "s-measure",
        min_support=1,
        reading="recurrence",
        include_member_set_ids=True,
    )
    assert survey.ok, survey.error
    compact_json = json.dumps(survey.result, separators=(",", ":"))
    # Compare against legacy 28-char IDs for every P*/U*/col-* ID in the response
    def _inflate(obj):
        if isinstance(obj, dict):
            return {k: _inflate(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_inflate(v) for v in obj]
        if isinstance(obj, str):
            if is_pattern_id(obj) and not is_legacy_pattern_id(obj):
                return "csp-" + "a" * 24
            if is_local_set_id(obj) and not is_legacy_local_set_id(obj):
                return "csu-" + "b" * 24
            if re.fullmatch(r"c[0-9a-z]{6}\.\d+", obj):
                return "col-" + "c" * 24
        return obj

    legacy_json = json.dumps(_inflate(survey.result), separators=(",", ":"))
    # Even on a 4-concept fixture, compact IDs cut total serialized JSON by ~19%
    # and cut the ID bytes themselves by >75%.
    assert len(compact_json) < len(legacy_json) * 0.85
    assert (len(legacy_json) - len(compact_json)) >= 1000
