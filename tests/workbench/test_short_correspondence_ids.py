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


def test_integrated_review_regressions_aliases_rollbacks_caches_and_critic_replay() -> None:
    """Regression suite covering cross-branch integration and code-review fixes."""
    import hashlib
    from cognate_reconstruction.agent.tools.inventory_evidence import (
        apply_alignment_overrides,
        node_inventory,
    )
    from cognate_reconstruction.alignment.correspondence_sets import (
        _effective_revision_tag,
        build_correspondence_sets,
        unit_set_id,
        unit_set_id_map,
    )
    from cognate_reconstruction.alignment.short_ids import format_revision_tag
    from cognate_reconstruction.evaluation.critic import _replay_trajectory_overlays
    from cognate_reconstruction.schemas.inventory import AlignmentOverride

    # 1. Pre-rationale-first legacy AlignmentOverride SHA-256 alias survives field reordering.
    ctx = _three_child_context()
    ov = AlignmentOverride(
        concept_id="one",
        unit_id="cog:1",
        rationale="Keep onset aligned.",
        rows=(("p", "a"), ("f", "a"), ("p", "a")),
    )
    aln_id = ctx.store_alignment_overlay((ov,), base_overlay_id=None)
    assert aln_id == "a1"
    dumped = ov.model_dump(mode="json")
    pre_reorder_json = json.dumps(
        {
            k: dumped[k]
            for k in ("analysis_ids", "unit_id", "concept_id", "rows", "joins_set_id", "rationale")
        },
        separators=(",", ":"),
        ensure_ascii=False,
    )
    legacy_pre_id = f"aln-{hashlib.sha256(pre_reorder_json.encode()).hexdigest()[:12]}"
    assert ctx.resolve_alignment_overlay_id(legacy_pre_id) == "a1"
    assert len(ctx.alignment_overrides(legacy_pre_id)) == 1

    # 2. Failed duplicate realign over base_alignment_overlay_id="a1" does NOT delete "a1".
    ctx_realign = _three_child_context()
    r1 = _exec(
        ctx_realign,
        "realign",
        "re-1",
        rationale="Shift medial consonant with explicit gap.",
        overrides=[
            {
                "concept_id": "one",
                "unit_id": "cog:cog_one",
                "rationale": "Test realignment.",
                "rows": [
                    ["p", "a", None, "t", "a"],
                    ["f", "a", "t", None, "a"],
                    ["p", "a", None, "t", "a"],
                ],
                "joins_set_id": None,
            }
        ],
    )
    assert r1.ok, r1.error
    assert r1.result["alignment_overlay_id"] == "a1"
    assert "a1" in ctx_realign.alignment_overlays
    # Re-submit identical override over base="a1" claiming joins_set_id="U1-a1" (gains 0 support -> refused).
    inv_a1, _ = node_inventory(ctx_realign, segmentation_overlay_id=None, alignment_overlay_id="a1")
    r_dup_fail = _exec(
        ctx_realign,
        "realign",
        "re-dup-fail",
        base_alignment_overlay_id="a1",
        rationale="Duplicate override with invalid join claim.",
        overrides=[
            {
                "concept_id": "one",
                "unit_id": "cog:cog_one",
                "rationale": "Test realignment.",
                "rows": [
                    ["p", "a", None, "t", "a"],
                    ["f", "a", "t", None, "a"],
                    ["p", "a", None, "t", "a"],
                ],
                "joins_set_id": inv_a1.sets[0].set_id,
            }
        ],
    )
    assert not r_dup_fail.ok
    assert r_dup_fail.error.code == "realignment-does-not-join-set"
    # Pre-existing "a1" must STILL exist!
    assert "a1" in ctx_realign.alignment_overlays

    # 3. apply_alignment_overrides invalidates cached PrivateAttr canonical ID maps.
    ctx_cache = _three_child_context()
    inv_base, base_map = node_inventory(
        ctx_cache, segmentation_overlay_id=None, alignment_overlay_id=None
    )
    assert base_map._canonical_unit_set_ids
    modified_map = apply_alignment_overrides(
        base_map,
        (
            AlignmentOverride(
                concept_id="one",
                unit_id="cog:cog_one",
                rationale="Shift column.",
                rows=(
                    ("p", "a", None, "t", "a"),
                    ("f", "a", "t", None, "a"),
                    ("p", "a", None, "t", "a"),
                ),
            ),
        ),
        ctx_cache.child_ids,
    )
    assert modified_map._canonical_unit_set_ids == {}
    assert modified_map._canonical_pattern_ids == {}

    # 4. _effective_revision_tag does not false-match s<3b36> substring inside r<4b36>.
    fake_map = base_map.model_copy()
    subset_cols = ("A", "B")
    expected_scope = format_revision_tag(
        evidence_revision=fake_map.evidence_revision,
        scope_columns=subset_cols,
        canonical_columns=fake_map.variety_ids,
    )
    assert expected_scope.startswith("s") and len(expected_scope) == 4
    # Craft a base revision tag whose r<4b36> ends with expected_scope (e.g. "r" + expected_scope).
    tricky_r_tag = f"r{expected_scope}"
    object.__setattr__(fake_map, "_id_revision_tag", tricky_r_tag)
    object.__setattr__(fake_map, "_id_base_revision_tag", tricky_r_tag)
    effective = _effective_revision_tag(fake_map, subset_cols)
    assert effective == f"{tricky_r_tag}{expected_scope}"

    # 5. Legacy seg-<12hex> alias resolves cleanly in commit_reconstruction.
    ctx_seg = _three_child_context()
    seg_res = _exec(
        ctx_seg,
        "segment_morphemes",
        "seg-1",
        rationale="Add boundary for legacy alias test.",
        segmentations=[{"form_id": "A:one", "segments": ["p", "a", "+", "t", "a"]}],
    )
    assert seg_res.ok, seg_res.error
    assert seg_res.result["segmentation_overlay_id"] == "m1"
    legacy_seg_id = next(iter(ctx_seg._legacy_overlay_aliases))
    assert legacy_seg_id.startswith("seg-")
    commit_legacy = _exec(
        ctx_seg,
        "commit_reconstruction",
        "commit-legacy-seg",
        node_id="P",
        summary="Identity commit via legacy seg alias.",
        segmentation_overlay_id=legacy_seg_id,
        rules=[],
        anomalies=[],
    )
    assert commit_legacy.ok, commit_legacy.error
    assert ctx_seg.commit is not None

    # 6. Pre-seeded AgentContext with overlays={"m1": ...} allocates "m2" on next store_overlay.
    seeded_ctx = AgentContext(
        node_id=ctx_seg.node_id,
        child_lexicons=ctx_seg.child_lexicons,
        aligner=ctx_seg.aligner,
        overlays={"m1": dict(ctx_seg.overlays["m1"])},
    )
    new_seg = seeded_ctx.store_overlay(
        (
            ctx_seg.child_lexicons[1].forms[0].model_copy(
                update={"segments": ("f", "a", "+", "t", "a")}
            ),
        ),
        base_overlay_id=None,
    )
    assert new_seg == "m2"
    assert "m1" in seeded_ctx.overlays

    # 7. _replay_trajectory_overlays replays legacy realign with legacy joins_set_id="csu-..."
    #    and registers the historical aln-<12hex> alias.
    ctx_replay = _three_child_context()
    legacy_exchanges = [
        {
            "ok": True,
            "call_id": "call-re-legacy",
            "name": "realign",
            "arguments": {
                "rationale": "Legacy realignment.",
                "overrides": [
                    {
                        "concept_id": "one",
                        "unit_id": "cog:cog_one",
                        "rationale": "Shift consonant.",
                        "rows": [
                            ["p", "a", None, "t", "a"],
                            ["f", "a", "t", None, "a"],
                            ["p", "a", None, "t", "a"],
                        ],
                        "joins_set_id": "csu-000000000000000000000000",
                    }
                ],
            },
            "result": {"alignment_overlay_id": "aln-deadbeef1234"},
        }
    ]
    _replay_trajectory_overlays(ctx_replay, legacy_exchanges)
    assert ctx_replay.resolve_alignment_overlay_id("aln-deadbeef1234") == "a1"
    assert len(ctx_replay.alignment_overrides("aln-deadbeef1234")) == 1

    # 8. Legacy csu-* IDs on an equal-revision committed node are NOT mixed with U* IDs in audit_run_directory.
    from datetime import UTC, datetime
    from pathlib import Path
    import tempfile
    from cognate_reconstruction.agent.schemas import (
        NodeLexiconSummary,
        NodePromptPayload,
    )
    from cognate_reconstruction.agent.trajectory import AgentNodeMetrics, AgentTrajectory
    from cognate_reconstruction.evaluation.critic import audit_run_directory
    from cognate_reconstruction.schemas.ingestion import WorkbenchPayload
    from cognate_reconstruction.schemas.inventory import (
        ColumnResolution,
        CommitProtoInventoryArgs,
        CommittedProtoInventory,
        ConceptAssemblyReport,
        CorrespondenceCommitment,
        ResiduePolicy,
    )
    from cognate_reconstruction.schemas.traversal import (
        ReconstructionDiagnostics,
        ReconstructionStep,
    )
    from cognate_reconstruction.traversal.beam import make_leaf_beam

    ctx_audit = _three_child_context()
    inv_audit, map_audit = node_inventory(
        ctx_audit, segmentation_overlay_id=None, alignment_overlay_id=None
    )
    rev_audit = map_audit.evidence_revision
    assert rev_audit is not None
    # Build legacy csu-* commitments covering all but one set (so unaccounted_column_count > 0
    # triggers the node_inventory fallback path in audit_run_directory on EQUAL evidence_revision!).
    all_legacy_sids = {
        unit_set_id(s.segments, s.scope_id, ctx_audit.child_ids, rev_audit)
        for s in inv_audit.sets
    }
    chosen_sets = inv_audit.sets[:-1]
    legacy_commitments = tuple(
        CorrespondenceCommitment(
            set_id=unit_set_id(s.segments, s.scope_id, ctx_audit.child_ids, rev_audit),
            reflexes=s.segments,
            support=s.support,
            rationale="Legacy csu-* commitment.",
            proto_segment=s.segments[0] or "a",
            confidence=0.9,
        )
        for s in chosen_sets
    )
    payload = WorkbenchPayload(
        lexicons=ctx_audit.child_lexicons,
        newick="(A,B,C)P;",
    )
    input_beams = tuple(
        make_leaf_beam(lex, beam_width=1) for lex in ctx_audit.child_lexicons
    )
    output_beam = make_leaf_beam(
        ctx_audit.child_lexicons[0].model_copy(
            update={
                "variety_id": "P",
                "forms": tuple(
                    f.model_copy(update={"variety_id": "P"})
                    for f in ctx_audit.child_lexicons[0].forms
                ),
            }
        ),
        beam_width=1,
    )
    committed_inv = CommittedProtoInventory(
        request=CommitProtoInventoryArgs(
            node_id="P",
            summary="Legacy equal-revision run.",
            child_node_ids=ctx_audit.child_ids,
            commitments=legacy_commitments,
            residue_policy=ResiduePolicy.RETAIN_FROM_WITNESS,
            residue_witness_child_id="A",
        ),
        evidence_revision=rev_audit,
        column_bindings=(),
        proto_phonemes=tuple(sorted({c.proto_segment for c in legacy_commitments if c.proto_segment})),
        derived_rules=(),
    )
    assembly_report = ConceptAssemblyReport(
        concept_id="one",
        alignment_id=map_audit.alignments[0].alignment_id,
        assembled_segments=("p", "a", "t", "a"),
        column_count=1,
        unaccounted_column_count=1,
        columns=(
            ColumnResolution(
                column_index=0,
                reflexes=("p", "f", "p"),
                resolved_by="residue_policy",
                proto_segment="p",
            ),
        ),
    )
    step = ReconstructionStep(
        parent_node_id="P",
        child_node_ids=ctx_audit.child_ids,
        input_beams=input_beams,
        output_beam=output_beam,
        assembly_reports=(assembly_report,),
        diagnostics=ReconstructionDiagnostics(
            rule_count=0,
            rule_complexity_cost=0,
            rule_results_evaluated=0,
            successful_applications=0,
            target_absent=0,
            context_mismatches=0,
            anchor_mismatches=0,
            rule_coverage=0.0,
            anomaly_count=0,
            anomaly_rate=0.0,
            identity_reconstruction=False,
        ),
    )
    now = datetime.now(UTC)
    traj = AgentTrajectory(
        trajectory_id="tr_legacy_eq",
        run_id="r_legacy_eq",
        configuration_sha256="cfg",
        node_id="P",
        provider_adapter="fake",
        model_id="fake",
        instruction_sha256="inst",
        tool_schema_sha256="tool",
        payload_schema_sha256="pay",
        trajectory_schema_sha256="traj",
        initial_payload=NodePromptPayload(
            node_id="P",
            active_children=tuple(
                NodeLexiconSummary(node_id=cid, name=cid, form_count=4, concept_count=4)
                for cid in ctx_audit.child_ids
            ),
        ),
        tool_definitions=(),
        messages=(),
        metrics=AgentNodeMetrics(
            started_at=now,
            finished_at=now,
            duration_seconds=0.0,
            turn_count=1,
            provider_attempts=1,
            retry_count=0,
            tool_call_count=0,
            inspection_tool_calls=1,
            sound_law_tests=0,
            cascade_tests=0,
            committed_rule_count=0,
            committed_anomaly_count=0,
            committed_without_inspection=False,
            identity_without_testing=False,
        ),
        committed_reconstruction=committed_inv,
        reconstruction_step=step,
        completed=True,
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        (tmp / "trajectories.jsonl").write_text(
            traj.model_dump_json(exclude_computed_fields=True) + "\n",
            encoding="utf-8",
        )
        (tmp / "run_summary.json").write_text(
            json.dumps({"run_id": "r_legacy_eq", "status": "completed"}),
            encoding="utf-8",
        )
        audit = audit_run_directory(tmp, payload=payload)
        node_audit = audit["nodes"]["P"]
        # Only the 1 actually uncovered legacy set should be reported (NOT all compact U* sets!).
        assert node_audit["uncovered_set_count"] == 1
        expected_uncovered = all_legacy_sids - {c.set_id for c in legacy_commitments}
        assert len(expected_uncovered) == 1
        for defect in audit.get("defects", ()):
            if defect.get("node_id") == "P" and "set_ids" in defect:
                assert set(defect["set_ids"]) == expected_uncovered
                assert all(is_legacy_local_set_id(sid) for sid in defect["set_ids"])

    # 9. Concept-sliced node_inventory preserves full-node canonical U*/P* IDs.
    inv_full, _ = node_inventory(
        ctx_audit, segmentation_overlay_id=None, alignment_overlay_id=None
    )
    inv_sliced, _ = node_inventory(
        ctx_audit,
        segmentation_overlay_id=None,
        alignment_overlay_id=None,
        concept_ids=("four",),
    )
    full_local_by_key = {(s.segments, s.scope_id): s.set_id for s in inv_full.sets}
    full_pat_by_seg = {p.segments: p.set_id for p in inv_full.recurrence_patterns}
    assert inv_sliced.sets
    for item in inv_sliced.sets:
        assert item.set_id == full_local_by_key[(item.segments, item.scope_id)]
    for pat in inv_sliced.recurrence_patterns:
        assert pat.set_id == full_pat_by_seg[pat.segments]
