"""Tests for Bug 3: Sanitizing dangling & doubled morphological boundary tokens ('-' / '+').

Covers:
1. Unit behavior of ``sanitize_assembled_boundaries`` and ``_append_boundary_safe``.
2. ``_assemble_aligned_rows`` DP transition + post-DP exact log-sum-exp deduplication,
   ``WIDTH1_DASH`` flanking guard, residue boundary stripping, and fallback sanitization.
3. ``concept_overrides`` (``WorkspaceTestProtoAssemblyArgs`` + ``workspace_test_proto_assembly``)
   and ``revise_promoted_proto_form`` (``RevisePromotedProtoFormArgs`` + execution)
   sanitization and all-boundary rejection.
4. ``traversal/assembler.py`` ``structural_boundaries=True`` parity (``-+`` / ``+-`` -> ``+``
   across ``_filter_structural_boundary_entries``, ``_prune_dangling_structural_boundaries``,
   ``_assemble_segments``, and ``_assembled_analysis``) without altering ``structural_boundaries=False``.
5. Live checkpoint replay on ``run1_v4_helium_high_500k_div1_fusional_iso_10l/checkpoint.json``
   for ``Proto_L04_L06``, ``Proto_West``, and ``Root`` (``CONCEPT_051``, ``CONCEPT_068``,
   ``CONCEPT_076``, ``CONCEPT_082``), asserting zero boundary defects across 100% of
   assembled forms and candidate beams while preserving legitimate interior boundaries.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from pydantic import ValidationError

from cognate_reconstruction.agent.tools.node_assembly_tools import (
    WorkspaceSharedClaimSpec,
    WorkspaceTestProtoAssemblyArgs,
    _append_boundary_safe,
    _assemble_aligned_rows,
    sanitize_assembled_boundaries,
    workspace_test_proto_assembly,
)
from cognate_reconstruction.agent.tools.promotion_tools import (
    RevisePromotedProtoFormArgs,
    revise_promoted_proto_form,
)
from cognate_reconstruction.traversal.beam import (
    FEATURE_NATURALNESS_TIE_BREAK_POLICY,
    AdaptiveBeamRetentionPolicy,
)
from cognate_reconstruction.schemas.common import MORPHOLOGICAL_BOUNDARY_TOKENS
from cognate_reconstruction.schemas.evidence import (
    EvidenceColumn,
    EvidencePiece,
    FormAnalysis,
    PieceSource,
)
from cognate_reconstruction.schemas.inventory import (
    CorrespondenceCommitment,
    ResiduePolicy,
    derive_set_id,
)
from cognate_reconstruction.schemas.lexicon import LexicalForm
from cognate_reconstruction.schemas.wordlist_input import (
    InputForm,
    TaxonSpec,
    WordlistInput,
)
from cognate_reconstruction.traversal.assembler import (
    _assemble_segments,
    _assembled_analysis,
    _filter_structural_boundary_entries,
    _prune_dangling_structural_boundaries,
    build_plan,
    resolve_columns,
)
from cognate_reconstruction.traversal.checkpoint import CheckpointStore
from cognate_reconstruction.workspace.state import FamilyWorkspace


REPO_ROOT = Path(__file__).resolve().parents[2]
LIVE_CHECKPOINT_PATH = (
    REPO_ROOT
    / "runs"
    / "bench_muse_diverse"
    / "run1_v4_helium_high_500k_div1_fusional_iso_10l"
    / "checkpoint.json"
)


def _has_boundary_defect(segs: tuple[str, ...]) -> bool:
    if not segs:
        return True
    if (
        segs[0] in MORPHOLOGICAL_BOUNDARY_TOKENS
        or segs[-1] in MORPHOLOGICAL_BOUNDARY_TOKENS
    ):
        return True
    for left, right in zip(segs, segs[1:]):
        if (
            left in MORPHOLOGICAL_BOUNDARY_TOKENS
            and right in MORPHOLOGICAL_BOUNDARY_TOKENS
        ):
            return True
    return False


def _default_policy() -> AdaptiveBeamRetentionPolicy:
    return AdaptiveBeamRetentionPolicy(
        target_cumulative_mass=0.98,
        min_candidates=3,
        max_candidates=12,
        reserve_simplex_stem_slot=True,
    )


def _commitment(
    reflexes: tuple[str | None, ...],
    proto: str | None,
    *,
    children: tuple[str, ...] = ("A", "B"),
    confidence: float = 0.9,
) -> CorrespondenceCommitment:
    return CorrespondenceCommitment(
        set_id=derive_set_id(
            reflexes,
            children,
            segmentation_overlay_id=None,
            alignment_overlay_id=None,
        ),
        reflexes=reflexes,
        proto_segment=proto,
        support=2,
        confidence=confidence,
        rationale="test commitment for boundary sanitization",
    )


# ---------------------------------------------------------------------------
# 1. Unit tests for sanitize_assembled_boundaries & _append_boundary_safe
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ((), ()),
        (("-",), ()),
        (("+",), ()),
        (("-", "+"), ()),
        (("+", "-", "-"), ()),
        (("-", "p", "a"), ("p", "a")),
        (("+", "-", "p", "a"), ("p", "a")),
        (("p", "a", "-"), ("p", "a")),
        (("p", "a", "+"), ("p", "a")),
        (("p", "a", "-", "-"), ("p", "a")),
        (("p", "a", "-", "+"), ("p", "a")),
        (("-", "p", "a", "-", "-", "t", "a", "+"), ("p", "a", "-", "t", "a")),
        (("p", "a", "+", "+", "t", "a"), ("p", "a", "+", "t", "a")),
        (("p", "a", "-", "+", "t", "a"), ("p", "a", "+", "t", "a")),
        (("p", "a", "+", "-", "t", "a"), ("p", "a", "+", "t", "a")),
        (("p", "a", "-", "-", "+", "-", "t", "a"), ("p", "a", "+", "t", "a")),
        (
            ("w", "i", "p", "s", "i", "+", "m", "ˈa", "u", "-", "s"),
            ("w", "i", "p", "s", "i", "+", "m", "ˈa", "u", "-", "s"),
        ),
    ],
)
def test_sanitize_assembled_boundaries_unit(
    raw: tuple[str, ...], expected: tuple[str, ...]
) -> None:
    assert sanitize_assembled_boundaries(raw) == expected


def test_append_boundary_safe_unit() -> None:
    # Leading boundary tokens are dropped whenever prefix is empty.
    assert _append_boundary_safe((), ("-",)) == ()
    assert _append_boundary_safe((), ("+",)) == ()
    assert _append_boundary_safe((), ("-", "+", "p", "a")) == ("p", "a")

    # Intermediate trailing boundary is preserved so subsequent suffix material completes it.
    mid = _append_boundary_safe(("s", "t", "e", "m"), ("-",))
    assert mid == ("s", "t", "e", "m", "-")
    assert _append_boundary_safe(mid, ("s",)) == ("s", "t", "e", "m", "-", "s")

    # Consecutive boundaries collapse immediately in-beam, with '+' winning over '-'.
    assert _append_boundary_safe(("a", "-"), ("-",)) == ("a", "-")
    assert _append_boundary_safe(("a", "-"), ("+",)) == ("a", "+")
    assert _append_boundary_safe(("a", "+"), ("-",)) == ("a", "+")
    assert _append_boundary_safe(("a", "+"), ("+",)) == ("a", "+")
    assert _append_boundary_safe(("a", "-"), ("+", "b", "-", "-")) == ("a", "+", "b", "-")
    assert _append_boundary_safe(("a", "b"), ()) == ("a", "b")


# ---------------------------------------------------------------------------
# 2. _assemble_aligned_rows: WIDTH1_DASH, DP merging & fallback sanitization
# ---------------------------------------------------------------------------


def test_assemble_aligned_rows_width1_dash_flanking_guard_and_interior_preservation() -> None:
    policy = _default_policy()

    # Dangling trailing '-' on one child (no material to the right in dash child):
    # WIDTH1_DASH must emit () rather than '-'.
    top1_trail, beam_trail, unacc_trail, _ = _assemble_aligned_rows(
        ("C1", "C2"),
        ("C1", "C2"),
        {
            "C1": ("l", "i", "n", "a", "s", None),
            "C2": ("l", "i", "n", "a", "s", "-"),
        },
        {},
        residue_policy="retain_from_witness",
        witness_idx=1,
        tie_break_policy=FEATURE_NATURALNESS_TIE_BREAK_POLICY,
        adaptive_policy=policy,
    )
    assert top1_trail == ("l", "i", "n", "a", "s")
    assert [s for s, _ in beam_trail] == [("l", "i", "n", "a", "s")]
    assert unacc_trail == 0

    # Dangling leading '-' on one child (no material to the left):
    top1_lead, beam_lead, unacc_lead, _ = _assemble_aligned_rows(
        ("C1", "C2"),
        ("C1", "C2"),
        {
            "C1": ("-", "l", "i", "n"),
            "C2": (None, "l", "i", "n"),
        },
        {},
        residue_policy="retain_from_witness",
        witness_idx=0,
        tie_break_policy=FEATURE_NATURALNESS_TIE_BREAK_POLICY,
        adaptive_policy=policy,
    )
    assert top1_lead == ("l", "i", "n")
    assert [s for s, _ in beam_lead] == [("l", "i", "n")]
    assert unacc_lead == 0

    # Legitimate interior '-' with non-boundary material on BOTH sides in dash child:
    # preserved intact!
    top1_int, beam_int, unacc_int, _ = _assemble_aligned_rows(
        ("C1", "C2"),
        ("C1", "C2"),
        {
            "C1": ("l", "i", "n", "-", "i"),
            "C2": ("l", "i", "n", None, "i"),
        },
        {},
        residue_policy="retain_from_witness",
        witness_idx=0,
        tie_break_policy=FEATURE_NATURALNESS_TIE_BREAK_POLICY,
        adaptive_policy=policy,
    )
    assert top1_int == ("l", "i", "n", "-", "i")
    assert [s for s, _ in beam_int] == [("l", "i", "n", "-", "i")]
    assert unacc_int == 0


def test_assemble_aligned_rows_post_dp_logsumexp_merges_trailing_boundary_paths() -> None:
    """Paths ('l','i','n','a','s','-') and ('l','i','n','a','s') merge via exact log-sum-exp."""
    policy = _default_policy()

    # Col 5 is an unaccounted residue ('-', None) -> emits both ('-',) and () under
    # residue_policy="retain_from_witness" (with penalties 0.0 and -0.45) when we use
    # a 3-way column where one child has '+' (non-dash, so it bypasses WIDTH1_DASH)
    # and one child has None and another has 'i' (so we also test a competing real suffix).
    # Specifically:
    #   Col 0..4: unanimous l i n a s
    #   Col 5: ('+', None, 's') -> residue options: ('+',) [log(0.25)], () [log(0.25)-0.45], ('s',) [log(0.25)-0.90]
    # Post-DP, ('l','i','n','a','s','+') strips to ('l','i','n','a','s') and merges via
    # exact log-sum-exp with ('l','i','n','a','s')!
    top1, beam, unacc, _ = _assemble_aligned_rows(
        ("C1", "C2", "C3"),
        ("C1", "C2", "C3"),
        {
            "C1": ("l", "i", "n", "a", "s", "+"),
            "C2": ("l", "i", "n", "a", "s", None),
            "C3": ("l", "i", "n", "a", "s", "k"),
        },
        {},
        residue_policy="retain_from_witness",
        witness_idx=0,
        tie_break_policy=FEATURE_NATURALNESS_TIE_BREAK_POLICY,
        adaptive_policy=policy,
    )
    assert unacc == 1
    assert top1 == ("l", "i", "n", "a", "s")
    assert all(not _has_boundary_defect(segs) for segs, _ in beam)
    # Exact probability check:
    # raw log weights: '+' -> 0.0, None -> -0.45, 'k' -> -0.90 (common log(0.25) cancels).
    # Merged ('l','i','n','a','s') gets exp(0.0) + exp(-0.45); ('l','i','n','a','s','k') gets exp(-0.90).
    w_merged = math.exp(0.0) + math.exp(-0.45)
    w_k = math.exp(-0.90)
    expected_p_merged = round(w_merged / (w_merged + w_k), 6)
    expected_p_k = round(w_k / (w_merged + w_k), 6)
    assert dict(beam) == {
        ("l", "i", "n", "a", "s"): expected_p_merged,
        ("l", "i", "n", "a", "s", "k"): expected_p_k,
    }


def test_assemble_aligned_rows_collapses_doubled_dash_and_sanitizes_empty_fallback() -> None:
    policy = _default_policy()

    # Exact Proto_West.CONCEPT_068 doubled-dash geometry:
    # col 4 ('-', None), col 5 ('aː', None) claimed -> None, col 6 (None, '-').
    claim_drop_a = WorkspaceSharedClaimSpec(
        pattern_id="P42",
        proto_segment=None,
        confidence=0.9,
    )
    top1, beam, _, _ = _assemble_aligned_rows(
        ("L03", "PL0406"),
        ("L03", "PL0406"),
        {
            "L03": ("s", "r", "u", "p", "-", "aː", None),
            "PL0406": ("s", "r", "u", "p", None, None, "-"),
        },
        {("aː", None): claim_drop_a},
        residue_policy="retain_from_witness",
        witness_idx=0,
        tie_break_policy=FEATURE_NATURALNESS_TIE_BREAK_POLICY,
        adaptive_policy=policy,
    )
    assert top1 == ("s", "r", "u", "p")
    assert all(not _has_boundary_defect(segs) for segs, _ in beam)
    # Valid interior suffix candidate ('s','r','u','p','-','aː') stays in beam as runner-up.
    assert ("s", "r", "u", "p", "-", "aː") in [s for s, _ in beam]

    # Empty-path fallback sanitization: all columns drop via residue_policy="drop" while
    # witness row carries trailing '-'.
    top1_fb, beam_fb, _, _ = _assemble_aligned_rows(
        ("C1", "C2"),
        ("C1", "C2"),
        {
            "C1": ("p", "a", "-"),
            "C2": ("t", "i", None),
        },
        {},
        residue_policy="drop",
        witness_idx=0,
        tie_break_policy=FEATURE_NATURALNESS_TIE_BREAK_POLICY,
        adaptive_policy=policy,
    )
    assert top1_fb == ("p", "a")
    assert beam_fb == [(("p", "a"), 1.0)]


# ---------------------------------------------------------------------------
# 3. concept_overrides & revise_promoted_proto_form sanitization + rejection
# ---------------------------------------------------------------------------


def _build_minimal_workspace() -> FamilyWorkspace:
    concepts = tuple(f"C{i:03d}" for i in range(1, 11))
    forms: list[InputForm] = []
    for idx, cid in enumerate(concepts):
        segs = ("p", "a", "t", "a") if idx % 2 == 0 else ("m", "a", "s")
        for tid in ("L01", "L02"):
            forms.append(
                InputForm(
                    form_id=f"F_{tid}_{cid}",
                    taxon_id=tid,
                    concept_id=cid,
                    segments=segs,
                )
            )
    wl = WordlistInput(
        dataset_id="boundary_test_family",
        taxa=(
            TaxonSpec(taxon_id="L01", origin="attested"),
            TaxonSpec(taxon_id="L02", origin="attested"),
        ),
        concept_ids=concepts,
        forms=tuple(forms),
    )
    return FamilyWorkspace(wl)


def _build_promoted_stage3_workspace() -> FamilyWorkspace:
    concepts = tuple(f"C{i:03d}" for i in range(1, 11))
    forms: list[InputForm] = []
    for idx, cid in enumerate(concepts):
        ca_segs = ("m", "a", "s", "-") if idx == 0 else ("p", "a", "t", "a")
        l3_segs = ("m", "a", "s") if idx == 0 else ("p", "a", "t", "a")
        forms.append(
            InputForm(
                form_id=f"Clade_A:{cid}:1",
                taxon_id="Clade_A",
                concept_id=cid,
                segments=ca_segs,
                origin="llm_reconstructed",
                candidate_rank=1,
                confidence=0.85,
                witness_role="primary_proto",
                witness_support_count=2,
            )
        )
        forms.append(
            InputForm(
                form_id=f"L03:{cid}:1",
                taxon_id="L03",
                concept_id=cid,
                segments=l3_segs,
                origin="attested",
            )
        )
    wl = WordlistInput(
        dataset_id="promoted_boundary_test",
        taxa=(
            TaxonSpec(
                taxon_id="Clade_A",
                origin="llm_reconstructed",
                subsession_id="sub_1",
                member_leaf_ids=("L01", "L02"),
                promoted_inventory=("m", "ˈm", "a", "s", "p", "t"),
            ),
            TaxonSpec(taxon_id="L03", origin="attested"),
        ),
        concept_ids=concepts,
        forms=tuple(forms),
    )
    return FamilyWorkspace(wl)


def test_concept_overrides_sanitization_and_all_boundary_rejection() -> None:
    args = WorkspaceTestProtoAssemblyArgs(
        node_id="Root",
        concept_overrides={
            "C001": ("-", "ˈ", "p", "a", "-", "+", "t", "a", "-"),
            "C002": ("+", "m", "a", "-", "-", "s", "+"),
        },
    )
    assert args.concept_overrides["C001"] == ("ˈp", "a", "+", "t", "a")
    assert args.concept_overrides["C002"] == ("m", "a", "-", "s")

    for bad_override in (("-",), ("+",), ("-", "+"), ()):
        with pytest.raises(ValidationError, match="non-boundary"):
            WorkspaceTestProtoAssemblyArgs(
                node_id="Root",
                concept_overrides={"C001": bad_override},
            )

    ws = _build_minimal_workspace()
    res = workspace_test_proto_assembly(args, ws, "c_ovr_san")
    hyp = ws._node_hypotheses[res.hypothesis_id]
    assert hyp["proto_forms_by_concept"]["C001"] == ("ˈp", "a", "+", "t", "a")
    assert hyp["proto_forms_by_concept"]["C002"] == ("m", "a", "-", "s")
    for cid, segs in hyp["proto_forms_by_concept"].items():
        assert not _has_boundary_defect(segs), f"{cid}: {segs}"


def test_revise_promoted_proto_form_sanitization_and_all_boundary_rejection() -> None:
    args = RevisePromotedProtoFormArgs(
        rationale="Revise promoted proto-form to strip dangling suffix hyphen and attach stress.",
        taxon_id="Clade_A",
        concept_id="C001",
        revised_segments=("-", "ˈ", "m", "a", "-", "+", "s", "-"),
    )
    assert args.revised_segments == ("ˈm", "a", "+", "s")

    for bad_segs in (("-",), ("+",), ("-", "+"), ()):
        with pytest.raises(ValidationError, match="revised_segments"):
            RevisePromotedProtoFormArgs(
                rationale="Attempt invalid all-boundary promoted proto-form revision.",
                taxon_id="Clade_A",
                concept_id="C001",
                revised_segments=bad_segs,
            )

    ws = _build_promoted_stage3_workspace()
    res = revise_promoted_proto_form(args, ws, "c_rev_san")
    assert res.revised_segments == ("ˈm", "a", "+", "s")
    stored = ws.current_snapshot.promoted_proto_revisions["Clade_A:C001"]
    assert stored.revised_segments == ("ˈm", "a", "+", "s")
    assert not _has_boundary_defect(stored.revised_segments)


# ---------------------------------------------------------------------------
# 4. traversal/assembler.py structural_boundaries=True ('-+' / '+-' -> '+')
# ---------------------------------------------------------------------------


def test_traversal_assembler_adjacent_mixed_boundaries_prefer_plus() -> None:
    # Direct helper check: structural_boundaries=True prefers '+' over '-' on both '-+' and '+-'.
    assert _filter_structural_boundary_entries(
        [(False, "p"), (True, "-"), (True, "+"), (False, "t")],
        structural_boundaries=True,
    ) == ["p", "+", "t"]
    assert _filter_structural_boundary_entries(
        [(False, "p"), (True, "+"), (True, "-"), (False, "t")],
        structural_boundaries=True,
    ) == ["p", "+", "t"]
    # Legacy structural_boundaries=False remains untouched.
    assert _filter_structural_boundary_entries(
        [(True, "-"), (False, "p"), (True, "-"), (True, "+"), (False, "t"), (True, "-")],
        structural_boundaries=False,
    ) == ["-", "p", "-", "+", "t", "-"]

    # End-to-end ColumnOutcome pipeline: _prune_dangling_structural_boundaries,
    # _assemble_segments, and _assembled_analysis all stay 1-to-1 and keep '+'.
    plan = build_plan(
        ("A", "B"),
        (
            _commitment(("p", "p"), "p"),
            _commitment(("t", "t"), "t"),
            _commitment(("x", "x"), None),
        ),
        residue_policy=ResiduePolicy.DROP,
    )
    rows = (("p", "-", "x", "+", "t"), ("p", "-", "x", "+", "t"))
    outcomes, stats = resolve_columns(rows, "c_mix", plan)
    assert stats.unaccounted == 0

    pruned = _prune_dangling_structural_boundaries(
        outcomes, {}, structural_boundaries=True
    )
    # Column 1 ('-') cleared, column 3 ('+') retained!
    assert pruned[1].resolution.proto_segment is None
    assert pruned[3].resolution.proto_segment == "+"

    assembled = _assemble_segments(pruned, {}, structural_boundaries=True)
    assert assembled == ("p", "+", "t")
    # Also identical when called directly on unpruned outcomes:
    assert _assemble_segments(outcomes, {}, structural_boundaries=True) == ("p", "+", "t")

    ev_cols = tuple(
        EvidenceColumn(column_id=f"col:{idx}", unit_id=uid, scope_id=uid)
        for idx, uid in enumerate(("cog:u1", "boundary:1", "cog:u2", "boundary:2", "cog:u3"))
    )
    fid = "A:c_mix"
    form_a = LexicalForm(
        form_id=fid,
        variety_id="A",
        concept_id="c_mix",
        segments=("p", "-", "x", "+", "t"),
        analysis=FormAnalysis(
            claim="source",
            pieces=tuple(
                EvidencePiece(
                    unit_id=uid,
                    cognate_set_id=cid,
                    kind=kind,
                    segment_indices=idxs,
                    sources=(
                        PieceSource(
                            form_id=fid,
                            cognate_set_id=cid,
                            segment_indices=idxs,
                        ),
                    ),
                )
                for uid, cid, kind, idxs in (
                    ("cog:u1", "u1", "cognate", (0,)),
                    ("boundary:1", None, "boundary", (1,)),
                    ("cog:u2", "u2", "cognate", (2,)),
                    ("boundary:2", None, "boundary", (3,)),
                    ("cog:u3", "u3", "cognate", (4,)),
                )
            ),
        ),
    )
    analysis_from_pruned = _assembled_analysis(
        pruned, ev_cols, {}, (form_a,), structural_boundaries=True
    )
    analysis_from_raw = _assembled_analysis(
        outcomes, ev_cols, {}, (form_a,), structural_boundaries=True
    )
    analysis_from_pruned.validate_segments(len(assembled))
    analysis_from_raw.validate_segments(len(assembled))
    assert [p.unit_id for p in analysis_from_pruned.pieces] == [
        "cog:u1",
        "boundary:2",
        "cog:u3",
    ]
    assert [p.unit_id for p in analysis_from_raw.pieces] == [
        "cog:u1",
        "boundary:2",
        "cog:u3",
    ]


# ---------------------------------------------------------------------------
# 5. Live checkpoint replay: Proto_L04_L06, Proto_West, and Root
# ---------------------------------------------------------------------------


def test_live_checkpoint_replay_zero_boundary_defects_across_nodes_and_beams() -> None:
    if not LIVE_CHECKPOINT_PATH.exists():
        pytest.skip(f"Live checkpoint not present: {LIVE_CHECKPOINT_PATH}")

    cp = CheckpointStore(LIVE_CHECKPOINT_PATH).load()
    sess = cp.workspace_session
    assert sess is not None
    ws = FamilyWorkspace.from_checkpoint_state(
        sess.wordlist_input,
        latest_snapshot=sess.latest_snapshot,
        delta_journal=sess.delta_journal,
        id_counters=sess.id_counters,
        stored_node_hypotheses=sess.stored_node_hypotheses,
        units_v3_id_maps=sess.units_v3_id_maps,
        last_event_id=sess.last_event_id,
    )

    replayed: dict[str, dict[str, tuple[str, ...]]] = {}
    for node_id, base_hid in (
        ("Proto_L04_L06", "h4"),
        ("Proto_West", "h15"),
        ("Root", "h16"),
    ):
        res = workspace_test_proto_assembly(
            WorkspaceTestProtoAssemblyArgs(
                node_id=node_id,
                base_hypothesis_id=base_hid,
            ),
            ws,
            f"replay_{node_id}",
        )
        hyp = ws._node_hypotheses[res.hypothesis_id]
        proto_map = hyp["proto_forms_by_concept"]
        beam_map = hyp["beam_by_concept"]
        replayed[node_id] = proto_map

        assert len(proto_map) >= 90
        for cid, segs in proto_map.items():
            assert not _has_boundary_defect(segs), (
                f"{node_id}.{cid} top-1 has boundary defect: {segs}"
            )
        for cid, beam in beam_map.items():
            assert beam, f"{node_id}.{cid} beam is empty"
            for cand_segs, _prob in beam:
                assert not _has_boundary_defect(cand_segs), (
                    f"{node_id}.{cid} beam candidate has boundary defect: {cand_segs}"
                )

    # Verify the exact previously-defective forms are now cleanly sanitized:
    assert replayed["Proto_L04_L06"]["CONCEPT_068"] == ("s", "r", "u", "p")
    assert replayed["Proto_L04_L06"]["CONCEPT_076"] == ("l", "i", "n")
    assert replayed["Proto_L04_L06"]["CONCEPT_082"] == ("n", "i", "l", "a", "j")
    # Legitimate interior '+' and '-' preserved intact!
    assert replayed["Proto_L04_L06"]["CONCEPT_078"] == (
        "l",
        "o",
        "e",
        "+",
        "k",
        "e",
        "l",
        "-",
        "a",
    )

    assert replayed["Proto_West"]["CONCEPT_051"] == ("e", "l", "u", "t", "m", "e", "sː")
    assert replayed["Proto_West"]["CONCEPT_068"] == ("s", "r", "u", "p")
    assert replayed["Proto_West"]["CONCEPT_076"] == ("l", "i", "n", "a", "s")
    assert replayed["Proto_West"]["CONCEPT_082"] == ("n", "i", "l", "aː", "j")

    assert replayed["Root"]["CONCEPT_051"] == ("e", "l", "u", "t", "m", "e", "sː", "s")
    assert replayed["Root"]["CONCEPT_068"] == ("s", "r", "u", "p", "s")
    assert replayed["Root"]["CONCEPT_076"] == ("l", "i", "n", "a", "s")
    assert replayed["Root"]["CONCEPT_082"] == ("n", "i", "l", "aː", "j", "s")
