"""Licensed token diagnostics and explicitly identified cognate-piece comparison.

No phonetic mapping, learned normalizer, substring matching or inferred cognacy.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from collections import Counter

from cognate_reconstruction.evaluation.metrics import compare_to_nearest
from cognate_reconstruction.schemas.historical import TokenEvaluationDiagnostics

SUPERSCRIPTS = frozenset("⁰¹²³⁴⁵⁶⁷⁸⁹")
BOUNDARIES = frozenset({"+", "-"})


def tone_token(token: str) -> bool:
    return bool(token) and set(token) <= SUPERSCRIPTS


def partition(tokens: Sequence[str]):
    return (
        tuple(token for token in tokens if not tone_token(token)),
        tuple(token for token in tokens if tone_token(token)),
    )


def pieces(tokens: Sequence[str]) -> tuple[tuple[str, ...], ...]:
    output: list[list[str]] = [[]]
    for token in tokens:
        if token in BOUNDARIES:
            output.append([])
        else:
            output[-1].append(token)
    return tuple(tuple(part) for part in output)


def token_diagnostics(candidate, alternatives, *, unresolved_scope=False):
    target_pieces = tuple(pieces(target) for target in alternatives)
    target_tones = tuple(partition(target)[1] for target in alternatives)
    status = "superscript_token_partition_only"
    tone_status = "token_comparison_only_no_category_mapping"
    segment_exact = segment_ned = tone_exact = None
    predicted_tones = predicted_pieces = None
    if candidate is None:
        status = tone_status = "missing_output"
    else:
        predicted_pieces = pieces(candidate)
        segment_tokens, predicted_tones = partition(candidate)
        # Keep attached digits and source slash notation visible; never strip them.
        ambiguous = any(
            (set(token) & SUPERSCRIPTS and not tone_token(token))
            or any(ch.isdecimal() for ch in token) and not tone_token(token)
            or "/" in token
            for tokens in (candidate, *alternatives) for token in tokens
        )
        if ambiguous:
            status = tone_status = "ambiguous_notation_unscored"
        elif not segment_tokens or any(not partition(t)[0] for t in alternatives):
            status = "missing_segment_analysis_unscored"
        else:
            comparison = compare_to_nearest(
                segment_tokens, [partition(target)[0] for target in alternatives]
            )
            segment_exact = comparison.exact
            segment_ned = comparison.normalized_edit_distance
            if not predicted_tones and not any(target_tones):
                tone_status = "both_unmarked"
            else:
                tone_exact = predicted_tones in target_tones
                if not predicted_tones or any(not t for t in target_tones):
                    tone_status = "one_side_or_alternative_unmarked"
    morphology_status = (
        "unresolved_lexical_scope" if unresolved_scope else
        "missing_output" if candidate is None else
        "boundary_only_output_memberships_unknown" if
        any(t in BOUNDARIES for tokens in (candidate, *alternatives) for t in tokens)
        else "unanalyzed_output_memberships_unknown"
    )
    return TokenEvaluationDiagnostics(
        analysis_status=status, segment_only_exact=segment_exact,
        segment_only_ned=segment_ned, predicted_tone_tokens=predicted_tones,
        target_tone_alternatives=target_tones, tone_status=tone_status,
        tone_token_exact=tone_exact, morphology_status=morphology_status,
        predicted_pieces=predicted_pieces, target_piece_alternatives=target_pieces,
    )


def compare_cognate_units(
    predicted: Sequence[tuple[str, Sequence[str]]] | None,
    target: Sequence[tuple[str, Sequence[str]]] | None,
) -> Mapping[str, object]:
    """Compare complete explicitly named units, never infer IDs from token equality.

    IDs must be independent analyses. Duplicate IDs are ambiguous (e.g. repeated
    morphemes with unspecified occurrences). Whole-word order stays a separate
    diagnostic; extra predicted units cannot be hidden by high target-unit recall.
    """
    if predicted is None or target is None:
        return {"status": "missing_analysis", "unit_exact_rate": None}
    if (len({key for key, _ in predicted}) != len(predicted)
            or len({key for key, _ in target}) != len(target)
            or not target or any(not tokens for _, tokens in (*predicted, *target))):
        return {"status": "ambiguous_analysis", "unit_exact_rate": None}
    p = {key: tuple(tokens) for key, tokens in predicted}
    t = {key: tuple(tokens) for key, tokens in target}
    hits = sorted(key for key, tokens in t.items() if p.get(key) == tokens)
    shared_order_p = [key for key, _ in predicted if key in t]
    shared_order_t = [key for key, _ in target if key in p]
    return {
        "status": "explicit_units", "target_units": len(t), "exact_unit_ids": hits,
        "unit_exact_rate": len(hits) / len(t), "missing_unit_ids": sorted(t.keys() - p.keys()),
        "extra_unit_ids": sorted(p.keys() - t.keys()),
        "shared_units_reordered": shared_order_p != shared_order_t,
        "whole_analysis_exact": ([(key, tuple(tokens)) for key, tokens in predicted]
                                 == [(key, tuple(tokens)) for key, tokens in target]),
    }


def annotated_units(form):
    """Read complete explicit pieces; refuse incomplete or inferred membership."""
    if form is None:
        return None
    if form.analysis is not None:
        selected = [piece for piece in form.analysis.pieces if piece.kind != "boundary"]
        if not selected or any(piece.cognate_set_id is None for piece in selected):
            return None
        return [(piece.cognate_set_id, tuple(form.segments[i] for i in piece.segment_indices))
                for piece in selected]
    non_boundary = [i for i, token in enumerate(form.segments) if token not in BOUNDARIES]
    if not non_boundary:
        return None
    memberships = getattr(form, "cognate_memberships", ())
    if memberships:
        whole_form = [
            m for m in memberships
            if getattr(m, "scope", None) == "whole_form"
            or getattr(getattr(m, "scope", None), "value", None) == "whole_form"
        ]
        if whole_form:
            # Accept a single unambiguous whole-form membership (whose segment_indices is empty);
            # refuse multiple alternative analyses or mixed scopes.
            if len(memberships) != 1:
                return None
            m = whole_form[0]
            interp = getattr(m, "interpretation", None)
            interp_val = getattr(interp, "value", interp)
            if interp_val == "alternative_analysis" or m.cognate_set_id is None:
                return None
            return [(m.cognate_set_id, tuple(form.segments[i] for i in non_boundary))]
        positions = [i for m in memberships for i in m.segment_indices]
        if sorted(positions) != non_boundary:
            return None
        return [(m.cognate_set_id, tuple(form.segments[i] for i in m.segment_indices)) for m in memberships]
    cognate_set_id = getattr(form, "cognate_set_id", None)
    if cognate_set_id is not None:
        return [(cognate_set_id, tuple(form.segments[i] for i in non_boundary))]
    return None


def with_unit_diagnostics(diagnostics, top, targets):
    # OLD MAN's scope remains unresolved even if source piece IDs are present.
    if diagnostics.morphology_status == "unresolved_lexical_scope":
        return diagnostics
    predicted = annotated_units(top)
    if predicted is None:
        return diagnostics
    comparisons = tuple(dict(compare_cognate_units(predicted, annotated_units(target))) for target in targets)
    scored = [c for c in comparisons if c["status"] == "explicit_units"]
    return diagnostics.model_copy(update={
        "unit_evaluator_version": "task04-units-v1",
        "morphology_status": "explicit_output_units_target_unknown" if not scored else "explicit_cognate_units",
        "cognate_unit_comparisons": comparisons,
        "cognate_unit_exact": (any(c["unit_exact_rate"] == 1 and not c["extra_unit_ids"] for c in scored)
                               if scored else None),
    })


def diagnostic_text(evaluation) -> str:
    """Compact report with measured denominators and unknown analyses visible."""
    recorded = [c.token_diagnostics for c in evaluation.concepts if c.token_diagnostics]
    if not recorded:
        return "token diagnostics not measured"
    segments = [d for d in recorded if d.segment_only_exact is not None]
    tones = [d for d in recorded if d.tone_token_exact is not None]
    statuses = dict(sorted(Counter(d.analysis_status for d in recorded).items()))
    morphology = dict(sorted(Counter(d.morphology_status for d in recorded).items()))
    return (
        f"task01-v1 token partition: segment-only exact "
        f"{sum(d.segment_only_exact for d in segments)}/{len(segments)} measured; "
        f"tone-token exact {sum(d.tone_token_exact for d in tones)}/{len(tones)} measured "
        f"(no category mapping); analysis {statuses}; morphology {morphology}; "
        f"{len(evaluation.concepts)-len(recorded)} concepts without diagnostics"
    )


SEGMENT_ONLY_DIAGNOSTICS_VERSION = "task01-v1"


def gold_has_superscript_tones(target_or_alternatives) -> bool:
    """True when any gold target alternative contains a standalone SUPERSCRIPTS tone token."""
    if hasattr(target_or_alternatives, "concepts"):
        return any(
            tone_token(tok)
            for concept in target_or_alternatives.concepts
            for alt in concept.target_segment_alternatives
            for tok in alt
        )
    if hasattr(target_or_alternatives, "forms"):
        return any(
            tone_token(tok)
            for form in target_or_alternatives.forms
            for tok in form.segments
        )
    return any(
        tone_token(tok)
        for alt in target_or_alternatives
        for tok in alt
    )


def summarize_target_segment_only(
    evaluation,
    step=None,
) -> dict[str, object]:
    """Roll up target-level `task01-v1` segment-only exactness and NED for top and beam.

    Leaves `token_diagnostics` and `task02-v1` headline scoring untouched.
    """
    distributions = {
        dist.concept_id: dist
        for dist in (step.output_beam.distributions if step is not None else ())
    }
    has_superscript_tones = gold_has_superscript_tones(evaluation)
    evaluated_concepts = len(evaluation.concepts)

    top_exact_matches = 0
    beam_exact_matches = 0
    top_neds: list[float] = []
    beam_neds: list[float] = []
    scored_top_concepts = 0
    scored_beam_concepts = 0

    for concept in evaluation.concepts:
        alternatives = concept.target_segment_alternatives
        top_diag = concept.token_diagnostics
        if top_diag is None:
            top_diag = token_diagnostics(concept.top_candidate_segments, alternatives)
        if top_diag.segment_only_exact is not None:
            scored_top_concepts += 1
            if top_diag.segment_only_exact:
                top_exact_matches += 1
        if top_diag.segment_only_ned is not None:
            top_neds.append(float(top_diag.segment_only_ned))

        dist = distributions.get(concept.concept_id)
        if dist is not None and dist.candidates:
            candidate_segments = tuple(
                dict.fromkeys(cand.segments for cand in dist.candidates)
            )
            cand_diags = [
                (
                    segs,
                    top_diag
                    if segs == concept.top_candidate_segments
                    else token_diagnostics(segs, alternatives),
                )
                for segs in candidate_segments
            ]
        else:
            fallback_segs = tuple(
                dict.fromkeys(
                    segs
                    for segs in (
                        concept.top_candidate_segments,
                        concept.beam_best_candidate_segments,
                    )
                    if segs is not None
                )
            )
            cand_diags = [
                (
                    segs,
                    top_diag
                    if segs == concept.top_candidate_segments
                    else token_diagnostics(segs, alternatives),
                )
                for segs in fallback_segs
            ]

        scored_cands = [
            (segs, d) for segs, d in cand_diags if d.segment_only_exact is not None
        ]
        if scored_cands:
            scored_beam_concepts += 1
            if any(d.segment_only_exact for _segs, d in scored_cands):
                beam_exact_matches += 1
        scored_ned_cands = [
            (segs, float(d.segment_only_ned))
            for segs, d in cand_diags
            if d.segment_only_ned is not None
        ]
        if scored_ned_cands:
            _best_segs, best_ned = min(scored_ned_cands, key=lambda item: item[1])
            beam_neds.append(best_ned)

    return {
        "version": SEGMENT_ONLY_DIAGNOSTICS_VERSION,
        "node_id": evaluation.node_id,
        "has_superscript_tones_in_gold": has_superscript_tones,
        "beam_evaluated_from_full_beam": step is not None,
        "evaluated_concepts": evaluated_concepts,
        "scored_top_concepts": scored_top_concepts,
        "scored_beam_concepts": scored_beam_concepts,
        "segment_only_top_exact_matches": top_exact_matches,
        "segment_only_top_exact_rate": (
            top_exact_matches / evaluated_concepts if evaluated_concepts else 0.0
        ),
        "scored_segment_only_top_exact_rate": (
            top_exact_matches / scored_top_concepts if scored_top_concepts else None
        ),
        "mean_segment_only_top_ned": (
            sum(top_neds) / len(top_neds) if top_neds else None
        ),
        "segment_only_beam_exact_matches": beam_exact_matches,
        "segment_only_beam_exact_rate": (
            beam_exact_matches / evaluated_concepts if evaluated_concepts else 0.0
        ),
        "scored_segment_only_beam_exact_rate": (
            beam_exact_matches / scored_beam_concepts if scored_beam_concepts else None
        ),
        "mean_segment_only_beam_ned": (
            sum(beam_neds) / len(beam_neds) if beam_neds else None
        ),
    }


def summarize_segment_only_targets(
    target_summaries: Sequence[Mapping[str, object]],
    *,
    output_kinds: Sequence[str] | None = None,
) -> dict[str, object]:
    """Aggregate target-level `task01-v1` segment-only summaries across multiple targets."""
    planned = 0
    scored_top = 0
    scored_beam = 0
    top_matches = 0
    beam_matches = 0
    weighted_top_ned = 0.0
    weighted_beam_ned = 0.0
    any_tones = False

    committed_planned = 0
    committed_scored_top = 0
    committed_scored_beam = 0
    committed_top_matches = 0
    committed_beam_matches = 0
    committed_weighted_top_ned = 0.0
    committed_weighted_beam_ned = 0.0
    fallback_planned = 0
    fallback_top_matches = 0

    for idx, item in enumerate(target_summaries):
        any_tones = any_tones or bool(item.get("has_superscript_tones_in_gold"))
        eval_n = int(item.get("evaluated_concepts", 0))
        t_matches = int(item.get("segment_only_top_exact_matches", 0))
        b_matches = int(item.get("segment_only_beam_exact_matches", 0))
        st = int(item.get("scored_top_concepts", 0))
        sb = int(item.get("scored_beam_concepts", 0))
        t_ned = item.get("mean_segment_only_top_ned")
        b_ned = item.get("mean_segment_only_beam_ned")

        planned += eval_n
        top_matches += t_matches
        beam_matches += b_matches
        if st > 0 and t_ned is not None:
            scored_top += st
            weighted_top_ned += float(t_ned) * st
        if sb > 0 and b_ned is not None:
            scored_beam += sb
            weighted_beam_ned += float(b_ned) * sb

        if output_kinds is not None and idx < len(output_kinds):
            kind = output_kinds[idx]
            if kind == "committed":
                committed_planned += eval_n
                committed_top_matches += t_matches
                committed_beam_matches += b_matches
                if st > 0 and t_ned is not None:
                    committed_scored_top += st
                    committed_weighted_top_ned += float(t_ned) * st
                if sb > 0 and b_ned is not None:
                    committed_scored_beam += sb
                    committed_weighted_beam_ned += float(b_ned) * sb
            elif kind == "identity_fallback":
                fallback_planned += eval_n
                fallback_top_matches += t_matches

    out: dict[str, object] = {
        "version": SEGMENT_ONLY_DIAGNOSTICS_VERSION,
        "has_superscript_tones_in_gold": any_tones,
        "planned_concepts": planned,
        "scored_top_concepts": scored_top,
        "scored_beam_concepts": scored_beam,
        "segment_only_top_exact_matches": top_matches,
        "segment_only_top_exact_rate": (
            top_matches / planned if planned else None
        ),
        "mean_segment_only_top_ned": (
            weighted_top_ned / scored_top if scored_top else None
        ),
        "segment_only_beam_exact_matches": beam_matches,
        "segment_only_beam_exact_rate": (
            beam_matches / planned if planned else None
        ),
        "mean_segment_only_beam_ned": (
            weighted_beam_ned / scored_beam if scored_beam else None
        ),
    }
    if output_kinds is not None:
        out.update(
            {
                "committed_node_concepts": committed_planned,
                "committed_scored_top_concepts": committed_scored_top,
                "committed_scored_beam_concepts": committed_scored_beam,
                "committed_segment_only_top_exact_matches": committed_top_matches,
                "committed_segment_only_beam_exact_matches": committed_beam_matches,
                "conditional_committed_segment_only_top_exact_rate": (
                    committed_top_matches / committed_planned
                    if committed_planned
                    else None
                ),
                "conditional_committed_segment_only_beam_exact_rate": (
                    committed_beam_matches / committed_planned
                    if committed_planned
                    else None
                ),
                "conditional_committed_mean_segment_only_top_ned": (
                    committed_weighted_top_ned / committed_scored_top
                    if committed_scored_top
                    else None
                ),
                "conditional_committed_mean_segment_only_beam_ned": (
                    committed_weighted_beam_ned / committed_scored_beam
                    if committed_scored_beam
                    else None
                ),
                "end_to_end_model_segment_only_top_exact_rate": (
                    committed_top_matches / planned if planned else None
                ),
                "fallback_node_concepts": fallback_planned,
                "fallback_segment_only_top_exact_matches": fallback_top_matches,
            }
        )
    return out
